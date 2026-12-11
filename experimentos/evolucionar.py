"""Optimización de los parámetros de la base de reglas con un algoritmo genético.

- Individuo: vector con los genes de ``Parametros`` (``agente.reglas.LIMITES``).
- Aptitud: media de
      progreso + completado + 0.5 · completado · (1 − fotogramas / límite)
  sobre K episodios en condiciones estocásticas (peso 0.75) y K/4 episodios con
  salto de 4 fotogramas (peso 0.25), para que el agente funcione aunque el
  evaluador repita las acciones. Todos los individuos de una generación usan las
  mismas semillas (números aleatorios comunes) y las semillas cambian en cada
  generación, para que no se premie memorizar un único escenario.
- Operadores: torneo (k = 3), cruza BLX-α (α = 0.5), mutación gaussiana
  (σ = 15 % del rango) y elitismo (los 2 mejores pasan sin cambios y se
  reevalúan con las semillas nuevas).
- Selección final: los 5 mejores de la última generación se reevalúan en un
  conjunto de validación de semillas distinto; el mejor se guarda como
  ``modelos/parametros_optimizada.json``.

Uso: python -m experimentos.evolucionar [--generaciones 15 --poblacion 24 --episodios 8]
"""

import argparse
import json
import os
import platform
import time

import numpy as np
import pandas as pd

from agente.comun import PARAMETROS, RESULTADOS
from agente.episodio import LIMITE_FOTOGRAMAS, _tarea, crear_pool
from agente.reglas import LIMITES, Parametros

GENES = list(LIMITES)
SALIDA = RESULTADOS / "evolucion"


PESOS = {"estocastica": 0.75, "salto4": 0.25}


def aptitud(resultados, limite=LIMITE_FOTOGRAMAS):
    df = pd.DataFrame(resultados)
    eficiencia = (df.completado * (1 - df.fotogramas / limite)).mean()
    return float(df.progreso.mean() + df.completado.mean() + 0.5 * eficiencia), df


def evaluar_generacion(individuos, semillas, pool):
    """Aptitud ponderada por condición de cada individuo.

    Todas las tareas de la generación se envían juntas al grupo de procesos.
    Devuelve una lista de (aptitud, resultados por episodio).
    """
    tareas, indice = [], []
    for i, p in enumerate(individuos):
        for cond in PESOS:
            sem = semillas if cond == "estocastica" else semillas[: max(len(semillas) // 4, 1)]
            tareas += [(p, cond, int(s), LIMITE_FOTOGRAMAS) for s in sem]
            indice += [(i, cond)] * len(sem)
    resultados = pool.map(_tarea, tareas, chunksize=1)
    salida = []
    for i in range(len(individuos)):
        total, partes = 0.0, []
        for cond, peso in PESOS.items():
            res = [r for (j, c), r in zip(indice, resultados) if j == i and c == cond]
            f, df = aptitud(res)
            total += peso * f
            partes.append(df)
        salida.append((total, pd.concat(partes, ignore_index=True)))
    return salida


def a_parametros(v):
    d = {}
    for g, x in zip(GENES, v):
        lo, hi, entero = LIMITES[g]
        x = float(np.clip(x, lo, hi))
        d[g] = int(round(x)) if entero else round(x, 2)
    return d


def aleatorio(rng):
    return np.array([rng.uniform(LIMITES[g][0], LIMITES[g][1]) for g in GENES])


def vector(d):
    return np.array([float(d[g]) for g in GENES])


def cruzar(a, b, rng, alfa=0.5):
    hijo = np.empty_like(a)
    for i, g in enumerate(GENES):
        if g == "correr":
            hijo[i] = a[i] if rng.random() < 0.5 else b[i]
            continue
        lo, hi = min(a[i], b[i]), max(a[i], b[i])
        d = hi - lo
        hijo[i] = rng.uniform(lo - alfa * d, hi + alfa * d)
    return hijo


def mutar(v, rng, prob, sigma=0.15):
    v = v.copy()
    for i, g in enumerate(GENES):
        if rng.random() < prob:
            lo, hi, _ = LIMITES[g]
            if g == "correr":
                v[i] = 1 - round(v[i])
            else:
                v[i] += rng.normal(0, sigma * (hi - lo))
    return np.array([np.clip(x, LIMITES[g][0], LIMITES[g][1]) for x, g in zip(v, GENES)])


def torneo(poblacion, aptitudes, rng, k=3):
    idx = rng.choice(len(poblacion), size=k, replace=False)
    return poblacion[max(idx, key=lambda i: aptitudes[i])]


def nombre_cpu():
    try:
        for linea in open("/proc/cpuinfo"):
            if linea.startswith("model name"):
                return linea.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generaciones", type=int, default=15)
    ap.add_argument("--poblacion", type=int, default=24)
    ap.add_argument("--episodios", type=int, default=8)
    ap.add_argument("--elite", type=int, default=2)
    ap.add_argument("--validacion", type=int, default=40)
    ap.add_argument("--procesos", type=int, default=6)
    ap.add_argument("--semilla", type=int, default=7)
    ap.add_argument("--reanudar", action="store_true", help="continúa desde el último punto de control")
    ap.add_argument("--lote", type=int, default=0, help="generaciones a procesar en esta ejecución (0 = todas)")
    args = ap.parse_args()

    rng = np.random.default_rng(args.semilla)
    SALIDA.mkdir(parents=True, exist_ok=True)
    inicial = json.loads(PARAMETROS["inicial"].read_text())
    poblacion = [vector(inicial)] + [aleatorio(rng) for _ in range(args.poblacion - 1)]
    prob_mut = 1 / len(GENES)
    registros, resumen = [], []
    gen_inicial, minutos_previos = 0, 0.0
    control = SALIDA / "punto_control.json"
    if args.reanudar and control.exists():
        c = json.loads(control.read_text())
        gen_inicial, minutos_previos = c["generacion"], c["minutos"]
        poblacion = [np.array(v) for v in c["poblacion"]]
        rng.bit_generator.state = c["rng"]
        registros = pd.read_csv(SALIDA / "historial.csv").query("generacion < @gen_inicial").to_dict("records")
        resumen = pd.read_csv(SALIDA / "resumen_generaciones.csv").query("generacion < @gen_inicial").to_dict("records")
        print(f"Reanudando en la generación {gen_inicial}", flush=True)
    t0 = time.time() - 60 * minutos_previos
    pool = crear_pool(args.procesos)

    for gen in range(gen_inicial, args.generaciones):
        # Punto de control: población y generador aleatorio al inicio de la generación
        control.write_text(json.dumps({"generacion": gen, "minutos": (time.time() - t0) / 60,
                                       "poblacion": [list(map(float, v)) for v in poblacion],
                                       "rng": rng.bit_generator.state}))
        if args.lote and gen - gen_inicial >= args.lote:
            pool.close()
            print(f"Pausa en la generación {gen}; continuar con --reanudar", flush=True)
            return
        semillas = [100_000 + 100 * gen + k for k in range(args.episodios)]
        aptitudes = []
        tg = time.time()
        individuos = [a_parametros(v) for v in poblacion]
        for i, (p, (f, df)) in enumerate(zip(individuos, evaluar_generacion(individuos, semillas, pool))):
            aptitudes.append(f)
            est = df[df.condiciones == "estocástica"]
            registros.append({"generacion": gen, "individuo": i, "aptitud": f,
                              "completado": est.completado.mean(), "progreso": est.progreso.mean(),
                              "completado_salto4": df[df.condiciones != "estocástica"].completado.mean(),
                              "fotogramas_exito": df[df.completado].fotogramas.mean() if df.completado.any() else np.nan,
                              **p})
        orden = np.argsort(aptitudes)[::-1]
        a = np.array(aptitudes)
        mejor = registros[-len(poblacion) + int(orden[0])]
        resumen.append({"generacion": gen, "aptitud_max": a.max(), "aptitud_media": a.mean(),
                        "aptitud_std": a.std(), "completado_mejor": mejor["completado"],
                        "completado_medio": float(np.mean([r["completado"] for r in registros[-len(poblacion):]])),
                        "completado_salto4_mejor": mejor["completado_salto4"],
                        "fotogramas_mejor": mejor["fotogramas_exito"], "segundos": time.time() - tg})
        print(f"gen {gen:2d}  máx {a.max():.3f}  media {a.mean():.3f}  completado(mejor) {mejor['completado']:.2f}/{mejor['completado_salto4']:.2f}"
              f"  fotogramas {mejor['fotogramas_exito']:.0f}  correr {mejor['correr']}  ({time.time() - tg:.0f} s)",
              flush=True)
        pd.DataFrame(registros).to_csv(SALIDA / "historial.csv", index=False)
        pd.DataFrame(resumen).to_csv(SALIDA / "resumen_generaciones.csv", index=False)
        if gen == args.generaciones - 1:
            break
        nueva = [poblacion[i] for i in orden[: args.elite]]
        while len(nueva) < args.poblacion:
            p1, p2 = torneo(poblacion, aptitudes, rng), torneo(poblacion, aptitudes, rng)
            hijo = cruzar(p1, p2, rng) if rng.random() < 0.9 else p1.copy()
            nueva.append(mutar(hijo, rng, prob_mut))
        poblacion = nueva

    # Selección final en un conjunto de validación independiente
    candidatos = [a_parametros(poblacion[i]) for i in orden[:5]]
    semillas_val = [50_000 + k for k in range(args.validacion)]
    validacion = []
    t_val = time.time()
    for i, (p, (f, df)) in enumerate(zip(candidatos, evaluar_generacion(candidatos, semillas_val, pool))):
        est = df[df.condiciones == "estocástica"]
        validacion.append({"candidato": i, "aptitud_validacion": f, "completado": est.completado.mean(),
                           "completado_salto4": df[df.condiciones != "estocástica"].completado.mean(),
                           "progreso": est.progreso.mean(),
                           "fotogramas_exito": df[df.completado].fotogramas.mean() if df.completado.any() else np.nan,
                           **p})
        print(f"validación candidato {i}: aptitud {f:.3f} completado {validacion[-1]['completado']:.2f}"
              f" / salto4 {validacion[-1]['completado_salto4']:.2f}", flush=True)
    pool.close()
    val = pd.DataFrame(validacion).sort_values("aptitud_validacion", ascending=False)
    val.to_csv(SALIDA / "validacion_candidatos.csv", index=False)
    elegido = Parametros.desde(val.iloc[0].to_dict()).como_dict()
    elegido = a_parametros(vector(elegido))
    PARAMETROS["optimizada"].write_text(json.dumps(elegido, indent=2))
    meta = {"generaciones": args.generaciones, "poblacion": args.poblacion, "episodios_por_individuo": args.episodios,
            "elite": args.elite, "prob_mutacion": prob_mut, "episodios_validacion": args.validacion,
            "semilla": args.semilla, "procesos": args.procesos, "pesos_condiciones": PESOS,
            "episodios_totales": (len(registros) * (args.episodios + max(args.episodios // 4, 1))
                                  + len(validacion) * (args.validacion + args.validacion // 4)),
            # Tiempo de cómputo: suma de las generaciones y la validación (no incluye pausas)
            "minutos": (sum(r["segundos"] for r in resumen) + time.time() - t_val) / 60, "cpu": nombre_cpu(),
            "nucleos_logicos": os.cpu_count(), "elegido": elegido}
    (SALIDA / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
