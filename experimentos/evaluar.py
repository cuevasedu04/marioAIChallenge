"""Protocolo experimental: compara la configuración inicial y la optimizada.

Condiciones (``agente.entorno.CONDICIONES``):
- determinista: inicio estándar, sin perturbaciones (3 repeticiones para comprobar
  que el resultado es reproducible);
- estocástica: 0-30 no-ops al inicio y acciones pegajosas con p = 0.25;
- salto4: 0-30 no-ops y cada acción se repite 4 fotogramas.

Las semillas de prueba (90 000 en adelante) no se usaron durante la optimización
(100 000 en adelante) ni en la validación (50 000 en adelante).

Guarda en resultados/evaluacion/: episodios.csv, resumen.csv, pruebas.json y
trayectorias.json (posición x por fotograma en la condición determinista).

Uso: python -m experimentos.evaluar [--episodios 100 --episodios-salto 50]
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy import stats

from agente.comun import RESULTADOS
from agente.entorno import CONDICIONES
from agente.episodio import crear_pool, ejecutar_episodio, evaluar_lote
from agente.interfaz import AgenteMario

SALIDA = RESULTADOS / "evaluacion"
CONFIGURACIONES = ["inicial", "optimizada"]


def wilson(exitos, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = exitos / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    m = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(c - m, 0.0), min(c + m, 1.0))


def resumir(df):
    filas = []
    for (cfg, cond), g in df.groupby(["configuracion", "condiciones"], sort=False):
        ok = g[g.completado]
        lo, hi = wilson(int(g.completado.sum()), len(g))
        filas.append({
            "configuracion": cfg, "condiciones": cond, "episodios": len(g),
            "tasa_finalizacion": g.completado.mean(), "ic95_inf": lo, "ic95_sup": hi,
            "progreso_medio": g.progreso.mean(), "progreso_max": g.progreso.max(),
            "x_max_medio": g.x_max.mean(),
            "fotogramas_exito_media": ok.fotogramas.mean() if len(ok) else np.nan,
            "fotogramas_exito_std": ok.fotogramas.std() if len(ok) > 1 else np.nan,
            "fotogramas_exito_min": ok.fotogramas.min() if len(ok) else np.nan,
            "fotogramas_media": g.fotogramas.mean(),
            "fallos_enemigo": int((g.causa == "contacto con enemigo").sum()),
            "fallos_hueco": int((g.causa == "caída a un hueco").sum()),
            "fallos_limite": int((g.causa == "límite de fotogramas").sum()),
            "segundos_por_episodio": g.segundos.mean(),
        })
    return pd.DataFrame(filas)


def pruebas(df):
    """Fisher exacta (tasa de finalización) y Mann-Whitney (fotogramas de éxitos)."""
    res = {}
    for cond in df.condiciones.unique():
        a = df[(df.configuracion == "inicial") & (df.condiciones == cond)]
        b = df[(df.configuracion == "optimizada") & (df.condiciones == cond)]
        if a.empty or b.empty or len(a) < 5:
            continue
        tabla = [[int(a.completado.sum()), int((~a.completado).sum())],
                 [int(b.completado.sum()), int((~b.completado).sum())]]
        r = {"tabla_exitos_fallos": tabla, "fisher_p": float(stats.fisher_exact(tabla)[1]),
             "progreso_mannwhitney_p": float(stats.mannwhitneyu(a.progreso, b.progreso).pvalue)}
        fa, fb = a[a.completado].fotogramas, b[b.completado].fotogramas
        if len(fa) > 1 and len(fb) > 1:
            r["fotogramas_mannwhitney_p"] = float(stats.mannwhitneyu(fa, fb).pvalue)
        res[cond] = r
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodios", type=int, default=100)
    ap.add_argument("--episodios-salto", type=int, default=50)
    ap.add_argument("--procesos", type=int, default=6)
    args = ap.parse_args()
    SALIDA.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    registros, trayectorias = [], {}

    # Determinista: tres repeticiones con trayectoria completa
    for cfg in CONFIGURACIONES:
        for rep in range(3):
            r = ejecutar_episodio(AgenteMario(cfg), CONDICIONES["determinista"], semilla=rep, trayectoria=True)
            trayectorias.setdefault(cfg, [int(x) for x in r.pop("trayectoria")])
            registros.append({"configuracion": cfg, **r})
        print(cfg, "determinista:", registros[-1]["causa"], registros[-1]["fotogramas"], flush=True)

    pool = crear_pool(args.procesos)
    for cond, n, base in [("estocastica", args.episodios, 90_000), ("salto4", args.episodios_salto, 95_000)]:
        for cfg in CONFIGURACIONES:
            res = evaluar_lote(cfg, cond, range(base, base + n), pool=pool)
            registros += [{"configuracion": cfg, **r} for r in res]
            g = pd.DataFrame(res)
            print(f"{cfg} {cond}: finalización {g.completado.mean():.2f}, progreso {g.progreso.mean():.3f}",
                  flush=True)
    pool.close()

    df = pd.DataFrame(registros).fillna({c: 0 for c in pd.DataFrame(registros).columns
                                         if c.startswith(("act_", "salto_"))})
    df.to_csv(SALIDA / "episodios.csv", index=False)
    resumen = resumir(df)
    resumen.to_csv(SALIDA / "resumen.csv", index=False)
    (SALIDA / "pruebas.json").write_text(json.dumps(pruebas(df), indent=2, ensure_ascii=False))
    (SALIDA / "trayectorias.json").write_text(json.dumps(trayectorias))
    (SALIDA / "meta.json").write_text(json.dumps({"minutos": (time.time() - t0) / 60,
                                                  "procesos": args.procesos}, indent=2))
    pd.set_option("display.width", 200)
    print(resumen[["configuracion", "condiciones", "episodios", "tasa_finalizacion", "ic95_inf", "ic95_sup",
                   "progreso_medio", "fotogramas_exito_media"]].to_string(index=False))
    print(json.dumps(pruebas(df), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
