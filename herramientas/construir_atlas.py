"""Construye el atlas de plantillas de tiles de la percepción y un conjunto de validación.

Recorre el Mundo 1-1 con un explorador de recolección de datos (búsqueda aleatoria
con guardado y restauración del emulador) y etiqueta automáticamente cada celda de
16×16 con el mapa de tiles de la RAM: sólida si el metatile es distinto de cero.
Las celdas que se traslapan con Mario o con enemigos se descartan, porque no
muestran el fondo puro.

Este explorador solo genera datos de entrenamiento de la percepción; no forma
parte del agente ni se usa durante la evaluación.

Uso: python -m herramientas.construir_atlas [--recorridos 4]
"""

import argparse
import json
from collections import Counter, defaultdict

import numpy as np

from agente.comun import ATLAS, MODELOS, RAIZ, X_META
from agente.entorno import DERECHA, DERECHA_A, DERECHA_AB, DERECHA_B, NOOP, SALTO, crear_entorno, etiquetas
from agente.percepcion import COLUMNAS, FILAS, TAM, Y0, Atlas, a_entero, hashes_celdas

VALIDACION = RAIZ / "datos" / "validacion_percepcion.npz"
MACROS = [DERECHA, DERECHA, DERECHA_A, DERECHA_B, DERECHA_AB, DERECHA_AB, SALTO, NOOP]


def cajas_dinamicas(et):
    """Mario, enemigos y objeto especial (hongo, estrella) en pantalla."""
    return [et["mario"]] + et["enemigos"] + ([et["objeto"]] if et["objeto"] else [])


def celdas_cubiertas(cajas, x0):
    m = np.zeros((FILAS, COLUMNAS), bool)
    for bx0, by0, bx1, by1 in cajas:
        c0, c1 = (bx0 - 2 - x0) // TAM, (bx1 + 1 - x0) // TAM   # margen de 2 px
        f0, f1 = (by0 - 2 - Y0) // TAM, (by1 + 1 - Y0) // TAM
        m[max(f0, 0): max(f1 + 1, 0), max(c0, 0): max(c1 + 1, 0)] = True
    return m


def muerto(env, info, terminado):
    return terminado and not info["flag_get"]


def simular(env, secuencia, duracion):
    """Ejecuta una secuencia de macroacciones; devuelve (x final, vivo, bandera)."""
    info = {"x_pos": 0, "flag_get": False}
    for a in secuencia:
        for _ in range(duracion):
            _, _, term, info = env.step(a)
            if term:
                return info["x_pos"], not muerto(env, info, term), info["flag_get"]
    return info["x_pos"], True, False


def recorrido(semilla, registrar, horizonte=6, duracion=8, intentos=20, max_pasos=6000):
    """Explorador de datos: elige la mejor de varias secuencias aleatorias y avanza."""
    rng = np.random.default_rng(semilla)
    env = crear_entorno()
    obs = env.reset()
    nes = env.unwrapped
    pasos, info = 0, {"x_pos": 0, "flag_get": False}
    while pasos < max_pasos and not info["flag_get"]:
        nes._backup()
        mejor, mejor_x = None, -1
        for _ in range(intentos):
            sec = rng.choice(MACROS, size=horizonte)
            x, vivo, bandera = simular(env, sec, duracion)
            puntaje = x + (10_000 if bandera else 0) if vivo else -1
            if puntaje > mejor_x:
                mejor, mejor_x = sec, puntaje
            nes._restore()
            nes.done = False
        if mejor_x < 0:          # ninguna secuencia sobrevive: retroceder un poco
            mejor = [NOOP, NOOP]
        for a in mejor[:2]:
            for _ in range(duracion):
                previas = etiquetas(env)        # el fotograma se dibuja con la RAM previa al paso
                obs, _, term, info = env.step(a)
                pasos += 1
                registrar(previas, obs)
                if term:
                    break
            if term:
                break
        if term and not info["flag_get"]:
            break
    env.close()
    return info, pasos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recorridos", type=int, default=4)
    ap.add_argument("--cada", type=int, default=6, help="fotogramas entre muestras de validación")
    args = ap.parse_args()

    conteo = defaultdict(Counter)
    uniforme = {}
    val_obs, val_x0, val_rej, val_cub, val_mario, val_enem = [], [], [], [], [], []
    resumen = []

    for k in range(args.recorridos):
        validar = k == args.recorridos - 1      # el último recorrido no alimenta el atlas
        contador = [0]

        def registrar(et, obs, validar=validar, contador=contador):
            x0, rej = et["x0"], et["rejilla"]
            cub = celdas_cubiertas(cajas_dinamicas(et), x0)
            if validar:
                contador[0] += 1
                if contador[0] % args.cada == 0:
                    val_obs.append(obs.copy()); val_x0.append(x0); val_rej.append(rej); val_cub.append(cub)
                    val_mario.append(et["mario"])
                    e = et["enemigos"]
                    val_enem.append(np.array(e + [(-1, -1, -1, -1)] * (5 - len(e)), np.int16))
                return
            px = a_entero(obs)
            h = hashes_celdas(px, x0)
            completas = np.zeros(COLUMNAS, bool)
            completas[1 if x0 < 0 else 0: COLUMNAS - 1] = True
            for f in range(FILAS):
                for c in np.nonzero(completas)[0]:
                    if cub[f, c]:
                        continue
                    clave = int(h[f, c])
                    conteo[clave][int(rej[f, c])] += 1
                    if clave not in uniforme:
                        y, x = Y0 + TAM * f, x0 + TAM * c
                        uniforme[clave] = bool((px[y:y + TAM, x:x + TAM] == px[y, x]).all())

        info, pasos = recorrido(semilla=k, registrar=registrar)
        resumen.append({"recorrido": k, "uso": "validación" if validar else "atlas",
                        "x_max": int(info["x_pos"]), "bandera": bool(info["flag_get"]), "fotogramas": pasos})
        print(resumen[-1], f"plantillas: {len(conteo)}")

    claves = list(conteo)
    clases = [conteo[c].most_common(1)[0][0] for c in claves]
    conflictos = sum(len(conteo[c]) > 1 for c in claves)
    atlas = Atlas(np.array(claves, np.uint64), clases, [uniforme[c] for c in claves])
    MODELOS.mkdir(exist_ok=True)
    atlas.guardar(ATLAS)
    VALIDACION.parent.mkdir(exist_ok=True)
    np.savez_compressed(VALIDACION, obs=np.array(val_obs), x0=np.array(val_x0), rejilla=np.array(val_rej),
                        cubiertas=np.array(val_cub), mario=np.array(val_mario), enemigos=np.array(val_enem))
    meta = {"plantillas": len(atlas), "solidas": int(np.sum(atlas.clases == 1)),
            "conflictos_de_etiqueta": conflictos, "observaciones": int(sum(sum(c.values()) for c in conteo.values())),
            "fotogramas_validacion": len(val_obs), "recorridos": resumen, "x_meta": X_META}
    (MODELOS / "atlas_tiles.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
