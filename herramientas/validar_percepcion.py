"""Valida la percepción contra la RAM en fotogramas de un recorrido no usado para el atlas.

Mide la exactitud de la fase de desplazamiento, la exactitud de la rejilla de
sólidos, el error de localización de Mario y la sensibilidad y precisión de la
detección de enemigos. Guarda resultados/percepcion.json y una figura de ejemplo.

Uso: python -m herramientas.validar_percepcion
"""

import json
import time

import numpy as np

from agente.comun import ATLAS, FIGURAS, RESULTADOS
from agente.percepcion import COLUMNAS, SOLIDO, SPRITE, Atlas, Percepcion
from herramientas.construir_atlas import VALIDACION


def centro(c):
    return ((c[0] + c[2]) / 2, (c[1] + c[3]) / 2)


def main():
    d = dict(np.load(VALIDACION))
    per = Percepcion(Atlas.cargar(ATLAS))
    n = len(d["obs"])
    fase_ok, celdas_ok, celdas_tot, sprite_fondo = 0, 0, 0, 0
    err_mario, enem_vp, enem_fn, enem_fp, enem_cajas = [], 0, 0, 0, 0
    tiempos = []
    for i in range(n):
        t = time.perf_counter()
        per.reiniciar()              # muestras no consecutivas: sin odometría ni memoria
        esc = per(d["obs"][i])
        tiempos.append(time.perf_counter() - t)
        fase_ok += esc.x0 == d["x0"][i]
        # Rejilla: solo columnas completas y celdas sin sprites según la RAM
        completas = np.zeros(COLUMNAS, bool)
        completas[1 if d["x0"][i] < 0 else 0: COLUMNAS - 1] = True
        m = ~d["cubiertas"][i] & completas[None, :]
        pred = esc.rejilla == SOLIDO
        celdas_ok += int((pred == d["rejilla"][i].astype(bool))[m].sum())
        celdas_tot += int(m.sum())
        sprite_fondo += int((esc.rejilla == SPRITE)[m].sum())
        if esc.mario is not None:
            mc, rc = centro(esc.mario), centro(d["mario"][i])
            err_mario.append(abs(mc[0] - rc[0]))
        # Enemigos visibles en la zona de juego
        reales = [e for e in d["enemigos"][i] if e[1] >= 0 and -8 < e[0] < 248 and e[3] <= 240]
        # Un enemigo se considera detectado si alguna caja lo cubre (dos enemigos
        # juntos pueden compartir una caja); una caja es falsa si no cubre ninguno.
        def cubre(caja, e, m=4):
            cx, cy = centro(e)
            return caja[0] - m <= cx <= caja[2] + m and caja[1] - m <= cy <= caja[3] + m
        for r in reales:
            if any(cubre(k, r) for k in esc.enemigos):
                enem_vp += 1
            else:
                enem_fn += 1
        enem_cajas += len(esc.enemigos)
        enem_fp += sum(not any(cubre(k, r) for r in reales) for k in esc.enemigos)

    res = {
        "fotogramas": n,
        "exactitud_fase": fase_ok / n,
        "exactitud_celdas_solidas": celdas_ok / celdas_tot,
        "celdas_evaluadas": celdas_tot,
        "celdas_fondo_marcadas_sprite": sprite_fondo,
        "mario_detectado": len(err_mario) / n,
        "mario_error_x_medio_px": float(np.mean(err_mario)),
        "enemigos_verdaderos_positivos": enem_vp,
        "enemigos_falsos_negativos": enem_fn,
        "enemigos_falsos_positivos": enem_fp,
        "enemigos_sensibilidad": enem_vp / max(enem_vp + enem_fn, 1),
        "enemigos_cajas_totales": enem_cajas,
        "enemigos_precision": 1 - enem_fp / max(enem_cajas, 1),
        "tiempo_medio_ms": 1000 * float(np.mean(tiempos)),
    }
    RESULTADOS.mkdir(exist_ok=True)
    (RESULTADOS / "percepcion.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
