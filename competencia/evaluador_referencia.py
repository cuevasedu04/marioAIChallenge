"""Evaluador de referencia con el entorno estándar de gym-super-mario-bros.

Reproduce un protocolo de competencia típico: entorno ``SuperMarioBros-1-1-v0``
con ``JoypadSpace(SIMPLE_MOVEMENT)``, varios intentos independientes, un límite de
fotogramas por intento y métricas comunes (finalización, progreso normalizado y
fotogramas). El evaluador no modifica la RAM ni el estado del juego; el agente
solo recibe el fotograma.

Uso:
    python -m competencia.evaluador_referencia --intentos 5
    python -m competencia.evaluador_referencia --intentos 1 --ver      # demostración en ventana
    python -m competencia.evaluador_referencia --salto 4               # evaluador con salto de fotogramas
"""

import argparse
import json
import time
import warnings

warnings.filterwarnings("ignore")

import gym_super_mario_bros  # noqa: E402
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT  # noqa: E402
from nes_py.wrappers import JoypadSpace  # noqa: E402

from competencia.agente_competencia import crear_agente  # noqa: E402

X_META = 3161


def jugar(agente, ver=False, salto=1, limite=5000, noops=0):
    modo = "human" if ver else None
    env = JoypadSpace(gym_super_mario_bros.make("SuperMarioBros-1-1-v0", apply_api_compatibility=True,
                                                render_mode=modo), SIMPLE_MOVEMENT)
    obs, info = env.reset()
    for _ in range(noops):
        obs, _, _, _, info = env.step(0)
    agente.reset()
    fotogramas, x_max, fin = 0, 0, False
    info = {"x_pos": 0, "flag_get": False, **info}
    while fotogramas < limite and not fin:
        accion = agente.act(obs)
        for _ in range(salto):
            obs, _, term, trunc, info = env.step(accion)
            fotogramas += 1
            x_max = max(x_max, info["x_pos"])
            fin = term or trunc
            if fin or fotogramas >= limite:
                break
    agente.close()
    env.close()
    return {"completado": bool(info["flag_get"]), "progreso": round(min(x_max / X_META, 1.0), 4),
            "x_max": int(x_max), "fotogramas": fotogramas}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--intentos", type=int, default=5)
    ap.add_argument("--salto", type=int, default=1, help="fotogramas por acción del evaluador")
    ap.add_argument("--limite", type=int, default=5000)
    ap.add_argument("--noops", type=int, default=0)
    ap.add_argument("--ver", action="store_true", help="muestra el juego en una ventana")
    ap.add_argument("--config", default="optimizada")
    args = ap.parse_args()
    agente = crear_agente(args.config, fotogramas_por_accion=args.salto)     # inicialización
    resultados = []
    for i in range(args.intentos):
        t = time.time()
        r = jugar(agente, args.ver, args.salto, args.limite, args.noops)
        r["segundos"] = round(time.time() - t, 1)
        resultados.append(r)
        print(f"intento {i + 1}: {json.dumps(r, ensure_ascii=False)}", flush=True)
    n = len(resultados)
    exitos = [r for r in resultados if r["completado"]]
    print(json.dumps({
        "tasa_finalizacion": len(exitos) / n,
        "progreso_maximo": max(r["progreso"] for r in resultados),
        "progreso_medio": sum(r["progreso"] for r in resultados) / n,
        "fotogramas_exito_medio": (sum(r["fotogramas"] for r in exitos) / len(exitos)) if exitos else None,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
