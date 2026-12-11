"""Ejecución de episodios con el protocolo experimental y registro de métricas."""

import time

import numpy as np

from agente.comun import X_META
from agente.entorno import NOOP, causa_de_fallo, crear_entorno

LIMITE_FOTOGRAMAS = 5000

# Zonas del Mundo 1-1 (x del nivel) para describir dónde ocurren los fallos.
ZONAS = [
    (0, 430, "inicio y primer Goomba"),
    (430, 1000, "tubos y Goombas"),
    (1000, 1150, "primer hueco"),
    (1150, 1440, "bloques y segundo hueco"),
    (1440, 2100, "Goombas en grupo y Koopa"),
    (2100, 2300, "primera pirámide de escalones"),
    (2300, 2560, "pirámide con hueco"),
    (2560, 2900, "último tubo y Goombas finales"),
    (2900, 4000, "escalera final y bandera"),
]


def zona(x):
    for a, b, nombre in ZONAS:
        if a <= x < b:
            return nombre
    return "desconocida"


def ejecutar_episodio(agente, condiciones, semilla, env=None, limite=LIMITE_FOTOGRAMAS,
                      trayectoria=False, fotogramas=None):
    """Juega un intento completo. Devuelve un diccionario de métricas.

    ``fotogramas``: lista opcional donde se guardan las observaciones (para video).
    """
    propio = env is None
    env = env or crear_entorno()
    rng = np.random.default_rng(semilla)
    obs = env.reset()
    info = {"x_pos": 40, "flag_get": False}
    n_noops = int(rng.integers(0, condiciones.noops + 1)) if condiciones.noops else 0
    for _ in range(n_noops):
        obs, _, _, info = env.step(NOOP)
    agente.reiniciar()
    t0 = time.perf_counter()
    previa, x_max, pasos, repetidas, recompensa = NOOP, 0, 0, 0, 0.0
    xs = []
    terminado = False
    while pasos < limite and not terminado:
        accion = agente.actuar(obs, info)
        if condiciones.pegajosas and rng.random() < condiciones.pegajosas:
            accion, repetidas = previa, repetidas + 1
        previa = accion
        for _ in range(condiciones.repeticion):
            obs, r, terminado, info = env.step(accion)
            recompensa += r
            pasos += 1
            x_max = max(x_max, info["x_pos"])
            if trayectoria:
                xs.append(info["x_pos"])
            if fotogramas is not None:
                fotogramas.append(obs.copy())
            if terminado or pasos >= limite:
                break
    bandera = bool(info["flag_get"])
    if bandera:
        x_max, causa = max(x_max, X_META), "completado"
    elif not terminado:
        causa = "límite de fotogramas"
    else:
        causa = causa_de_fallo(env, info)
    resumen = agente.finalizar()
    res = {
        "semilla": semilla,
        "condiciones": condiciones.nombre,
        "noops": n_noops,
        "completado": bandera,
        "x_max": int(x_max),
        "progreso": min(x_max / X_META, 1.0),
        "fotogramas": pasos,
        "causa": causa,
        "zona_fallo": "" if bandera else zona(info["x_pos"]),
        "x_final": int(info["x_pos"]),
        "recompensa_entorno": recompensa,
        "acciones_repetidas": repetidas,
        "segundos": time.perf_counter() - t0,
        **{f"act_{k}": v for k, v in resumen["activaciones"].items()},
        **{f"salto_{k}": v for k, v in resumen["saltos"].items()},
    }
    if trayectoria:
        res["trayectoria"] = xs
    if propio:
        env.close()
    return res


# ----------------------------------------------------------------------------
# Lotes de episodios en paralelo
# ----------------------------------------------------------------------------

_TRABAJADOR = {}


def _iniciar_trabajador():
    import warnings
    warnings.filterwarnings("ignore")
    _TRABAJADOR["env"] = crear_entorno()


def _tarea(args):
    from agente.entorno import CONDICIONES
    from agente.interfaz import AgenteMario
    parametros, condicion, semilla, limite = args
    cond = CONDICIONES[condicion]
    agente = AgenteMario(parametros, fotogramas_por_accion=cond.repeticion)
    return ejecutar_episodio(agente, cond, semilla, env=_TRABAJADOR["env"], limite=limite)


def evaluar_lote(parametros, condicion, semillas, procesos=6, limite=LIMITE_FOTOGRAMAS, pool=None):
    """Ejecuta un episodio por semilla; ``parametros`` es un dict o el nombre de una configuración."""
    tareas = [(parametros, condicion, int(s), limite) for s in semillas]
    if pool is not None:
        return pool.map(_tarea, tareas)
    from multiprocessing import Pool
    with Pool(procesos, initializer=_iniciar_trabajador) as p:
        return p.map(_tarea, tareas)


def crear_pool(procesos=6):
    from multiprocessing import Pool
    return Pool(procesos, initializer=_iniciar_trabajador)
