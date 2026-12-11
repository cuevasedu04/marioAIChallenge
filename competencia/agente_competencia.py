"""Punto de entrada del agente para el evaluador del Mario AI Challenge.

El evaluador solo necesita importar ``crear_agente``:

    from competencia.agente_competencia import crear_agente
    agente = crear_agente()                  # 1. inicializar (carga atlas y parámetros)
    agente.reset()                           # 2. reiniciar el estado interno
    accion = agente.act(observacion)         # 3-4. observación RGB 240×256×3 → índice SIMPLE_MOVEMENT
    agente.close()                           # 5. finalizar

Si el evaluador repite cada acción k fotogramas (salto de fotogramas), se debe
indicar con ``crear_agente(fotogramas_por_accion=k)``.

Si el protocolo usa otro espacio de acciones, ``a_botones`` convierte la acción a
la lista de botones de la NES y ``a_indice`` la busca en otro espacio.
"""

from gym_super_mario_bros.actions import SIMPLE_MOVEMENT

from agente.interfaz import AgenteMario

CONFIGURACION_FINAL = "optimizada"


def crear_agente(configuracion=CONFIGURACION_FINAL, fotogramas_por_accion=1):
    return AgenteMario(configuracion, fotogramas_por_accion=fotogramas_por_accion)


def a_botones(indice):
    """Índice de SIMPLE_MOVEMENT → lista de botones, p. ej. ['right', 'A']."""
    return list(SIMPLE_MOVEMENT[indice])


def a_indice(indice, espacio):
    """Traduce un índice de SIMPLE_MOVEMENT al índice equivalente de otro espacio de acciones."""
    botones = set(SIMPLE_MOVEMENT[indice])
    for i, combo in enumerate(espacio):
        if set(combo) == botones:
            return i
    # Sin equivalente exacto: la combinación con más botones en común
    return max(range(len(espacio)), key=lambda i: len(botones & set(espacio[i])))
