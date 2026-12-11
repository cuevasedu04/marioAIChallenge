"""Interfaz común del agente para el evaluador.

    agente = AgenteMario("optimizada")       # 1. inicializar (carga atlas y parámetros)
    agente.reiniciar()                       # 2. reiniciar el estado interno
    accion = agente.actuar(observacion)      # 3-4. recibir observación, devolver acción
    agente.finalizar()                       # 5. finalizar la ejecución

La observación es el fotograma RGB de 240×256×3 que devuelve gym-super-mario-bros
y la acción es un índice válido del espacio SIMPLE_MOVEMENT. También se ofrecen los
alias ``reset``, ``act`` y ``close``.
"""

import json
from collections import Counter

import numpy as np

from agente.comun import ATLAS, PARAMETROS
from agente.entorno import DERECHA, DERECHA_A, DERECHA_AB, DERECHA_B, IZQUIERDA, NOOP
from agente.percepcion import Atlas, Percepcion
from agente.reglas import IMPULSO, BaseDeReglas, Estimador, MaquinaSalto, Parametros

_ATLAS = None


def cargar_parametros(configuracion):
    if isinstance(configuracion, Parametros):
        return configuracion
    if isinstance(configuracion, dict):
        return Parametros.desde(configuracion)
    return Parametros.desde(json.loads(PARAMETROS[configuracion].read_text()))


class AgenteMario:
    """Agente autónomo: percepción → rasgos → reglas → máquina de salto → acción.

    ``fotogramas_por_accion``: fotogramas que dura cada acción si el evaluador
    aplica salto de fotogramas (los contadores internos se miden en fotogramas).
    """

    def __init__(self, configuracion="optimizada", fotogramas_por_accion=1):
        global _ATLAS
        if _ATLAS is None:
            _ATLAS = Atlas.cargar(ATLAS)
        self.parametros = cargar_parametros(configuracion)
        self.k = fotogramas_por_accion
        self.reglas = BaseDeReglas(self.parametros, self.k)
        self.percepcion = Percepcion(_ATLAS)
        self.estimador = Estimador(self.k)
        self.salto = MaquinaSalto()
        self.reiniciar()

    # -- ciclo de vida ------------------------------------------------------
    def reiniciar(self):
        self.percepcion.reiniciar()
        self.salto.reiniciar()
        self.estimador.reiniciar()
        self.mejor_x, self.sin_avance = -1.0, 0
        self.activaciones = Counter()     # fotogramas en que se activó cada regla
        self.saltos = Counter()           # saltos decididos por cada regla
        self.ultima = {}

    def finalizar(self):
        return {"activaciones": dict(self.activaciones), "saltos": dict(self.saltos)}

    # -- decisión -------------------------------------------------------------
    def actuar(self, observacion, info=None):
        """Acción para el fotograma ``observacion``. ``info`` se ignora: solo se usa la imagen."""
        escena = self.percepcion(np.asarray(observacion))
        self.ultima = {"escena": escena}
        if escena.mario is None:          # Mario parpadea o está fuera de pantalla
            self.activaciones["sin_mario"] += 1
            return self._botones(self.salto.estado == IMPULSO)

        r = self.estimador(escena)
        if r.x_nivel > self.mejor_x + 1:
            self.mejor_x, self.sin_avance = r.x_nivel, 0
        else:
            self.sin_avance += self.k

        self.salto.avanzar(r, self.k)
        regla, accion, activadas = self.reglas.decidir(r, self.salto, self.sin_avance)
        self.activaciones.update(activadas)
        if isinstance(accion, tuple):
            self.salto.iniciar(accion[1])
            self.saltos[regla] += 1
            if regla == "atasco":
                self.sin_avance = 0
        self.ultima.update(regla=regla, rasgos=r, estado=self.salto.estado)
        if accion == "esperar":
            return NOOP
        if accion == "frenar":
            return IZQUIERDA
        return self._botones(self.salto.estado == IMPULSO)

    def _botones(self, a):
        if self.parametros.correr:
            return DERECHA_AB if a else DERECHA_B
        return DERECHA_A if a else DERECHA

    # -- alias en inglés -----------------------------------------------------
    reset = reiniciar
    act = actuar
    close = finalizar
