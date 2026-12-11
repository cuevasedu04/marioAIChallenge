"""Entorno del Mundo 1-1, condiciones de evaluación y lectura de RAM para desarrollo.

La RAM se lee únicamente para etiquetar datos de la percepción, validar la
percepción y registrar métricas. El agente nunca la recibe: decide solo con el
fotograma RGB.
"""

import warnings

import numpy as np

warnings.filterwarnings("ignore", module="gym")
warnings.filterwarnings("ignore", category=DeprecationWarning)

from gym_super_mario_bros import SuperMarioBrosEnv  # noqa: E402
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT  # noqa: E402
from nes_py.wrappers import JoypadSpace  # noqa: E402

# Índices del espacio de acciones SIMPLE_MOVEMENT de gym-super-mario-bros.
NOOP, DERECHA, DERECHA_A, DERECHA_B, DERECHA_AB, SALTO, IZQUIERDA = range(7)
NOMBRES_ACCION = ["+".join(b) for b in SIMPLE_MOVEMENT]


def crear_entorno():
    """SuperMarioBros-1-1 (ROM original, un fotograma por paso) con SIMPLE_MOVEMENT."""
    return JoypadSpace(SuperMarioBrosEnv(rom_mode="vanilla", target=(1, 1)), SIMPLE_MOVEMENT)


def ram(env):
    return env.unwrapped.ram


# ----------------------------------------------------------------------------
# Verdad de referencia desde la RAM (solo desarrollo y métricas)
# ----------------------------------------------------------------------------

def desplazamiento(env):
    """Coordenada x del nivel en el borde izquierdo de la pantalla.

    Se usa el registro de desplazamiento que el juego envía a la PPU (0x073F). El
    fotograma que devuelve ``step`` se dibuja con el valor que tenía la RAM *antes*
    del paso, así que las etiquetas deben leerse antes de llamar a ``step``.
    """
    r = ram(env)
    return int(r[0x71A]) * 256 + int(r[0x73F])


def rejilla_ram(env, columnas=17):
    """Mapa de tiles sólidos (13 filas × columnas) alineado a la cuadrícula del nivel.

    La columna 0 es la primera celda cuyo borde izquierdo está en pantalla o justo
    antes; la fila r ocupa los píxeles y = 32 + 16 r.
    """
    r = ram(env)
    x0 = desplazamiento(env) // 16 * 16
    g = np.zeros((13, columnas), np.int8)
    for c in range(columnas):
        x = x0 + 16 * c
        pagina, sub = (x // 256) % 2, (x % 256) // 16
        for f in range(13):
            g[f, c] = r[0x500 + pagina * 208 + f * 16 + sub] != 0
    return g


def enemigos_ram(env):
    """Cajas (x0, y0, x1, y1) en pantalla de los enemigos activos."""
    r, izq = ram(env), desplazamiento(env)
    cajas = []
    for i in range(5):
        if r[0x0F + i]:
            x = int(r[0x6E + i]) * 256 + int(r[0x87 + i]) - izq
            y = int(r[0xCF + i]) + 9  # 8 px de desfase de la RAM más la línea de retraso de los sprites
            if -16 < x < 256:
                cajas.append((x, y, x + 16, y + 16))
    return cajas


def mario_ram(env):
    """Caja de Mario en pantalla (alto de 32 px cuando es grande)."""
    r = ram(env)
    x, y = int(r[0x3AD]), int(r[0x3B8])
    alto = 16 if r[0x754] else 32  # 0x754 = 1 cuando Mario es pequeño
    return (x, y + 33 - alto, x + 16, y + 33)  # los sprites se dibujan una línea abajo


def etiquetas(env):
    """Verdad de referencia del fotograma que producirá el siguiente ``step``."""
    s = desplazamiento(env)
    return {"x0": -(s % 16), "desplazamiento": s, "rejilla": rejilla_ram(env), "mario": mario_ram(env),
            "enemigos": enemigos_ram(env), "objeto": objeto_ram(env)}


def objeto_ram(env):
    """Caja del objeto especial (hongo, estrella) si está activo."""
    r = ram(env)
    if not r[0x14]:
        return None
    x = int(r[0x73]) * 256 + int(r[0x8C]) - desplazamiento(env)
    y = int(r[0xD4]) + 9
    return (x, y, x + 16, y + 16)


def causa_de_fallo(env, info):
    """Clasifica el final de un episodio sin bandera."""
    r = ram(env)
    if r[0xB5] > 1 or info.get("y_pos", 100) < 0:
        return "caída a un hueco"
    if r[0x0E] in (0x0B, 0x06):
        return "contacto con enemigo"
    return "otro"


# ----------------------------------------------------------------------------
# Condiciones de evaluación
# ----------------------------------------------------------------------------

class Condiciones:
    """Perturbaciones del protocolo experimental.

    - ``noops``: el entorno ejecuta entre 0 y ``noops`` fotogramas sin acción antes
      de ceder el control (inicio aleatorio).
    - ``pegajosas``: con probabilidad ``p`` el entorno repite la acción anterior en
      lugar de la elegida por el agente (Machado et al., 2018).
    - ``repeticion``: cada acción del agente se mantiene ``repeticion`` fotogramas y
      el agente solo observa el último (salto de fotogramas).
    """

    def __init__(self, nombre="determinista", noops=0, pegajosas=0.0, repeticion=1):
        self.nombre, self.noops, self.pegajosas, self.repeticion = nombre, noops, pegajosas, repeticion

    def __repr__(self):
        return f"Condiciones({self.nombre}, noops={self.noops}, p={self.pegajosas}, k={self.repeticion})"


CONDICIONES = {
    "determinista": Condiciones("determinista"),
    "estocastica": Condiciones("estocástica", noops=30, pegajosas=0.25),
    "salto4": Condiciones("salto de 4 fotogramas", noops=30, repeticion=4),
}
