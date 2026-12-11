"""Percepción: del fotograma RGB (240×256×3) a una escena discreta.

El fondo de la NES se dibuja en metatiles de 16×16 alineados a la cuadrícula del
nivel. Si se conoce el desplazamiento horizontal módulo 16 (la *fase*), cada celda
de la pantalla coincide exactamente con una plantilla de fondo conocida. Un atlas
aprendido asocia el hash de cada plantilla con su clase (vacía o sólida). Las
celdas que no coinciden con ninguna plantilla contienen un sprite: Mario (por sus
colores) o un objeto dinámico, que se trata como enemigo.

Representación resultante (``Escena``):
- ``rejilla``: 13 filas × 16 columnas con VACIO, SOLIDO o SPRITE, alineada al nivel.
- ``x0``: coordenada en pantalla del borde izquierdo de la columna 0 (de −15 a 0).
- ``mario``: caja (x0, y0, x1, y1) en pantalla o ``None``.
- ``enemigos``: cajas de los grupos de celdas SPRITE ajenas a Mario.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

VACIO, SOLIDO, SPRITE = 0, 1, 2
FILAS, TAM, Y0 = 13, 16, 32          # la fila 0 de la rejilla empieza en y = 32
COLUMNAS = 17                        # 16 celdas completas más una parcial

# Colores de Mario que no usa ningún tile de fondo del Mundo 1-1 (rojo y café);
# el color piel también aparece en los bloques «?».
COLORES_MARIO = np.array([0xF83800, 0xAC7C00], np.uint32)
PIEL = 0xFCA044
CIELO = 0x6888FC
BLANCO = 0xFCFCFC

# Pesos del hash. La primera fila de cada celda no se usa: los sprites se dibujan
# una línea más abajo y un personaje parado invade 1 px el tile sobre el que está.
_PESOS = np.random.default_rng(1985).integers(1, 2**63, size=TAM * TAM, dtype=np.uint64)
_PESOS[:TAM] = 0
COLUMNAS_NIVEL = 256


def a_entero(obs):
    """RGB uint8 (H, W, 3) → entero 0xRRGGBB por píxel (H, W) uint32."""
    return (obs[..., 0].astype(np.uint32) << 16) | (obs[..., 1].astype(np.uint32) << 8) | obs[..., 2]


def hashes_celdas(px, x0, filas=slice(0, FILAS)):
    """Hash de 64 bits de cada celda de 16×16 para la fase ``x0`` (−15…0).

    Devuelve (filas, COLUMNAS) uint64. Las celdas que salen de la pantalla se
    rellenan con un valor que no existe en el atlas.
    """
    f0, f1 = filas.start, filas.stop
    zona = px[Y0 + TAM * f0: Y0 + TAM * f1]
    ancho = COLUMNAS * TAM
    lienzo = np.full((zona.shape[0], ancho), 0xFFFFFFFF, np.uint64)
    ini = -x0
    lienzo[:, ini: ini + min(256, ancho - ini)] = zona[:, : ancho - ini]
    celdas = lienzo.reshape(f1 - f0, TAM, COLUMNAS, TAM).transpose(0, 2, 1, 3).reshape(f1 - f0, COLUMNAS, -1)
    return celdas @ _PESOS          # aritmética módulo 2^64


class Atlas:
    """Diccionario hash de plantilla → clase de fondo (VACIO o SOLIDO)."""

    def __init__(self, claves, clases, uniformes):
        orden = np.argsort(claves)
        self.claves = np.asarray(claves, np.uint64)[orden]
        self.clases = np.asarray(clases, np.int8)[orden]
        self.uniformes = np.asarray(uniformes, bool)[orden]

    @classmethod
    def cargar(cls, ruta):
        d = np.load(ruta)
        return cls(d["claves"], d["clases"], d["uniformes"])

    def guardar(self, ruta):
        np.savez_compressed(ruta, claves=self.claves, clases=self.clases, uniformes=self.uniformes)

    def __len__(self):
        return len(self.claves)

    def buscar(self, h):
        """Clase de cada hash; SPRITE si no está en el atlas. También indica uniformidad."""
        i = np.clip(np.searchsorted(self.claves, h), 0, len(self.claves) - 1)
        hallado = self.claves[i] == h
        clase = np.where(hallado, self.clases[i], SPRITE).astype(np.int8)
        return clase, hallado & ~self.uniformes[i]


@dataclass
class Escena:
    rejilla: np.ndarray
    x0: int
    mario: tuple | None
    enemigos: list = field(default_factory=list)
    coincidencias: int = 0
    desplazamiento: int = 0      # odometría: píxeles que ha avanzado la pantalla

    def columna(self, x):
        """Columna de la rejilla que contiene la coordenada de pantalla x."""
        return int((x - self.x0) // TAM)

    @staticmethod
    def fila(y):
        return int((y - Y0) // TAM)


class Percepcion:
    """Convierte fotogramas en escenas.

    Estado interno: la fase anterior (para desempatar), la odometría (desplazamiento
    acumulado de la pantalla, que se deduce de los cambios de fase) y una memoria
    de las celdas del nivel ya vistas. La memoria permite clasificar una celda
    sólida aunque Mario la tape en el fotograma actual.
    """

    def __init__(self, atlas):
        self.atlas = atlas
        self.reiniciar()

    def reiniciar(self):
        self.fase, self.desplazamiento, self.iniciada = 0, 0, False
        self.mario_previo = None
        self.memoria = np.full((FILAS, COLUMNAS_NIVEL), -1, np.int8)

    def estimar_fase(self, px, minimo=3):
        """Fase de desplazamiento del fotograma.

        La pantalla solo avanza unos píxeles por fotograma, así que primero se prueban
        la fase anterior y las siguientes; se acepta la primera con al menos
        ``minimo`` celdas no uniformes reconocidas en las tres filas inferiores. Una
        fase equivocada casi nunca produce coincidencias. Si ninguna cercana sirve, se
        busca la mejor entre las 16.
        """
        filas = slice(FILAS - 3, FILAS)
        cercanas = [-((-self.fase + k) % TAM) for k in range(7)]
        for x0 in cercanas:
            p = int(self.atlas.buscar(hashes_celdas(px, x0, filas))[1].sum())
            if p >= minimo:
                return x0, p
        mejor, puntos = self.fase, -1
        for x0 in range(-15, 1):
            p = int(self.atlas.buscar(hashes_celdas(px, x0, filas))[1].sum())
            if p > puntos:
                mejor, puntos = x0, p
        return mejor, puntos

    def __call__(self, obs):
        px = a_entero(obs)
        x0, puntos = self.estimar_fase(px)
        if self.iniciada:
            self.desplazamiento += (self.fase - x0) % TAM      # la pantalla solo avanza
        self.fase, self.iniciada = x0, True
        rejilla, _ = self.atlas.buscar(hashes_celdas(px, x0))
        # Columnas parciales en los bordes de la pantalla: no se pueden comparar
        # con el atlas y quedan lejos de Mario, así que se consideran vacías.
        visibles = np.ones(COLUMNAS, bool)
        visibles[COLUMNAS - 1] = False
        if x0 < 0:
            visibles[0] = False
        rejilla[:, ~visibles] = VACIO
        # Memoria del nivel: la columna 0 de la rejilla es la columna base del nivel
        base = self.desplazamiento // TAM
        cols = np.arange(COLUMNAS) + base
        ok = visibles & (cols < COLUMNAS_NIVEL)
        vista = self.memoria[:, cols[ok]]
        actual = rejilla[:, ok]
        self.memoria[:, cols[ok]] = np.where(actual == SPRITE, vista, actual)
        rejilla[:, ok] = np.where((actual == SPRITE) & (vista == SOLIDO), SOLIDO, actual)
        mario = self._mario(px)
        enemigos = self._enemigos(px, rejilla, x0, mario)
        return Escena(rejilla, x0, mario, enemigos, puntos, self.desplazamiento)

    def _mario(self, px):
        """Caja de Mario: componente conexa de sus colores más cercana a la anterior.

        El hongo y otros objetos comparten el rojo de Mario; separar componentes y
        seguir la posición previa evita mezclarlos.
        """
        zona = px[Y0:]
        mascara = np.isin(zona, COLORES_MARIO)
        if mascara.sum() < 12:
            return None
        etiquetas, n = ndimage.label(ndimage.binary_dilation(mascara, iterations=2), structure=np.ones((3, 3)))
        objetos = ndimage.find_objects(etiquetas)
        candidatos = []
        for i, sl in enumerate(objetos, start=1):
            pix = int((mascara[sl] & (etiquetas[sl] == i)).sum())
            if pix < 12:
                continue
            cy, cx = (sl[0].start + sl[0].stop) / 2 + Y0, (sl[1].start + sl[1].stop) / 2
            if self.mario_previo is not None:
                px0, py0, px1, py1 = self.mario_previo
                costo = abs(cx - (px0 + px1) / 2) + abs(cy - (py0 + py1) / 2)
            else:
                costo = -pix
            candidatos.append((costo, sl))
        if not candidatos:
            return None
        sl = min(candidatos, key=lambda c: c[0])[1]
        ys, xs = sl
        y0, y1, x0, x1 = ys.start, ys.stop, xs.start, xs.stop
        ventana = zona[y0:y1, x0:x1]
        yy, xx = np.nonzero(np.isin(ventana, COLORES_MARIO) | (ventana == PIEL))
        caja = (x0 + int(xx.min()), y0 + int(yy.min()) + Y0, x0 + int(xx.max()) + 1, y0 + int(yy.max()) + 1 + Y0)
        self.mario_previo = caja
        return caja

    @staticmethod
    def _enemigos(px, rejilla, x0, mario):
        """Agrupa celdas SPRITE contiguas que no pertenecen a Mario ni son solo texto."""
        sprite = rejilla == SPRITE
        if mario is not None:
            mx0, my0, mx1, my1 = mario
            c0, c1 = int((mx0 - x0) // TAM), int((mx1 - 1 - x0) // TAM)
            f0, f1 = int((my0 - Y0) // TAM), int((my1 - 1 - Y0) // TAM)
            sprite[max(f0, 0): f1 + 1, max(c0, 0): c1 + 1] = False
        cajas = []
        visto = np.zeros_like(sprite)
        for f, c in zip(*np.nonzero(sprite)):
            if visto[f, c]:
                continue
            # componente conexa (4 vecinos)
            pila, comp = [(f, c)], []
            visto[f, c] = True
            while pila:
                a, b = pila.pop()
                comp.append((a, b))
                for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    na, nb = a + da, b + db
                    if 0 <= na < FILAS and 0 <= nb < COLUMNAS and sprite[na, nb] and not visto[na, nb]:
                        visto[na, nb] = True
                        pila.append((na, nb))
            fs = [a for a, _ in comp]
            cs = [b for _, b in comp]
            x_ini, x_fin = x0 + TAM * min(cs), x0 + TAM * (max(cs) + 1)
            y_ini, y_fin = Y0 + TAM * min(fs), Y0 + TAM * (max(fs) + 1)
            zona = px[y_ini:y_fin, max(x_ini, 0):min(x_fin, 256)]
            colores = set(np.unique(zona).tolist()) - {CIELO}
            if not colores or colores <= {BLANCO}:   # puntaje flotante o celda vacía
                continue
            # caja ajustada a los píxeles que no son cielo
            ys, xs = np.nonzero(zona != CIELO)
            caja = (max(x_ini, 0) + int(xs.min()), y_ini + int(ys.min()),
                    max(x_ini, 0) + int(xs.max()) + 1, y_ini + int(ys.max()) + 1)
            if caja[2] - caja[0] >= 4 and caja[3] - caja[1] >= 4:   # descarta restos de 1-3 px
                cajas.append(caja)
        return cajas
