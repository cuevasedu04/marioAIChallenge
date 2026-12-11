"""Sistema experto: estimación de rasgos, base de reglas y máquina de estados de salto.

Ciclo de decisión por observación:
1. ``Estimador``: a partir de la escena y de su estado interno (fotograma anterior,
   enemigos seguidos) calcula hechos simbólicos: si Mario está en el suelo, su
   velocidad, el siguiente obstáculo y hueco, el enemigo más próximo con su tiempo
   hasta el contacto (TTC) y, en el aire, la separación prevista con ese enemigo
   al aterrizar.
2. ``BaseDeReglas``: todas las reglas cuya condición se cumple se activan y un
   criterio de resolución de conflictos elige la acción.
3. ``MaquinaSalto``: un salto mantiene A durante n fotogramas (la altura depende
   de n) y después lo suelta, porque el juego exige soltar A para volver a saltar.

Los umbrales se expresan en fotogramas (tiempo) y no en píxeles, así el mismo
criterio sirve caminando, corriendo o con salto de fotogramas.
"""

from dataclasses import asdict, dataclass, fields

import numpy as np

from agente.percepcion import COLUMNAS, FILAS, SOLIDO, TAM, Y0

SUELO, IMPULSO, AIRE = "suelo", "impulso", "aire"
REGLAS = ["enemigo", "hueco", "obstaculo", "atasco", "frenar_aire", "aterrizaje", "avanzar"]

# Física de caída medida en el emulador (px por fotograma)
GRAVEDAD, VY_MAX = 0.5, 5.0


@dataclass
class Parametros:
    """Parámetros de la base de reglas (genes del algoritmo genético)."""
    t_enemigo: float = 16.0      # saltar si el contacto con un enemigo ocurrirá en ≤ t fotogramas
    alto_enemigo: float = 24.0   # diferencia vertical máxima para considerar amenaza (px)
    salto_enemigo: int = 10      # fotogramas con A para saltar un enemigo
    t_hueco: float = 4.0         # saltar si el borde de un hueco está a ≤ t fotogramas
    salto_hueco: int = 20        # fotogramas con A para cruzar un hueco
    t_obstaculo: float = 8.0     # saltar si un obstáculo está a ≤ t fotogramas
    salto_base: int = 2          # fotogramas con A para un obstáculo de altura 0
    salto_por_altura: int = 5    # fotogramas adicionales por tile de altura
    margen_aterrizaje: float = 16.0  # px: frenar en el aire si se aterrizará así de cerca de un enemigo
    paciencia: int = 24          # fotogramas sin avanzar antes de declarar atasco
    correr: int = 0              # 1 = mantener B (velocidad de carrera)

    @classmethod
    def desde(cls, d):
        nombres = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in nombres})

    def como_dict(self):
        return asdict(self)


# Límites de búsqueda de cada gen (mínimo, máximo, entero)
LIMITES = {
    "t_enemigo": (2, 40, False),
    "alto_enemigo": (8, 48, False),
    "salto_enemigo": (1, 30, True),
    "t_hueco": (0, 20, False),
    "salto_hueco": (6, 36, True),
    "t_obstaculo": (0, 30, False),
    "salto_base": (1, 20, True),
    "salto_por_altura": (0, 10, True),
    "margen_aterrizaje": (0, 48, False),
    "paciencia": (6, 60, True),
    "correr": (0, 1, True),
}


@dataclass
class Rasgos:
    en_suelo: bool
    vy: float              # px/fotograma, negativo: sube
    vx: float              # px/fotograma (odometría visual)
    d_obstaculo: float     # px hasta el siguiente obstáculo a la altura de Mario
    alto_obstaculo: int    # tiles sólidos apilados sobre el nivel de los pies
    d_hueco: float         # px hasta el borde del siguiente hueco
    d_enemigo: float       # px hasta el enemigo más cercano delante de Mario
    dy_enemigo: float      # diferencia vertical de ese enemigo (positivo: más abajo)
    ttc_enemigo: float     # fotogramas hasta el contacto con ese enemigo
    separacion_aterrizaje: float  # px previstos entre Mario y el enemigo al aterrizar
    x_nivel: float         # posición estimada en el nivel


def tiempo_caida(altura, vy):
    """Fotogramas para descender ``altura`` px partiendo con velocidad ``vy``."""
    y, v, t = 0.0, vy, 0
    while y < altura and t < 90:
        v = min(v + GRAVEDAD, VY_MAX)
        y += max(v, 0)
        t += 1
    return t


class Estimador:
    """Calcula los rasgos y mantiene el estado necesario entre observaciones."""

    def __init__(self, k=1, alcance=6):
        self.k, self.alcance = k, alcance
        self.reiniciar()

    def reiniciar(self):
        self.y_previa = None
        self.x_previa = None
        self.vx = 0.0
        self.enemigos_previos = []     # (x izquierda en el nivel, y inferior, vx)

    def _seguir_enemigos(self, escena):
        """Asocia cada caja con la del fotograma anterior para estimar su velocidad."""
        actuales = []
        for ex0, ey0, ex1, ey1 in escena.enemigos:
            xn = escena.desplazamiento + ex0
            vx = -0.5                  # a priori: los Goombas caminan hacia la izquierda
            cand = [(abs(xn - px), pvx, px) for px, py, pvx in self.enemigos_previos
                    if abs(xn - px) <= 4 * self.k + 8 and abs(ey1 - py) <= 12]
            if cand:
                _, pvx, px = min(cand)
                vx = 0.5 * pvx + 0.5 * (xn - px) / self.k
            actuales.append((xn, ey1, vx))
        self.enemigos_previos = actuales
        return [v for _, _, v in actuales]

    def __call__(self, escena):
        rej = escena.rejilla
        mx0, my0, mx1, my1 = escena.mario
        k = self.k
        x_nivel = escena.desplazamiento + (mx0 + mx1) / 2
        vy = (my1 - self.y_previa) / k if self.y_previa is not None else 0.0
        if self.x_previa is not None:
            self.vx = 0.5 * self.vx + 0.5 * (x_nivel - self.x_previa) / k
        primera = self.y_previa is None
        self.y_previa, self.x_previa = my1, x_nivel
        vx_enemigos = self._seguir_enemigos(escena)

        fila_pie = escena.fila(my1 - 2)
        fila_cabeza = escena.fila(my0 + 2)
        c_ini, c_fin = max(escena.columna(mx0 + 3), 0), max(escena.columna(mx1 - 3), 0)

        # En el suelo: los pies están justo sobre el borde superior de un tile sólido y
        # Mario no sube (vy ≥ 0). No se exige vy = 0 para reaccionar desde el primer
        # fotograma del aterrizaje, aun con salto de fotogramas.
        alineado = (my1 - 1 - Y0) % TAM == 0
        fila_soporte = escena.fila(my1 + 1)
        soporte = alineado and 0 <= fila_soporte < FILAS and (rej[fila_soporte, c_ini: c_fin + 1] == SOLIDO).any()
        en_suelo = not primera and vy >= 0 and soporte

        # Obstáculos y huecos en las columnas siguientes
        d_obs, alto_obs, d_hueco = np.inf, 0, np.inf
        c_mario = escena.columna((mx0 + mx1) / 2)
        for c in range(max(c_mario, 0), min(c_mario + self.alcance + 1, COLUMNAS - 1)):
            borde = escena.x0 + TAM * c
            if borde + TAM <= mx1 - 2:          # columna ya debajo o detrás de Mario
                continue
            col = rej[:, c]
            if d_obs == np.inf and 0 <= fila_pie < FILAS and (col[max(fila_cabeza, 0): fila_pie + 1] == SOLIDO).any():
                d_obs = max(borde - mx1, 0)
                f = fila_pie
                while f >= 0 and col[f] == SOLIDO:
                    alto_obs += 1
                    f -= 1
            if d_hueco == np.inf and 0 <= fila_pie + 1 < FILAS and not (col[fila_pie + 1:] == SOLIDO).any():
                d_hueco = max(borde - mx1, 0)

        # Enemigo más cercano delante de Mario y tiempo hasta el contacto
        d_enem, dy_enem, ttc, caja, vx_e = np.inf, np.inf, np.inf, None, 0.0
        for (ex0, ey0, ex1, ey1), ve in zip(escena.enemigos, vx_enemigos):
            if ex1 <= mx0 - 4:                  # enemigo detrás de Mario
                continue
            dx = max(ex0 - mx1, 0)
            if dx < d_enem:
                d_enem, dy_enem, caja, vx_e = dx, ey1 - my1, (ex0, ey0, ex1, ey1), ve
        if caja is not None:
            cierre = max(self.vx - vx_e, 0.25)
            ttc = d_enem / cierre

        # En el aire: separación prevista con el enemigo cuando Mario aterrice
        separacion = np.inf
        if caja is not None and not en_suelo and vy >= 0:
            suelo = None
            for f in range(max(fila_pie + 1, 0), FILAS):
                if (rej[f, c_ini: c_fin + 1] == SOLIDO).any():
                    suelo = Y0 + TAM * f + 1
                    break
            if suelo is not None and abs(caja[3] - suelo) <= 8:
                t = tiempo_caida(suelo - my1, vy)
                separacion = d_enem - max(self.vx - vx_e, 0) * t if d_enem > 0 else -1.0

        return Rasgos(en_suelo, vy, self.vx, d_obs, alto_obs, d_hueco, d_enem, dy_enem, ttc,
                      separacion, x_nivel)


class MaquinaSalto:
    """SUELO → IMPULSO (A presionado n fotogramas) → AIRE (A suelto) → SUELO."""

    def __init__(self):
        self.reiniciar()

    def reiniciar(self):
        self.estado, self.restante = SUELO, 0

    def iniciar(self, fotogramas):
        self.estado, self.restante = IMPULSO, max(int(fotogramas), 1)

    def avanzar(self, rasgos, k=1):
        if self.estado == IMPULSO:
            self.restante -= k
            if self.restante <= 0:
                self.estado = AIRE
        elif self.estado == AIRE and rasgos.en_suelo:
            self.estado = SUELO
        elif self.estado == SUELO and not rasgos.en_suelo and rasgos.vy > 0:
            self.estado = AIRE          # cayó de una plataforma sin saltar


class BaseDeReglas:
    """Base de reglas de producción con agenda.

    Todas las reglas cuya condición se cumple se *activan*. Si se activan varias
    reglas de salto, el conflicto se resuelve con el salto más alto que exige
    alguna de ellas (así un enemigo frente a un tubo no provoca un salto corto).

    Los umbrales de tiempo se convierten a distancia con la velocidad de Mario y
    nunca son menores que lo que Mario avanza entre dos observaciones (``k``).
    """

    def __init__(self, parametros: Parametros, k=1):
        self.p, self.k = parametros, k

    def _cerca(self, distancia, t, vx):
        return distancia <= max(vx, 1.0) * max(t, self.k)

    def decidir(self, r: Rasgos, salto: MaquinaSalto, sin_avance: int):
        """Devuelve (regla decisora, acción, reglas activadas)."""
        p = self.p
        if salto.estado != SUELO or not r.en_suelo:
            # Control aéreo: si Mario aterrizará justo delante de un enemigo, frena
            # para caer más lejos; si caerá encima, sigue para aplastarlo.
            if salto.estado == AIRE and 0 <= r.separacion_aterrizaje < p.margen_aterrizaje:
                return "frenar_aire", "frenar", ["frenar_aire"]
            return "aterrizaje", "avanzar", ["aterrizaje"]
        agenda = []
        if r.ttc_enemigo <= max(p.t_enemigo, self.k) and abs(r.dy_enemigo) <= p.alto_enemigo:
            agenda.append(("enemigo", p.salto_enemigo))
        if self._cerca(r.d_hueco, p.t_hueco, r.vx):
            agenda.append(("hueco", p.salto_hueco))
        if self._cerca(r.d_obstaculo, p.t_obstaculo, r.vx):
            agenda.append(("obstaculo", p.salto_base + p.salto_por_altura * r.alto_obstaculo))
        if sin_avance >= p.paciencia:
            agenda.append(("atasco", max(p.salto_hueco, p.salto_base + p.salto_por_altura * 4)))
        activadas = [n for n, _ in agenda]
        if agenda:
            regla, fotogramas = max(agenda, key=lambda x: x[1])
            return regla, ("saltar", fotogramas), activadas
        return "avanzar", "avanzar", ["avanzar"]
