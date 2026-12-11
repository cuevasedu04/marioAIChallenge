"""Reconstruye el mapa de tiles sólidos del Mundo 1-1 y las posiciones de sus enemigos.

Usa el explorador de recolección de datos y la RAM (solo desarrollo). Guarda
resultados/mapa_nivel.npz y la figura resultados/figuras/mapa_nivel.png, que sirve
para ubicar las zonas donde fallan los agentes.

Uso: python -m herramientas.mapa_nivel
"""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from agente.comun import FIGURAS, RESULTADOS, X_META  # noqa: E402
from agente.episodio import ZONAS  # noqa: E402
from herramientas.construir_atlas import recorrido  # noqa: E402

COLUMNAS_NIVEL = 212


def main():
    mapa = np.full((13, COLUMNAS_NIVEL), -1, np.int8)
    enemigos = set()

    def registrar(et, obs):
        base = et["desplazamiento"] // 16
        for c in range(et["rejilla"].shape[1]):
            if base + c < COLUMNAS_NIVEL:
                mapa[:, base + c] = et["rejilla"][:, c]
        for x0, y0, _, _ in et["enemigos"]:
            enemigos.add((int((et["desplazamiento"] + x0) // 16), int((y0 - 32) // 16)))

    recorrido(semilla=0, registrar=registrar)
    huecos = [c for c in range(COLUMNAS_NIVEL) if mapa[11, c] == 0 and mapa[12, c] == 0]
    print("columnas de hueco:", huecos, "→ x =", [16 * c for c in huecos])
    RESULTADOS.mkdir(exist_ok=True)
    np.savez_compressed(RESULTADOS / "mapa_nivel.npz", mapa=mapa)

    FIGURAS.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(13, 2.4))
    img = np.where(mapa == 1, 0.25, 1.0)
    ax.imshow(img, cmap="gray", vmin=0, vmax=1, aspect="auto", extent=(0, 16 * COLUMNAS_NIVEL, 13, 0),
              interpolation="nearest")
    for i, (a, b, nombre) in enumerate(ZONAS):
        ax.axvspan(a, min(b, 16 * COLUMNAS_NIVEL), color="#2a78d6" if i % 2 else "#eb6834", alpha=0.08)
        ax.text((a + min(b, 3300)) / 2, 0.6, str(i + 1), ha="center", va="top", fontsize=8, color="#444")
    ax.axvline(X_META, color="#1baf7a", lw=1.5)
    ax.set_yticks([]); ax.set_xlabel("x del nivel (píxeles)")
    ax.set_xlim(0, 16 * COLUMNAS_NIVEL)
    plt.tight_layout()
    plt.savefig(FIGURAS / "mapa_nivel.png", dpi=160)
    print("enemigos (columna, fila) vistos:", sorted(enemigos)[:60])


if __name__ == "__main__":
    main()
