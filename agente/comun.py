"""Rutas y constantes compartidas."""

from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
MODELOS = RAIZ / "modelos"
RESULTADOS = RAIZ / "resultados"
FIGURAS = RESULTADOS / "figuras"

ATLAS = MODELOS / "atlas_tiles.npz"
PARAMETROS = {
    "inicial": MODELOS / "parametros_inicial.json",
    "optimizada": MODELOS / "parametros_optimizada.json",
}

# Posición horizontal (píxeles del nivel) del asta de la bandera en el Mundo 1-1.
X_META = 3161
