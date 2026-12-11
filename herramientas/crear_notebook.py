"""Genera notebooks/experimentacion.ipynb (después se ejecuta con nbconvert).

Uso:
    python -m herramientas.crear_notebook
    jupyter nbconvert --to notebook --execute --inplace notebooks/experimentacion.ipynb
"""

import nbformat as nbf

from agente.comun import RAIZ

C = []
md = lambda t: C.append(nbf.v4.new_markdown_cell(t.strip()))
code = lambda t: C.append(nbf.v4.new_code_cell(t.strip()))

md("""
# Agente experto para el Mundo 1-1 de Super Mario Bros.: experimentación

Notebook del proyecto *Mario AI Challenge*. Documenta:

1. Representación del problema
2. Estrategia seleccionada
3. Configuración inicial
4. Procedimiento de optimización (algoritmo genético)
5. Segunda configuración experimental
6. Resultados de ambas configuraciones
7. Gráficas y tablas comparativas
8. Análisis de errores
9. Selección del agente final

Usa los módulos del repositorio (`agente/`, `herramientas/`, `experimentos/`). Por defecto **lee los resultados ya calculados** en `resultados/`, porque la evolución tarda más de una hora en CPU; para repetir cada etapa se indica el comando. Las celdas que juegan episodios en vivo tardan unos segundos.
""")
md("## 0. Entorno")
code("""
import os, sys, json, platform
from pathlib import Path
if "google.colab" in sys.modules and not Path("marioAIChallenge").exists():
    !git clone https://github.com/cuevasedu04/marioAIChallenge.git
    %pip install -q -r marioAIChallenge/requirements.txt
raiz = Path.cwd()
for c in [raiz, raiz.parent, raiz / "marioAIChallenge"]:
    if (c / "agente").is_dir():
        raiz = c; break
os.chdir(raiz); sys.path.insert(0, str(raiz))

import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import Image as Img, display
import gym_super_mario_bros, nes_py, scipy
from agente.comun import RESULTADOS, FIGURAS, MODELOS, X_META
print(f"Python {platform.python_version()} · numpy {np.__version__} · gym-super-mario-bros 7.4.0 · scipy {scipy.__version__}")
AZUL, NARANJA, REJILLA = "#2a78d6", "#eb6834", "#e4e3de"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
pd.set_option("display.precision", 3)
""")

md("""
## 1. Representación del problema

**Entorno.** `gym-super-mario-bros` 7.4.0 (emulador `nes-py`), Mundo 1-1, ROM original, un fotograma por paso y acciones `SIMPLE_MOVEMENT`. El episodio termina al llegar a la bandera, al perder una vida o al alcanzar el límite de 5000 fotogramas.

**Observación.** Solo el fotograma RGB de 240×256. La percepción lo convierte en una **escena discreta**: una rejilla de 13×17 celdas de 16×16 px alineada a la cuadrícula del nivel (vacía, sólida o sprite), la caja de Mario y las cajas de los enemigos. La celda se clasifica comparando su hash con un **atlas de plantillas** aprendido con etiquetas automáticas de la RAM; durante el juego la RAM nunca se consulta.
""")
code("""
display(Img(filename=str(FIGURAS / "percepcion.png"), width=760))
print(json.dumps(json.loads((RESULTADOS / "percepcion.json").read_text()), indent=1, ensure_ascii=False))
""")
md("""
La validación usa un recorrido que no participó en la construcción del atlas. La fase de desplazamiento y las celdas sólidas se reconocen casi sin error. La detección de enemigos pierde sobre todo los que están en el borde de la pantalla o pegados a Mario.

El mapa del nivel, reconstruido con la RAM solo para el análisis, muestra los tubos, los tres huecos y las escaleras. Los números marcan las zonas que se usan para clasificar los fallos.
""")
code("""
display(Img(filename=str(FIGURAS / "mapa_nivel.png"), width=900))
from agente.episodio import ZONAS
pd.DataFrame(ZONAS, columns=["x inicial", "x final", "zona"]).rename(index=lambda i: i + 1)
""")

md("""
## 2. Estrategia seleccionada

Sistema experto reactivo (**base de reglas con agenda y máquina de estados de salto**) sobre rasgos simbólicos de la escena, con sus parámetros optimizados por un **algoritmo genético**. Los rasgos son: Mario en el suelo, velocidades, distancia y altura del siguiente obstáculo, distancia al siguiente hueco, enemigo más próximo con su **tiempo hasta el contacto** (TTC) y la **separación prevista al aterrizar**. Las reglas:
""")
code("""
from agente.reglas import Parametros, LIMITES, REGLAS
import inspect, agente.reglas as R
print(inspect.getsource(R.BaseDeReglas.decidir))
""")

md("## 3. Configuración inicial (diseñada a mano)")
code("""
inicial = json.loads((MODELOS / "parametros_inicial.json").read_text())
optimizada = json.loads((MODELOS / "parametros_optimizada.json").read_text())
pd.DataFrame({"inicial": inicial, "optimizada": optimizada,
              "mínimo": {k: v[0] for k, v in LIMITES.items()}, "máximo": {k: v[1] for k, v in LIMITES.items()}})
""")
md("Un episodio en vivo con la configuración inicial (condición determinista):")
code("""
from agente.interfaz import AgenteMario
from agente.episodio import ejecutar_episodio
from agente.entorno import CONDICIONES
r = ejecutar_episodio(AgenteMario("inicial"), CONDICIONES["determinista"], semilla=0)
{k: r[k] for k in ["completado", "x_max", "fotogramas", "causa", "segundos"]}
""")

md("""
## 4. Procedimiento de optimización

`python -m experimentos.evolucionar` (≈ 1-2 h con 8 procesos):

- **Individuo:** los 11 parámetros de la tabla anterior, cada uno en su intervalo.
- **Población:** 24 individuos (la configuración inicial y 23 aleatorios); 15 generaciones.
- **Aptitud:** `progreso + completado + 0.5·completado·(1 − fotogramas/5000)`, promediada en 8 episodios estocásticos (peso 0.75) y 2 con salto de 4 fotogramas (peso 0.25). Todos los individuos de una generación comparten semillas y las semillas cambian cada generación.
- **Operadores:** torneo (k = 3), cruza BLX-α (α = 0.5, prob. 0.9), mutación gaussiana (σ = 15 % del rango, prob. 1/11 por gen) y elitismo de 2.
- **Selección final:** los 5 mejores de la última generación se reevalúan en 40 + 10 episodios de validación con semillas nuevas.
""")
code("""
meta = json.loads((RESULTADOS / "evolucion" / "meta.json").read_text())
print({k: meta[k] for k in ["generaciones", "poblacion", "episodios_totales", "minutos", "cpu", "procesos"]})
resumen_gen = pd.read_csv(RESULTADOS / "evolucion" / "resumen_generaciones.csv")
resumen_gen
""")
code("""display(Img(filename=str(FIGURAS / "evolucion_aptitud.png"), width=860))""")
code("""
hist = pd.read_csv(RESULTADOS / "evolucion" / "historial.csv")
ultima = hist[hist.generacion == hist.generacion.max()]
print("Correlación de cada gen con la aptitud (todas las generaciones):")
hist[list(LIMITES)].corrwith(hist.aptitud).sort_values()
""")
code("""pd.read_csv(RESULTADOS / "evolucion" / "validacion_candidatos.csv")""")
md("""
**Lectura del proceso.** La aptitud media de la población sube de forma sostenida (de 0.69 a 2.08), mientras que la del mejor individuo se estabiliza desde la generación 4 en torno a 2.30, que corresponde a completar todos los episodios de la muestra en ambas condiciones. La población converge: en la última generación casi todos los genes tienen poca dispersión. El gen con mayor efecto es `correr` (correlación −0.55 con la aptitud): correr acorta el tiempo pero exige reaccionar antes de lo que permiten las reglas, y la población lo descartó (solo 4 % de la última generación corre). Los genes con correlación positiva describen la estrategia que se impuso: **saltar antes y más alto** ante obstáculos (`t_obstaculo`, `salto_base`) y **frenar más en el aire** (`margen_aterrizaje`).
""")

md("## 5. Segunda configuración: parámetros optimizados")
code("""
r = ejecutar_episodio(AgenteMario("optimizada"), CONDICIONES["determinista"], semilla=0)
{k: r[k] for k in ["completado", "x_max", "fotogramas", "causa", "segundos"]}
""")

md("""
## 6. Resultados de ambas configuraciones

`python -m experimentos.evaluar`: 3 episodios deterministas, 100 estocásticos y 50 con salto de 4 fotogramas por configuración, con semillas que no se usaron en la optimización ni en la validación.
""")
code("""
res = pd.read_csv(RESULTADOS / "evaluacion" / "resumen.csv")
res[["configuracion", "condiciones", "episodios", "tasa_finalizacion", "ic95_inf", "ic95_sup",
     "progreso_medio", "fotogramas_exito_media", "fotogramas_exito_min", "fallos_enemigo", "fallos_hueco"]]
""")
code("""print(json.dumps(json.loads((RESULTADOS / "evaluacion" / "pruebas.json").read_text()), indent=1, ensure_ascii=False))""")
md("""
**Análisis.** Las dos configuraciones completan el nivel en la condición determinista (2029 y 1962 fotogramas). En la estocástica, la optimizada sube la finalización de 80 % a 89 %, pero con 100 episodios la diferencia **no es significativa** (Fisher, p = 0.12; los intervalos de Wilson se traslapan). Sí son significativos la reducción de la duración (de 2017 a 1966 fotogramas de media, Mann-Whitney p < 10⁻¹⁵) y, sobre todo, el resultado con salto de 4 fotogramas: la inicial nunca termina (0/50) y la optimizada siempre termina (50/50).

La explicación está en los parámetros: con salto de fotogramas el agente decide cada 4 fotogramas, así que un salto puede empezar hasta 4 fotogramas tarde. Los saltos cortos y tardíos de la configuración inicial (2 fotogramas de impulso base y 8 fotogramas de anticipación) dejan entonces a Mario chocando con los enemigos. Los saltos largos y anticipados de la optimizada (19 fotogramas de impulso base y 30 de anticipación ante obstáculos) toleran ese retraso. Saltar antes también evita detenerse frente a los tubos, por eso es más rápida.
""")

md("## 7. Gráficas comparativas")
code("""
for f in ["comparacion_configuraciones.png", "trayectorias_deterministas.png", "activacion_reglas.png"]:
    display(Img(filename=str(FIGURAS / f), width=860))
""")

md("## 8. Análisis de errores")
code("""
ep = pd.read_csv(RESULTADOS / "evaluacion" / "episodios.csv")
fallos = ep[~ep.completado & (ep.condiciones != "determinista")]
pd.crosstab([fallos.configuracion, fallos.condiciones], [fallos.zona_fallo, fallos.causa])
""")
code("""display(Img(filename=str(FIGURAS / "fallos_por_posicion.png"), width=900))""")
md("""
**Interpretación de los fallos.** Todos los fallos son por contacto con un enemigo; ningún agente cae en un hueco ni se queda sin tiempo. Se concentran en dos tramos:

1. **Goombas en grupo bajo las plataformas altas** (x ≈ 1500-1800). Hay pares de Goombas debajo de bloques que interrumpen el salto. Si un salto se acorta por un bloque o por una acción pegajosa, Mario cae junto al segundo Goomba sin tiempo para volver a saltar. Es el fallo dominante de la configuración inicial (16 de sus 20 fallos estocásticos) y de todos sus fallos con salto de 4 (x = 1532 y 2013).
2. **Par de Goombas tras el último tubo** (x ≈ 2750). Al bajar del tubo, Mario aterriza frente a dos Goombas que se acercan. Es el fallo principal de la optimizada (6 de 11).

En ambos casos la causa de fondo es la misma: la base de reglas es reactiva y no planifica la secuencia de dos saltos que exige un par de enemigos cuando el primer salto no sale como se esperaba.
""")

md("## 9. Selección del agente final")
code("""
est = res[res.condiciones == "estocástica"].set_index("configuracion")
print(est[["tasa_finalizacion", "progreso_medio", "fotogramas_exito_media"]])
print("Agente final: configuración", "optimizada" if est.loc["optimizada", "tasa_finalizacion"] >= est.loc["inicial", "tasa_finalizacion"] else "inicial")
""")
md("""
**Selección.** Se elige la **configuración optimizada** como agente final: completa el nivel en las tres condiciones, es la única que funciona con salto de fotogramas (una incertidumbre real del protocolo de la competencia), tiene mayor finalización y progreso en la condición estocástica y es significativamente más rápida. Se carga con `competencia.agente_competencia.crear_agente()`.
""")


def main():
    nb = nbf.v4.new_notebook()
    nb["cells"] = C
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    ruta = RAIZ / "notebooks" / "experimentacion.ipynb"
    ruta.parent.mkdir(exist_ok=True)
    nbf.write(nb, ruta)
    print("Notebook:", ruta)


if __name__ == "__main__":
    main()
