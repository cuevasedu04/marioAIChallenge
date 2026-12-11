# Mario AI Challenge: agente experto para el Mundo 1-1

Agente autónomo que juega el Mundo 1-1 de *Super Mario Bros.* usando **solo el fotograma RGB**. Combina tres técnicas de inteligencia artificial:

- **Percepción por plantillas:** un atlas de tiles aprendido con etiquetas automáticas convierte la imagen en una escena discreta.
- **Sistema experto:** una base de reglas con agenda y una máquina de estados de salto deciden la acción.
- **Algoritmo genético:** optimiza los 11 parámetros de las reglas.

Durante el juego no se lee ni se modifica la RAM y no se reproduce ninguna secuencia fija de botones.

> Proyecto de la asignatura Inteligencia Artificial, Ingeniería en Computación, FES Aragón, UNAM.

![Agente final completando el Mundo 1-1](resultados/episodio_optimizada.gif)

## Resultados

Prueba con semillas no usadas durante la optimización (`python -m experimentos.evaluar`):

| Condición | Configuración inicial (manual) | Configuración optimizada (AG) |
|---|---|---|
| Determinista | completa · 2029 fotogramas | **completa · 1962 fotogramas** |
| Estocástica: 0-30 no-ops y acciones pegajosas p = 0.25 (100 ep.) | 80 % (IC 95 %: 71-87) · 2017 fotogramas | **89 % (81-94) · 1966 fotogramas** |
| Salto de 4 fotogramas (50 ep.) | 0 % | **100 % · 1876 fotogramas** |

- La diferencia en la condición estocástica **no es significativa** (Fisher, p = 0.12). Sí lo son la menor duración (Mann-Whitney, p < 10⁻¹⁵) y la diferencia con salto de 4 fotogramas (p < 10⁻²⁸).
- El algoritmo genético descubrió una estrategia de **saltos anticipados y largos, sin correr**. Por eso el agente tolera que el evaluador repita cada acción 4 fotogramas.
- Todos los fallos son por contacto con pares de Goombas: bajo las plataformas altas (x ≈ 1500-1800) y después del último tubo (x ≈ 2750).
- Validación de la percepción contra la RAM, en un recorrido no usado para el atlas: fase 100 %, celdas 99.9 %, Mario 99.3 % (0.2 px de error), enemigos con sensibilidad de 92 % y precisión de 93 %, en 2.3 ms por fotograma.

## Uso en la competencia

```python
from competencia.agente_competencia import crear_agente

agente = crear_agente()                  # inicializar: carga el atlas y los parámetros optimizados
agente.reset()                           # reiniciar el estado interno
accion = agente.act(observacion)         # fotograma RGB 240x256x3 -> índice de SIMPLE_MOVEMENT
agente.close()                           # finalizar
```

- Si el evaluador repite cada acción *k* fotogramas, usa `crear_agente(fotogramas_por_accion=k)`.
- Para otro espacio de acciones, `a_indice` traduce el índice.
- Evaluador de referencia con el entorno estándar `SuperMarioBros-1-1-v0`:

```bash
python -m competencia.evaluador_referencia --intentos 5           # métricas
python -m competencia.evaluador_referencia --intentos 1 --ver     # demostración en ventana
python -m competencia.evaluador_referencia --salto 4              # evaluador con salto de fotogramas
```

## Instalación

Requiere Python 3.10 o superior (se desarrolló con 3.12) y un compilador de C++ para `nes-py`.

```bash
git clone https://github.com/cuevasedu04/marioAIChallenge.git
cd marioAIChallenge
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # NumPy debe quedar en 1.26: gym 0.26 y nes-py no soportan NumPy 2
```

El atlas (`modelos/atlas_tiles.npz`) y los parámetros (`modelos/parametros_*.json`) vienen incluidos, así que el agente funciona sin repetir los experimentos.

## Reproducción de los experimentos

```bash
python -m herramientas.construir_atlas     # atlas de plantillas y conjunto de validación (~10 min)
python -m herramientas.validar_percepcion  # exactitud de la percepción frente a la RAM
python -m herramientas.mapa_nivel          # mapa del nivel para el análisis de fallos
python -m experimentos.evolucionar         # algoritmo genético (~70 min con 6 procesos; --reanudar si se interrumpe)
python -m experimentos.evaluar             # protocolo de prueba de ambas configuraciones (~20 min)
python -m experimentos.graficas            # figuras en resultados/figuras/
python -m herramientas.visualizar --video  # GIF anotado de un episodio
python -m herramientas.crear_notebook && jupyter nbconvert --to notebook --execute --inplace notebooks/experimentacion.ipynb
```

**Entorno y recursos.** Todo se hizo en una laptop con AMD Ryzen 5 4600H (6 núcleos y 12 hilos), 8 GB de RAM y sin GPU, con Ubuntu, Python 3.12.3, gym-super-mario-bros 7.4.0, nes-py 8.2.1, gym 0.26.2, NumPy 1.26.4 y SciPy 1.14.1. La evolución usó 3850 episodios y unos 67 min de cómputo.

## Estructura

```
agente/
├── percepcion.py      Fase de desplazamiento, atlas de plantillas, memoria del nivel, Mario y enemigos
├── reglas.py          Estimador de rasgos (TTC, aterrizaje), base de reglas con agenda, máquina de salto
├── interfaz.py        AgenteMario: reiniciar/actuar/finalizar (reset/act/close)
├── episodio.py        Ejecución de episodios, métricas, zonas de fallo y lotes en paralelo
└── entorno.py         Entorno, condiciones de evaluación y lectura de RAM (solo desarrollo y métricas)
competencia/           Punto de entrada para el evaluador y evaluador de referencia
herramientas/          Atlas, validación de la percepción, mapa del nivel, visualización y notebook
experimentos/          Algoritmo genético, protocolo de evaluación y gráficas
modelos/               Atlas y parámetros de las dos configuraciones
resultados/            Evolución, evaluación (CSV/JSON), figuras y GIF
notebooks/             experimentacion.ipynb (Jupyter / Colab)
docs/                  arquitectura.md y reporte técnico en LaTeX/PDF
```

Ver [docs/arquitectura.md](docs/arquitectura.md) y el [reporte técnico](docs/reporte/reporte.pdf).

## Licencias y atribuciones

- **gym-super-mario-bros** y **nes-py** (MIT, Christian Kauten). La ROM de *Super Mario Bros.* viene dentro de ese paquete y **no se distribuye en este repositorio**.
- *Super Mario Bros.* es propiedad de Nintendo. Las capturas del juego en `resultados/` y en el reporte se muestran solo con fines académicos. Los fotogramas de validación de la percepción no se versionan (`datos/`).
- El atlas guarda solo hashes de las plantillas, no imágenes.
