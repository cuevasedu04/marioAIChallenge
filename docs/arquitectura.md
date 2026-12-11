# Arquitectura del agente

El agente es un **sistema experto reactivo con percepción aprendida y parámetros optimizados por un algoritmo genético** (estrategia híbrida: categorías D + C + E del enunciado). Juega solo con el fotograma RGB, sin leer la RAM.

```
fotograma RGB 240×256
   │
   ▼
Percepción (agente/percepcion.py)                       estado: fase, odometría, memoria del nivel
   1. fase de desplazamiento (x mod 16) por coincidencia con el atlas
   2. hash de cada celda de 16×16 → VACÍO / SÓLIDO / SPRITE   (atlas de 529 plantillas)
   3. memoria: una celda tapada por un sprite conserva la clase que tenía
   4. Mario: componente conexa de sus colores más cercana a la posición anterior
   5. enemigos: grupos de celdas SPRITE ajenas a Mario
   │  Escena (rejilla 13×17, cajas, desplazamiento)
   ▼
Estimador de rasgos (agente/reglas.py)                  estado: fotograma anterior, enemigos seguidos
   en_suelo, vx, vy, obstáculo (distancia, altura), hueco, enemigo (distancia, Δy,
   tiempo hasta el contacto) y separación prevista al aterrizar
   │  Rasgos
   ▼
Base de reglas con agenda (agente/reglas.py)
   enemigo · hueco · obstáculo · atasco → saltar n fotogramas (gana el salto más alto)
   frenar_aire (en el aire) · avanzar (por defecto)
   │
   ▼
Máquina de estados del salto: SUELO → IMPULSO (A presionado n fotogramas) → AIRE → SUELO
   │
   ▼
Acción SIMPLE_MOVEMENT (right, right+A, right+B, right+A+B, left, NOOP)
```

## Percepción por plantillas

La NES dibuja el fondo con *metatiles* de 16×16 alineados a la cuadrícula del nivel. Si se conoce la fase del desplazamiento horizontal, cada celda de la pantalla es idéntica, píxel a píxel, a una plantilla ya vista. El atlas guarda el hash de 64 bits de cada plantilla y su clase:

- **Construcción** (`herramientas/construir_atlas.py`): un explorador de recolección de datos recorre el nivel tres veces; cada celda se etiqueta con el mapa de *metatiles* de la RAM (sólida si es distinto de cero). Las celdas que tocan a Mario o a un enemigo se descartan. La RAM se usa solo aquí, como etiquetador automático, y en la validación y las métricas; el agente nunca la recibe.
- **Detalles de la NES que hubo que modelar**: el fotograma devuelto por `step` se dibuja con el registro de desplazamiento previo al paso (0x073F) y los sprites aparecen una línea más abajo, por lo que el hash ignora la primera fila de cada celda.
- **Validación** (`herramientas/validar_percepcion.py`, recorrido no usado en el atlas): fase 100 %, celdas sólidas 99.9 %, Mario 99.3 % con 0.2 px de error y enemigos con sensibilidad de 92.4 % y precisión de 92.6 %, en ~2.3 ms por fotograma.

## Base de reglas

Los umbrales se expresan en **fotogramas** y se convierten a distancia con la velocidad estimada de Mario; nunca son menores que lo que avanza entre dos observaciones. Así el mismo criterio sirve al caminar, al correr o con salto de fotogramas.

| Regla | Condición | Acción |
|---|---|---|
| enemigo | TTC ≤ `t_enemigo` y \|Δy\| ≤ `alto_enemigo` | saltar `salto_enemigo` fotogramas |
| hueco | borde a ≤ `t_hueco` fotogramas | saltar `salto_hueco` |
| obstáculo | obstáculo a ≤ `t_obstaculo` fotogramas | saltar `salto_base + salto_por_altura · altura` |
| atasco | sin avanzar `paciencia` fotogramas | salto máximo |
| frenar_aire | en el aire y la separación prevista al aterrizar < `margen_aterrizaje` | izquierda |
| avanzar | ninguna otra | derecha (con B si `correr`) |

**Resolución de conflictos:** todas las reglas cuya condición se cumple se activan y gana la que exige el salto más alto.

## Interfaz con el evaluador

`competencia/agente_competencia.py` expone `crear_agente()`; el objeto tiene `reset()`, `act(obs) → índice SIMPLE_MOVEMENT` y `close()` (también `reiniciar`, `actuar`, `finalizar`). `competencia/evaluador_referencia.py` lo prueba con `gym_super_mario_bros.make("SuperMarioBros-1-1-v0")`. Si el evaluador repite cada acción k fotogramas, basta con `crear_agente(fotogramas_por_accion=k)`.
