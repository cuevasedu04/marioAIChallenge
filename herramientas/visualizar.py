"""Visualiza lo que percibe y decide el agente.

- ``--figura``: figura de percepción (fotograma original y escena discreta) para el reporte.
- ``--video``: GIF de un episodio con la percepción superpuesta y la regla activa.

Uso:
    python -m herramientas.visualizar --figura
    python -m herramientas.visualizar --video --config optimizada [--cada 2]
"""

import argparse

import numpy as np
from PIL import Image, ImageDraw

from agente.comun import FIGURAS, RESULTADOS
from agente.entorno import CONDICIONES, crear_entorno
from agente.interfaz import AgenteMario
from agente.percepcion import COLUMNAS, FILAS, SOLIDO, SPRITE, TAM, Y0

ROJO, AZUL, VERDE, AMARILLO = (229, 83, 61), (42, 120, 214), (27, 175, 122), (237, 161, 0)


def anotar(obs, agente, accion_nombre=""):
    """Fotograma con celdas sólidas, enemigos, Mario y texto de la decisión."""
    u = agente.ultima
    esc = u.get("escena")
    im = Image.fromarray(obs).convert("RGB")
    d = ImageDraw.Draw(im, "RGBA")
    if esc is not None:
        for f in range(FILAS):
            for c in range(COLUMNAS):
                x, y = esc.x0 + TAM * c, Y0 + TAM * f
                if esc.rejilla[f, c] == SOLIDO:
                    d.rectangle([x, y, x + TAM - 1, y + TAM - 1], outline=AZUL + (200,))
                elif esc.rejilla[f, c] == SPRITE:
                    d.rectangle([x, y, x + TAM - 1, y + TAM - 1], fill=AMARILLO + (60,))
        for e in esc.enemigos:
            d.rectangle(e, outline=ROJO + (255,), width=2)
        if esc.mario:
            d.rectangle(esc.mario, outline=VERDE + (255,), width=2)
    r = u.get("rasgos")
    if r is not None:
        texto = f"{u['regla']} | {u['estado']} | {accion_nombre}"
        d.rectangle([0, 0, 255, 22], fill=(0, 0, 0, 170))
        d.text((3, 1), texto, fill=(255, 255, 255))
        fmt = lambda v: "-" if v == np.inf else f"{v:.0f}"
        d.text((3, 11), f"obs {fmt(r.d_obstaculo)}/{r.alto_obstaculo}  hueco {fmt(r.d_hueco)}  "
                        f"enem {fmt(r.d_enemigo)}", fill=(255, 255, 255))
    return im


def figura_percepcion(config="inicial", pasos=(240, 560)):
    """Dos momentos del nivel: fotograma original y escena percibida lado a lado."""
    agente = AgenteMario(config)
    env = crear_entorno()
    obs = env.reset()
    agente.reiniciar()
    paneles = []
    for t in range(max(pasos) + 1):
        a = agente.actuar(obs)
        if t in pasos:
            paneles.append((Image.fromarray(obs), anotar(obs, agente)))
        obs, _, fin, _ = env.step(a)
        if fin:
            break
    env.close()
    ancho, alto = 256, 240
    lienzo = Image.new("RGB", (2 * ancho + 8, len(paneles) * (alto + 8) - 8), (255, 255, 255))
    for i, (orig, anot) in enumerate(paneles):
        lienzo.paste(orig, (0, i * (alto + 8)))
        lienzo.paste(anot, (ancho + 8, i * (alto + 8)))
    FIGURAS.mkdir(parents=True, exist_ok=True)
    ruta = FIGURAS / "percepcion.png"
    lienzo.resize((lienzo.width * 2, lienzo.height * 2), Image.NEAREST).save(ruta)
    print("Figura:", ruta)


def video(config, cada=2, condiciones="determinista", semilla=0, limite=5000):
    from agente.entorno import NOMBRES_ACCION
    agente = AgenteMario(config)
    env = crear_entorno()
    obs = env.reset()
    agente.reiniciar()
    cuadros, info = [], {}
    cond = CONDICIONES[condiciones]
    rng = np.random.default_rng(semilla)
    previa = 0
    for t in range(limite):
        a = agente.actuar(obs)
        if cond.pegajosas and rng.random() < cond.pegajosas:
            a = previa
        previa = a
        if t % cada == 0:
            cuadros.append(anotar(obs, agente, NOMBRES_ACCION[a]))
        obs, _, fin, info = env.step(a)
        if fin:
            break
    env.close()
    ruta = RESULTADOS / f"episodio_{config}.gif"
    cuadros[0].save(ruta, save_all=True, append_images=cuadros[1:], duration=int(1000 / 60 * cada), loop=0)
    print(f"Video: {ruta} ({len(cuadros)} cuadros) · bandera={info.get('flag_get')} x={info.get('x_pos')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figura", action="store_true")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--config", default="optimizada")
    ap.add_argument("--condiciones", default="determinista")
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--cada", type=int, default=2)
    args = ap.parse_args()
    if args.figura:
        figura_percepcion()
    if args.video:
        video(args.config, args.cada, args.condiciones, args.semilla)


if __name__ == "__main__":
    main()
