"""Figuras de la evolución y de la comparación de configuraciones.

Lee resultados/evolucion/ y resultados/evaluacion/ y guarda las figuras en
resultados/figuras/.

Uso: python -m experimentos.graficas
"""

import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from agente.comun import FIGURAS, RESULTADOS, X_META  # noqa: E402
from agente.episodio import ZONAS  # noqa: E402

# Paleta categórica validada (slots 1 y 2) y tintas de texto
COLOR = {"inicial": "#2a78d6", "optimizada": "#eb6834"}
NOMBRE = {"inicial": "Inicial (manual)", "optimizada": "Optimizada (AG)"}
TEXTO, TEXTO2, REJILLA, SUPERFICIE = "#0b0b0b", "#52514e", "#e4e3de", "#fcfcfb"
COND = {"determinista": "Determinista", "estocástica": "Estocástica", "salto de 4 fotogramas": "Salto de 4"}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "font.size": 9, "axes.edgecolor": TEXTO2,
    "axes.labelcolor": TEXTO, "xtick.color": TEXTO2, "ytick.color": TEXTO2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.facecolor": SUPERFICIE,
    "figure.facecolor": "white", "legend.frameon": False,
})


def rejilla(ax, eje="y"):
    ax.grid(True, axis=eje, color=REJILLA, lw=0.8)
    ax.set_axisbelow(True)


def guardar(fig, nombre):
    FIGURAS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURAS / nombre, bbox_inches="tight")
    plt.close(fig)
    print("figura:", FIGURAS / nombre)


def evolucion():
    r = pd.read_csv(RESULTADOS / "evolucion" / "resumen_generaciones.csv")
    h = pd.read_csv(RESULTADOS / "evolucion" / "historial.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.1))
    g = r.generacion
    a1.fill_between(g, r.aptitud_media - r.aptitud_std, r.aptitud_media + r.aptitud_std,
                    color=COLOR["inicial"], alpha=0.12, lw=0)
    a1.plot(g, r.aptitud_media, color=COLOR["inicial"], lw=2, label="media de la población")
    a1.plot(g, r.aptitud_max, color=COLOR["optimizada"], lw=2, marker="o", ms=4, label="mejor individuo")
    a1.scatter(h.generacion, h.aptitud, s=6, color=TEXTO2, alpha=0.25, lw=0, label="individuos")
    a1.set_xlabel("Generación"); a1.set_ylabel("Aptitud")
    a1.legend(loc="lower right", markerscale=3); rejilla(a1)
    a2.plot(g, 100 * r.completado_medio, color=COLOR["inicial"], lw=2, label="media de la población")
    a2.plot(g, 100 * r.completado_mejor, color=COLOR["optimizada"], lw=2, marker="o", ms=4,
            label="mejor individuo")
    a2.set_xlabel("Generación"); a2.set_ylabel("Finalización (%) · condición estocástica")
    a2.set_ylim(-3, 103); a2.legend(loc="lower right"); rejilla(a2)
    fig.tight_layout()
    guardar(fig, "evolucion_aptitud.png")


def comparacion():
    s = pd.read_csv(RESULTADOS / "evaluacion" / "resumen.csv")
    e = pd.read_csv(RESULTADOS / "evaluacion" / "episodios.csv")
    conds = [c for c in ["estocástica", "salto de 4 fotogramas"] if c in set(s.condiciones)]
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.1))
    x = np.arange(len(conds))
    for i, cfg in enumerate(["inicial", "optimizada"]):
        f = s[s.configuracion == cfg].set_index("condiciones").loc[conds]
        dx = (i - 0.5) * 0.36
        tasa = 100 * f.tasa_finalizacion.values
        err = [tasa - 100 * f.ic95_inf.values, 100 * f.ic95_sup.values - tasa]
        axs[0].bar(x + dx, tasa, 0.34, color=COLOR[cfg], label=NOMBRE[cfg])
        axs[0].errorbar(x + dx, tasa, yerr=err, fmt="none", ecolor=TEXTO2, capsize=3, lw=1)
        for xi, t in zip(x + dx, tasa):
            axs[0].text(xi, 2, f"{t:.0f}", ha="center", va="bottom", fontsize=8, color="white")
        axs[1].bar(x + dx, 100 * f.progreso_medio.values, 0.34, color=COLOR[cfg])
    for a, t in [(axs[0], "Finalización (%) e IC 95 %"), (axs[1], "Progreso medio (%)")]:
        a.set_xticks(x, [COND[c] for c in conds]); a.set_ylim(0, 105); a.set_title(t, fontsize=9); rejilla(a)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=8,
               bbox_to_anchor=(0.5, 1.06))
    # Duración de los episodios exitosos (condición estocástica)
    datos = [e[(e.configuracion == c) & (e.condiciones == "estocástica") & e.completado].fotogramas
             for c in ["inicial", "optimizada"]]
    b = axs[2].boxplot(datos, widths=0.5, patch_artist=True, medianprops={"color": TEXTO})
    for caja, cfg in zip(b["boxes"], ["inicial", "optimizada"]):
        caja.set_facecolor(COLOR[cfg]); caja.set_alpha(0.85); caja.set_edgecolor(TEXTO2)
    axs[2].set_xticks([1, 2], [NOMBRE["inicial"], NOMBRE["optimizada"]])
    axs[2].set_title("Fotogramas para completar (estocástica)", fontsize=9); rejilla(axs[2])
    fig.tight_layout()
    guardar(fig, "comparacion_configuraciones.png")


def fallos():
    e = pd.read_csv(RESULTADOS / "evaluacion" / "episodios.csv")
    mapa = np.load(RESULTADOS / "mapa_nivel.npz")["mapa"]
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(10, 3.6), sharex=True, gridspec_kw={"height_ratios": [1, 1.3]})
    a0.imshow(np.where(mapa == 1, 0.3, 1.0), cmap="gray", vmin=0, vmax=1, aspect="auto",
              extent=(0, 16 * mapa.shape[1], 13, 0), interpolation="nearest")
    for i, (a, b, _) in enumerate(ZONAS):
        a0.axvline(a, color=REJILLA, lw=0.8)
        a0.text((a + min(b, 3392)) / 2, 1.0, str(i + 1), ha="center", va="top", fontsize=8, color=TEXTO2)
    a0.axvline(X_META, color="#1baf7a", lw=1.5)
    a0.set_yticks([])
    bins = np.arange(0, 3400, 50)
    for cfg in ["inicial", "optimizada"]:
        f = e[(e.configuracion == cfg) & ~e.completado & (e.condiciones != "determinista")]
        a1.hist(f.x_final, bins=bins, color=COLOR[cfg], alpha=0.85, label=f"{NOMBRE[cfg]}: {len(f)} fallos (estocástica + salto de 4)",
                histtype="stepfilled" if cfg == "inicial" else "step", lw=2)
    a1.set_xlabel("x del nivel donde termina el intento fallido (píxeles)"); a1.set_ylabel("Fallos")
    a1.legend(loc="upper left", fontsize=8); rejilla(a1)
    a1.set_xlim(0, 16 * mapa.shape[1])
    fig.tight_layout()
    guardar(fig, "fallos_por_posicion.png")


def reglas():
    e = pd.read_csv(RESULTADOS / "evaluacion" / "episodios.csv")
    e = e[e.condiciones == "estocástica"]
    nombres = {"salto_enemigo": "enemigo", "salto_obstaculo": "obstáculo", "salto_hueco": "hueco",
               "salto_atasco": "atasco", "act_frenar_aire": "frenar en el aire*"}
    cols = [c for c in nombres if c in e.columns]
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    y = np.arange(len(cols))
    for i, cfg in enumerate(["inicial", "optimizada"]):
        v = e[e.configuracion == cfg][cols].fillna(0).mean().values
        ax.barh(y + (i - 0.5) * 0.38, v, 0.36, color=COLOR[cfg], label=NOMBRE[cfg])
        for yi, vi in zip(y + (i - 0.5) * 0.38, v):
            ax.text(vi + 0.3, yi, f"{vi:.1f}", va="center", fontsize=7, color=TEXTO2)
    ax.set_yticks(y, [nombres[c] for c in cols]); ax.invert_yaxis()
    ax.set_xlabel("Decisiones por episodio (saltos; *fotogramas de frenado)")
    ax.legend(loc="upper center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, 1.16)); rejilla(ax, "x")
    ax.set_xlim(0, ax.get_xlim()[1] * 1.08)
    fig.tight_layout()
    guardar(fig, "activacion_reglas.png")


def trayectorias():
    t = json.loads((RESULTADOS / "evaluacion" / "trayectorias.json").read_text())
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    for cfg, xs in t.items():
        ax.plot(np.arange(len(xs)), xs, color=COLOR[cfg], lw=2, label=f"{NOMBRE[cfg]}: {len(xs)} fotogramas")
    ax.axhline(X_META, color="#1baf7a", lw=1, ls="--")
    ax.text(5, X_META + 40, "bandera", color=TEXTO2, fontsize=8)
    ax.set_xlabel("Fotograma"); ax.set_ylabel("x del nivel (px)")
    ax.legend(loc="lower right", fontsize=8); rejilla(ax)
    fig.tight_layout()
    guardar(fig, "trayectorias_deterministas.png")


def main():
    if (RESULTADOS / "evolucion" / "resumen_generaciones.csv").exists():
        evolucion()
    if (RESULTADOS / "evaluacion" / "resumen.csv").exists():
        comparacion()
        fallos()
        reglas()
        trayectorias()


if __name__ == "__main__":
    main()
