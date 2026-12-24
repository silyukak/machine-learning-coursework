"""Типографика, цвета, форматы и экспорт научных графиков Silverbox."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

OUT = Path("results/figures")
INPUT, OBS = "#087e82", "#1a2e47"
FREE, PH = "Neural ODE", "pH Neural ODE"
DUFF, FIX = "Дуффинг", "Дуффинг + поправка"
COLORS = {FREE: "#3b68bf", PH: "#ce4818", DUFF: "#ad7a07", FIX: "#098567",
          "ARX": "#895da5", "NARX": "#566779"}
PALETTE = ("#3369aa", "#d34c22", "#138466", "#894f98")
STYLE = {
    "font.size": 18, "axes.labelsize": 18, "axes.titlesize": 18,
    "xtick.labelsize": 18, "ytick.labelsize": 18, "legend.fontsize": 16,
    "figure.titlesize": 22, "figure.titleweight": "bold",
    "axes.linewidth": 1.5, "axes.labelpad": 6, "axes.titlepad": 10,
    "lines.linewidth": 2, "lines.markersize": 7,
    "xtick.major.size": 6, "ytick.major.size": 6,
    "xtick.major.width": 1.4, "ytick.major.width": 1.4,
    "legend.frameon": False, "legend.columnspacing": 1.2,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.dpi": 200, "pdf.fonttype": 42, "axes.unicode_minus": True,
}
SIZES = {
    "overview": (18, 14), "windows": (19, 13), "short": (10, 10),
    "signals": (19, 10.7), "square_panels": (16, 13), "learning": (20, 12),
    "comparison": (23, 8), "search": (18, 8), "correction": (20, 8),
    "long": (17, 10), "slide": (16, 9),
}


def science_style():
    """Локальный контекст, не меняет настройки следующих ячеек ноутбука."""
    return plt.rc_context(STYLE)


def style_axes_black(*axes):
    for ax in axes:
        ax.tick_params(colors="black")
        ax.xaxis.label.set_color("black")
        ax.yaxis.label.set_color("black")
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("black")
            spine.set_linewidth(STYLE["axes.linewidth"])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, min_n_ticks=3))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        ax.grid(alpha=.18)
        ax.set_axisbelow(True)


def figure(title, rows=1, cols=1, *, layout="slide", **kw):
    fig, axes = plt.subplots(rows, cols, figsize=SIZES[layout], layout="constrained", **kw)
    fig.suptitle(title, color=OBS)
    style_axes_black(*np.ravel(axes))
    return fig, axes


def legend_below(fig, ax, columns):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=columns)


def save(fig, name, *, pdf=None):
    OUT.mkdir(parents=True, exist_ok=True)
    if pdf is None:
        fig.savefig(OUT / (name+".png"))
    else:
        pdf.savefig(fig)
    plt.close(fig)
