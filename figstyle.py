"""Shared figure style: Okabe-Ito palette, STIXGeneral fonts, panel labels."""

import matplotlib as mpl
import matplotlib.pyplot as plt

# Okabe-Ito colour-blind-safe palette
OI = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
}

DPI = 500


def apply(base=11.0):
    mpl.rcParams.update({
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": base,
        "axes.labelsize": base + 0.5,
        "axes.titlesize": base,
        "xtick.labelsize": base - 0.5,
        "ytick.labelsize": base - 0.5,
        "legend.fontsize": base - 1.0,
        "axes.linewidth": 0.9,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "xtick.minor.width": 0.6,
        "ytick.minor.width": 0.6,
        "legend.frameon": False,
        "figure.dpi": 120,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "axes.grid": False,
    })


def panel_label(ax, text, y=-0.195):
    """Panel label centred under the axes, non-bold."""
    ax.text(0.5, y, text, transform=ax.transAxes,
            ha="center", va="top", fontsize=mpl.rcParams["font.size"])


def panel_labels(fig, axes, labels, pad=0.014, size=8.5):
    """Label each panel just under its own tight bounding box.

    Using the tight bbox keeps the labels clear of axis labels on plotted
    panels and sits them close under axis-off panels, which is what a mixed
    grid of schematics and plots needs.
    """
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for ax, lab in zip(axes, labels):
        tb = ax.get_tightbbox(r).transformed(fig.transFigure.inverted())
        box = ax.get_position()
        fig.text(box.x0 + box.width / 2, tb.y0 - pad, lab,
                 ha="center", va="top", fontsize=size)


def save(fig, path):
    fig.savefig(path, dpi=DPI, bbox_inches='tight', pad_inches=0.01)
    plt.close(fig)
    print("wrote", path)
