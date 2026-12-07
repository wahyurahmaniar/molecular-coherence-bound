"""Graphical abstract: hypothesis, ceiling and matched-isomer test.

Elsevier asks for at least 1328 x 531 pixels (width x height) at 300 dpi or
more, in the ratio 5:2, with Times-like lettering large enough to survive the
reduction to a 200-pixel-high table-of-contents window. The figure is drawn at
8.0 x 3.2 in and saved at 400 dpi without cropping, giving 3200 x 1280 pixels.

Run:  python graphical_abstract.py      (writes graphical_abstract.png)
"""

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.transforms import Bbox

import numerics as nm

W, H = 8.0, 3.2
DPI = 400
BLUE, RED, GREY = "#0044FF", "#E8000B", "#6E6E6E"
GREEN = "#00A651"   # the shared capacity
IN_PER_A = 0.074    # common drawing scale of every molecule, inch per angstrom
_ENS = {}


def ensembles():
    """MMFF94 minima of the matched C10 pair, computed once per run."""
    if not _ENS:
        import conformers as cf
        import moldraw as md
        for name, smi in cf.SPECIES.items():
            _ENS[name] = md.ensemble(smi)
    return _ENS


def ball_inset(fig, ax, x, y, ens, k, carbon, tilt=30.0, pad=0.6):
    """Computed conformer k as balls and sticks, centred on data point (x, y)
    of ax and drawn at IN_PER_A inch per angstrom."""
    import moldraw as md
    X = md.own_frame(ens, k, tilt)
    x0, x1 = X[:, 0].min() - pad, X[:, 0].max() + pad
    y0, y1 = X[:, 1].min() - pad, X[:, 1].max() + pad
    w_in, h_in = (x1 - x0) * IN_PER_A, (y1 - y0) * IN_PER_A
    fx, fy = fig.transFigure.inverted().transform(
        ax.transData.transform((x, y)))
    iax = fig.add_axes([fx - w_in / 2 / W, fy - h_in / 2 / H, w_in / W,
                        h_in / H])
    md.draw_ball_and_stick(iax, ens, coords=X,
                           offset=(-(x0 + x1) / 2, -(y0 + y1) / 2),
                           c_face=carbon, rc=0.40, rh=0.25, bond_lw=1.3)
    iax.set_xlim(-(x1 - x0) / 2, (x1 - x0) / 2)
    iax.set_ylim(-(y1 - y0) / 2, (y1 - y0) / 2)
    iax.set_aspect("equal")
    iax.axis("off")
    return iax
FS = 15          # descriptor lines under the panels
FS_AX = 13       # axis labels, tick labels and in-panel words


def style():
    mpl.rcParams.update({
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": FS_AX,
        "axes.labelsize": FS_AX,
        "xtick.labelsize": FS_AX,
        "ytick.labelsize": FS_AX,
        "xtick.top": False,
        "ytick.right": False,
        "axes.linewidth": 1.0,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "savefig.dpi": DPI,
    })


def panel_hypothesis(fig, ax):
    """Two paths, each register holding a computed n-decane conformer, both
    drawing on one finite capacity before the paths recombine into fringes."""
    import moldraw as md
    from matplotlib.colors import LinearSegmentedColormap
    dec = ensembles()["n-decane"]
    ax.set_xlim(0, 10)
    ax.set_ylim(0.9, 6.1)
    ax.axis("off")
    yu, yl, ym = 5.2, 1.8, 3.5
    bx0, bx1, bh = 2.95, 6.75, 0.625
    k = dict(color="black", lw=1.6, zorder=2)
    ax.plot([0.35, 1.3], [ym, ym], **k)
    for y in (yu, yl):
        ax.plot([1.3, 2.3, bx0], [ym, y, y], **k)
        ax.plot([bx1, 7.4, 8.4], [y, y, ym], **k)
    ax.plot([8.4, 8.85], [ym, ym], **k)
    ax.plot(0.35, ym, "o", color="black", ms=6, zorder=3)
    for y in (yu, yl):
        ax.add_patch(FancyBboxPatch((bx0, y - bh), bx1 - bx0, 2 * bh,
                                    boxstyle="round,pad=0.04,rounding_size=0.25",
                                    lw=0, fc=BLUE, alpha=0.10, zorder=1))
        ax.add_patch(FancyBboxPatch((bx0, y - bh), bx1 - bx0, 2 * bh,
                                    boxstyle="round,pad=0.04,rounding_size=0.25",
                                    lw=1.3, ec=BLUE, fc="none", zorder=3))
    # fringes, dark where molecules land
    xs = np.linspace(0, 1, 200)
    fr = 0.5 + 0.5 * np.cos(2 * np.pi * 4.5 * xs)
    cmap = LinearSegmentedColormap.from_list("fringe", ["white", BLUE])
    ax.imshow(fr[:, None].T.repeat(2, axis=0).T,
              extent=(8.95, 9.75, 2.45, 4.85), cmap=cmap, vmin=0.0,
              vmax=1.0, aspect="auto", zorder=2)
    ax.add_patch(Rectangle((8.95, 2.45), 0.8, 2.4, fill=False, lw=0.8,
                           ec=GREY, zorder=3))
    # one shared capacity between the arms, fed by both registers
    ax.add_patch(FancyBboxPatch((bx0, ym - 0.58), bx1 - bx0, 1.16,
                                boxstyle="round,pad=0.04,rounding_size=0.2",
                                lw=0, fc=GREEN, alpha=0.14, zorder=1))
    ax.add_patch(FancyBboxPatch((bx0, ym - 0.58), bx1 - bx0, 1.16,
                                boxstyle="round,pad=0.04,rounding_size=0.2",
                                lw=1.3, ec=GREEN, fc="none", zorder=3))
    ax.text((bx0 + bx1) / 2, ym, "one finite\ncapacity", ha="center",
            va="center", fontsize=FS_AX, linespacing=1.0, zorder=4)
    for x0 in (3.55, 6.15):
        ax.annotate("", xy=(x0, ym + 0.66), xytext=(x0, yu - bh - 0.06),
                    arrowprops=dict(arrowstyle="-|>", lw=1.4, color=GREEN,
                                    shrinkA=0, shrinkB=0), zorder=2)
        ax.annotate("", xy=(x0, ym - 0.66), xytext=(x0, yl + bh + 0.06),
                    arrowprops=dict(arrowstyle="-|>", lw=1.4, color=GREEN,
                                    shrinkA=0, shrinkB=0), zorder=2)
    # the conformer each path holds: two n-decane minima drawn by their
    # 500 K Boltzmann weights, the same two as in Fig. 1(a)
    k_up, k_lo = md.pick(dec)[:2]
    ball_inset(fig, ax, (bx0 + bx1) / 2, yu, dec, k_up, BLUE)
    ball_inset(fig, ax, (bx0 + bx1) / 2, yl, dec, k_lo, BLUE)


def panel_ceiling(ax):
    # ceiling against conformational entropy at a fixed illustrative capacity
    s = np.linspace(0.0, 2.0, 801)
    imax = 3.0
    d = imax - 2.0 * s
    v = nm.v_max(d)
    feas = d >= 0
    s0 = s[feas][-1]
    # every visibility above the ceiling is forbidden, and past the
    # feasibility boundary no two-branch state is left at all
    ax.fill_between(s[feas], v[feas], 1.06, color="#D9D9D9", lw=0, zorder=1)
    ax.axvspan(s0, 2.0, color="#D9D9D9", lw=0, zorder=1)
    ax.plot(s[feas], v[feas], color="black", lw=1.8, zorder=3)
    for sx, col, mk in ((1.17, RED, "^"), (1.42, BLUE, "s")):
        vv = nm.v_max(imax - 2 * sx)[0]
        ax.plot(sx, vv, mk, color=col, ms=9, mec="black", mew=0.6, zorder=4)
    ax.set_xlim(0.85, 1.8)
    ax.set_ylim(0, 1.06)
    ax.set_yticks([0, 1])
    ax.set_xticks([])
    ax.set_xlabel("conformational\nentropy", fontsize=FS_AX, labelpad=4,
                  linespacing=1.0)
    ax.set_ylabel("visibility ceiling", fontsize=FS_AX, labelpad=2)
    ax.text(1.565, 0.80, "forbidden", ha="center", va="center",
            fontsize=FS_AX, color="black", zorder=4)


def panel_test(ax, state):
    lin, bra = state["family"][0], state["family"][1]
    rec = state["kt_rec"]
    ax.axhline(rec, color="black", lw=1.2, ls=(0, (4, 2)), zorder=2)
    for x, f, col, mk in ((XL, lin, BLUE, "s"), (XB, bra, RED, "^")):
        ax.plot([x, x], [0, f["kt"]], color=col, lw=2.0, zorder=3)
        ax.plot(x, f["kt"], mk, color=col, ms=10, mec="black", mew=0.6,
                zorder=4)
    ax.text(2.68, rec + 0.005, "record bound", ha="right", va="bottom",
            fontsize=FS_AX, zorder=4)
    ax.set_xlim(0.3, 2.7)
    ax.set_ylim(0, 0.25)
    ax.set_yticks([0, 0.1, 0.2])
    ax.set_xticks([XL, XB])
    ax.set_xticklabels(["$n$-decane", "2,2,4,4-TMH"], fontsize=FS_AX)
    ax.set_ylabel("allocation threshold", fontsize=FS_AX, labelpad=2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return [(XL, lin["kt"] + 0.038, "n-decane", BLUE),
            (XB, bra["kt"] + 0.054, "2,2,4,4-tetramethylhexane", RED)]


XL, XB = 0.95, 2.05


def build_figure():
    style()
    state = nm.build()
    fig = plt.figure(figsize=(W, H))
    ax1 = fig.add_axes([0.0, 0.25, 0.305, 0.73])
    ax2 = fig.add_axes([0.41, 0.36, 0.19, 0.59])
    ax3 = fig.add_axes([0.725, 0.36, 0.265, 0.59])
    panel_hypothesis(fig, ax1)
    panel_ceiling(ax2)
    ens = ensembles()
    for x, y, name, col in panel_test(ax3, state):
        ball_inset(fig, ax3, x, y, ens[name], 0, col)   # lowest-energy minimum

    # flow arrows between the three stages
    for x0, x1 in ((0.31, 0.345), (0.615, 0.65)):
        fig.add_artist(FancyArrowPatch((x0, 0.62), (x1, 0.62),
                                       transform=fig.transFigure,
                                       arrowstyle="simple,head_length=0.6,"
                                                  "head_width=0.9,tail_width=0.35",
                                       mutation_scale=18, color=GREY, lw=0))

    # one descriptor under each stage, in place of panel titles
    for x, txt in ((0.168, "Postulate: path coherence and\nconformers share one capacity"),
                   (0.505, "Ceiling falls with\nconformational entropy"),
                   (0.857, "Matched isomers give\nan exclusion test")):
        fig.text(x, 0.03, txt, ha="center", va="bottom", fontsize=FS,
                 linespacing=1.05)
    return fig


def save(fig, path="graphical_abstract.png"):
    fig.savefig(path, dpi=DPI, bbox_inches=Bbox([[0, 0], [W, H]]))
    return path


if __name__ == "__main__":
    f = build_figure()
    print("wrote", save(f))
