"""Two full-width figures sized for the cas-dc double-column layout.

The cas-dc text block is 494.5 pt (6.87 in) wide, so both figures are drawn
close to that width and included at width=\textwidth inside figure*
environments, which keeps the lettering near its design size.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import figstyle as fs
import numerics as nm

fs.apply(base=8.5)
OI = fs.OI

FULL_W = 6.95
FIG_LEFT, FIG_RIGHT = 0.07, 0.985  # horizontal extent of the plotted panels
TILT = 30.0          # degrees, oblique view of every drawn conformer
_ENS = {}


def c10_ensembles():
    """MMFF94 minima of the matched C10 pair, computed once per run."""
    if not _ENS:
        import conformers as cf
        import moldraw as md
        for name, smi in cf.SPECIES.items():
            _ENS[name] = md.ensemble(smi)
    return _ENS


def conformer_results():
    """Entropies that conformers.py writes to conformers.json."""
    import json
    import os
    for p in ("conformers.json", os.path.join("..", "results", "conformers.json")):
        if os.path.exists(p):
            with open(p) as fh:
                return json.load(fh)
    raise FileNotFoundError("conformers.json missing: run conformers.py first")


def molecule_inset(ax, rect, ens, k, in_per_A, **kw):
    """Conformer k in an inset at `rect` (data coordinates of ax), drawn at a
    fixed scale of in_per_A inches per angstrom."""
    import moldraw as md
    fig = ax.figure
    box = ax.get_position()
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    w_in = rect[2] / (x1 - x0) * box.width * fig.get_figwidth()
    h_in = rect[3] / (y1 - y0) * box.height * fig.get_figheight()
    iax = ax.inset_axes(rect, transform=ax.transData)
    X = md.own_frame(ens, k, TILT)
    md.draw_ball_and_stick(iax, ens, coords=X, **kw)
    iax.set_xlim(-w_in / in_per_A / 2, w_in / in_per_A / 2)
    iax.set_ylim(-h_in / in_per_A / 2, h_in / in_per_A / 2)
    iax.axis("off")
    return iax


def panel_labels(fig, axes, labels, y=0.020):
    """Place panel labels on one baseline across mixed axis-off panels."""
    fig.canvas.draw()
    for ax, lab in zip(axes, labels):
        box = ax.get_position()
        fig.text(box.x0 + box.width / 2, y, lab, ha="center", va="bottom",
                 fontsize=8.5)


def fig1():
    fig, axs = plt.subplots(2, 2, figsize=(FULL_W, 3.63),
                            gridspec_kw=dict(width_ratios=[1.06, 0.94],
                                             height_ratios=[1.12, 1.0],
                                             wspace=0.30, hspace=0.30))
    fig.subplots_adjust(left=FIG_LEFT, right=FIG_RIGHT)
    ax1, ax2, ax3, ax4 = axs[0, 0], axs[0, 1], axs[1, 0], axs[1, 1]

    # ------------------------------------------------------ (a) two branches
    # The registers hold the conformer the molecule has on each path: two
    # n-decane conformers drawn by their 500 K Boltzmann weights over the
    # MMFF94 minima, the first two of those shown in Fig. 2(a).
    import moldraw as md
    dec = c10_ensembles()["n-decane"]
    k_up, k_lo = md.pick(dec)[:2]
    ax1.set_xlim(0.0, 12.2)
    ax1.set_ylim(0.05, 7.15)
    ax1.axis("off")
    y_up, y_lo, y_mid = 5.40, 1.25, 3.32
    bx0, bx1, bh = 3.80, 8.40, 0.86
    line = dict(color=OI["black"], lw=1.3)
    ax1.plot([0.9, 2.2], [y_mid, y_mid], **line)
    for y in (y_up, y_lo):
        ax1.plot([2.2, 3.4, bx0], [y_mid, y, y], **line)
        ax1.plot([bx1, 8.8, 10.0], [y, y, y_mid], **line)
    ax1.plot([10.0, 11.3], [y_mid, y_mid], **line)
    for yc, rlab, reg, col, kconf in (
            (y_up, r"$\mathcal{R}_L$", "$A$", OI["blue"], k_up),
            (y_lo, r"$\mathcal{R}_R$", "$B$", OI["vermillion"], k_lo)):
        ax1.add_patch(FancyBboxPatch(
            (bx0, yc - bh), bx1 - bx0, 2 * bh,
            boxstyle="round,pad=0.05,rounding_size=0.16",
            linewidth=1.1, edgecolor=col, facecolor=col, alpha=0.13))
        ax1.text(bx0 + 0.42, yc, rlab, ha="center", va="center", color=col,
                 fontsize=8.5)
        ax1.text(bx1 - 0.32, yc, reg, ha="center", va="center",
                 fontsize=8.5, color=OI["black"])
        molecule_inset(ax1, [bx0 + 0.85, yc - bh + 0.06, 3.15, 2 * bh - 0.12],
                       dec, kconf, in_per_A=0.046, rc=0.40, rh=0.24,
                       bond_lw=0.9)

    ax1.add_patch(FancyBboxPatch(
        (3.90, 2.94), 4.40, 0.76,
        boxstyle="round,pad=0.05,rounding_size=0.16",
        linewidth=1.1, edgecolor=OI["green"], facecolor=OI["green"],
        alpha=0.14))
    ax1.text(6.10, 3.32, r"one budget $I_{\max}$", ha="center", va="center",
             fontsize=8.5, color=OI["black"])
    ax1.add_patch(FancyArrowPatch((6.10, y_up - bh - 0.08), (6.10, 3.80),
                                  arrowstyle="-|>", mutation_scale=9, lw=1.0,
                                  color=OI["green"]))
    ax1.add_patch(FancyArrowPatch((6.10, y_lo + bh + 0.08), (6.10, 2.84),
                                  arrowstyle="-|>", mutation_scale=9, lw=1.0,
                                  color=OI["green"]))
    ax1.text(6.10, 6.78,
             r"$d_{\mathrm{path}}\,d_{\mathrm{alt}}\leq d_{\mathrm{eff}}$",
             ha="center", va="center", fontsize=9.5)

    # ------------------------------------------------------- (b) allocation
    ax2.set_xlim(-0.03, 1.30)
    ax2.set_ylim(-0.24, 1.44)
    ax2.axis("off")
    total = 1.20
    x, ybar, hbar = 0.0, 0.60, 0.32
    for lab, w, col in ((r"$I_{\mathrm{alt}}$", 0.56, OI["orange"]),
                        (r"$I_{\mathrm{coh}}$", 0.20, OI["sky"]),
                        (r"$I_{\mathrm{rec}}$", 0.20, OI["purple"])):
        ax2.add_patch(Rectangle((x, ybar), w, hbar, facecolor=col,
                                edgecolor=OI["black"], lw=0.8, alpha=0.85))
        ax2.text(x + w / 2, ybar + hbar / 2, lab, ha="center", va="center",
                 fontsize=8.8)
        x += w
    # the hatched remainder is unused; D spans everything right of I_alt
    ax2.add_patch(Rectangle((x, ybar), total - x, hbar, facecolor="white",
                            edgecolor=OI["black"], lw=0.8, hatch="////"))
    ytop = ybar + hbar + 0.11
    ax2.plot([0, total], [ytop, ytop], color=OI["black"], lw=1.4)
    for xe in (0, total):
        ax2.plot([xe, xe], [ytop - 0.06, ytop + 0.06], color=OI["black"],
                 lw=1.4)
    ax2.text(total / 2, ytop + 0.10, r"$I_{\max}$", ha="center", va="bottom",
             fontsize=9.5)
    for x0, x1, yb, lab in (
            (0.0, 0.56, ybar - 0.06, r"$2S_{\mathrm{alt}}-I(A{:}B)$"),
            (0.56, 0.96, ybar - 0.06, r"$\leq 1$ bit"),
            (0.56, total, ybar - 0.31,
             r"$D = I_{\max} - I_{\mathrm{alt}}$")):
        ax2.annotate("", xy=(x0, yb), xytext=(x1, yb),
                     arrowprops=dict(arrowstyle="|-|,widthA=0.3,widthB=0.3",
                                     lw=0.9, color=OI["black"]))
        ax2.text((x0 + x1) / 2, yb - 0.08, lab, ha="center", va="top",
                 fontsize=7.6)
    ax2.text(0.56, -0.11,
             r"$I_{\mathrm{coh}}+I_{\mathrm{rec}}+I_{\mathrm{alt}}"
             r"\leq I_{\max}$", ha="center", va="center", fontsize=9.0)

    # ---------------------------------------------------------- (c) ceiling
    d = np.linspace(0, 1, 1200)
    v = nm.v_max(d)
    ax3.fill_betweenx([0, 1.02], -0.32, 0, facecolor="none",
                      edgecolor=OI["black"], hatch="\\\\\\", lw=0.0,
                      alpha=0.55)
    ax3.fill_between(d, v, 1.02, facecolor=OI["black"], alpha=0.10, lw=0)
    ax3.fill_between([1, 1.30], [1, 1], [1.02, 1.02],
                     facecolor=OI["black"], alpha=0.10, lw=0)
    ax3.plot(d, v, color=OI["blue"], lw=1.7)
    ax3.plot([1, 1.30], [1, 1], color=OI["blue"], lw=1.7)
    ax3.plot(d[d < 0.20], np.sqrt(2 * d[d < 0.20] * np.log(2)),
             color=OI["vermillion"], lw=1.2, ls="--")
    ax3.axvline(0, color=OI["black"], lw=0.9)
    ax3.set_xlim(-0.32, 1.30)
    ax3.set_ylim(0, 1.02)
    ax3.set_xticks([0.0, 0.5, 1.0])
    ax3.set_yticks([0.0, 0.5, 1.0])
    ax3.set_xlabel(r"$D=I_{\max}-I_{\mathrm{alt}}$  (bits)")
    ax3.set_ylabel(r"$V_{\max}$")
    ax3.text(-0.16, 0.50, "inadmissible", ha="center", va="center",
             fontsize=7.4, rotation=90,
             bbox=dict(facecolor="white", edgecolor="none", pad=1.2))
    # zorder below the curve so the white patch masks only the shading
    ax3.text(0.26, 0.885, "forbidden\nby hypothesis", ha="center",
             va="center", fontsize=7.0, linespacing=1.2, zorder=1.5,
             bbox=dict(facecolor="white", edgecolor="none", pad=1.3))
    ax3.legend(handles=[Line2D([], [], color=OI["blue"], lw=1.7,
                               label=r"$2h_2^{-1}(1-D)-1$"),
                        Line2D([], [], color=OI["vermillion"], lw=1.2,
                               ls="--", label=r"$\sqrt{2D\ln 2}$")],
               loc="lower right", handlelength=1.3, borderaxespad=0.3,
               labelspacing=0.25, fontsize=7.2)
    # ------------------------------------------------ (d) correlated registers
    sa = np.linspace(0, 1.05, 800)
    # The dash-dot of mu = 1 is short enough that its dot falls inside the
    # legend handle, so the legend shows the same pattern as the curve.
    for mu, col, ls in ((0.0, OI["blue"], "-"),
                        (0.5, OI["green"], "--"),
                        (1.0, OI["vermillion"], (0, (4.5, 1.6, 1.0, 1.6)))):
        dd = 1.0 - (2.0 - mu) * sa
        vv = nm.v_max(np.clip(dd, -1.0, 2.0))
        ax4.plot(sa, np.where(dd < 0, np.nan, vv), color=col, lw=1.5, ls=ls,
                 label=r"$\mu=%.1f$" % mu)
    ax4.set_xlim(0, 1.05)
    ax4.set_ylim(0, 1.02)
    ax4.set_xticks([0.0, 0.5, 1.0])
    ax4.set_yticks([0.0, 0.5, 1.0])
    ax4.set_xlabel(r"$S_{\mathrm{alt}}$  (bits)")
    ax4.set_ylabel(r"$V_{\max}$")
    ax4.legend(loc="upper right", title=r"$\mu=I(A{:}B)/S_{\mathrm{alt}}$",
               title_fontsize=7.0, handlelength=1.5, borderaxespad=0.35,
               labelspacing=0.25, fontsize=7.2)
    ax4.text(0.03, 0.08, r"$I_{\max}=1$ bit", fontsize=7.4,
             transform=ax4.transAxes)

    fs.panel_labels(fig, (ax1, ax2, ax3, ax4), ("(a)", "(b)", "(c)", "(d)"))
    return fig


def fig2():
    import moldraw as md
    base = nm.build()
    rec, fam = base["record"], base["family"]
    kt_rec = base["kt_rec"]

    # ---------------------------------------------- (a) the matched C10 pair
    # Three conformers of each isomer, drawn without replacement by their
    # 500 K Boltzmann weights over the MMFF94 minima, on one common scale.
    ens = c10_ensembles()
    in_per_A, gap_in, gap_grp = 0.086, 1.4, 3.6      # inch per A; gaps in A
    placed, groups, x = [], [], 0.0
    for name, label, marker, ms, col in (
            ("n-decane", r"$n$-decane, C$_{10}$H$_{22}$", "s", 6.0,
             OI["blue"]),
            ("2,2,4,4-tetramethylhexane",
             r"2,2,4,4-tetramethylhexane, C$_{10}$H$_{22}$", "^", 6.5,
             OI["vermillion"])):
        e = ens[name]
        x_start, tops = x, []
        for k in md.pick(e, 3):
            X = md.own_frame(e, k, TILT)
            cx = x - X[:, 0].min()
            placed.append((e, X, cx))
            tops.append(X[:, 1].max())
            right = cx + X[:, 0].max()
            x = right + gap_in
        groups.append((x_start, max(tops), label, marker, ms, col))
        x = right + gap_grp
    span = right
    y_name = max(g[1] for g in groups) + 1.25
    y_hi = y_name + 0.9
    y_lo = min(X[:, 1].min() for _, X, _ in placed) - 0.45

    # vertical budget in inches: the three plots keep their earlier size
    b0, hb, gap, top = 0.592, 1.184, 0.24, 0.02
    hm = (y_hi - y_lo) * in_per_A
    H = b0 + hb + gap + hm + top
    fig = plt.figure(figsize=(FULL_W, H))
    gs = fig.add_gridspec(1, 3, left=FIG_LEFT, right=FIG_RIGHT,
                          bottom=b0 / H, top=(b0 + hb) / H, wspace=0.42)
    ax1, ax2, ax3 = (fig.add_subplot(gs[0, i]) for i in range(3))
    # the molecule row is only as wide as the molecules, centred over the
    # plots, so it leaves the printed scale of the figure unchanged
    xc = (FIG_LEFT + FIG_RIGHT) / 2
    wm = (span + 0.6) * in_per_A / FULL_W
    axm = fig.add_axes([xc - wm / 2, (b0 + hb + gap) / H, wm, hm / H])
    for e, X, cx in placed:
        md.draw_ball_and_stick(axm, e, coords=X, offset=(cx, 0.0),
                               rc=0.36, rh=0.22, bond_lw=1.0)
    for x_start, _, label, marker, ms, col in groups:
        axm.plot(x_start + 0.45, y_name, marker, ms=ms, color=col)
        axm.text(x_start + 1.25, y_name, label, ha="left", va="center",
                 fontsize=8.5)
    axm.set_xlim(-0.3, span + 0.3)
    axm.set_ylim(y_lo, y_hi)
    axm.set_aspect("equal")
    axm.axis("off")

    top = 0.30
    ax1.axhspan(0, kt_rec, facecolor=OI["black"], alpha=0.11, lw=0)
    ax1.axhspan(kt_rec, top, facecolor=OI["yellow"], alpha=0.22, lw=0)
    ax1.axhline(kt_rec, color=OI["black"], lw=1.1, ls="-.")
    ax1.axhline(0.262, color=OI["black"], lw=0.9, ls=":")
    ax1.plot([r["nrot"] / r["N"] for r in rec if r["nrot"]],
             [r["kt"] for r in rec if r["nrot"]],
             "o", ms=5.0, mfc="white", mec=OI["black"], mew=1.0)
    ax1.plot([f["frac"] for f in fam[0::2]], [f["kt"] for f in fam[0::2]],
             "s", ms=5.5, color=OI["blue"])
    ax1.plot([f["frac"] for f in fam[1::2]], [f["kt"] for f in fam[1::2]],
             "^", ms=6.0, color=OI["vermillion"])
    for f in fam:
        ax1.plot([f["frac"], f["frac"]], [0, f["kt"]], color=OI["black"],
                 lw=0.4, alpha=0.25, zorder=0)
    ax1.set_xlim(0, 0.35)
    ax1.set_ylim(0, top)
    ax1.set_xticks([0.0, 0.1, 0.2, 0.3])
    ax1.set_xlabel(r"flexibility fraction $n_{\mathrm{rot}}/N$")
    ax1.set_ylabel(r"threshold $\tilde{\kappa}^{\ast}_{\mathrm{alt}}$")
    ax1.text(0.010, 0.026, "excluded", fontsize=7.4)
    ax1.text(0.010, 0.271, "linear-alkane limit", fontsize=7.4)
    ax1.legend(handles=[Line2D([], [], ls="", marker="o", ms=5.0, mfc="white",
                               mec=OI["black"], mew=1.0, label="record"),
                        Line2D([], [], ls="", marker="s", ms=5.5,
                               color=OI["blue"], label="linear"),
                        Line2D([], [], ls="", marker="^", ms=6.0,
                               color=OI["vermillion"], label="branched")],
               loc="upper left", bbox_to_anchor=(0.01, 0.88),
               handletextpad=0.2, borderaxespad=0.0,
               labelspacing=0.22, fontsize=7.2)

    lin = [f["kt"] for f in fam[0::2]]
    bra = [f["kt"] for f in fam[1::2]]
    xpos = np.arange(3)
    ax2.axhspan(0, kt_rec, facecolor=OI["black"], alpha=0.11, lw=0)
    ax2.axhline(kt_rec, color=OI["black"], lw=1.1, ls="-.")
    for i in range(3):
        ax2.plot([xpos[i], xpos[i]], [bra[i], lin[i]], color=OI["black"],
                 lw=0.8, alpha=0.45, zorder=0)
    ax2.plot(xpos, lin, "s", ms=6.0, color=OI["blue"], label="linear")
    ax2.plot(xpos, bra, "^", ms=6.5, color=OI["vermillion"], label="branched")
    for i, m in enumerate((142, 283, 423)):   # above the inward tick marks
        ax2.text(xpos[i], 0.018, "%d" % m, ha="center", fontsize=7.4)
    ax2.set_xticks(xpos)
    ax2.set_xticklabels([r"C$_{10}$", r"C$_{20}$", r"C$_{30}$"])
    ax2.set_xlim(-0.5, 2.5)
    ax2.set_ylim(0, 0.30)
    ax2.set_xlabel("matched isomer pair (amu)")
    ax2.set_ylabel(r"$\tilde{\kappa}^{\ast}_{\mathrm{alt}}$")
    # right of the C20 pair, clear of every stem and marker
    ax2.text(2.40, kt_rec - 0.028, "record bound", ha="right", fontsize=7.4)
    ax2.legend(loc="upper left", handletextpad=0.2, borderaxespad=0.3,
               labelspacing=0.22, fontsize=7.2)

    vals = []
    for t in (400, 450, 500, 550, 600):
        vals.append(nm.margins(nm.build(temp=t))["C10"])
    for g in (2.0, 3.0, 3.8, 5.0, 6.0):
        vals.append(nm.margins(nm.build(deg_alk=g))["C10"])
    for w in (8.4, 11.0, 14.0, 18.0):
        vals.append(nm.margins(nm.build(dew_bra=w))["C10"])
    for o in (-2, -1, 0, 1, 2):
        vals.append(nm.margins(nm.build(nrot_offset=o))["C10"])
    # conformer-level entropies of both members, record bound unchanged
    cj, base = conformer_results(), nm.build()
    for tag in ("mmff", "xtb_sp", "xtb_opt"):
        kt = [nm.kappa_star(cj[name]["S_" + tag], 32) / base["c_ref"]
              for name in ("n-decane", "2,2,4,4-tetramethylhexane")]
        vals.append(min(base["kt_rec"] - kt[1], kt[0] - base["kt_rec"]))
    # green and purple, since blue and vermillion name the isomers here
    pos, neg = OI["green"], OI["purple"]
    cols = [pos if v > 0 else neg for v in vals]
    ax3.bar(np.arange(1, len(vals) + 1), vals, color=cols, width=0.74,
            edgecolor="none")
    ax3.axhline(0, color=OI["black"], lw=1.6, zorder=3)
    # group separators stop at zero, leaving the space below for the legend
    ytop = 0.052
    for b in (5.5, 10.5, 14.5, 19.5):
        ax3.plot([b, b], [0.0, ytop], color=OI["black"], lw=0.6, ls=":",
                 alpha=0.6)
    xr = len(vals) + 1.4
    for c, n in zip((3, 8, 12.5, 17, 0.5 * (19.5 + xr)),
                    (r"$T$", r"$\Delta E_g$", r"$\Delta E_\omega$",
                     r"$n_{\mathrm{rot}}$", r"$S_{\mathrm{alt}}$")):
        ax3.text(c, ytop - 0.0062, n, ha="center", fontsize=9.2)
    ax3.set_xlim(0.3, xr)
    ax3.set_ylim(-0.021, ytop)
    ax3.set_yticks([-0.01, 0.0, 0.01, 0.02, 0.03, 0.04])
    ax3.set_xlabel("variation")
    ax3.set_ylabel(r"margin $M$")
    ax3.legend(handles=[Patch(facecolor=pos, label=r"$M>0$"),
                        Patch(facecolor=neg, label=r"$M<0$")],
               loc="lower right", handlelength=1.0, handletextpad=0.4,
               borderaxespad=0.3, labelspacing=0.25, fontsize=7.2)
    ax3.set_xticks([1, 5, 10, 15, 20])
    fig.canvas.draw()
    tb = axm.get_tightbbox(fig.canvas.get_renderer())
    fig.text(xc, tb.transformed(fig.transFigure.inverted()).y0 - 0.014,
             "(a)", ha="center", va="top", fontsize=8.5)
    panel_labels(fig, (ax1, ax2, ax3), ("(b)", "(c)", "(d)"), y=0.037 / H)
    return fig


if __name__ == "__main__":
    fs.save(fig1(), "fig1_hypothesis.png")
    fs.save(fig2(), "fig2_test.png")
