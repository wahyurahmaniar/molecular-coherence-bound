"""Ball-and-stick depictions of the matched C10H22 pair from computed conformers.

Every drawn geometry is an MMFF94 minimum found by conformers.py; nothing is
placed by hand. Coordinates are in angstrom, so the two isomers share one scale
when drawn on equal-aspect axes.
"""

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle

import conformers as cf

C_FACE, C_EDGE = "#3A3A3A", "#000000"
H_FACE, H_EDGE = "#FFFFFF", "#6E6E6E"


def ensemble(smiles, temp=cf.TEMP):
    """Distinct MMFF94 minima of one isomer, lowest energy first, with their
    Boltzmann populations at `temp`."""
    mol, cids, _, ener, keep = cf.mmff_ensemble(smiles)
    e = np.asarray(ener)[keep]
    w = np.exp(-(e - e.min()) / (cf.R_KCAL * temp))
    pos = np.array([mol.GetConformer(cids[i]).GetPositions() for i in keep])
    heavy = np.array([a.GetAtomicNum() > 1 for a in mol.GetAtoms()])
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    return dict(pos=pos, pop=w / w.sum(), heavy=heavy, bonds=bonds,
                energy=e - e.min())


def principal_frame(X):
    """Centre and right-handed principal axes of X, largest variance first."""
    c = X.mean(axis=0)
    _, v = np.linalg.eigh(np.cov((X - c).T))
    v = v[:, ::-1]
    if np.linalg.det(v) < 0:
        v[:, 2] *= -1
    return c, v


def kabsch(P, Q):
    """Rotation R, centres cP and cQ with (P - cP) @ R + cQ closest to Q."""
    cP, cQ = P.mean(axis=0), Q.mean(axis=0)
    U, _, Vt = np.linalg.svd((P - cP).T @ (Q - cQ))
    d = np.sign(np.linalg.det(U @ Vt))
    return U @ np.diag([1.0, 1.0, d]) @ Vt, cP, cQ


def tilt(deg):
    """Rotation about the horizontal axis, for a slightly oblique view."""
    a = np.radians(deg)
    return np.array([[1.0, 0.0, 0.0],
                     [0.0, np.cos(a), -np.sin(a)],
                     [0.0, np.sin(a), np.cos(a)]])


def own_frame(ens, k, tilt_deg=0.0):
    """Conformer k in its own principal frame (longest extent horizontal,
    viewed along its thinnest axis), tilted about the horizontal axis and
    centred on its carbons."""
    X = ens["pos"][k]
    c, v = principal_frame(X[ens["heavy"]])
    return (X - c) @ v @ tilt(tilt_deg)


def pick(ens, n=3, seed=20260819):
    """n distinct conformers drawn without replacement by their populations."""
    rng = np.random.default_rng(seed)
    return list(rng.choice(len(ens["pop"]), size=min(n, len(ens["pop"])),
                           replace=False, p=ens["pop"]))


def oriented(ens, k=0, view=None):
    """Conformer k aligned on its carbons to the oriented global minimum."""
    ref = ens["pos"][0]
    c, v = principal_frame(ref[ens["heavy"]])
    if view is not None:
        v = v @ view
    ref_o = (ref - c) @ v
    if k == 0:
        return ref_o
    X = ens["pos"][k]
    R, cP, cQ = kabsch(X[ens["heavy"]], ref_o[ens["heavy"]])
    return (X - cP) @ R + cQ


def draw_overlay(ax, ens, color, offset=(0.0, 0.0), alpha_max=0.55,
                 lw=1.1, view=None, zorder=1):
    """Carbon skeletons of every minimum, opacity set by its population."""
    heavy = ens["heavy"]
    cc = [(i, j) for i, j in ens["bonds"] if heavy[i] and heavy[j]]
    pmax = ens["pop"].max()
    for k in range(len(ens["pop"]))[::-1]:
        a = alpha_max * ens["pop"][k] / pmax
        if a < 0.01:
            continue
        X = oriented(ens, k, view)[:, :2] + offset
        segs = [(X[i], X[j]) for i, j in cc]
        ax.add_collection(LineCollection(segs, colors=color, linewidths=lw,
                                         alpha=a, capstyle="round",
                                         zorder=zorder))


def draw_ball_and_stick(ax, ens, k=0, offset=(0.0, 0.0), rc=0.36, rh=0.22,
                        bond_lw=1.3, view=None, hydrogens=True, zorder=10,
                        c_face=C_FACE, coords=None):
    """Conformer k as balls and sticks, drawn back to front."""
    X = oriented(ens, k, view) if coords is None else coords
    heavy = ens["heavy"]
    xy = X[:, :2] + offset
    z = X[:, 2]
    items = []
    for i, j in ens["bonds"]:
        if not hydrogens and not (heavy[i] and heavy[j]):
            continue
        items.append(((z[i] + z[j]) / 2 - 0.01, "bond", (i, j)))
    for i in range(len(X)):
        if heavy[i] or hydrogens:
            items.append((z[i], "atom", i))
    items.sort(key=lambda t: t[0])
    for rank, (_, kind, what) in enumerate(items):
        zo = zorder + rank * 1e-3
        if kind == "bond":
            i, j = what
            ax.plot(*zip(xy[i], xy[j]), color="#555555", lw=bond_lw,
                    solid_capstyle="round", zorder=zo)
        else:
            i = what
            if heavy[i]:
                ax.add_patch(Circle(xy[i], rc, facecolor=c_face,
                                    edgecolor=C_EDGE, lw=0.4, zorder=zo))
            else:
                ax.add_patch(Circle(xy[i], rh, facecolor=H_FACE,
                                    edgecolor=H_EDGE, lw=0.5, zorder=zo))
    return xy
