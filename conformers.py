"""Conformer ensembles of the matched C10H22 pair.

Section 4 check of the transfer-matrix entropies. MMFF94 minima are found from
every torsional sequence of the backbone and from ETKDGv3 random embeddings,
classed by torsional sequence, and counted on the state space of the transfer
matrix: every torsional sequence is one state, weighted by the summed 500 K
Boltzmann factors of the minima that fall on it, and a symmetry class (mirror
image, the two end-to-end readings of the symmetric n-decane chain, the three
equivalent positions of the tert-butyl group of the branched isomer) supplies
all of its sequences. The same minima are
then re-ranked with GFN2-xTB electronic energies (tblite), first as single
points at the MMFF94 geometries and then after GFN2-xTB relaxation.

Three further counts are stored for comparison: every distinct minimum as a
state of its own, one weight per symmetry class (each class counted once), and
one weight per distinct conformer (copies that differ only by a permutation of
identical atoms merged, mirror images kept).

Run:  python conformers.py            (writes conformers.json)
"""

import itertools
import json
import time

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import rdMolTransforms

SPECIES = {
    "n-decane": "CCCCCCCCCC",
    "2,2,4,4-tetramethylhexane": "CC(C)(C)CC(C)(C)CC",
}

# Backbone torsions (heavy-atom indices in SMILES order) and the permutation
# of identical atoms that maps one torsional sequence onto an equivalent one.
BACKBONE = {
    "n-decane": dict(quads=[(i, i + 1, i + 2, i + 3) for i in range(7)],
                     perm="end-to-end"),
    "2,2,4,4-tetramethylhexane": dict(quads=[(0, 1, 4, 5), (1, 4, 5, 8),
                                             (4, 5, 8, 9)],
                                      perm="tert-butyl"),
}

N_EMBED = 6000            # embedded conformers per isomer
SEED = 20260819           # ETKDGv3 random seed
PRUNE_RMS = 0.5           # Angstrom, embedding-stage pruning
MAX_ITERS = 2000          # MMFF94 iteration cap
MERGE_KCAL = 1e-3         # drawing ensemble: minima closer than this merge
CLASS_TOL_KCAL = 1e-2     # minima of one symmetry class within this are one
WINDOW_KCAL = 40.0        # retained energy window above the global minimum
TEMP = 500.0              # K, Boltzmann weighting
START_DEG = {0: 180.0, 1: 65.0, 2: -65.0}   # t, g+, g- starting angles

R_KCAL = 1.987204259e-3   # kcal mol^-1 K^-1
HARTREE_KCAL = 627.509474
BOHR_ANG = 0.529177210903


# ------------------------------------------------------- drawing ensemble
def shannon_bits(energies_kcal, temp=TEMP):
    """Shannon entropy (bits) of Boltzmann factors over a list of minima."""
    e = np.asarray(energies_kcal, dtype=float)
    w = np.exp(-(e - e.min()) / (R_KCAL * temp))
    p = w / w.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def distinct_minima(energies, merge=MERGE_KCAL, window=WINDOW_KCAL):
    """Indices of energy-distinct minima within the window, used to pick the
    drawn conformers (moldraw.py); energy-degenerate partners are merged."""
    order = np.argsort(energies)
    e0 = energies[order[0]]
    keep, last = [], None
    for i in order:
        e = energies[i]
        if e - e0 > window:
            break
        if last is None or e - last > merge:
            keep.append(int(i))
            last = e
    return keep


def mmff_ensemble(smiles, seed=SEED, n_embed=N_EMBED):
    """ETKDGv3 embedding and MMFF94 minimization of one isomer.

    Pruning compares heavy-atom RMS without symmetry matching, so symmetry
    partners survive the embedding stage as separate conformers.
    """
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.pruneRmsThresh = PRUNE_RMS
    params.useSymmetryForPruning = False
    params.onlyHeavyAtomsForRMS = True
    params.numThreads = 0
    cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n_embed, params=params))
    res = AllChem.MMFFOptimizeMoleculeConfs(mol, numThreads=0,
                                            maxIters=MAX_ITERS,
                                            mmffVariant="MMFF94")
    conv = np.array([r[0] for r in res])
    ener = np.array([r[1] for r in res])
    keep = distinct_minima(ener)
    return mol, cids, conv, ener, keep


# ------------------------------------------------------ torsional classes
def dihedral(p0, p1, p2, p3):
    """Signed dihedral angle in degrees."""
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    n = b1 / np.linalg.norm(b1)
    v = b0 - (b0 @ n) * n
    w = b2 - (b2 @ n) * n
    return float(np.degrees(np.arctan2(np.cross(n, v) @ w, v @ w)))


def torsion_label(phi):
    """0 for trans, 1 for gauche+, 2 for gauche-."""
    return 0 if abs(phi) > 120.0 else (1 if phi > 0 else 2)


def sequence(name, pos):
    """Torsional sequence of one geometry."""
    return tuple(torsion_label(dihedral(*pos[list(q)]))
                 for q in BACKBONE[name]["quads"])


def mirror(seq):
    return tuple({0: 0, 1: 2, 2: 1}[s] for s in seq)


def permutation_copies(name, seq):
    """Sequences that describe the same conformer up to a permutation of
    identical atoms."""
    kind = BACKBONE[name]["perm"]
    if kind == "end-to-end":
        return {seq, seq[::-1]}
    if kind == "tert-butyl":
        return {(x,) + seq[1:] for x in range(3)}
    raise ValueError(kind)


def symmetry_class(name, seq):
    """All torsional sequences that share one energy with seq: permutation
    copies of the conformer and of its mirror image."""
    return permutation_copies(name, seq) | permutation_copies(name, mirror(seq))


def classify(name, records, tol=CLASS_TOL_KCAL, window=WINDOW_KCAL):
    """Distinct minima from (energy, sequence, positions) records: one per
    symmetry class and energy cluster, within the window."""
    by_class = {}
    for r in records:
        by_class.setdefault(min(symmetry_class(name, r[1])), []).append(r)
    out = []
    for rs in by_class.values():
        last = None
        for r in sorted(rs, key=lambda r: r[0]):
            if last is None or r[0] - last > tol:
                out.append(r)
                last = r[0]
    out.sort(key=lambda r: r[0])
    return [r for r in out if r[0] - out[0][0] <= window]


def counted_entropies(name, minima, temp=TEMP):
    """Shannon entropies (bits) of the minima under four counts.

    S: the count of the transfer matrix. Every torsional sequence is one
       state; minima that fall on the same sequence (a crowded torsion
       twisting within its well) add their Boltzmann factors, and each
       symmetry class contributes all of its sequences, so S never exceeds
       n_rot log2 3.
    S_minima: every distinct minimum kept as a state of its own, times the
       sequences of its class, a finer state space than the transfer matrix.
    S_once: each symmetry class counted once.
    S_conformers: torsional states with permutation copies merged and mirror
       images kept apart.
    """
    e = np.array([r[0] for r in minima])
    w = np.exp(-(e - e.min()) / (R_KCAL * temp))
    g = np.array([len(symmetry_class(name, r[1])) for r in minima])
    q = w / (g * w).sum()
    s_minima = float(-(g * q * np.log2(q)).sum())
    cls = {}
    for wi, r in zip(w, minima):
        c = cls.setdefault(min(symmetry_class(name, r[1])), [0.0, r[1]])
        c[0] += wi
    W = np.array([v[0] for v in cls.values()])
    G = np.array([len(symmetry_class(name, v[1])) for v in cls.values()])
    NM = np.array([len(symmetry_class(name, v[1]))
                   // len(permutation_copies(name, v[1])) for v in cls.values()])
    M = G // NM
    Q = W / (G * W).sum()
    P1 = W / W.sum()
    PC = M * Q
    return dict(S=float(-(G * Q * np.log2(Q)).sum()), S_minima=s_minima,
                S_once=float(-(P1 * np.log2(P1)).sum()),
                S_conformers=float(-(NM * PC * np.log2(PC)).sum()),
                n_sequences=int(G.sum()))


# --------------------------------------------------------------- searches
def systematic_minima(name, smiles):
    """MMFF94 minimization from every torsional sequence of the backbone."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=SEED)
    AllChem.MMFFOptimizeMolecule(mol, mmffVariant="MMFF94", maxIters=MAX_ITERS)
    quads = BACKBONE[name]["quads"]
    base = Chem.Conformer(mol.GetConformer())
    mol.RemoveAllConformers()
    for seq in itertools.product(range(3), repeat=len(quads)):
        conf = mol.GetConformer(mol.AddConformer(Chem.Conformer(base),
                                                 assignId=True))
        for q, s in zip(quads, seq):
            rdMolTransforms.SetDihedralDeg(conf, *q, START_DEG[s])
    for _ in range(3):     # restart any minimization that hit the cap
        res = AllChem.MMFFOptimizeMoleculeConfs(mol, numThreads=0,
                                                maxIters=MAX_ITERS,
                                                mmffVariant="MMFF94")
        if not any(r[0] for r in res):
            break
    recs = []
    for conf, (flag, e) in zip(mol.GetConformers(), res):
        pos = conf.GetPositions()
        recs.append((e, sequence(name, pos), pos))
    return mol, recs, int(sum(r[0] for r in res))


def embedded_minima(name, smiles, seed=SEED):
    """MMFF94 minima of the ETKDGv3 random embeddings."""
    mol, cids, conv, ener, _ = mmff_ensemble(smiles, seed=seed)
    recs = []
    for c, e in zip(cids, ener):
        pos = mol.GetConformer(c).GetPositions()
        recs.append((float(e), sequence(name, pos), pos))
    return recs, len(cids), int(conv.sum())


# --------------------------------------------------------------- GFN2-xTB
def xtb_energy_gradient(numbers, pos_ang):
    """GFN2-xTB energy (Hartree) and gradient (Hartree/Bohr)."""
    from tblite.interface import Calculator
    calc = Calculator("GFN2-xTB", numbers, np.asarray(pos_ang) / BOHR_ANG)
    calc.set("verbosity", 0)
    res = calc.singlepoint()
    return float(res.get("energy")), np.array(res.get("gradient"))


def xtb_relax(numbers, pos_ang, gtol=5e-4, max_steps=600):
    """GFN2-xTB relaxation with SciPy L-BFGS (gradient tolerance in
    Hartree/Bohr, the xtb 'normal' level)."""
    from scipy.optimize import minimize

    def fun(x):
        e, g = xtb_energy_gradient(numbers, x.reshape(-1, 3) * BOHR_ANG)
        return e, g.ravel()

    x0 = np.asarray(pos_ang).ravel() / BOHR_ANG
    out = minimize(fun, x0, jac=True, method="L-BFGS-B",
                   options=dict(maxiter=max_steps, gtol=gtol, maxcor=30))
    e, g = fun(out.x)
    return e, out.x.reshape(-1, 3) * BOHR_ANG, float(np.abs(g).max())


def _put(rec, tag, ent):
    rec["S_" + tag] = ent["S"]
    rec["S_%s_minima" % tag] = ent["S_minima"]
    rec["S_%s_once" % tag] = ent["S_once"]
    rec["S_%s_conformers" % tag] = ent["S_conformers"]
    rec["n_sequences_%s" % tag] = ent["n_sequences"]


def run(relax=True):
    out = {}
    for name, smi in SPECIES.items():
        t0 = time.time()
        mol, sys_recs, n_unc_sys = systematic_minima(name, smi)
        emb_recs, n_emb, n_unc_emb = embedded_minima(name, smi)
        minima = classify(name, sys_recs + emb_recs)
        found_by_sys = classify(name, sys_recs)
        rec = dict(n_systematic_starts=len(sys_recs), n_embedded=n_emb,
                   n_unconverged=n_unc_sys + n_unc_emb,
                   n_classes=len({min(symmetry_class(name, r[1]))
                                  for r in minima}),
                   n_minima=len(minima), n_minima_systematic=len(found_by_sys),
                   S_bound=len(BACKBONE[name]["quads"]) * float(np.log2(3)))
        _put(rec, "mmff", counted_entropies(name, minima))

        # sampling check: the same union with the next embedding seed
        emb2, _, _ = embedded_minima(name, smi, seed=SEED + 1)
        minima2 = classify(name, sys_recs + emb2)
        rec.update(n_minima_seed2=len(minima2),
                   S_mmff_seed2=counted_entropies(name, minima2)["S"])

        numbers = np.array([a.GetAtomicNum() for a in mol.GetAtoms()])
        sp = [(xtb_energy_gradient(numbers, r[2])[0] * HARTREE_KCAL, r[1], r[2])
              for r in minima]
        _put(rec, "xtb_sp", counted_entropies(name, sp))

        if relax:
            relaxed, gmax = [], []
            for r in minima:
                e, p, g = xtb_relax(numbers, r[2])
                relaxed.append((e * HARTREE_KCAL, sequence(name, p), p))
                gmax.append(g)
            minima_x = classify(name, relaxed)
            rec.update(n_minima_xtb=len(minima_x),
                       max_residual_gradient=float(max(gmax)))
            _put(rec, "xtb_opt", counted_entropies(name, minima_x))
        rec["seconds"] = round(time.time() - t0, 1)
        out[name] = rec
        print(name, {k: (round(v, 4) if isinstance(v, float) else v)
                     for k, v in rec.items()})
    return out


if __name__ == "__main__":
    import sys
    res = run(relax="--no-relax" not in sys.argv)
    with open("conformers.json", "w") as fh:
        json.dump(res, fh, indent=1)
    print("conformers.json written")
