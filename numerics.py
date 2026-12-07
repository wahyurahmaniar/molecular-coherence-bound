"""Numerical core for "Structure-Dependent Coherence Bound for Molecular
Matter Waves under Shared Finite-Capacity Hypothesis".

Reproduces every quantitative assertion: torsional populations, finite-chain
transfer-matrix conformational entropies, Landauer-inspired capacity
thresholds, conventional decoherence differentials, and the parameter sweep.

Run:  python3 numerics.py            -> prints a full report
      python3 numerics.py --json     -> writes results.json for the figures
"""

import json
import sys

import numpy as np

# ---------------------------------------------------------------- constants
RGAS = 8.314462618          # J mol^-1 K^-1
KB = 1.380649e-23           # J K^-1
HBAR = 1.054571817e-34      # J s
HPL = 6.62607015e-34        # J s
CLIGHT = 2.99792458e8       # m s^-1
GNEWT = 6.67430e-11         # m^3 kg^-1 s^-2
AMU = 1.66053907e-27        # kg
LN2 = np.log(2.0)

# baseline torsional parameters (kJ/mol)
DEG_ALK, DEW_ALK = 3.8, 8.4       # n-alkane
DEG_BRA, DEW_BRA = 5.4, 11.0      # bond adjacent to a methyl-bearing carbon
DEG_REF, DEW_REF = 6.0, 14.0      # fluoroalkyl reference torsions
T_INT_TEMP = 500.0                # K, internal molecular temperature

# interferometer benchmark
D_GRAT = 266e-9        # m, grating period = maximal path separation
L_SEP = 0.105          # m
V_BEAM = 100.0         # m/s
T_INT = 2.0 * L_SEP / V_BEAM      # 2.1 ms
P_RES = 1e-7           # Pa  (1e-9 mbar)
T_WALL = 300.0         # K
VBAR = 500.0           # m/s
LAM_GAMMA = 10e-6      # m
A_EINSTEIN = 1.0       # s^-1 per mode
R_CSL = 100e-9         # m


# ------------------------------------------------------- torsional statistics
def single_torsion_entropy(deg_kj, temp):
    """Shannon entropy (bits) of one three-state torsion."""
    s = np.exp(-deg_kj * 1e3 / (RGAS * temp))
    z = 1.0 + 2.0 * s
    p = np.array([1.0, s, s]) / z
    return float(-(p * np.log2(p)).sum()), float(s), float(z), p


def weight_matrix(sigma, omega):
    """Rotational-isomeric-state statistical-weight matrix over t, g+, g-."""
    return np.array([[1.0, sigma, sigma],
                     [1.0, sigma, sigma * omega],
                     [1.0, sigma * omega, sigma]])


def chain_entropy(sigmas, omegas):
    """Exact finite-chain conformational entropy in bits.

    sigmas[k], omegas[k] carry the first-order and pair weights of bond k.
    The opening vector holds the first-order weight of bond 0; matrix k links
    bond k to bond k+1 and carries the first-order weight of bond k+1.
    Probabilities are formed by explicit enumeration for short chains and by
    a forward-backward contraction otherwise; both agree to machine precision.
    """
    n = len(sigmas)
    if n == 0:
        return 0.0
    u = np.array([1.0, sigmas[0], sigmas[0]])
    mats = [weight_matrix(sigmas[k + 1], omegas[k + 1]) for k in range(n - 1)]

    # forward and backward messages
    fwd = [u]
    for m in mats:
        fwd.append(fwd[-1] @ m)
    bwd = [np.ones(3)]
    for m in reversed(mats):
        bwd.append(m @ bwd[-1])
    bwd.reverse()

    z = float(fwd[-1] @ np.ones(3))
    # pair marginals give the entropy of a Markov chain exactly
    ent = 0.0
    # single-site marginal of bond 0
    p0 = fwd[0] * bwd[0] / z
    ent += float(-(p0[p0 > 0] * np.log2(p0[p0 > 0])).sum())
    for k, m in enumerate(mats):
        joint = np.outer(fwd[k], np.ones(3)) * m * np.outer(np.ones(3), bwd[k + 1]) / z
        marg = joint.sum(axis=1)
        cond = np.zeros_like(joint)
        nz = marg > 0
        cond[nz] = joint[nz] / marg[nz, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            term = np.where(joint > 0, -joint * np.log2(np.where(cond > 0, cond, 1.0)), 0.0)
        ent += float(term.sum())
    return ent


def brute_force_entropy(sigmas, omegas):
    """Direct enumeration of all 3**n torsional sequences (validation only)."""
    n = len(sigmas)
    mats = [weight_matrix(sigmas[k + 1], omegas[k + 1]) for k in range(n - 1)]
    u = np.array([1.0, sigmas[0], sigmas[0]])
    weights = []
    for idx in range(3 ** n):
        digits = []
        r = idx
        for _ in range(n):
            digits.append(r % 3)
            r //= 3
        w = u[digits[0]]
        for k, m in enumerate(mats):
            w *= m[digits[k], digits[k + 1]]
        weights.append(w)
    w = np.array(weights)
    p = w / w.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def stationary_rate(deg, dew, temp):
    """Asymptotic entropy rate per bond of the homogeneous chain."""
    s = np.exp(-deg * 1e3 / (RGAS * temp))
    o = np.exp(-dew * 1e3 / (RGAS * temp))
    m = weight_matrix(s, o)
    ev, evec = np.linalg.eig(m.T)
    i = int(np.argmax(ev.real))
    lam = ev[i].real
    left = np.abs(evec[:, i].real)
    ev2, evec2 = np.linalg.eig(m)
    j = int(np.argmax(ev2.real))
    right = np.abs(evec2[:, j].real)
    pi = left * right
    pi /= pi.sum()
    p_cond = m * right[None, :] / (lam * right[:, None])
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(p_cond > 0, -p_cond * np.log2(p_cond), 0.0)
    return float((pi * term.sum(axis=1)).sum())


def species_entropy(n_rot, hindered, temp, deg_alk, dew_alk,
                    deg_bra=DEG_BRA, dew_bra=DEW_BRA):
    """Conformational entropy of a chain whose bonds in `hindered` are
    adjacent to a methyl-bearing carbon and carry the larger penalties."""
    sb = np.exp(-deg_bra * 1e3 / (RGAS * temp))
    ob = np.exp(-dew_bra * 1e3 / (RGAS * temp))
    sa = np.exp(-deg_alk * 1e3 / (RGAS * temp))
    oa = np.exp(-dew_alk * 1e3 / (RGAS * temp))
    sig = [sb if k in hindered else sa for k in range(n_rot)]
    om = [ob if k in hindered else oa for k in range(n_rot)]
    return chain_entropy(sig, om)


def reference_entropy(n_rot, temp, deg=DEG_REF, dew=DEW_REF):
    s = np.exp(-deg * 1e3 / (RGAS * temp))
    o = np.exp(-dew * 1e3 / (RGAS * temp))
    return chain_entropy([s] * n_rot, [o] * n_rot)


# ------------------------------------------------------------------ capacity
def capacity_landauer(n_atoms):
    """Landauer-inspired simultaneous-bit count 3N/ln 2."""
    return 3.0 * n_atoms / LN2


def kappa_star(s_alt, n_atoms, mu=0.0):
    """Physical allocation a species probes, at correlation fraction mu."""
    return (2.0 - mu) * s_alt / capacity_landauer(n_atoms)


# ---------------------------------------------------------- coherence ceiling
def h2(p):
    p = np.asarray(p, dtype=float)
    out = np.zeros_like(p)
    m = (p > 0) & (p < 1)
    out[m] = -p[m] * np.log2(p[m]) - (1 - p[m]) * np.log2(1 - p[m])
    return out


def h2inv_upper(y):
    """Inverse of h2 on [1/2, 1] by bisection."""
    y = np.atleast_1d(np.asarray(y, dtype=float))
    lo = np.full_like(y, 0.5)
    hi = np.ones_like(y)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        f = h2(mid)
        gt = f > y
        lo = np.where(gt, mid, lo)
        hi = np.where(gt, hi, mid)
    return 0.5 * (lo + hi)


def v_max(d_room):
    d = np.atleast_1d(np.asarray(d_room, dtype=float))
    out = np.full_like(d, np.nan)
    mid = (d >= 0) & (d <= 1)
    out[mid] = 2.0 * h2inv_upper(1.0 - d[mid]) - 1.0
    out[d > 1] = 1.0
    return out


def coherence_charge(vis):
    return 1.0 - h2(np.atleast_1d((1.0 + np.asarray(vis, dtype=float)) / 2.0))


# ------------------------------------------------- conventional decoherence
def gamma_csl(mass_amu, lam, dx=D_GRAT):
    return lam * (mass_amu ** 2) * (1.0 - np.exp(-dx ** 2 / (4.0 * R_CSL ** 2)))


def gamma_dp(mass_amu, radius_m, dx=D_GRAT):
    m = mass_amu * AMU
    return GNEWT * m ** 2 / HBAR * (6.0 / (5.0 * radius_m) - 2.0 / dx)


def gamma_gas(sigma_m2, pressure=P_RES, temp=T_WALL, vbar=VBAR):
    return pressure / (KB * temp) * sigma_m2 * vbar


def gamma_thermal(n_atoms, a_coeff=A_EINSTEIN, temp=T_INT_TEMP,
                  lam_g=LAM_GAMMA, dx=D_GRAT):
    nbar = 1.0 / (np.exp(HPL * CLIGHT / (lam_g * KB * temp)) - 1.0)
    return (3 * n_atoms - 6) * a_coeff * nbar / 3.0 * (2 * np.pi * dx / lam_g) ** 2


def contrast_loss(gamma, t=T_INT):
    return -np.expm1(-gamma * t)


# ------------------------------------------------------------------- species
# Hindered bond indices follow the connectivity of each structure: a
# rotatable backbone bond is hindered when one of the two carbons it joins
# carries a methyl substituent.
FAMILY = [
    # label, formula, N atoms, n_rot, hindered bond indices, mass amu
    ("$n$-decane", "C10", 32, 7, frozenset(), 142.28),
    ("2,2,4,4-tetramethylhexane", "C10", 32, 3, frozenset({0, 1, 2}), 142.28),
    ("$n$-eicosane", "C20", 62, 17, frozenset(), 282.55),
    ("phytane", "C20", 62, 13, frozenset({0, 3, 4, 7, 8, 11, 12}), 282.55),
    ("$n$-triacontane", "C30", 92, 27, frozenset(), 422.81),
    ("squalane", "C30", 92, 21,
     frozenset({0, 3, 4, 7, 8, 12, 13, 16, 17, 20}), 422.81),
]

RECORD = [
    # label, N atoms, n_rot, mass amu, reference torsions?
    ("C60", 60, 0, 721.0, False),
    ("C70", 70, 0, 841.0, False),
    ("TPPF152", 430, 104, 5310.0, True),
    ("PFNS10", 810, 152, 10123.0, True),
    ("oligoporphyrin", 2000, 398, 25000.0, True),
]


def build(temp=T_INT_TEMP, deg_alk=DEG_ALK, dew_alk=DEW_ALK,
          deg_bra=DEG_BRA, dew_bra=DEW_BRA, nrot_offset=0):
    """Assemble the whole numerical picture at one parameter choice."""
    h_t, sigma, z_tor, pops = single_torsion_entropy(deg_alk, temp)

    # reference species fixes the common reduced denominator
    s_ref = reference_entropy(104, temp)
    c_ref = s_ref / (104 * h_t)
    k_ref = kappa_star(s_ref, 430)
    kt_ref = k_ref / c_ref

    rec = []
    for lab, n_at, n_rot, mass, is_ref in RECORD:
        s = reference_entropy(n_rot, temp) if is_ref else 0.0
        c = s / (n_rot * h_t) if n_rot else float("nan")
        k = kappa_star(s, n_at)
        rec.append(dict(label=lab, N=n_at, nrot=n_rot, mass=mass,
                        S=s, c=c, IC=capacity_landauer(n_at),
                        kappa=k, kt=k / c_ref))

    fam = []
    for lab, form, n_at, n_rot, hin, mass in FAMILY:
        # the offset acts on the branched member; added bonds are plain
        # backbone bonds and removed bonds shorten the chain
        nr = max(n_rot + (nrot_offset if hin else 0), 1)
        hh = frozenset(k for k in hin if k < nr)
        s = species_entropy(nr, hh, temp, deg_alk, dew_alk, deg_bra, dew_bra)
        c = s / (nr * h_t) if nr else float("nan")
        k = kappa_star(s, n_at)
        fam.append(dict(label=lab, formula=form, N=n_at, nrot=nr, nhin=len(hh),
                        mass=mass, S=s, c=c, IC=capacity_landauer(n_at),
                        kappa=k, kt=k / c_ref, frac=nr / n_at))

    return dict(h=h_t, sigma=sigma, Z=z_tor, pops=pops.tolist(),
                S_ref=s_ref, c_ref=c_ref, kt_rec=kt_ref,
                kappa_rec=k_ref, record=rec, family=fam)


def margins(state):
    """Straddling margin of each matched pair."""
    out = {}
    fam = state["family"]
    for i in range(0, len(fam), 2):
        lin, bra = fam[i], fam[i + 1]
        out[lin["formula"]] = min(state["kt_rec"] - bra["kt"],
                                  lin["kt"] - state["kt_rec"])
    return out


# ----------------------------------------------------------------- reporting
def report():
    base = build()
    h_t = base["h"]
    print("=" * 74)
    print("TORSIONAL STATISTICS  (T = %.0f K)" % T_INT_TEMP)
    print("  exp(-beta dEg) = %.4f   Z_tor = %.4f" % (base["sigma"], base["Z"]))
    print("  p_a = %.4f   p_g = %.4f   h(T) = %.4f bits"
          % (base["pops"][0], base["pops"][1], h_t))
    print("  log2(3) = %.4f" % np.log2(3))

    tau = 1e-12 * np.exp(14e3 / (RGAS * T_INT_TEMP))
    eb = RGAS * T_INT_TEMP * np.log(1e12 * T_INT) / 1e3
    print("  tau = %.2e s   t_int = %.2e s   E_b(tau~t_int) = %.1f kJ/mol"
          % (tau, T_INT, eb))

    print("\nSTATIONARY ENTROPY RATES (bits/bond)")
    print("  n-alkane   H = %.3f" % stationary_rate(DEG_ALK, DEW_ALK, T_INT_TEMP))
    print("  branched   H = %.3f" % stationary_rate(DEG_BRA, DEW_BRA, T_INT_TEMP))
    print("  reference  H = %.3f" % stationary_rate(DEG_REF, DEW_REF, T_INT_TEMP))

    print("\nENUMERATION CHECK (n_rot <= 7, mixed matrices)")
    worst = 0.0
    for nr in range(1, 8):
        for nh in range(0, nr + 1):
            sig, om = [], []
            for k in range(nr):
                if k < nh:
                    sig.append(np.exp(-DEG_BRA * 1e3 / (RGAS * T_INT_TEMP)))
                    om.append(np.exp(-DEW_BRA * 1e3 / (RGAS * T_INT_TEMP)))
                else:
                    sig.append(np.exp(-DEG_ALK * 1e3 / (RGAS * T_INT_TEMP)))
                    om.append(np.exp(-DEW_ALK * 1e3 / (RGAS * T_INT_TEMP)))
            worst = max(worst, abs(chain_entropy(sig, om)
                                   - brute_force_entropy(sig, om)))
    print("  max |transfer matrix - enumeration| = %.2e bit" % worst)

    print("\nREFERENCE SPECIES")
    print("  S_ref^(104) = %.1f bits   c_ref = %.3f   kappa_rec = %.4f"
          " kt_rec = %.4f" % (base["S_ref"], base["c_ref"],
                             base["kappa_rec"], base["kt_rec"]))

    print("\nINTERFERENCE RECORD")
    print("  %-16s %6s %5s %5s %8s %7s %8s %8s"
          % ("species", "mass", "N", "nrot", "S", "c", "I_C", "kt*"))
    for r in base["record"]:
        print("  %-16s %6.0f %5d %5d %8.1f %7s %8.0f %8.4f"
              % (r["label"], r["mass"], r["N"], r["nrot"], r["S"],
                 ("%.3f" % r["c"]) if r["nrot"] else "---",
                 r["IC"], r["kt"]))

    print("\nCAPACITY CALIBRATIONS on the reference species")
    e_a = 3 * 430 * KB * T_INT_TEMP
    r_ref = 1.5e-9   # outer radius adopted for the reference species
    ic_bek_e = 2 * np.pi * e_a * r_ref / (HBAR * CLIGHT * LN2)
    ic_bek_m = 2 * np.pi * (5310 * AMU) * CLIGHT * r_ref / (HBAR * LN2)
    ic_lan = capacity_landauer(430)
    for nm, ic in (("Bekenstein, accessible energy", ic_bek_e),
                   ("Bekenstein, rest energy", ic_bek_m),
                   ("Landauer-inspired 3N/ln2", ic_lan)):
        print("  %-32s I_C = %10.3e  kappa* = %10.3e"
              % (nm, ic, 2 * base["S_ref"] / ic))

    print("\nMOLECULAR FAMILY")
    print("  %-28s %4s %5s %5s %7s %8s %7s %8s"
          % ("species", "N", "nrot", "nhin", "nrot/N", "S", "c", "kt*"))
    for f in base["family"]:
        print("  %-28s %4d %5d %5d %7.3f %8.2f %7.3f %8.4f"
              % (f["label"].replace("$n$-", "n-"), f["N"], f["nrot"],
                 f["nhin"], f["frac"], f["S"], f["c"], f["kt"]))
    mg = margins(base)
    print("  margins:", {k: round(v, 4) for k, v in mg.items()})
    print("  pair separations:",
          [round(base["family"][i]["kt"] - base["family"][i + 1]["kt"], 3)
           for i in (0, 2, 4)])

    # linear-alkane limit
    lim_c = stationary_rate(DEG_ALK, DEW_ALK, T_INT_TEMP) / h_t
    lim = lim_c / base["c_ref"] * (2 * h_t * LN2 / 3) * (1 / 3)
    print("  linear-alkane limit kt* -> %.3f" % lim)

    print("\nCOHERENCE CEILING")
    for d in (0.25, 0.5, 0.75):
        print("  D = %.2f -> V_max = %.4f" % (d, v_max(d)[0]))
    for d in (1e-3, 1e-2):
        print("  D = %.0e -> V_max = %.5f  sqrt(2D ln2) = %.5f"
              % (d, v_max(d)[0], np.sqrt(2 * d * LN2)))

    print("\nCONVENTIONAL DECOHERENCE, C10H22 pair")
    geom = {"n-decane": (0.74e-18, 0.77e-9), "2,2,4,4-TMH": (0.64e-18, 0.63e-9)}
    mass = 142.28
    rows = {}
    for lam in (1e-16, 1e-8):
        vals = [contrast_loss(gamma_csl(mass, lam)) for _ in geom]
        rows["CSL lam=%.0e" % lam] = (vals[0], vals[1], abs(vals[0] - vals[1]))
    vals = [contrast_loss(gamma_dp(mass, geom[k][1])) for k in geom]
    rows["Diosi-Penrose"] = (vals[0], vals[1], abs(vals[0] - vals[1]))
    vals = [contrast_loss(gamma_gas(geom[k][0])) for k in geom]
    rows["residual gas"] = (vals[0], vals[1], abs(vals[0] - vals[1]))
    g_th = gamma_thermal(32)
    v1 = contrast_loss(g_th)
    v2 = contrast_loss(g_th * 0.90)
    rows["thermal emission"] = (v1, v2, abs(v1 - v2))
    tot = 0.0
    for k, (a, b, d) in rows.items():
        print("  %-18s %10.2e %10.2e %10.2e" % (k, a, b, d))
        if not k.startswith("CSL lam=1e-08"):
            tot += d
    print("  summed differential (CSL at 1e-16) = %.2e" % tot)
    nbar = 1.0 / (np.exp(HPL * CLIGHT / (LAM_GAMMA * KB * T_INT_TEMP)) - 1.0)
    print("  nbar(500 K, 10 um) = %.4f   photon rate = %.2f /s"
          % (nbar, (3 * 32 - 6) * nbar))
    print("  per-photon coherence removal = %.2e"
          % ((2 * np.pi * D_GRAT / LAM_GAMMA) ** 2 / 3))
    print("  Gamma_th = %.4f /s" % g_th)
    for dA in (0.0, 0.10, 0.50):
        v2 = contrast_loss(g_th * (1 - dA))
        s = (abs(contrast_loss(gamma_dp(mass, geom["n-decane"][1]))
                 - contrast_loss(gamma_dp(mass, geom["2,2,4,4-TMH"][1])))
             + abs(contrast_loss(gamma_gas(geom["n-decane"][0]))
                   - contrast_loss(gamma_gas(geom["2,2,4,4-TMH"][0])))
             + abs(v1 - v2))
        print("  dA/A = %.2f -> summed differential %.2e" % (dA, s))

    print("\nROBUSTNESS SWEEP (C10 pair)")
    sweep = []
    for t in (400, 450, 500, 550, 600):
        st = build(temp=t)
        sweep.append(("T (K)", t, st["family"][0]["kt"], st["kt_rec"],
                      st["family"][1]["kt"], margins(st)["C10"]))
    for g in (2.0, 3.0, 3.8, 5.0, 6.0):
        st = build(deg_alk=g)
        sweep.append(("dEg (kJ/mol)", g, st["family"][0]["kt"], st["kt_rec"],
                      st["family"][1]["kt"], margins(st)["C10"]))
    for w in (8.4, 11.0, 14.0, 18.0):
        st = build(dew_bra=w)
        sweep.append(("dEw branched", w, st["family"][0]["kt"], st["kt_rec"],
                      st["family"][1]["kt"], margins(st)["C10"]))
    for o in (-2, -1, 0, 1, 2):
        st = build(nrot_offset=o)
        sweep.append(("nrot offset", o, st["family"][0]["kt"], st["kt_rec"],
                      st["family"][1]["kt"], margins(st)["C10"]))
    for row in sweep:
        print("  %-16s %6s  lin %.3f  rec %.3f  bra %.3f  M %+.3f"
              % (row[0], row[1], row[2], row[3], row[4], row[5]))
    pos = [r for r in sweep if r[5] > 0]
    print("  positive margins: %d of %d, range %+.3f to %+.3f"
          % (len(pos), len(sweep), min(r[5] for r in pos),
             max(r[5] for r in pos)))

    # margin survival in dEg
    lo, hi = 3.8, 6.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if margins(build(deg_alk=mid))["C10"] > 0:
            lo = mid
        else:
            hi = mid
    print("  margin survives to dEg = %.2f kJ/mol" % lo)

    # C20 sweep count
    cnt = 0
    allsw = []
    for t in (400, 450, 500, 550, 600):
        allsw.append(build(temp=t))
    for g in (2.0, 3.0, 3.8, 5.0, 6.0):
        allsw.append(build(deg_alk=g))
    for w in (8.4, 11.0, 14.0, 18.0):
        allsw.append(build(dew_bra=w))
    for o in (-2, -1, 0, 1, 2):
        allsw.append(build(nrot_offset=o))
    for st in allsw:
        if margins(st)["C20"] > 0:
            cnt += 1
    print("  C20 pair positive margins: %d of %d" % (cnt, len(allsw)))

    # C30 conventional differential for the discussion
    geom30 = {"lin": (1.55e-18, 1.10e-9), "bra": (1.34e-18, 0.90e-9)}
    m30 = 422.81
    d_dp = abs(contrast_loss(gamma_dp(m30, geom30["lin"][1]))
               - contrast_loss(gamma_dp(m30, geom30["bra"][1])))
    d_gas = abs(contrast_loss(gamma_gas(geom30["lin"][0]))
                - contrast_loss(gamma_gas(geom30["bra"][0])))
    g30 = gamma_thermal(92)
    d_th = abs(contrast_loss(g30) - contrast_loss(g30 * 0.90))
    print("  C30 summed conventional differential = %.1e"
          % (d_dp + d_gas + d_th))

    print("\nSENSITIVITY OF THE THRESHOLD TO ROTATABLE-BOND MISCOUNT")
    print("  dkappa*/dnrot for TPPF152 = %.5f per bond"
          % (2 * h_t / capacity_landauer(430)))
    need = (base["family"][0]["kt"] - base["kt_rec"]) \
        * capacity_landauer(430) / (2 * h_t)
    print("  torsions of miscount needed to close the window: %.1f" % need)
    print("=" * 74)
    return base


def dump():
    base = build()
    out = dict(base=base, margins=margins(base))
    out["sweep"] = []
    for name, kwargs, val in (
            [("T", dict(temp=t), t) for t in (400, 450, 500, 550, 600)]
            + [("dEg", dict(deg_alk=g), g) for g in (2.0, 3.0, 3.8, 5.0, 6.0)]
            + [("dEw", dict(dew_bra=w), w) for w in (8.4, 11.0, 14.0, 18.0)]
            + [("nrot", dict(nrot_offset=o), o) for o in (-2, -1, 0, 1, 2)]):
        st = build(**kwargs)
        out["sweep"].append(dict(kind=name, value=val,
                                 lin=st["family"][0]["kt"],
                                 rec=st["kt_rec"],
                                 bra=st["family"][1]["kt"],
                                 M=margins(st)["C10"]))
    with open("results.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print("results.json written")


if __name__ == "__main__":
    report()
    if "--json" in sys.argv:
        dump()
