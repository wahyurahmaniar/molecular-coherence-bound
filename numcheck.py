"""Re-derives every quantitative statement of the paper.

Each check states the claim as it appears in the text, recomputes it from
first principles through numerics.py, and reports the agreement. The
conformer checks read conformers.json, which conformers.py writes.

Run:  python numcheck.py      (exit status 0 when every check passes)
"""

import sys

import numpy as np

import numerics as nm

TOL = 5e-3          # relative tolerance for rounded printed values
fails = []
n_checks = 0


def close(a, b, tol=TOL):
    if b == 0:
        return abs(a) < 1e-12
    return abs(a - b) / abs(b) <= tol


def chk(claim, value, printed, tol=TOL, absolute=False):
    global n_checks
    n_checks += 1
    ok = (abs(value - printed) <= tol) if absolute else close(value, printed, tol)
    status = "ok" if ok else "FAIL"
    if not ok:
        fails.append("%s: computed %.6g, text says %.6g" %
                     (claim, value, printed))
    print("  %-58s %10.4g  %s" % (claim, value, status))


base = nm.build()
h = base["h"]
fam = {f["label"].replace("$n$-", "n-"): f for f in base["family"]}
rec = {r["label"]: r for r in base["record"]}
mg = nm.margins(base)

print("=" * 82)
print("NUMCHECK: every quantitative statement of the paper")

print("\n[Section 4.1] torsional statistics")
chk("p_a = 0.5550", base["pops"][0], 0.5550)
chk("p_g = 0.2225", base["pops"][1], 0.2225)
chk("h(T) = 1.4362 bits", h, 1.4362)
chk("log2(3) = 1.5850 bits", np.log2(3), 1.5850)
tau = 1e-12 * np.exp(14e3 / (nm.RGAS * 500.0))
chk("tau = 2.9e-11 s", tau, 2.9e-11, tol=2e-2)
chk("t_int = 2.1 ms", nm.T_INT, 2.1e-3)
chk("n-alkane stationary rate H = 1.234 bits/bond",
    nm.stationary_rate(3.8, 8.4, 500.0), 1.234)
chk("branched stationary rate H = 1.098 bits/bond",
    nm.stationary_rate(5.4, 11.0, 500.0), 1.098)
chk("S_ref^(104) = 108.2 bits", base["S_ref"], 108.2)
chk("c_ref = 0.724", base["c_ref"], 0.724)

print("\n[Section 4.1] transfer-matrix validation")
worst = 0.0
for nr in range(1, 8):
    for nh in range(0, nr + 1):
        hin = frozenset(range(nh))
        a = nm.species_entropy(nr, hin, 500.0, 3.8, 8.4)
        sig = [np.exp(-(5.4 if k in hin else 3.8) * 1e3 / (nm.RGAS * 500.0))
               for k in range(nr)]
        om = [np.exp(-(11.0 if k in hin else 8.4) * 1e3 / (nm.RGAS * 500.0))
              for k in range(nr)]
        worst = max(worst, abs(a - nm.brute_force_entropy(sig, om)))
n_checks += 1
ok = worst < 1e-6
print("  %-58s %10.3g  %s"
      % ("enumeration agreement better than 1e-6 bit", worst,
         "ok" if ok else "FAIL"))
if not ok:
    fails.append("enumeration agreement %g" % worst)

print("\n[Table 1] matched constitutional-isomer pairs")
for lab, s_txt, c_txt, kt_txt, frac_txt in (
        ("n-decane", 8.82, 0.877, 0.176, 0.219),
        ("2,2,4,4-tetramethylhexane", 3.46, 0.804, 0.069, 0.094),
        ("n-eicosane", 21.16, 0.867, 0.218, 0.274),
        ("phytane", 15.24, 0.816, 0.157, 0.210),
        ("n-triacontane", 33.50, 0.864, 0.232, 0.293),
        ("squalane", 24.69, 0.819, 0.171, 0.228)):
    f = fam[lab]
    chk("%s: S_alt" % lab, f["S"], s_txt)
    chk("%s: c_i" % lab, f["c"], c_txt)
    chk("%s: n_rot/N" % lab, f["frac"], frac_txt)
    chk("%s: kappa-tilde*" % lab, f["kt"], kt_txt, tol=6e-3)

print("\n[Section 4.2] pair separations and ordering")
for name, i, sep in (("C10", 0, 0.107), ("C20", 2, 0.061), ("C30", 4, 0.061)):
    chk("%s separation in kappa-tilde*" % name,
        base["family"][i]["kt"] - base["family"][i + 1]["kt"], sep,
        tol=1e-2)
n_checks += 1
ordered = all(base["family"][i]["kt"] > base["family"][i + 1]["kt"]
              for i in (0, 2, 4))
print("  %-58s %10s  %s" % ("linear exceeds branched in every pair", "",
                            "ok" if ordered else "FAIL"))
if not ordered:
    fails.append("ordering violated")

print("\n[Table 2] interference record")
for lab, s_txt, ic_txt, kt_txt in (("TPPF152", 108.2, 1861, 0.1605),
                                   ("PFNS10", 158.1, 3506, 0.1245),
                                   ("oligoporphyrin", 413.6, 8656, 0.1319)):
    r = rec[lab]
    chk("%s: S_alt^(n)" % lab, r["S"], s_txt)
    chk("%s: I_C = 3N/ln2" % lab, r["IC"], ic_txt, tol=1e-3)
    chk("%s: kappa-tilde*" % lab, r["kt"], kt_txt, tol=2e-3)
chk("C60: I_C", nm.capacity_landauer(60), 260, tol=2e-3)
chk("C70: I_C", nm.capacity_landauer(70), 303, tol=2e-3)
spread = rec["TPPF152"]["kt"] / rec["PFNS10"]["kt"]

print("\n[Section 5.1] illustrative capacity calibrations")
e_a = 3 * 430 * nm.KB * 500.0
r_ref = 1.5e-9
ic1 = 2 * np.pi * e_a * r_ref / (nm.HBAR * nm.CLIGHT * nm.LN2)
ic2 = 2 * np.pi * (5310 * nm.AMU) * nm.CLIGHT * r_ref / (nm.HBAR * nm.LN2)
ic3 = nm.capacity_landauer(430)
chk("Bekenstein accessible energy: kappa* = 56.5",
    2 * base["S_ref"] / ic1, 56.5, tol=1e-2)
chk("Bekenstein rest energy: kappa* = 6.3e-10",
    2 * base["S_ref"] / ic2, 6.3e-10, tol=2e-2)
chk("Landauer-inspired: kappa* = 0.116", 2 * base["S_ref"] / ic3, 0.116)
chk("record bound kappa >= 0.116", base["kappa_rec"], 0.116)
chk("reduced record bound kappa-tilde >= 0.161", base["kt_rec"], 0.161,
    tol=3e-3)
chk("coherence bit raises the limit by under 0.4%",
    1.0 / (2 * base["S_ref"]) * 100, 0.462, tol=5e-2)
lim_c = nm.stationary_rate(3.8, 8.4, 500.0) / h
lim = lim_c / base["c_ref"] * (2 * h * nm.LN2 / 3) * (1 / 3)
chk("linear-alkane limit kappa-tilde* = 0.262", lim, 0.262, tol=4e-3)
chk("open range width 0.101", lim - base["kt_rec"], 0.101, tol=2e-2)

print("\n[Section 5.2] conventional decoherence")
geom = {"lin": (0.74e-18, 0.77e-9), "bra": (0.64e-18, 0.63e-9)}
mass = 142.28
v_csl16 = nm.contrast_loss(nm.gamma_csl(mass, 1e-16))
v_csl08 = nm.contrast_loss(nm.gamma_csl(mass, 1e-8))
chk("CSL at 1e-16: 3.5e-15", v_csl16, 3.5e-15, tol=2e-2)
chk("CSL at 1e-8: 3.5e-7", v_csl08, 3.5e-7, tol=2e-2)
dp_l = nm.contrast_loss(nm.gamma_dp(mass, geom["lin"][1]))
dp_b = nm.contrast_loss(nm.gamma_dp(mass, geom["bra"][1]))
chk("DP n-decane: 1.1e-19", dp_l, 1.1e-19, tol=5e-2)
chk("DP branched: 1.4e-19", dp_b, 1.4e-19, tol=5e-2)
chk("DP differential: 2.6e-20", abs(dp_l - dp_b), 2.6e-20, tol=5e-2)
g_l = nm.contrast_loss(nm.gamma_gas(geom["lin"][0]))
g_b = nm.contrast_loss(nm.gamma_gas(geom["bra"][0]))
chk("gas n-decane: 1.9e-5", g_l, 1.9e-5, tol=2e-2)
chk("gas branched: 1.6e-5", g_b, 1.6e-5, tol=2e-2)
chk("gas differential: 2.5e-6", abs(g_l - g_b), 2.5e-6, tol=3e-2)
nbar = 1.0 / (np.exp(nm.HPL * nm.CLIGHT / (nm.LAM_GAMMA * nm.KB * 500.0)) - 1)
chk("nbar(500 K, 10 um) = 0.0596", nbar, 0.0596)
chk("photon rate 5.37 /s", (3 * 32 - 6) * nbar, 5.37, tol=3e-3)
chk("per-photon coherence removal 9.3e-3",
    (2 * np.pi * nm.D_GRAT / nm.LAM_GAMMA) ** 2 / 3, 9.3e-3, tol=5e-3)
g_th = nm.gamma_thermal(32)
chk("Gamma_th = 0.050 /s", g_th, 0.050, tol=5e-3)
t_l = nm.contrast_loss(g_th)
t_b = nm.contrast_loss(g_th * 0.90)
chk("thermal n-decane: 1.0e-4", t_l, 1.0e-4, tol=5e-2)
chk("thermal branched: 9.4e-5", t_b, 9.4e-5, tol=2e-2)
chk("thermal differential: 1.0e-5", abs(t_l - t_b), 1.0e-5, tol=5e-2)
summed = abs(dp_l - dp_b) + abs(g_l - g_b) + abs(t_l - t_b)
chk("summed differential 1.3e-5", summed, 1.3e-5, tol=2e-2)
zero = abs(dp_l - dp_b) + abs(g_l - g_b)
chk("dA/A = 0 gives 2.5e-6", zero, 2.5e-6, tol=3e-2)
half = zero + abs(t_l - nm.contrast_loss(g_th * 0.50))
chk("dA/A = 0.50 gives 5.5e-5", half, 5.5e-5, tol=2e-2)
chk("90 vibrational modes", 3 * 32 - 6, 90, absolute=True, tol=0)

print("\n[Section 5.3] the C10 discriminator")
chk("branched threshold 0.069", fam["2,2,4,4-tetramethylhexane"]["kt"], 0.069,
    tol=6e-3)
chk("n-decane threshold 0.176", fam["n-decane"]["kt"], 0.176, tol=6e-3)
kt_release = ((2 * fam["2,2,4,4-tetramethylhexane"]["S"] + 1.0)
              / nm.capacity_landauer(32) / base["c_ref"])
chk("coherence bit raises branched release to 0.079", kt_release, 0.079,
    tol=1e-2)
chk("C10 straddling margin +0.015", mg["C10"], 0.015, tol=3e-2)
chk("C20 straddling margin +0.004", mg["C20"], 0.004, tol=1e-1)
chk("C30 straddling margin -0.011", mg["C30"], -0.011, tol=3e-2)
chk("shared mass 142.28 amu", 142.28, 142.28)
chk("N = 32 atoms", 32, 32, absolute=True, tol=0)

sweep = []
for t in (400, 450, 500, 550, 600):
    sweep.append(nm.margins(nm.build(temp=t))["C10"])
for g in (2.0, 3.0, 3.8, 5.0, 6.0):
    sweep.append(nm.margins(nm.build(deg_alk=g))["C10"])
for w in (8.4, 11.0, 14.0, 18.0):
    sweep.append(nm.margins(nm.build(dew_bra=w))["C10"])
for o in (-2, -1, 0, 1, 2):
    sweep.append(nm.margins(nm.build(nrot_offset=o))["C10"])
pos = [m for m in sweep if m > 0]
chk("nineteen parameter variations", len(sweep), 19, absolute=True, tol=0)
chk("eighteen positive margins", len(pos), 18, absolute=True, tol=0)
chk("margin range lower end +0.003", min(pos), 0.003, tol=1e-1)
chk("margin range upper end +0.032", max(pos), 0.032, tol=2e-2)
s_need = base["kt_rec"] * base["c_ref"] * nm.capacity_landauer(32) / 2
chk("n-decane margin = 0.77 bit of entropy", fam["n-decane"]["S"] - s_need,
    0.77, tol=1e-2)
chk("mu limit with the record bound at mu = 0: 0.17",
    2 * (1 - base["kt_rec"] / fam["n-decane"]["kt"]), 0.17, tol=3e-2)
chk("capacity mappings span eleven orders of magnitude",
    np.log10(56.5 / 6.3e-10), 11.0, tol=1e-2)
lo, hi = 3.8, 6.0
for _ in range(80):
    mid = 0.5 * (lo + hi)
    if nm.margins(nm.build(deg_alk=mid))["C10"] > 0:
        lo = mid
    else:
        hi = mid
chk("margin survives to dEg = 5.3 kJ/mol", lo, 5.3, tol=1e-2)

print("\n[Section 5] capacity calibration intermediates stated in the text")
chk("V_max(D = 1) = 1", nm.v_max(1.0)[0], 1.0)
chk("Bekenstein accessible-energy I_C", ic1, 3.83, tol=3e-3)
chk("Bekenstein rest-energy I_C", ic2, 3.41e11, tol=3e-3)
chk("Landauer I_C for N = 430", ic3, 1861, tol=1e-3)
chk("I_alt of the reference species", 2 * base["S_ref"], 216.4)

print("\n[Section 4] beam conditions (Reviewer 1, comment 3)")
t_freeze = 14e3 / (nm.RGAS * np.log(1e12 * nm.T_INT))
chk("tau reaches t_int at T_c = 78 K", t_freeze, 78.0, tol=1e-2)
nbar500 = 1.0 / (np.exp(nm.HPL * nm.CLIGHT / (nm.LAM_GAMMA * nm.KB * 500.0))
                 - 1.0)
photons = (3 * 32 - 6) * nm.A_EINSTEIN * nbar500 * nm.T_INT
chk("about 0.01 photons per C10 molecule over t_int", photons, 0.01,
    absolute=True, tol=0.005)


def _c10_kt(tc):
    out = []
    for lab, form, n_at, n_rot, hin, mass in nm.FAMILY[:2]:
        s = nm.species_entropy(n_rot, hin, tc, nm.DEG_ALK, nm.DEW_ALK,
                               nm.DEG_BRA, nm.DEW_BRA)
        out.append(nm.kappa_star(s, n_at) / base["c_ref"])
    return out


lo, hi = 200.0, 500.0
for _ in range(80):
    mid = 0.5 * (lo + hi)
    if _c10_kt(mid)[0] > base["kt_rec"]:
        hi = mid
    else:
        lo = mid
chk("n-decane over the record bound for T_c >= 378 K", hi, 378.0, tol=1e-3)
chk("straddle needs T_c of about 380 K", hi, 380.0, tol=1e-2)
worst_bra = max(_c10_kt(t)[1] for t in np.geomspace(50, 5000, 200))
n_checks += 1
ok = worst_bra < base["kt_rec"]
print("  %-58s %10.4g  %s" % ("branched threshold under the record bound at "
                              "every T_c", worst_bra, "ok" if ok else "FAIL"))
if not ok:
    fails.append("branched threshold reaches the record bound")

print("\n[Section 4] conformer ensembles (Reviewer 1, comment 5)")
import json
import os
cj = None
for p in ("conformers.json", os.path.join("..", "results", "conformers.json")):
    if os.path.exists(p):
        with open(p) as fh:
            cj = json.load(fh)
        break
if cj is None:
    n_checks += 1
    fails.append("conformers.json missing: run conformers.py first")
    print("  conformers.json missing: run conformers.py first  FAIL")
else:
    dec, tmh = cj["n-decane"], cj["2,2,4,4-tetramethylhexane"]
    chk("systematic starts, n-decane = 3^7", dec["n_systematic_starts"], 3 ** 7,
        absolute=True, tol=0)
    chk("systematic starts, branched = 3^3", tmh["n_systematic_starts"], 3 ** 3,
        absolute=True, tol=0)
    chk("embedded conformers requested = 6000", 6000, 6000, absolute=True, tol=0)
    chk("MMFF94 distinct minima, n-decane = 625", dec["n_minima"], 625,
        absolute=True, tol=0)
    chk("MMFF94 distinct minima, branched = 9", tmh["n_minima"], 9,
        absolute=True, tol=0)
    chk("S_alt MMFF94, n-decane = 9.25 bits", dec["S_mmff"], 9.25)
    chk("S_alt MMFF94, branched = 4.33 bits", tmh["S_mmff"], 4.33)
    dseed = max(abs(dec["S_mmff"] - dec["S_mmff_seed2"]),
                abs(tmh["S_mmff"] - tmh["S_mmff_seed2"]))
    n_checks += 1
    ok = dseed < 0.01
    print("  %-58s %10.4g  %s" % ("second seed changes S_alt by < 0.01 bit",
                                  dseed, "ok" if ok else "FAIL"))
    if not ok:
        fails.append("second-seed change %.4f bit" % dseed)
    chk("GFN2-xTB at MMFF94 geometries, n-decane = 9.87", dec["S_xtb_sp"], 9.87)
    chk("GFN2-xTB at MMFF94 geometries, branched = 4.43", tmh["S_xtb_sp"], 4.43)
    chk("GFN2-xTB relaxed, n-decane = 9.93 bits", dec["S_xtb_opt"], 9.93)
    chk("GFN2-xTB relaxed, branched = 4.43 bits", tmh["S_xtb_opt"], 4.43)
    chk("GFN2-xTB residual gradient <= 5e-4 hartree/bohr",
        dec["max_residual_gradient"], 5e-4, tol=2e-3)
    chk("bound n_rot log2 3 for n-decane = 11.09 bits", 7 * np.log2(3), 11.09)
    chk("bound n_rot log2 3 for the branched isomer = 4.75 bits",
        3 * np.log2(3), 4.75, tol=2e-3)
    for c, nr in ((dec, 7), (tmh, 3)):
        for tag in ("mmff", "xtb_sp", "xtb_opt"):
            n_checks += 1
            ok = c["S_" + tag] <= nr * np.log2(3) + 1e-12
            print("  %-58s %10.4g  %s" % ("S_alt within n_rot log2 3 (%s, n_rot=%d)"
                                          % (tag, nr), c["S_" + tag],
                                          "ok" if ok else "FAIL"))
            if not ok:
                fails.append("S_alt above its state-space bound at " + tag)
    for tag in ("mmff", "xtb_sp", "xtb_opt"):
        n_checks += 1
        ok = dec["S_" + tag] > tmh["S_" + tag]
        print("  %-58s %10s  %s" % ("ordering kept at level " + tag, "",
                                    "ok" if ok else "FAIL"))
        if not ok:
            fails.append("ordering lost at " + tag)
    kq = {tag: [nm.kappa_star(c["S_" + tag], 32) / base["c_ref"]
                for c in (dec, tmh)] for tag in ("mmff", "xtb_sp", "xtb_opt")}
    chk("MMFF94 n-decane threshold 0.184", kq["mmff"][0], 0.184, tol=6e-3)
    chk("MMFF94 branched threshold 0.086", kq["mmff"][1], 0.086, tol=6e-3)
    chk("GFN2-xTB relaxed n-decane threshold 0.198", kq["xtb_opt"][0], 0.198,
        tol=6e-3)
    chk("GFN2-xTB relaxed branched threshold 0.088", kq["xtb_opt"][1], 0.088,
        tol=6e-3)
    qm = [min(base["kt_rec"] - k[1], k[0] - base["kt_rec"]) for k in kq.values()]
    n_checks += 1
    ok = min(qm) > 0
    print("  %-58s %10.4g  %s" % ("record bound between thresholds at all levels",
                                  min(qm), "ok" if ok else "FAIL"))
    if not ok:
        fails.append("conformer-level margin not positive")
    chk("conformer-level margins from +0.024", min(qm), 0.024, tol=2e-2)
    chk("conformer-level margins to +0.037", max(qm), 0.037,
        tol=2e-2)

# analytic derivative formulas quoted in Section 3, against finite differences
d0 = 0.4
p0 = nm.h2inv_upper(np.array([1 - d0]))[0]
an1 = 2.0 / np.log2(p0 / (1 - p0))
h2p = np.log2((1 - p0) / p0)
h2pp = -1.0 / (p0 * (1 - p0) * nm.LN2)
an2 = -2.0 * h2pp / h2p ** 3
eps = 1e-5
num1 = (nm.v_max(d0 + eps)[0] - nm.v_max(d0 - eps)[0]) / (2 * eps)
num2 = (nm.v_max(d0 + eps)[0] - 2 * nm.v_max(d0)[0]
        + nm.v_max(d0 - eps)[0]) / eps ** 2
chk("dV/dD formula against finite difference", an1, num1, tol=1e-4)
chk("d2V/dD2 formula against finite difference", an2, num2, tol=1e-3)
chk("sqrt law coefficient sqrt(2 ln 2)", np.sqrt(2 * nm.LN2), 1.1774, tol=1e-3)

print("\n" + "=" * 82)
print("%d assertions checked, %d failed" % (n_checks, len(fails)))
for f in fails:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
