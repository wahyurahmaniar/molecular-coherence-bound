# Structure-Dependent Coherence Bound for Molecular Matter Waves under Shared Finite-Capacity Hypothesis

![Graphical abstract](graphical_abstract.png)

Code for the manuscript by Wahyu Rahmaniar for Physics Letters A. It reproduces
every number, table and figure of the paper from the equations and parameter
values stated there.

## Purpose

The paper postulates that path coherence, which-path records and
branch-conditioned conformational information share one finite effective
capacity, derives from that postulate a tight upper bound on matter-wave fringe
visibility, and evaluates the bound for matched constitutional isomers. The
proposed test compares n-decane with 2,2,4,4-tetramethylhexane, two isomers
matched in formula, mass and atom count that differ strongly in conformational
entropy, and the bound separates them by far more than conventional
decoherence mechanisms do.

This repository makes that chain checkable end to end. One script evaluates the
transfer-matrix entropies and the thresholds they imply, a second checks those
entropies against force-field and GFN2-xTB conformer calculations, a third
re-derives every quantitative statement of the paper, and the remaining scripts
draw the figures. Everything follows from the equations and parameter values
given in the paper, so the scripts need no measured input data.

## Files

| File | Content |
|---|---|
| `numerics.py` | Torsional statistics, finite-chain rotational-isomeric-state (transfer-matrix) entropies, the illustrative Landauer-inspired thresholds of Tables 1 and 2, the conventional decoherence estimates of Table 3 and the robustness sweep of Fig. 2(d). `python numerics.py` prints a full report; `--json` also writes `results.json`. |
| `conformers.py` | Conformer check of Section 4 for n-decane and 2,2,4,4-tetramethylhexane. MMFF94 minima from every torsional sequence of the backbone (3^7 and 3^3 starts) and from ETKDGv3 embeddings (seed 20260819) are classed by torsional sequence and counted as the transfer matrix counts states: every torsional sequence is one state, weighted by the summed 500 K Boltzmann factors of the minima that fall on it, and a symmetry class (mirror image, end-to-end reading of the n-decane chain, tert-butyl rotations) supplies all of its sequences, so the entropy stays under n_rot log2 3. Includes a second-seed check and GFN2-xTB single points and relaxation through tblite. Writes `conformers.json`, which also stores the finer count with every minimum as its own state, the count with each symmetry class once, and the count with permutation copies merged. |
| `numcheck.py` | Re-derives every quantitative statement of the paper (137 checks) and exits with status 1 if any fails. Reads `conformers.json`. |
| `figures.py` | Figs. 1 and 2 of the paper (`fig1_hypothesis.png`, `fig2_test.png`). The molecules in Fig. 1(a) and Fig. 2(a) are conformers computed by `conformers.py`, so this script runs the MMFF94 search first (about half a minute); the last three bars of Fig. 2(d) read `conformers.json`, so run `conformers.py` before it. |
| `moldraw.py` | Ball-and-stick drawings of computed conformers: Boltzmann populations at 500 K, principal-axis orientation and population-weighted choice of the conformers shown. |
| `graphical_abstract.py` | The graphical abstract (`graphical_abstract.png`, 3200 x 1280 pixels), with the molecules drawn from the conformers of `conformers.py`. |
| `figstyle.py` | Shared fonts, palette and saving settings for the figures. |

## Installation

Python 3.10 or later.

```
pip install -r requirements.txt
```

## Reproducing the paper

```
python numerics.py             # report of every number in Sections 3 to 5
python conformers.py           # conformer check of Section 4, about ten minutes
python numcheck.py             # 137 checks against the values printed in the paper
python figures.py              # Figs. 1 and 2, with the computed conformers
python graphical_abstract.py   # graphical abstract
```

`python conformers.py --no-relax` skips the GFN2-xTB relaxation and runs in
a few minutes; `numcheck.py` and Fig. 2(d) need the full run.

## Notes

- The capacity calibrations are illustrative, as the paper states; the
  ordering of the matched isomers holds at equal capacity and equal register
  correlation, independently of the calibration.
- Conformer counts were obtained with RDKit 2026.09.3 and tblite 0.8.0, which
  `requirements.txt` pins. Other versions can change the number of high-energy
  minima found.

## How to cite

The manuscript is under review at Physics Letters A (PHYLA-D-26-02782). Until it
appears, cite it as

> W. Rahmaniar, Structure-Dependent Coherence Bound for Molecular Matter Waves
> under Shared Finite-Capacity Hypothesis, submitted to Physics Letters A
> (2026).

```bibtex
@article{Rahmaniar2026coherence,
  author  = {Rahmaniar, Wahyu},
  title   = {Structure-Dependent Coherence Bound for Molecular Matter Waves
             under Shared Finite-Capacity Hypothesis},
  journal = {Physics Letters A},
  year    = {2026},
  note    = {Submitted}
}
```

Replace the note with the volume, article number and DOI once the paper appears.

## License

MIT, see `LICENSE`.
