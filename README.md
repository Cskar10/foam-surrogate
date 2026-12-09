# foam-surrogate

Physics AI with error bars. An open pipeline that generates 2D airfoil RANS data with OpenFOAM, runs
a three-grid study on every case to give its lift and drag a numerical error bar wherever the grids
converge, and trains surrogates on the data (a Gaussian process, an MLP ensemble and an NVIDIA
PhysicsNeMo Transolver) to judge them the way a CFD result is judged.

## The result so far

The Gaussian process, the MLP ensemble and the Transolver's five members were fitted and frozen
([studies/surrogates](studies/surrogates/README.md)), and then each predicted the cases it is
judged on, once, as [the pre-registration](prereg.md) sets out. Its first question asks whether a
surrogate's error E, the prediction less the fine grid's value, is bigger than the CFD's own error
bar U, the case's numerical and iterative uncertainty combined: it is where the median of |E|/U
over a set's cases exceeds one. On the test set, the errors of the Gaussian process and of the MLP
ensemble are not bigger than the CFD's, in lift or in drag, and the Transolver's are bigger in
both. The table counts the cases within 0.01 in lift and 2% of the fine grid's value in drag, the
engineering tolerance, and those within U, of the cases that have one; the unflagged cases are the
test cases whose lift and drag settled on every grid and have a U_num.

<!-- question 1 on the test set, written by studies/surrogates/table.py -->
| Surrogate | Quantity | Within the tolerance | Within U | Median \|E\|/U (95% interval) | Error bigger than the CFD's? | Unflagged cases: median, answer |
|---|---|--:|--:|--:|---|---|
| S0 (Gaussian process) | lift | 150 of 150 | 134 of 148 | 0.0701 (0.0458 to 0.0955) | not bigger | 0.0379 (0.0278 to 0.0508), not bigger |
| S0 (Gaussian process) | drag | 150 of 150 | 146 of 150 | 0.0243 (0.0153 to 0.0295) | not bigger | 0.0112 (0.00838 to 0.0152), not bigger |
| S1 (MLP ensemble) | lift | 150 of 150 | 100 of 148 | 0.471 (0.389 to 0.687) | not bigger | 0.345 (0.294 to 0.447), not bigger |
| S1 (MLP ensemble) | drag | 150 of 150 | 149 of 150 | 0.0655 (0.0477 to 0.079) | not bigger | 0.0365 (0.0312 to 0.0498), not bigger |
| S2 (Transolver ensemble) | lift | 150 of 150 | 58 of 148 | 1.36 (1.13 to 1.77) | bigger | 1.16 (0.97 to 1.49), bigger |
| S2 (Transolver ensemble) | drag | 51 of 150 | 30 of 150 | 2.5 (2.13 to 2.99) | bigger | 2.27 (1.44 to 2.53), bigger |
<!-- end of the table written by studies/surrogates/table.py -->

Every number of the first three questions, on every judged set and over the unflagged cases as
well, is in [studies/surrogates/results.md](studies/surrogates/results.md).

![The Transolver against the CFD on its median test case](studies/surrogates/s2-fields.png)

Before the surrogates, every case got its own grid study.
The dataset holds 790 cases: 760 NACA 4-digit sections and 30 of the NACA 230 series, drawn over
camber, its position, thickness, angle of attack and Reynolds number. 500 are for training, 50 for
validation and 150 for testing, and three sets of 30 each take one input out of range: thicker
sections, higher angles of attack and the NACA 230 camber line. Every case is solved on three grids,
and foam-verify's grid study gives its lift and drag a numerical uncertainty, U_num, wherever the
grids converge: drag on 789 of the 790 cases and lift on 761. For drag, U_num is a median 1.18% of
drag and at most 4.72%; for lift, which passes through zero in the design space, a median 0.0011 in
Cl and at most 0.053. Each case's U_num is in [the manifest](studies/dataset/manifest.csv), and how
it was made in [studies/dataset](studies/dataset/README.md).

![The numerical uncertainty of drag and lift across the design space](studies/dataset/uncertainty.png)

Each grid ran a fixed number of iterations, its cap. A stop rule then judged whether lift and drag
had settled on each grid: a coarse or medium grid still moving ran on to twice its cap, as did every
grid of the ten cases nearest zero lift, to test the rule, and the other fine grids were left as
they were. 263 of the 790 cases are still flagged, because lift or drag had not settled on some
grid, or had no U_num. They stay in the dataset, each with its reason in the manifest
([the counts](studies/dataset/summary.md)).

Before any of this, the generator was checked against the grid-converged NACA 0012 values of NASA's
Turbulence Modeling Resource (TMR), with tolerances, and the rule for correcting lift to TMR's Mach
number, committed before the first solver run. At 10 degrees the extrapolated lift is 0.20% below
TMR's after that correction, measured with a compressible solver (1.31% below without it), and the
extrapolated drag 0.56% above (1.76% above with drag's own measured ratio applied), inside
tolerances of 1% and 3% ([studies/naca0012](studies/naca0012/README.md)). The check is not blind to
one fix: the mesh generator was corrected with TMR's values in view, before the check ran.

The numbers in this section and the next come from committed files, with the build, the settings
and the machine behind them, and a test checks each one written in digits against its file.

## What it cost

One laptop ran everything; the dataset ran 12 single-core OpenFOAM runs at once (the timing study's
choice) on an Intel(R) Core(TM) Ultra 9 290HX Plus, in a container pinned by its digest. A case cost
a mean 4,511 core-seconds at its caps, 23% more than the 3,678 it was sized on in the timing study,
and the dataset took 990 core-hours at the caps and 92 more for the run-ons.

## What is new here, and what is not

Kirsch, Rider and Fathi (Sandia and Texas A&M) put a three-grid GCI on every training case of an
airfoil surrogate before this project ran its grid studies: 44 cases of the NACA 0012 in Ansys
Fluent (ASME VVUQ Symposium 2025), after their 2024 study and followed by a journal paper (J. Verif.
Valid. Uncert. 10(4), 041001). This project's per-case grid study follows theirs. Their data are
not public.

NASA's PALMO database (Cornelius, NASA/TM-20240014546) is open and spans a family of shapes: 52,480
OVERFLOW runs over 16 NACA 4-series sections, on grids set by a grid study on the NACA 0012; it was
made for rotorcraft tables and as a machine-learning benchmark. Its cases carry no error bar of
their own. Three of its sections are set beside this project's in
[studies/palmo](studies/palmo/README.md), by a rule committed before the runs.

What this project adds is a dataset across a family of shapes with a per-case error bar on its lift
and drag wherever the grids converge, from a generator checked against TMR's grid-converged values,
to be published openly: the per-case results are in the repository now (the manifest), and the
meshes, fields and force histories go out with the dataset at release. The surrogates are judged
against that error bar. Setinek et al. (arXiv 2610.17221) have already studied how best to
mix coarse and fine training data on this kind of airfoil set, so that is not asked again here.

## Questions

1. Is the surrogate's error bigger than the CFD's own numerical uncertainty?
2. Can a surrogate trained on coarse-mesh data beat the coarse CFD it learned from? Koehler and
   Thuerey (NeurIPS 2025) showed surrogates can beat their low-fidelity training data through error
   accumulation in time-stepping; this asks whether another mechanism does it on a steady case.
3. Does it know when it is wrong?
4. Does its optimum survive a re-run in CFD?

How each answer will be decided, and on which cases, is fixed in [prereg.md](prereg.md), committed
and pushed before any surrogate was trained on the dataset.

## Reproduce

Each study's results and figures again with no solver: from the committed runs for the NACA 0012
check, the timing study and the PALMO comparison, and from the committed manifests for the dataset.

```bash
uv sync --group plots                             # numpy, foam-verify, matplotlib, ruff and pytest
make ci                                           # ruff and the tests
make naca0012 timing palmo dataset-summary plots  # the studies and their figures
```

The solver runs need podman (the scripts read `ENGINE=docker` too, but docker is untried) and the
pinned OpenFOAM image: the command, and what a run does, are in
[studies/dataset](studies/dataset/README.md) under "The run".
For the surrogates: `make setup-ml` (PyTorch, PhysicsNeMo and scikit-learn, several GB),
`make gpu-check` (one Transolver pass on the GPU) and `make surrogates` (S0 and S1, fitted from the
training and validation cases: [studies/surrogates](studies/surrogates/README.md)).

## What broke

- The first mesh generator put too much drag on the NACA 0012: its wall cells at the leading edge
  were much thinner than at the trailing edge. It was found with TMR's values in view and fixed
  before the check ran, so the check is not blind to it; the tolerances stayed as committed
  ([studies/naca0012](studies/naca0012/README.md), "Deviations after the tolerance commit").
- Strongly cambered sections folded the grid below the section, near the point of maximum camber
  (the timing study's NACA 6218). The generator was fixed, and a test meshes every section of the
  dataset on every grid without a fold.
- Drag at zero angle kept creeping for tens of thousands of iterations. foam-verify's iterative
  uncertainty, taken over the last tenth of a run, hardly sees a slow creep, so the stop rule adds a
  second test, the change over the last third ([studies/timing](studies/timing/README.md)).
- A shutdown recorded the grids then solving as failed solvers, which a restart would have kept.
  They were redone by hand, and a grid stopped that way is now solved again
  ([studies/dataset](studies/dataset/README.md), "Interruptions").
- The run-ons were first planned once, from the misses at the caps, and left 13 coarse and medium
  grids that began to miss only after another grid of their case had run on. Further passes now run
  such grids on.
- foam-verify's clean-pass verdict would fail every dataset case on its settings check alone: each
  finer grid starts from the coarser one's solution, which the check counts as a difference. So the
  dataset gives no settings or clean-pass verdict, and the timing study no settings verdict; the
  NACA 0012 study's clean passes are of committed copies whose initial field is each grid's set-up
  template, and it says so.

## Limits

- 2D, incompressible, steady, fully turbulent Spalart-Allmaras RANS, for attached flow; the
  high-alpha set (10-14 degrees) is the nearest it comes to stall.
- One section family, NACA 4-digit, with two sets outside its ranges and one from the NACA 230
  series.
- U_num comes from three grids. Beside it the manifest gives each grid study's verdict (for lift:
  monotonic, oscillating or diverging) and observed order, but no judgement of the asymptotic
  range, and on some cases lift's observed order is far from the scheme's second order.
- The TMR check covers one symmetric section at one Reynolds number. The mean lines the cambered
  cases use are checked against outside tables: the 4-digit one on the NACA 2412 and 4412, both
  with the camber at 40% of the chord, against the coordinates of NASA's PALMO database
  ([studies/palmo](studies/palmo/README.md)), and the 230 one against NACA Report 824. No flow on
  a cambered section has an external check.
- The model-form error of RANS is not assessed: the NACA 0012 check compares codes, not experiment.
- The stop rule bounds what a run was still doing when it stopped, not the creep still to come.
  Outside the ten cases that tested the rule, no fine grid was run on; a case whose fine grid still
  misses the rule stays flagged.
- One laptop: every time and cost here depends on it.

## Builds on

- [foam-verify](https://github.com/Cskar10/foam-verify) `v0.1.0`: the grid convergence index and the
  ASME V&V 20 checks.
- NASA's Turbulence Modeling Resource NACA 0012 verification case, the check on the data generator.
- AirfRANS (Bonnet et al., NeurIPS 2022 Datasets and Benchmarks), whose airfoil RANS set-up the data
  follows.
- NVIDIA PhysicsNeMo and Transolver (Wu et al., ICML 2024).

## Licence

MIT, see [LICENSE](LICENSE).
