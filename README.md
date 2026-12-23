# foam-surrogate

Physics AI with error bars. An open pipeline that generates 2D airfoil RANS data with OpenFOAM, runs
a three-grid study on every case to give its lift and drag a numerical error bar wherever the grids
converge, and trains surrogates on the data (a Gaussian process, an MLP ensemble and an NVIDIA
PhysicsNeMo Transolver) to judge them the way a CFD result is judged.

## The demo page

**<https://cskar10.github.io/foam-surrogate/>** runs one of the surrogates live in your browser:
drag a NACA section into shape, or set it, its angle of attack and its Reynolds number on sliders,
and it gives lift and drag with their error band, at that angle and over the slider's whole range,
marks each as a trusted or a possible result by its trust gate, and shows the nearest verified CFD
case, with the Transolver's pressure around the section against the CFD's at the nearest case that
has it.
[studies/demo](studies/demo/README.md) says what the page runs, where each number comes from and how
to serve it from a clone.

## The result so far

The Gaussian process (S0), the MLP ensemble (S1) and the Transolver's five members (S2) were fitted
and frozen ([studies/surrogates](studies/surrogates/README.md)), and then each predicted the cases
it is judged on, once, as [the pre-registration](prereg.md) sets out: the test set, inside the
ranges the cases were drawn from, and three sets that each take one input out of range. Each answer
below is read by the rule the pre-registration fixed before training, over all of a set's cases (the
headline) and over its unflagged ones, whose lift and drag settled on every grid and have a U_num.
`studies/surrogates/table.py` writes the tables from the committed results, and every number behind
them is in [studies/surrogates/results.md](studies/surrogates/results.md).

### Is the surrogate's error bigger than the CFD's?

E is a prediction less the fine grid's value, and U the CFD's own error bar on the case, its
numerical and iterative uncertainty combined. The surrogate's error is bigger than the CFD's where
the median of |E|/U over a set's cases with a U exceeds one. On the test set the errors of S0 and
S1 are not bigger, in lift or in drag, and those of S2 are bigger in both. Every test prediction of
S0 and S1 is within 0.01 in lift and 2% of the fine grid's value in drag, the engineering
tolerance, as is S2's lift, and S2's drag is within it on 51 of the 150. Out of range, the drag
errors of S0 and S1 are not bigger on any set. Their lift errors are bigger on the 230xx set, a
camber line no surrogate was trained on, where the median of |E|/U is 50.1 for S0 and 52.1 for S1.
S1's are bigger on the thick and high-alpha sets as well. S0's are bigger on the thick set over all
its cases but not over its unflagged ones, and not bigger on the high-alpha set. The errors of S2
are bigger on every set, in lift and in drag.

<!-- question 1, written by studies/surrogates/table.py -->
| Surrogate | Quantity | Cases | test: 150 cases, 100 unflagged | thick: 30 cases, 11 unflagged | high-alpha: 30 cases, 30 unflagged | 230xx: 30 cases, 19 unflagged |
|---|---|---|---|---|---|---|
| S0 (Gaussian process) | lift | all | 0.0701 over 148 (2 without U), not bigger | 1.95 over 26 (4 without U), bigger | 0.436, not bigger | 50.1 over 28 (2 without U), bigger |
|  |  | unflagged | 0.0379, not bigger | 0.607, not bigger | 0.436, not bigger | 39.5, bigger |
| S0 (Gaussian process) | drag | all | 0.0243, not bigger | 0.259, not bigger | 0.0962, not bigger | 0.562, not bigger |
|  |  | unflagged | 0.0112, not bigger | 0.0788, not bigger | 0.0962, not bigger | 0.529, not bigger |
| S1 (MLP ensemble) | lift | all | 0.471 over 148 (2 without U), not bigger | 3.17 over 26 (4 without U), bigger | 1.08, bigger | 52.1 over 28 (2 without U), bigger |
|  |  | unflagged | 0.345, not bigger | 1.11, bigger | 1.08, bigger | 40.5, bigger |
| S1 (MLP ensemble) | drag | all | 0.0655, not bigger | 0.199, not bigger | 0.172, not bigger | 0.612, not bigger |
|  |  | unflagged | 0.0365, not bigger | 0.238, not bigger | 0.172, not bigger | 0.577, not bigger |
| S2 (Transolver ensemble) | lift | all | 1.36 over 148 (2 without U), bigger | 7.3 over 26 (4 without U), bigger | 15.2, bigger | 11.5 over 28 (2 without U), bigger |
|  |  | unflagged | 1.16, bigger | 4.56, bigger | 15.2, bigger | 7.99, bigger |
| S2 (Transolver ensemble) | drag | all | 2.5, bigger | 14.7, bigger | 5.01, bigger | 13.7, bigger |
|  |  | unflagged | 2.27, bigger | 11.4, bigger | 5.01, bigger | 9.26, bigger |
<!-- end of question 1, written by studies/surrogates/table.py -->

Each cell gives the median of |E|/U and the answer read from it, over the set's cases, or over
those with a U where some have none.

![The median of |E|/U of each surrogate on each set](studies/surrogates/question1.png)

### Can it beat the CFD it learned from?

S0 and S1 were trained again on the coarse grid's values, and their errors measured, as the coarse
grid's own are, against φ_ext, the value extrapolated from the three grids. A fit beats the coarse
CFD where the interval of mean |e_S| − mean |e_C| lies below zero, and is worse where it lies
above. On the test set, where the pre-registration asks it, neither is shown to beat the coarse CFD
or to be worse, in lift or in drag, over all the cases and over the unflagged ones. The hypothesis
that the coarse-trained surrogate averages out part of the coarse grid's case-to-case scatter and
keeps its bias, supported where its scatter is shown smaller and no shift in bias is detected, is
supported for neither.

<!-- question 2, written by studies/surrogates/table.py -->
| Fit | Quantity | Test cases | Mean \|e_S\| − mean \|e_C\| | Beats the coarse CFD? | SD of e_S − SD of e_C | Mean e_S − mean e_C | Less scatter, the same bias? |
|---|---|---|---|---|---|---|---|
| S0 (Gaussian process) | lift | all, 147 (3 without φ_ext) | 1.05e-05 (-1.06e-05 to 3.29e-05) | no difference shown | 9.74e-06 (-1.63e-05 to 3.83e-05) | -9.08e-06 (-3.04e-05 to 1.29e-05) | not supported |
|  |  | unflagged, 100 | 1.41e-05 (-7.23e-06 to 3.55e-05) | no difference shown | 2.29e-05 (-1.11e-06 to 4.47e-05) | -6.8e-06 (-2.74e-05 to 1.47e-05) | not supported |
| S0 (Gaussian process) | drag | all, 150 | 2.96e-07 (-1.16e-06 to 2.01e-06) | no difference shown | 7.5e-07 (-1.21e-06 to 2.72e-06) | 2.96e-07 (-1.16e-06 to 2.01e-06) | not supported |
|  |  | unflagged, 100 | 2.39e-07 (-1.23e-06 to 1.75e-06) | no difference shown | 9.88e-07 (-1.16e-06 to 3.14e-06) | 2.39e-07 (-1.23e-06 to 1.75e-06) | not supported |
| S1 (MLP ensemble) | lift | all, 147 (3 without φ_ext) | 0.000103 (-5.93e-05 to 0.000275) | no difference shown | 0.000283 (1.05e-05 to 0.000604) | 6.67e-06 (-0.000177 to 0.000193) | not supported |
|  |  | unflagged, 100 | 0.000103 (-8.69e-05 to 0.000315) | no difference shown | 0.000495 (0.000132 to 0.000946) | 2.91e-05 (-0.000161 to 0.000244) | not supported |
| S1 (MLP ensemble) | drag | all, 150 | 5.77e-07 (-2.49e-06 to 3.61e-06) | no difference shown | -1.42e-07 (-3.71e-06 to 3.9e-06) | 5.77e-07 (-2.49e-06 to 3.61e-06) | not supported |
|  |  | unflagged, 100 | -4.25e-07 (-4.22e-06 to 3.34e-06) | no difference shown | 6.77e-07 (-3.47e-06 to 5.46e-06) | -4.25e-07 (-4.22e-06 to 3.34e-06) | not supported |
<!-- end of question 2, written by studies/surrogates/table.py -->

Each row is over the test cases with a φ_ext, as its third cell says; the answer is read from the
interval of mean |e_S| − mean |e_C|, and the hypothesis from the two intervals beside it.

![The coarse-trained fits' errors against the coarse grid's](studies/surrogates/question2.png)

### Does it know when it is wrong?

A prediction fails where |E| exceeds the engineering tolerance. A gate flags a prediction from the
surrogate's spread and its inputs' distance to the training cases, and the surrogate knows when it
is wrong where the interval of the AUROC of the gate's score lies above 0.5. Over all of a set's
cases, 7 of the 24 combinations of surrogate, quantity and set have an answer. The surrogate knows
when it is wrong on 6: S0's drag on the high-alpha set, S1's lift on the thick set and its drag on
the high-alpha set, and S2's lift on the thick and high-alpha sets and its drag on the test set. S2
is not shown to rank its failures in lift on the 230xx set. The other 17 have no answer, with fewer
than 5 predictions failing or 5 passing: S0 and S1 fail on none of the test cases, and S2's drag
fails on 27 to 29 of each out-of-range set's 30. Over the unflagged cases 3 answers differ: S1's
lift on the thick set has none, and S2's lift on the thick set and its drag on the test set are not
shown.

<!-- question 3, written by studies/surrogates/table.py -->
| Surrogate | Quantity | Cases | test: 150 cases, 100 unflagged | thick: 30 cases, 11 unflagged | high-alpha: 30 cases, 30 unflagged | 230xx: 30 cases, 19 unflagged |
|---|---|---|---|---|---|---|
| S0 (Gaussian process) | lift | all | 0 of 150 fail, no answer | 1 of 30 fail, no answer | 3 of 30 fail, no answer | 30 of 30 fail, no answer |
|  |  | unflagged | 0 of 100 fail, no answer | 0 of 11 fail, no answer | 3 of 30 fail, no answer | 19 of 19 fail, no answer |
| S0 (Gaussian process) | drag | all | 0 of 150 fail, no answer | 1 of 30 fail, no answer | 1 (1 to 1), knows when it is wrong | 1 of 30 fail, no answer |
|  |  | unflagged | 0 of 100 fail, no answer | 0 of 11 fail, no answer | 1 (1 to 1), knows when it is wrong | 1 of 19 fail, no answer |
| S1 (MLP ensemble) | lift | all | 0 of 150 fail, no answer | 0.752 (0.544 to 0.928), knows when it is wrong | 3 of 30 fail, no answer | 30 of 30 fail, no answer |
|  |  | unflagged | 0 of 100 fail, no answer | 1 of 11 fail, no answer | 3 of 30 fail, no answer | 19 of 19 fail, no answer |
| S1 (MLP ensemble) | drag | all | 0 of 150 fail, no answer | 1 of 30 fail, no answer | 0.896 (0.75 to 0.986), knows when it is wrong | 1 of 30 fail, no answer |
|  |  | unflagged | 0 of 100 fail, no answer | 0 of 11 fail, no answer | 0.896 (0.75 to 0.986), knows when it is wrong | 1 of 19 fail, no answer |
| S2 (Transolver ensemble) | lift | all | 0 of 150 fail, no answer | 0.759 (0.571 to 0.92), knows when it is wrong | 0.91 (0.764 to 1), knows when it is wrong | 0.524 (0.316 to 0.738), not shown to rank its failures |
|  |  | unflagged | 0 of 100 fail, no answer | 0.767 (0.4 to 1), not shown to rank its failures | 0.91 (0.764 to 1), knows when it is wrong | 0.545 (0.273 to 0.807), not shown to rank its failures |
| S2 (Transolver ensemble) | drag | all | 0.634 (0.543 to 0.725), knows when it is wrong | 29 of 30 fail, no answer | 29 of 30 fail, no answer | 27 of 30 fail, no answer |
|  |  | unflagged | 0.612 (0.49 to 0.728), not shown to rank its failures | 10 of 11 fail, no answer | 29 of 30 fail, no answer | 18 of 19 fail, no answer |
<!-- end of question 3, written by studies/surrogates/table.py -->

Each cell gives the interval of the AUROC of the gate's score and the answer read from it, or the
failing predictions where there is none.

![Each gate's score against the error over the tolerance](studies/surrogates/question3.png)

### Does its optimum survive a re-run in CFD?

For each surrogate and search: its candidates, their solves, how many survive the re-run in CFD and
how many are not verified, and how many of the unflagged ones survive.

<!-- question 4, written by studies/surrogates/table.py -->
| Surrogate | Search | Candidates | Solves | Survive | Not verified | Unflagged that survive |
|---|---|---|---|---|---|---|
| S0 (Gaussian process) | plain | 3 | 3 | 3 | 0 | 3 of 3 |
| S0 (Gaussian process) | gated | 3 | 3 | 3 | 0 | 3 of 3 |
| S2 (Transolver ensemble) | plain | 3 | 3 | 0 | 0 | 0 of 2 |
| S2 (Transolver ensemble) | gated | 3 | 3 | 0 | 0 | 0 of 3 |
<!-- end of question 4, written by studies/surrogates/table.py -->

S0's 6 candidates all survive, plain and gated: each one's verified L/D, 91.5 to 91.6, lies within
its band about S0's prediction. S2's 6 do not: its gated candidates verify at 87.5 to 89.4 against a
predicted 102 to 104, and its plain ones at 52 to 81.1 against a predicted 5,246,107 to 156,542,881,
at designs where S2 predicts a drag of 3.17e-07 or less. None is not verified, and the one flagged
candidate, S2-plain-1, whose fine grid did not settle, changes neither answer.

Each candidate's Cp around its section, from the re-run in CFD and from S2:

![Each candidate's Cp from the re-run in CFD and from S2](studies/surrogates/question4.png)

### A reading beside the answers

The pre-registration ranks no surrogate against another, so what follows is a reading of the numbers
above, not one of its answers. On the test set S0 has the smallest errors: its median |E|/U is
0.0701 in lift and 0.0243 in drag, against 0.471 and 0.0655 for S1 and 1.36 and 2.5 for S2, and the
intervals of S0's medians lie below S1's. Its nominal 95% band, S ± 1.96σ, holds the fine grid's
value on 141 and 143 of the 150 test cases in lift and drag; S1's holds it on 118 and 91, and S2's
on 147 and 137. Out of range no surrogate is ahead everywhere: on the 230xx set S2's lift error is
the smallest, a median |E|/U of 11.5 against 50.1 for S0 and 52.1 for S1, and S2's band holds the
fine grid's lift on 27 of the 30 cases there, those of S0 and S1 on none.

### S2's fields

S2 predicts the flow around the section as well. Its fields beside the CFD's, on the test case
whose error in the pressure in the box around the section is the median of the 150, the lower of
the two middle ones:

![The Transolver against the CFD on its median test case](studies/surrogates/s2-fields.png)

### Camber lines it was not trained on

A later study ([studies/camber](studies/camber/README.md)), by a rule pushed before its runs, fitted
S0's recipe again with the camber line given in thin-airfoil terms and set it beside the committed
S0 on four camber lines that no case had used: its answer is no in lift and in drag, for the new
model's lift error, though within the engineering tolerance on every case where the committed S0's
is on none, is still bigger than the CFD's, and its drag error is not shown to be smaller than the
committed S0's.

Both models' errors, case by case, on the dataset's four judged sets and the study's four lines; the
new model's predictions of the judged sets were made after the study's answer and are judged by no
rule, as the probe that chose its inputs had seen those sets before the rule:

![Both models' errors, case by case, on each set and line](studies/camber/families.png)

### The data and its error bar

Every case got its own grid study before any surrogate was trained. The dataset holds 790 cases: 760
NACA 4-digit sections and 30 of the NACA 230 series, drawn over camber, its position, thickness,
angle of attack and Reynolds number. 500 are for training, 50 for validation and 150 for testing,
and three sets of 30 each take one input out of range: thicker sections, higher angles of attack and
the NACA 230 camber line. Every case is solved on three grids, and foam-verify's grid study gives
its lift and drag a numerical uncertainty, U_num, wherever the grids converge: drag on 789 of the
790 cases and lift on 761. For drag, U_num is a median 1.18% of drag and at most 4.72%; for lift,
which passes through zero in the design space, a median 0.0011 in Cl and at most 0.053. Each case's
U_num is in [the manifest](studies/dataset/manifest.csv), and how it was made in
[studies/dataset](studies/dataset/README.md).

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

The numbers in this section, in the next and in Limits come from committed files, with the build,
the settings and the machine behind them. A test checks each one written in digits against its file,
each answer this section states against the committed results, and each rule it restates against
the pre-registration's pinned text; outside this sub-section, it holds every sentence of the section
word for word, each number and answer in it written from the committed files.

## What it cost

One laptop ran everything; the dataset ran 12 single-core OpenFOAM runs at once (the timing study's
choice) on an Intel(R) Core(TM) Ultra 9 290HX Plus, in a container pinned by its digest. A case cost
a mean 4,511 core-seconds at its caps, 23% more than the 3,678 it was sized on in the timing study,
and the dataset took 990 core-hours at the caps and 92 more for the run-ons.

The surrogates cost little beside the data. Tuning and training took S0 0.118 CPU hours and S1
0.768, and S2's recipe search and its members' training took 20.1 GPU hours with 20.9 CPU hours
beside them. A prediction takes S0 0.000337 s and S1 0.000135 s of one CPU core, and S2 88.3 s; on
the laptop's GPU it takes S1 0.000375 s and S2 1 s. The CFD took 1.25 core-hours a case on its
three grids. Counted with the 1,082 core-hours of the data, S0 has cost less than the CFD only after
863.6 predictions and S1 only after 864.2: the break-even
([studies/surrogates/results.md](studies/surrogates/results.md), "Cost"). S2's break-even, worked
out the same way from its CPU time alone, is 897.8 predictions, and its 20.1 GPU hours are not in
it.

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

How each answer is decided, and on which cases, is fixed in [prereg.md](prereg.md), committed and
pushed before any surrogate was trained on the dataset. All four are answered above.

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
- A draft of the pre-registration was committed and pushed (`13896fb`) before its hash was set,
  while it was still under review, and CI failed on its pin test. It was left in place, and the
  pre-registration says so; no surrogate had been trained, and the pinned text came in the next
  commit.
- The first draft gave a wrong reason for searching only the Gaussian process in question 4: a mesh
  per design was taken to cost about 3 s, but the grid builds in memory in about 0.1 s (the 3 s was
  the write to disk). Both S0 and S2 are now searched.
- S2's training data were first read from each fine grid's folder at its cap, so the seven cases
  whose fine grid ran on gave 12 values off the manifest's. The comparison with the manifest found
  it before the review, and each case is now read at its level of record. Probes run before that
  review parsed the judged sets' rows of the manifest in memory before keeping only the training
  and validation ones (nothing of the judged rows printed, stored or used); probes now stop at the
  last validation row.
- S2's recipe search kept 3.25 CPU cores busy beside the GPU, mostly a thread spinning while it
  waited. Training now waits on one thread (0.5 cores; on synthetic cases of the real sizes, 300
  steps gave the same weights to the bit), which matters because the break-even counts that CPU
  time.
- Reviews before the judged run found that a stopped prediction run could have predicted the judged
  cases a second time (an interrupt deleted its staging folder), and that the timing held only the
  calling thread to one core while the libraries' workers spun on others. Both were fixed before any
  judged case was predicted: a stopped run now leaves a marker every later run refuses on, and every
  thread of the timed process is held to one core.
- The script that writes the README's tables refused the real README, after the judged labels had
  been read: the commit had left out its marker lines, and its tests used made-up READMEs only. The
  markers were added with tests on the real file, and both documents that script writes are now
  tested on the real files as well as on made-up results.
- S2's searches were sized at 15 to 35 minutes a run, from a made-up smooth L/D. Its plain searches
  took 7.5 to 16.1 hours each, two of the three running to SciPy's cap of 1,000 generations without
  settling, and S2 predicts a drag of zero or less on about a third of the designs they tried. The
  six took 41 hours, where 2 to 4 had been planned; the gated ones settled within the hour each.

## Limits

- 2D, incompressible, steady, fully turbulent Spalart-Allmaras RANS, for attached flow; the
  high-alpha set (10-14 degrees) is the nearest it comes to stall.
- One section family, NACA 4-digit, with two sets outside its ranges and one from the NACA 230
  series.
- U_num comes from three grids. Beside it the manifest gives each grid study's verdict (for lift:
  monotonic, oscillating or diverging) and observed order, but no judgement of the asymptotic
  range, and on some cases lift's observed order is far from the scheme's second order.
- The TMR check covers one symmetric section at one Reynolds number. The mean lines the cambered
  cases use are checked against outside tables: the 4-digit one on the NACA 2412 and 4412, both with
  the camber at 40% of the chord, against the coordinates of NASA's PALMO database
  ([studies/palmo](studies/palmo/README.md)), and the NACA 230 one against NACA Report 824. No flow
  on a cambered section has an external check.
- The model-form error of RANS is not assessed: the NACA 0012 check compares codes, not experiment.
- The stop rule bounds what a run was still doing when it stopped, not the creep still to come.
  Outside the ten cases that tested the rule, no fine grid was run on; a case whose fine grid still
  misses the rule stays flagged.
- One laptop: every time and cost here depends on it.
- The surrogates' intervals are nominal: the fitted models are held fixed, and the design's cases
  are not independent draws. Each out-of-range set has 30 cases, and question 3 has no answer on 17
  of its 24 combinations of surrogate, quantity and set over all of a set's cases (18 over the
  unflagged ones), where fewer than 5 predictions fail or 5 pass.
- The surrogates are judged against the CFD, not against experiment: against the fine grid and its
  error bar, and in question 2 against the value extrapolated from the three grids; and only on the
  sections and in the regime above.
- Question 4 re-runs one candidate a search run, at the searches' Reynolds number alone: it says
  whether these optima survive, not how often a surrogate's optimum would, or at other
  conditions.

## Builds on

- [foam-verify](https://github.com/Cskar10/foam-verify) `v0.1.0`: the grid convergence index and the
  ASME V&V 20 checks.
- NASA's Turbulence Modeling Resource NACA 0012 verification case, the check on the data generator.
- AirfRANS (Bonnet et al., NeurIPS 2022 Datasets and Benchmarks), whose airfoil RANS set-up the data
  follows.
- NVIDIA PhysicsNeMo and Transolver (Wu et al., ICML 2024).

## Licence

MIT, see [LICENSE](LICENSE).
