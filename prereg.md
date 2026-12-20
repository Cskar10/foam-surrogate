# Pre-registration: how the surrogates will be judged

This file fixes how the surrogates will be judged before any of them is trained on the dataset:
the questions, the cases each is judged on, the error bar, the metrics, and the rule that turns
each metric into an answer. It is committed, and pushed to GitHub, before the first commit that
trains a surrogate on the dataset. The only model trained so far is the GPU check of 9 Nov 2026
(`scripts/gpu_check.py`): a Transolver trained for a few steps on synthetic point clouds, to test
the software. A test (`tests/test_prereg.py`) holds the text above
[Changes after training](#changes-after-training) to the SHA-256 it was committed with: the hash
fixes the text, and the repository's history shows when it was committed. Anything decided after
that is added there, with its date and its reason; nothing above it is edited. A draft was pushed
as `13896fb` on 30 Nov 2026 before its hash was set; this text, the first the test pins, replaces
it, and no surrogate was trained in between. Another test checks every number written in digits
in [The data](#the-data) and [What was known before training](#what-was-known-before-training)
against the committed files.

## The questions

1. **Is the surrogate's error bigger than the CFD's own numerical uncertainty?** For lift and drag
   on held-out cases, inside and outside the training range.
2. **Can a surrogate trained on coarse-grid data beat the coarse CFD it learned from?** Both are
   measured against φ_ext, the value extrapolated from the three grids.
3. **Does it know when it is wrong?** A trust gate, from the model's spread and the distance to the
   training data, scored on the failing predictions it flags.
4. **Does its optimum survive a re-run in CFD?** Lift-to-drag is optimised on the Gaussian process
   (S0) and on the Transolver (S2), with and without the gate, and the designs they pick are solved
   again on three grids.

## The data

The 790 cases of [the dataset](studies/dataset/README.md), as its manifest (`manifest.csv`) holds
them at the levels of record, each solved on three grids. Its sets, with the values that lack the
error bar's U_num or the extrapolated value φ_ext:

| Set | Cases | Flagged | Lift without U_num | Drag without U_num | Lift without φ_ext | Drag without φ_ext | Used for |
|---|--:|--:|--:|--:|--:|--:|---|
| train | 500 | 164 | 20 | 1 | 29 | 1 | training |
| validation | 50 | 19 | 1 | 0 | 3 | 0 | choosing settings and the gate's thresholds; not judged |
| test | 150 | 50 | 2 | 0 | 3 | 0 | judging, in range |
| thick | 30 | 19 | 4 | 0 | 11 | 0 | judging, thickness out of range |
| high-alpha | 30 | 0 | 0 | 0 | 0 | 0 | judging, angle of attack out of range |
| 230xx | 30 | 11 | 2 | 0 | 2 | 0 | judging, a camber line not trained on |

- The inputs are those of `design.csv`: maximum camber m, its position p, thickness t, angle of
  attack α and Reynolds number Re. The NACA 230 sections have no m or p of their own. The scalar
  surrogates, and the distance of question three, take their mean line's maximum camber and its
  position: 1.84% of the chord at 15% (rounded here; the code takes the values `geometry.Naca5`
  gives). For the scalar surrogates the 230xx set is therefore out of range in p as well as in its
  camber line. The field surrogate sees each section's own shape.
- The flagged cases stay in, for training and for judging.
- A value can have U_num and no φ_ext: foam-verify extrapolates only where the three grids
  converge monotonically.
- Of the values with U_num, 20 lift values and 1 drag value have no u_it on the fine grid, where
  foam-verify gave none ([The error bar](#the-error-bar) says what stands in for it).
- Some of question three's flags follow from the design alone. On the scaled inputs
  ([The surrogates](#the-surrogates)), 19 of the 30 thick cases and 6 of the 30 high-alpha cases lie
  farther from their 5 nearest training cases than any validation case does (0.44 on the
  scaled inputs), so wherever the gate has thresholds its distance flags them, whatever a model
  predicts. Every case of the three out-of-range sets lies outside the training set's range in at
  least one input, as does 1 test case.

## What was known before training

No surrogate had been trained on the dataset when this was written. The dataset's labels, U_num
and flags were committed and public, with summaries over all 790 cases, test and out-of-range sets
included: the repository's README gives U_num's median and maximum, the dataset's README and
summary give the flags, and the dataset's figure plots each case's U_num against its angle of
attack and its thickness. The dataset's stop-rule check publishes the run-on results of the 10
cases nearest zero lift, 4 of them held out: test-009, test-020, test-134 and validation-032. Those
results shaped the dataset's run-on policy. For this file the training set's numbers below were
worked out, to choose the engineering tolerance and to frame the hypothesis of question two; the
other sets' were not, beyond the counts above.

- On the training set, U is a median 0.0011 in lift (0.0021 at its 95th percentile) and a median
  1.1% of drag (3.4% at its 95th percentile), and |Cl| is a median 0.65 and Cd a median 0.0105.
- On the training set, the coarse grid's value less φ_ext has a mean of -0.0029 with a standard
  deviation of 0.0023 in lift (471 cases), and a mean of 0.00058 with a standard deviation of
  0.00049 in drag (499 cases). In both, the coarse grid's bias is larger than its scatter.

## The error bar

For a quantity of a case, lift or drag, the error bar is U = √(U_num² + U_it²): its two parts are
added by root-sum-square, as ASME V&V 20 combines independent uncertainties.

- U_num is foam-verify's numerical uncertainty of the fine-grid value at 95%, from the case's three
  grids (`Cl_u_num` and `Cd_u_num` in the manifest).
- U_it is the fine grid's iterative uncertainty: the larger of foam-verify's u_it and the change
  over the last third of the fine run, which the manifest gives as ratios to U_num
  (`Cl_fine_u_it_ratio` and `Cl_fine_tail_ratio`, and the same for Cd). Where foam-verify gave no
  u_it, U_it is the change alone.
- A quantity without U_num has no U.

U is this project's error bar, and its 95% is nominal. U_num is a Richardson-based GCI where the
three grids converge monotonically and a bound from the spread of their values where they converge
with oscillation (the lift values with U_num and no φ_ext); the change over the last third is a
proxy for the iterative error, not a calibrated interval. This error bar, and keeping the flagged
cases, were decided on 29 Nov 2026 from the final manifest, before this file was written.

## Which cases enter each number

- Each number is worked out for one quantity over the cases that have what it needs: a U for a
  number that divides by U or compares with it, a φ_ext for one that uses φ_ext, nothing more for
  the rest (the engineering tolerance, the plain errors). The count it takes and the count left
  out are given beside it.
- Each number over cases is given twice, from the same predictions and the same frozen gate: over
  all those cases, and over the unflagged ones among them (`flagged` False in the manifest).
  Where a number decides an answer, the answer over all the cases is the headline, and the one
  over the unflagged cases is given beside it.
- The cases are taken in the manifest's order.

## The surrogates

S0 and S1 are trained on the fine-grid values of Cl, Cd and Cm of the 500 training cases, and S2
on their fine-grid fields. For S0, S1 and the distance of question 3, the inputs are m, p, t, α and
log10 Re, each mapped to [0, 1] by its minimum and maximum over the 500 training cases, without
clipping: a value outside the training range maps outside [0, 1].

- **S0, a Gaussian process** per quantity: scikit-learn's
  `GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=10, random_state=0)`,
  its other arguments the defaults, with
  `kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern([1.0] * 5, (1e-2, 1e2), nu=2.5)
  + WhiteKernel(1e-5, (1e-10, 1e-1))`: a Matérn 5/2 kernel with one length scale per input, and a
  white-noise term. Its prediction is the posterior mean, and its spread σ the predictive standard
  deviation, the noise term included.
- **S1, an ensemble of five MLPs** in PyTorch, members 0 to 4, each seeded with
  `torch.manual_seed(member)` and PyTorch's default initialisation: the five inputs to the three
  outputs, each output standardised by its mean and standard deviation (`ddof=0`) over the training
  cases; SiLU activations; full-batch Adam on the mean squared error for 5,000 epochs, with no early
  stopping. Its depth (2 or 3 hidden layers), width (64, 128 or 256), learning rate (0.001 or
  0.0003) and weight decay (0 or 0.0001) are chosen on the validation set: of the 24
  configurations, the one whose five-member mean has the lowest mean of the validation RMSEs of
  standardised Cl and of standardised Cd. A configuration with a member whose loss is not finite is
  left out, and a tie goes to the configuration that comes first with depth, width, learning rate
  and weight decay each in ascending order. Its prediction is the members' mean, and σ their
  standard deviation.
- **S2, an ensemble of five Transolvers** (Wu et al. 2024, PhysicsNeMo's `Transolver`; members 0
  to 4), the size of the paper's AirfRANS model: 8 blocks, width 256, 8 heads and 32 slices, from
  its Table 8, and an MLP ratio of 2, from the authors' AirfRANS code. From each case's fine grid
  and set-up alone, nothing from its solution, it predicts u, v, p and ν_t at points in a box
  around the section, and p and the wall shear stress on its surface. Its Cl and Cd are integrated
  from its surface predictions as `forceCoeffs` integrates the CFD's. Before S2 is trained, that
  integration, applied to the CFD's own fine-grid surface fields, must give `forceCoeffs`' Cl and
  Cd on every training case to within 0.01% of the value or 0.000001, whichever is larger, and the
  largest difference is reported; if it does not, S2's Cl and Cd are not judged, and that is
  reported. Its box, points, inputs and training recipe are chosen on the training and validation
  sets only, recorded with it, and frozen with the rest ([The freeze](#the-freeze)). Its prediction
  takes no random draw: it is the five members' mean Cl and Cd, and σ their standard deviation.

An ensemble's standard deviation takes `ddof=1`.

## The freeze

No surrogate predicts a judged set (test, thick, high-alpha or 230xx) until all of these are
committed and pushed: S0, S1 and S2 trained on the fine grid; S0 and S1 on the coarse and on the
medium grid; S0 and S1 on the learning curve's prefixes; the gate's thresholds of each
fine-trained surrogate, from the validation set; and the code that works out this file's numbers
and runs question 4's searches, tested on hand-worked cases. A fit is committed as the code and
settings that made it and the SHA-256 of the file that holds its fitted parameters, which is
published with the predictions. Then each surrogate predicts the judged sets once, and its
predictions are committed. Question 4's searches are run after the freeze too, once each, and their
candidates are committed and pushed before any is solved, each with its run's log: every design it
tried, with its f. A run that ends without a result is run again from its seed, and that is
reported. A surrogate trained again after the freeze, or a change after it to the code named above,
is a change after training.

## Question 1: is the surrogate's error bigger than the CFD's?

For each fine-trained surrogate, each quantity (Cl and Cd) and each judged set, with φ1 the
fine-grid value and S the prediction, E = S − φ1:

- **Within the error bar:** the share of cases with |E| ≤ U; the median and the 95th percentile of
  |E|/U (the maximum instead, where fewer than 20 cases have a U); and U's own median, in Cl for
  lift and in per cent of φ1 for drag.
- **Within an engineering tolerance:** the share of cases with |E| ≤ 0.01 for lift and
  |E| ≤ 0.02 |φ1| for drag. A pass against a wide error bar is a weak pass. The tolerance, about
  9 times lift's median U and twice drag's on the training set, says how close the surrogate comes
  in the terms an engineer would use. It was chosen on 30 Nov 2026 from the training set's
  numbers.
- **Closer to φ_ext than the fine grid:** the share of cases with φ_ext where
  |S − φ_ext| < |φ1 − φ_ext|.

**The answer:** on a quantity and set, the surrogate's error is bigger than the CFD's if the median
of |E|/U exceeds 1, and not bigger otherwise. The answer is read from the median itself, with its
95% interval beside it.

## Question 2: can it beat the CFD it learned from?

S0 and S1 are trained again on the coarse grid's values of the training cases (`Cl_coarse`,
`Cd_coarse` and `Cm_coarse` in the manifest), in the configuration chosen for their fine-trained
versions (S0's kernel, S1's point of its grid), fitted afresh. That configuration was chosen with
the fine grid's validation values, not the coarse grid's; this is stated, not corrected. For Cl
and for Cd, on each test case with φ_ext:

- e_S = S − φ_ext, the coarse-trained surrogate's error, and e_C = φ3 − φ_ext, the coarse grid's
  own, φ3 being the case's coarse-grid value.
- The share of cases with |e_S| < |e_C|; the mean (bias) and the standard deviation (scatter) of
  e_S and of e_C; and the mean |e_S| and the mean |e_C|.

**The answer**, for each surrogate and quantity: it beats the coarse CFD if the paired-bootstrap
95% interval of mean |e_S| − mean |e_C| lies below zero, it is worse if the interval lies above
zero, and otherwise no difference is shown.

**The hypothesis**, stated before training: the coarse-trained surrogate averages out part of the
coarse grid's case-to-case scatter and keeps its bias. It is supported if the 95% interval of the
difference of the two standard deviations lies below zero and that of mean e_S − mean e_C contains
zero: smaller scatter, and no shift in bias detected, which is weaker than showing the bias the
same. On the training set the coarse grid's bias is larger than its scatter, in lift and in drag,
so if the hypothesis holds the surrogate gains little in mean |error|, and no difference may be
shown. With one structured grid generator, much of the coarse grid's error may vary smoothly with
the design, and so be learned rather than averaged out. Whether the hypothesis is supported is
reported either way.

The same numbers are given without an answer for S0 and S1 trained on the medium grid's values,
against the medium grid's own error (φ2 − φ_ext) on the test set, and for the coarse- and the
medium-trained fits on each out-of-range set.

## Question 3: does it know when it is wrong?

For each fine-trained surrogate and each quantity (Cl and Cd):

- A prediction **fails** if |E| exceeds the engineering tolerance: 0.01 for lift, 2% of |φ1| for
  drag.
- Each prediction has two signals: its spread σ, and its distance d, the mean Euclidean distance
  from the case's scaled inputs to those of its 5 nearest training cases.
- **The thresholds** come from that surrogate's validation predictions of that quantity that do
  not fail: σ_95 and d_95, the 95th percentiles of σ and of d over them. The gate's score is
  g = max(σ/σ_95, d/d_95), and it flags a prediction when g > 1; a threshold of zero leaves its
  signal out of g. How many validation predictions the gate, and each signal, flags is reported.
  If every validation prediction fails, the gate does not exist for that surrogate and quantity,
  and only the AUROCs of σ and of d alone are given.
- **Scored** on the test set and on each out-of-range set: the catch rate, the share of the failing
  predictions that are flagged, where some fail; the false-alarm rate, the share of the others that
  are flagged, where some do not; and, where there are at least 5 of each, the AUROC of g, of σ and
  of d for ranking the failures above the rest (the Mann-Whitney statistic, ties counted as half).
  Its interval comes from a bootstrap that resamples the failures and the others separately,
  keeping their counts.
- For S2, NVIDIA's `OODGuard` (PhysicsNeMo 2.2.2, `physicsnemo.experimental.guardrails.embedded`)
  is scored as a third signal: its catch and false-alarm rates at its own flag, and the AUROC of
  its score, as for g. It enters neither g nor the answer. For each member, a case's latent is the
  mean, over the points S2 is given, of the 256 features that the Transolver's last block passes
  to its output layer (`ln_mlp2`). Each member has its own guard, `OODGuard(buffer_size=500,
  geometry_embed_dim=256, knn_k=10, sensitivity=1.5)`, filled by `collect()` with the 500 training
  cases' latents from the frozen member. A case's score is `score_geometry()`: the mean Euclidean
  distance from its latent to the 10 nearest training latents, all scaled to unit length (the
  guard's code calls it a cosine distance), averaged over the five members. The guard flags a case
  when that average exceeds the average of the members' thresholds from `compute_threshold()`, 1.5
  times the 99th percentile of the training latents' own mean distances to their 10 nearest
  others. Its bounds check (`global_dim`) is left off: filled with the training cases' five
  inputs, it would flag exactly the cases outside the training range, which
  [The data](#the-data) counts.

**The answer:** on a set and quantity, the surrogate knows when it is wrong if the 95% interval of
the AUROC of g lies above 0.5, that is, if the gate ranks its failures above its other predictions;
otherwise the gate is not shown to rank them. With fewer than 5 failures or 5 others in the set, or
no gate, there is no answer. The catch rate at the validation thresholds says how many failures
the gate would have stopped; a gate can rank well and still catch few, which is why both are
given. Part of what the distance flags is fixed by the design ([The data](#the-data)).

## Question 4: does its optimum survive a re-run in CFD?

- **The search**, on the fine-trained S0 and on S2, each on its own: maximise L/D = Ŝ_Cl/Ŝ_Cd, the
  surrogate's predicted lift over its predicted drag, at Re = 3 million over m from 0 to 8% of the
  chord, p from 0.2 to 0.6 chords, t from 12% to 18% and α from −4° to 14°: wider than the
  training range in m and in α, as an optimiser's bounds often are. SciPy 1.18's
  `differential_evolution(f, bounds, rng=seed)`, its other settings the defaults and `bounds` in
  the order m, p, t, α in `design.csv`'s units,
  `[(0, 0.08), (0.2, 0.6), (0.12, 0.18), (-4, 14)]`, minimises f = −Ŝ_Cl/Ŝ_Cd, with f = +∞ for a
  design whose predicted drag is not positive and finite, and is run with seeds 0, 1 and 2. A run
  whose best f is finite gives a candidate.
- **S2 in the search:** for each design the optimiser tries, the dataset's grid generator
  (`cgrid.generate` and `polymesh.build`) builds its fine grid in memory, and S2 predicts from that
  grid, the search's Re and the design's α as it does from a case's; f = +∞ for a design whose grid
  cannot be built. S2 is searched only if its Cl and Cd are judged
  ([The surrogates](#the-surrogates)).
- **Two searches** for each surrogate: plain, and gated, in which f = +∞ also for a design that its
  gate flags on lift or on drag (on whichever of the two has a gate; with neither, there is no
  gated search).
- **The re-run:** the candidates are solved, S0's before S2's, the plain search's before the gated
  search's and each in seed order, on three grids at the dataset's caps; a coarse or medium level
  that misses the stop rule runs on once, to twice its cap, and fine levels do not (the dataset's
  rule, without its check cases). A candidate within 0.001 of an earlier one in every scaled input
  is not solved again: it takes that solve, and is judged against its own prediction. A candidate
  whose solve fails is counted as not verified.
- **The answer:** a candidate survives if its verified L/D, φ1 of Cl over φ1 of Cd, lies within the
  band that question 1's tolerances give about its prediction, ends included. The band runs from the
  smallest to the largest of (Ŝ_Cl ± 0.01) k/Ŝ_Cd with k = 0.98 or 1.02: the L/D of every lift
  within 0.01 of Ŝ_Cl and every drag that Ŝ_Cd is within 2% of.

For each surrogate and search: the candidates, the solves, how many candidates survive and how
many are not verified, plain against gated. For each candidate: its predicted and verified Cl, Cd
and L/D, its band, and the U of its verified Cl and Cd where they have one (no uncertainty is worked
out for L/D). For comparison, the training case with t of 12% or more and the highest fine-grid L/D,
at its own Re. The unflagged numbers use each candidate's own re-run's flag.

## Also reported, without an answer

- Spearman's rank correlation of the predicted and the fine-grid Cl, and of Cd, per set: the
  measure AirfRANS reports.
- The empirical coverage of S ± 1.96σ, the share of cases with |E| ≤ 1.96σ: a band that would hold
  95% of the errors if they were normal with that spread, which is what is measured here.
- For S1 and S2, each member's own median |E|/U: how much the five seeds differ.
- A learning curve: S0 and S1 fitted to the first 64, 128 and 256 training cases as well as all
  500 (each a prefix of the training set's Sobol sequence), in the configuration chosen on all 500,
  with the inputs scaled as for all 500 and the outputs standardised over the prefix; each one's
  median |E|/U on the test set.
- Cm, for S0 and S1: the median |E|, and the median |E|/U_num over the cases whose Cm has a U_num;
  no tolerance, and no answer.
- S2's field errors: for each test case and each field (u, v, p and ν_t in the box; p and the
  wall shear stress's x and y components on the surface), the L2 norm of S − φ1 over the points S2
  is evaluated on, over that of φ1, unweighted, S being the mean of the five members' fields; the
  median over the cases.
- Each fine-trained surrogate's predictions of every candidate of question 4, beside its verified
  values.
- Cost: each surrogate's tuning and training time, and its inference time per case on one CPU core
  and, for S1 and S2, on the GPU. The break-even for S0 and S1, the number of predictions at which
  the surrogate has cost less than the CFD, is N = C_up/(C_case − C_inf) in core-hours: C_up is
  the dataset's solver core-hours, at the caps and in the run-ons, plus the surrogate's tuning and
  training CPU time; C_case is one case's mean solver core-hours over its three grids at their
  caps; and C_inf is the surrogate's CPU time per prediction. For S2 its GPU hours are given beside
  the same N, worked out from its CPU time alone.
- S0's fitted length scales, as kernel parameters of that fit.

## How the intervals are worked out

- A share (a pass rate, a catch rate, a false-alarm rate) is given with its Wilson 95% interval,
  without continuity correction, over the cases it counts.
- A median, a percentile, a mean, a difference of means or of standard deviations, or an AUROC is
  given with a 95% interval from 10,000 bootstrap resamples of the eligible cases, in the
  manifest's order, by a fresh `rng = numpy.random.default_rng(2026)` for each interval: resample r
  takes the n cases at the indices `rng.integers(0, n, n)`, the resamples drawn in turn, and the
  interval runs from the 2.5th to the 97.5th percentile of the resampled values. In question 2 a
  case's two errors are resampled together; in question 3 each resample draws the failures'
  indices, then the others'.
- Percentiles are numpy's default (linear interpolation), and standard deviations take `ddof=1`.
- These intervals are nominal and descriptive. They hold the fitted models fixed and treat a set's
  cases as independent draws, which the points of one scrambled Sobol sequence are not quite, and
  a 95th percentile from 30 cases or fewer is weakly known. Nothing is corrected for multiple
  comparisons. Questions 2 and 3 are decided at an end of an interval, question 1 at its median,
  and question 4 at its band.

The numbers are worked out from the committed predictions by code that implements this file as
written, committed with the freeze ([The freeze](#the-freeze)).

## The surrogate's uncertainty: a spread, not the standard error of a mean

A surrogate's uncertainty here is its predictive spread σ: the Gaussian process's predictive
standard deviation, or the standard deviation of an ensemble's five members. It is not the
standard error of a mean prediction. Kirsch, Rider and Fathi (ASME VVUQ Symposium 2025, their
Eq. 4) took U_surr = 1.96σ/√n over the 30 to 45 predictions each point received from 600
train/test/predict cycles, and their journal paper (Kirsch, Fathi and Rider 2025, Eq. 3) took
U_surr = C_t σ/√n, with C_t from Student's t, over 20 to 50 predictions from 1,800 cycles. That is
the uncertainty of the mean of many retrainings: it shrinks as 1/√n as more are run, and it does
not bound one prediction's error against the CFD. In the journal paper's Table 4, the surrogate's
mean percent difference from the CFD is 47-52% for drag and 11-19% for lift, against mean percent
uncertainties, the GCI and the run-to-run uncertainty combined, of 14-18% and about 5% (interior
and boundary points apart, the highest values removed column by column): averages over points, not
a point-by-point comparison. Here, question 3 asks whether the spread flags the predictions that
fail, and the coverage of S ± 1.96σ is measured, not assumed.

The per-case grid study on a surrogate's training data, and its V&V 20 framing, follow their work.

Schaefer, Cary and Khurana (2024), on the airfoil problem of the AIAA fluid dynamics UQ challenge,
solved with XFOIL, estimated a surrogate's error from withheld test points and added it as a term to
the uncertainty aggregation, and looked at the discretisation error by varying XFOIL's panel count;
how the uncertain inputs were characterised had a large effect on the results compared with either.
Question 1 sets a surrogate's error against the CFD's numerical uncertainty case by case, from three
RANS grids.

## Checked against Jakeman et al. (2026)

Jakeman, Barba, Martins and O'Leary-Roseberry make 16 recommendations for verifying and validating
scientific machine learning. Against each, by number: what this file plans, what is done already,
what is done only in part, and what is not done.

- 1, purpose, planned: the four questions. The surrogates are judged as stand-ins for this CFD, not
  for the flow. The CFD is checked only as a generator, against NASA TMR's grid-converged NACA 0012
  values; its model-form error is not assessed.
- 2, domains, planned: trained in range; judged in range (the test set) and on three out-of-range
  sets.
- 3, quantities of interest, planned: Cl and Cd judged; Cm and S2's fields reported.
- 4, model structure, in part: S0's and S1's are fixed here, and S2's architecture; S2's inputs
  and recipe are chosen before the freeze ([The surrogates](#the-surrogates)).
- 5, code verification, in part: the evaluation code will be tested on hand-worked numbers; the
  surrogates are not tested on manufactured data.
- 6, solution verification, planned: per set, with the seeds' spread and a learning curve.
- 7, probabilistic calibration with observations: not done; no experimental data are in scope.
- 8, purpose-specific validation, planned: question 1's error bar and engineering tolerance.
- 9, prediction uncertainty, in part: the spread σ is tested in question 3 and the CFD's U is
  carried beside it; the two are not propagated into one uncertainty.
- 10 and 11, the data and its processing, done: the dataset's README and manifest, and here the
  flagged cases, the values without U_num and the inputs' scaling.
- 12, sensitivity to the optimisation, planned: five seeds, and weight decay in S1's grid.
- 13, hyperparameter selection, planned: as stated for S0 and S1; S2's chosen on the validation set
  and recorded with it.
- 14, testing and reproducibility, planned: tests, committed predictions and seeds, and the pinned
  container.
- 15, alternatives and cost, planned: S0, S1 and S2 against each other, the coarse CFD in question
  2, and the break-even.
- 16, explanation, in part: S0's fitted length scales only.

## Sources

- ASME V&V 20-2009, Standard for Verification and Validation in Computational Fluid Dynamics and
  Heat Transfer.
- Jakeman, Barba, Martins and O'Leary-Roseberry, "Verification and validation for trustworthy
  scientific machine learning", Mach. Learn.: Sci. Technol. 7 (2026) 025055,
  doi:10.1088/2632-2153/ae59ec (arXiv 2502.15496).
- Kirsch, Rider and Fathi, "Wholistic Credibility Assessment of Machine Learning-Based Surrogate
  Model in an Aerodynamics Application", ASME VVUQ Symposium 2025, doi:10.1115/VVUQ2025-152225.
- Kirsch, Fathi and Rider, "Application of SciML-Adapted PCMM to Deep Neural Network Surrogate Model
  Used for Aerodynamic Coefficient Prediction", J. Verif. Valid. Uncert. 10(4) 041001 (2025),
  doi:10.1115/1.4071802.
- Schaefer, Cary and Khurana, "Surrogate Model and Discretization Error Impacts on the Fluid
  Dynamics Uncertainty Quantification Challenge Problem", AIAA SciTech 2024 Forum, AIAA 2024-0706,
  doi:10.2514/6.2024-0706 (cited from its abstract; the paper is not open access and was not
  read).
- Wu, Luo, Wang, Wang and Long, "Transolver: A Fast Transformer Solver for PDEs on General
  Geometries", ICML 2024 (arXiv 2402.02366).
- Bonnet, Mazari, Cinnella and Gallinari, "AirfRANS: High Fidelity Computational Fluid Dynamics
  Dataset for Approximating Reynolds-Averaged Navier-Stokes Solutions", NeurIPS 2022 Datasets and
  Benchmarks.

## Changes after training

### 1 December 2026: how S0 and S1 run, where the text above leaves it open

`studies/surrogates/fit.py` first fitted S0 and S1 on 30 November. The committed fits are from its
last run, on 1 December, made after a review of the first, and have the same fitted parameters.
The first three choices below were in the code that ran on 30 November; the last two were decided
on 1 December, in answer to that review. All are recorded here before any judged prediction, so
that the judged predictions and any refit can be reproduced from this record. None changes a rule
above.

- S0 and S1 run on the CPU, with PyTorch and numpy's and SciPy's BLAS on 8 threads; S1 in float32,
  with PyTorch's deterministic algorithms. The GPU only times S1's inference. How a matrix product
  is split among threads changes its sums in the last bits.
- S1's weight decay is PyTorch's `Adam(weight_decay=...)`, an L2 term added to the gradient, not
  AdamW's decoupled decay.
- A member's loss, which leaves its configuration out if it is not finite, is the mean squared
  error of the standardised outputs over its training cases after the last step.
- S0 and S1 each predict a set in one batch, in the manifest's order: one case at a time moves a
  prediction slightly (on the validation set, S1's lift by up to about 2e-7, S0's by up to about
  3e-10 and S0's spread by up to about 7e-6 of itself). Question 4's search predicts one design at
  a time, as `differential_evolution` calls f, and a candidate is judged on the values its search
  computed.
- The break-even's C_up counts, as the surrogate's tuning and training CPU time, S0's fit to the
  fine values of the 500 training cases, its restarts included, and S1's whole grid, whose run of
  the chosen configuration trained its members: counting that run again would count it twice. The
  refits for question 2 and the learning curve are not counted. Each is the process's CPU time,
  summed over its 8 threads with their waiting included, so it is an upper bound on what the fit
  needs.

### 2 December 2026: how the numbers and the searches are worked out

Set in the code that works out this file's numbers and runs question 4's searches
(`foam_surrogate.judge` and `foam_surrogate.search`, and `judge.py` and `search.py` in
`studies/surrogates`), written and tested on made-up data before any judged prediction or search,
so that each number can be worked out from this record. None changes a rule above.

- A number with no case to take has no value, and no answer follows from it. A value that a rule
  needs finite and is not (a prediction, a spread, a score, a label beside its U) stops the count,
  as does an empty cell where a case must have a value, a number not written in decimal, a U_num
  or a drag on a grid that is not above zero, a spread, ratio, time or field error below zero, or
  a flag that is not True or False.
- Every fit predicts every judged case, the learning curve's prefixes too, though only the test
  set's predictions enter the curve. Each fine-trained surrogate predicts question 4's candidates
  in one batch, in the order they are solved; a candidate is judged on its search's own values,
  and the others are reported beside them.
- Question 1: |E|/U's maximum, given below 20 cases with a U, has no interval; the intervals are
  given to medians, percentiles, means, differences and AUROCs. Drag's U is given in per cent of
  |φ1|.
- Question 2: the standard deviations of e_S and of e_C have no interval of their own, and their
  difference has one. Every interval over a population draws the same resamples, so a case's two
  errors are resampled together. For the medium grid and the out-of-range sets the numbers come
  without the answer and without the hypothesis's verdict.
- Question 3: a higher g, σ, d or OODGuard score ranks a prediction as likelier to fail. σ and d
  alone are given as AUROCs only. A catch rate's cases are the failing predictions, and a false
  alarm rate's the others: none is left out.
- Reported without an answer: Spearman's correlation ranks ties at their mean rank, has no
  interval, is given with its count of cases, and has no value where it is not defined (fewer
  than two cases, or a column of one value); the coverage takes 1.96 as written; each member's
  median |E|/U, each learning-curve fit's, the moment's medians and each of S2's fields' median
  error over the test cases take question 1's kind of interval.
- Question 4: f is +∞ for a design whose predicted drag is not positive and finite, whatever its
  other values, before its gate is asked; and for a point that is not a number, which SciPy's
  polish tries when every f it starts from is +∞, and which is not predicted. A valid drag beside a
  lift, spread or distance that is not finite has no rule, in the plain search as in the gated
  one: it ends the attempt without a result, and the run is attempted once more from its seed,
  both attempts recorded with their logs. An attempt whose ending was not recorded, its process
  ended, even after its search had finished, is recorded as stopped part-way and is not one of the
  two; it keeps no log, and the run is searched once more. A run whose best f is +∞ gives no
  candidate, and its record no best f. A run written before is kept only if it is the same run
  (its seed, gate, call, bounds, fit, commit and versions) with every call in its logs. The
  searches start only from a commit that holds the freeze's fits, gates and code, is pushed and
  has no tracked file modified, which each run's record names, and with SciPy 1.18 only.
- Question 4's candidates: each takes the solve of the first earlier candidate within 0.001 of it
  in every scaled input, ends included, with the five inputs scaled as for training; that solve
  may itself be an earlier candidate's. A search's solves are those run for its own candidates:
  one that takes an earlier candidate's solve, of its own search or another, adds none. A
  candidate that is not verified has no re-run flag, and is left out of the unflagged numbers,
  which so give no count of candidates not verified. Of tied comparison cases, the first is taken.
  The table of candidates must be what the runs' records give, their values, order and solves
  included, and a solve must have one re-run; a run whose record is not there is named as
  missing, and its search gives no count.
- The break-even: C_up's dataset part is the manifest's solver core-seconds at the levels of
  record, the caps' and the run-ons' together (990 and 92 core-hours, as the dataset's summary
  counts them); C_case is the mean core-seconds of the 790 cases at their caps (4,511); with C_inf
  at or above C_case there is no break-even. S2's N is worked out the same way, from its CPU times
  alone, with its GPU hours of tuning and training and its GPU seconds per prediction beside it;
  S1's GPU seconds per prediction are given beside its N.

### 2 December 2026: S2's integration, checked before S2 is trained

S2's Cl and Cd ([The surrogates](#the-surrogates)) are integrated by `foam_surrogate.solution`
from its predictions at the section's faces, the 600 faces of the fine grid's `airfoil` patch:
over those faces, the pressure times the face's area vector, which points into the section, less
the face's area times the wall shear stress that OpenFOAM's `wallShearStress` function object
writes (the stress on the flow); along the lift and drag directions the solver was given, over
half the span. A CFD face's pressure is its wall cell's, the wall being zeroGradient. Applied to
each of the 500 training cases' own fine-grid fields, at the fine level of record as the manifest
takes it (for six cases, the run-on to 6000 iterations) and its last iteration, against
`forceCoeffs`' row at that iteration (the manifest's fine value, which the code requires), it gave
Cl and Cd within 0.01% of the value or 0.000001 on every case: the largest differences were
7.7e-13 in Cl and 1.2e-13 in Cd, and the largest share of a tolerance was 7.8e-8
(`studies/surrogates/integration.csv` and `integration.json`, written by
`studies/surrogates/fields.py check`). So S2's Cl and Cd are judged. If S2's surface predictions
were integrated any other way, that integration would need this check again before S2 is
trained. Only the training and validation cases' solutions were read.


### 3 December 2026: S2's inputs, training and recipe search, fixed before the search runs

Set in the code that trains S2 and searches its recipe (`foam_surrogate.s2`,
`foam_surrogate.s2train` and `studies/surrogates/s2fit.py`), written and tested before the recipe
search, so that S2 can be trained again from this record. To test that code on the GPU, smoke runs
trained members on up to 64 training cases for up to 6 epochs and scored them on 4 validation cases;
one restart failed, and the checkpoint's loading was fixed. Nothing was chosen from their numbers.
None of this changes a rule above. Only the training and validation cases' rows and solutions are
read.

- **The points.** For each case, the cells whose centres lie in the box, edges included, in
  OpenFOAM's cell order, then the section's 600 faces. The fine grid is built in memory from the
  case's design by the dataset's own generator, so a judged case, or a design of question 4's
  search, is given its points from its grid and set-up alone. Each point's position (x, y) is the
  Transolver's embedding. Its seven features are its distance to the wall (to the nearest point of
  the section's faces taken as segments; zero at a face), cos α and sin α, log10 of the Reynolds
  number, the unit normal out of the section into the flow (zero at a cell), and a flag that is 1 at
  a face.
- **The outputs.** At a cell, u, v, p and ν_t; at a face, p and the x and y of the wall shear stress
  that OpenFOAM's `wallShearStress` writes. Cl and Cd are integrated from a member's faces as the 2
  December entry says.
- **The scaling.** Each input and each output is standardised by its mean and standard deviation
  (ddof = 0) over the 500 training cases' points, pooled: the cells and faces for the inputs, the
  cells for their outputs, the faces for theirs. A point's inputs, its position then its features,
  are rounded to float32, standardised in float64 and rounded to float32 again: one path
  (`s2.inputs`, then `Scalings.given`) for training, validation and every later prediction. The
  outputs are rounded to float32 before their means and standard deviations are taken, and are
  standardised in float64 from those float32 values.
- **The model.** PhysicsNeMo 2.2.2's `Transolver(functional_dim=7, out_dim=7, embedding_dim=2,
  n_layers=8, n_hidden=256, n_head=8, slice_num=32, mlp_ratio=2, use_te=False)`, its other arguments
  the defaults. The authors' AirfRANS code also gives each point its distances to an 8 by 8 grid
  (`unified_pos`); PhysicsNeMo's Transolver offers that only on structured grids, and S2 leaves it
  out.
- **The training.** A step takes one training case: the recipe's number of its box cells, drawn
  uniformly without replacement (all of them if it has fewer), and every face. Its loss is the mean
  squared error of the cells' four scaled outputs plus that of the faces' three, each point judged
  on its own outputs only (the authors' weighted loss, with a weight of 1). An epoch takes every
  training case once, in an order drawn afresh. Adam with PyTorch's defaults but the learning rate,
  no weight decay, under PyTorch's `OneCycleLR(max_lr=lr, total_steps=epochs * 500)` with its
  defaults, one step per case. The authors' code gives its schedule `(cases + 1) * epochs` steps and
  takes `cases * epochs` of them, so it stops short of the lowest rate; S2 takes every step. Member
  m is seeded with `torch.manual_seed(m)` for its initial weights and a generator of its own seeded
  m for the order and the cells; PyTorch's deterministic algorithms; float32 weights. A precision of
  bf16 runs the forward pass under bfloat16 autocast; tf32, in float32 with TensorFloat-32 products.
  No early stopping: a member is its weights after its last step. One whose mean loss over an epoch
  is not finite stops there. A checkpoint after every epoch keeps the generator's state, so a run
  stopped and started again ends as one run straight through (checked on the GPU on 64 training
  cases, killed in its third epoch: the same weights to the bit). A checkpoint and a member name the
  run that trains them, and one of another run is refused.
- **The prediction.** A member is given all of a case's points at once, in its training precision.
  On the CPU, where its time per prediction is measured, bf16 is the CPU's bfloat16 autocast, and
  tf32, which only the GPU has, is plain float32.
- **The recipe search.** Five candidates, each changing one thing of the first: (1) the base,
  AirfRANS's box [-2, 4] x [-1.5, 1.5], 32,768 cells a step, a peak learning rate of 0.001 and bf16;
  (2) the box [-5, 10] x [-5, 5]; (3) 16,384 cells a step; (4) a peak learning rate of 0.0003; (5)
  tf32. Each trains member 0 for 100 epochs and is scored as S1 is: the mean of the validation RMSEs
  of Cl and of Cd, each in the training cases' standard deviation of it (ddof = 0), Cl and Cd
  integrated from its faces. A candidate whose mean loss over an epoch, or whose Cl or Cd on a
  validation case, is not finite has no score and is left out, and the others go on; the lowest
  score is chosen, and a tie goes to the one listed first, in the order above. The chosen recipe
  trains S2's five members, 0 to 4, for 400 epochs (the authors' code: 398). The search runs only on
  the GPU, from a commit that is pushed, with no tracked file modified and no file of the code
  (`src/`, `studies/`, `pyproject.toml`, `uv.lock`) left out of it. It is one run: its commit, its
  machine and libraries, the cache it reads (each file's SHA-256, checked as the file is read, with
  the cache's lock held so that no cache run swaps in another), its cases and its candidates, all in
  `run.json`. Each candidate's start and record name all of them but the candidates; each checkpoint
  and member, its recipe, number, size and training cases, and the run's commit, machine and cache.
  Every candidate's files, and every box the candidates left to train need, are checked before any
  candidate is trained. Stopped part-way, it resumes only as the same run, and a candidate already
  searched is read back only with the member its record names.
- **The cost.** Each invocation of the search keeps its CPU time (its own and its workers'), its
  wall time and, on the GPU, its wall time as its GPU time, noted after every epoch so that one that
  is killed keeps its cost to its last epoch; the choice sums them. An invocation that trains
  nothing, or is refused before it trains anything, keeps no cost. They are the search's part of
  S2's tuning cost in the break-even.
- **Why 100 epochs.** A step on the GPU took 56 ms with the base recipe on the real cases (an epoch
  28 s), so a member of 400 epochs takes about 3.1 hours and five candidates at 400 epochs would
  take 16 to 20 hours. The ranking after 100 epochs stands in for the ranking after 400; it may not
  be the same.

### 4 December 2026: S2's recipe, recorded, and its members' run

The recipe search ran on 3 December from commit `a5647ea`, from 17:46 to 21:42 in one invocation on
the GPU, and chose the base recipe by the rule above: base 0.370, tf32 0.480, lr-0.0003 0.508,
wide-box 0.721 and cells-16384 0.808. `studies/surrogates/search-S2.json` records the search as
`s2fit.py record` reads it back, every candidate's record checked (its member, history, training
seconds, its validation's cases and their Cl and Cd of record, and its score): each candidate's
recipe, scaling, history, validation Cl and Cd, score, and its member's SHA-256 and seconds; the
run's commit, machine, cache and cases; and the cost, 3.93 GPU-hours and 12.75 CPU core-hours. It is
committed before the members train. None of this changes a rule above.

- **The members.** `s2fit.py members` trains members 0 to 4 of the recorded recipe for 400 epochs,
  each as the 3 December entry trains a member; one whose mean loss over an epoch is not finite
  stops there, is recorded so, and the others go on. If one does, S2's Cl and Cd are not judged, and
  that is reported, as when its integration check fails (above); S0 and S1 are judged as before. It
  refuses to train unless the committed record is, byte for byte, what `record` writes of the
  search, the cache is the one the search read (by its SHA-256), and the 500 training cases' scaling
  is the chosen candidate's, to the bit; the official run takes none of a smoke run's settings. Like
  the search, it is one run: its commit, machine, cache, training cases, size, recipe and the
  record's SHA-256 are in `run.json` and in each member's start and record; it resumes only as the
  same run; and it runs only on the GPU, from a pushed commit with nothing of the code modified or
  left out. Before any member trains, every member's files are checked, and every member trained
  already is read back with the training cases' scaling; one whose file is not a whole run's (its
  epochs numbered from 1, all of them with every loss finite, or stopped at the first loss that is
  not) is refused. Each invocation that trains keeps its cost, as the search's do, from its start to
  the end of its training; one that trains nothing, or only records a member trained already, keeps
  none. `members.json` names each member's file and SHA-256, the scaling and the summed cost: the
  members' part of S2's training cost in the break-even.
- **One CPU thread.** From the members on, `s2fit.py` trains S2 with PyTorch on one CPU thread and,
  on the GPU, the CPU waiting for it blocked rather than spinning (the CUDA driver's
  `CU_CTX_SCHED_BLOCKING_SYNC`, set by `s2train.settle` with the context's other flags kept); a
  run's environment records both, with the host and the NVIDIA driver. This is S2's training alone:
  the threads S2 predicts with, and is timed with on the CPU, are not set here. The 3 December
  search ran from `a5647ea` with PyTorch's defaults, 24 threads and a spinning wait, and its cost
  shows 3.25 cores in use on average beside the GPU; a search run again from this code would settle
  too. Most of that was waiting: on synthetic cases of the real sizes, 300 steps of the base recipe
  used 2.93 to 2.95 cores an epoch with the defaults and 0.49 to 0.53 with both changes, took the
  same time (5.73 to 5.84 s for 100 steps after the first epoch, 6.15 to 6.30 s in the first), and
  gave the same weights and losses to the bit. Smoke runs of `members` on 64 real cases used 0.49
  and 0.50 cores while they trained. The search's CPU time is thus an upper bound on what its
  training needed; the members' should be close to what theirs needs, with their cases' preparation
  on 8 processes counted as well.
- **The training's code.** It is unchanged but for its reading back of a member, which now refuses
  one that is not a whole run's, and its saving of a checkpoint or member, whose bytes now reach the
  disk before its name does, as do those of every file `s2fit.py` writes, so that a crash of the
  machine leaves each file whole, as a kill does. Its rules are now also checked against a loop
  written from the 3 December entry's words, in bf16 as in tf32, with PyTorch's own CPU kernels in
  place of oneDNN's, which refuses bf16's backward pass on this machine's CPU.

### 6 December 2026: S2 in question 4's search, the searches across commits, and the timing

Set in the code that runs question 4's searches, works out the numbers from their runs and times the
surrogates' predictions (`foam_surrogate.s2ensemble`, `foam_surrogate.guard` and
`foam_surrogate.search`, and `search.py`, `judge.py` and `timing.py` in `studies/surrogates`),
written and tested on made-up surrogates before any judged prediction or any search, and before S2's
validation predictions but for trials of its time and device on the first three validation cases
(below), so that each can be worked out from this record. It changes three rules of the 2 December
entry, under which nothing had run: for starting the searches, for keeping a run written before and
for a candidate a surrogate cannot predict (below). S2's training code (`foam_surrogate.s2`,
`foam_surrogate.s2train` and `studies/surrogates/s2fit.py`) is unchanged since its members trained,
from `e88d7aa`.

- **S2's Cl and Cd are judged.** Its integration check passed (the 2 December entry), and each of
  its five members trained for 400 epochs with every loss finite (`s2fit.py members`, 4 and 5
  December). So S2 is searched, and no path of the code takes its Cl and Cd as not judged.
- **S2 in the search.** For each design the optimiser tries, the dataset's own generator builds
  its fine grid in memory: `studies/dataset/generate.py`'s section and grid family, `cgrid.generate`
  at the fine level, then `polymesh.build`, once, as S2's points are worked out, as for a case. A
  design whose grid either of them refuses has f = +∞ and is not predicted; no other error is
  taken for a grid that cannot be built. Of 324 designs spread over the search's box in m, p and
  t, every grid was built. S2 then predicts the design from that grid, Re = 3 million and the
  design's α as it predicts a case: its points in its recipe's box, each member given all of them
  at once in bf16 autocast, each member's Cl and Cd integrated from its faces; the prediction is
  the members' mean Cl and Cd, and σ their standard deviation (ddof = 1), with the design's
  distance d to the training set as for S0. A member whose prediction at the faces, or whose Cl
  or Cd from it, is not finite gives neither, as on a validation case (the 3 December entry), so
  S2's mean Cl and Cd have no value; its drag is then not finite, and f = +∞ by the rule above.
  Each member is read from the bytes of its file whose SHA-256 is the one `fits-S2.json` names,
  not from the file read again. S2 is searched on the GPU: a prediction took about 1.0 s there
  (about 0.4 s of it for the grid and inputs on the CPU, about 0.12 s for each member) and about
  79 s on one CPU core (79.07 and 79.36 s, in a trial on two validation cases). The bf16 sums
  differ between the two: on validation-001 S2's Cl was 0.55230 on the GPU and 0.55198 on the
  CPU. So every prediction of S2 that is judged or searched is made on the GPU: those of the
  validation set that set its gate, those of the judged sets, and those of the searches' designs
  and candidates; on the CPU it is only timed. S2's adapter (`foam_surrogate.s2ensemble`, and
  `search.py`'s `S2Search`) reads its members onto no device by default: each caller names one, and
  members found on another are refused. Its gated search takes its gate from `gate-S2.json`; with no
  gate on lift or on drag there is none.
- **A run written before, after a later commit.** A run's record names the commit it was made from,
  and whether any file of the code differed from it. A run written before is kept only if it is the
  same run (its seed, gate, call, bounds, fit and versions, with every call in its logs, as the
  2 December entry has it) and was made by this code, where that entry asked for the same commit:
  with nothing modified, from a commit that is an ancestor of HEAD, with none of the files the
  searches read changed since (the code under `src/`, every Python file under `studies/`,
  `pyproject.toml`, `uv.lock`, the dataset's design and manifest, and the freeze's fits and gates).
  A record names its commit by the commit's full id; one named otherwise (a branch, HEAD or an
  abbreviation) is not this code's. So a commit of the runs' records, of the candidates or of the
  judged predictions does not stop the searches, and a change to what they read does. Each attempt
  of a run records the code it was made with, and a start that finds a run's attempts recorded
  before its record goes on only if each is this code's by the same rule; otherwise it stops, before
  anything runs, so that no attempt of other code is counted as one of the run's two. They start
  only from a commit that is pushed, with no tracked file modified and no file of the code (under
  `src/`, a Python file under `studies/`, `pyproject.toml` or `uv.lock`) left out of git; an
  untracked file of the code did not stop them before. `candidates.csv` holds the candidates of the
  runs a start wrote or kept, and no other record in `search/`.
- **A gate, read alike by the search and the numbers.** A gate file's thresholds on a quantity are
  each a finite number of at least 0, or null where there is no gate on it; anything else is
  refused, by the searches before any run is written (they read both gates, and S2's members,
  first) as by the numbers. The numbers refuse a run whose record holds another gate than its
  search's: none for a plain search, its surrogate's gate file's for a gated one; and a gated run
  whose surrogate's gate file is not there to check it by.
- **A candidate a surrogate cannot predict.** In a surrogate's predictions of question 4's
  candidates, a candidate whose Cl and Cd are both empty is one it could not predict (S2, for a
  design whose grid cannot be built), and is reported as not predicted; one of the two empty is
  refused.
- **The timing.** `studies/surrogates/timing.py` writes `timing.json`. A prediction is what a
  surrogate gives a case from its inputs alone: S0 and S1, Cl, Cd and Cm with their spreads, from
  the five inputs; S2, Cl and Cd with their spreads, and d, from the case's design and set-up, its
  grid, points and inputs included. Each surrogate predicts each of the 50 validation cases alone,
  in the manifest's order, after one prediction of the first that is not timed; its time per
  prediction is their mean, and each case's time is kept beside it. On the CPU every thread of
  the process, the worker threads its libraries started already among them, is held to one core,
  with one thread for PyTorch and for the BLAS and OpenMP libraries, from before the surrogates
  are built there; so a prediction's time, the process's CPU time, is one core's (with only the
  calling thread held there, a library's idle workers added their own CPU time on other cores).
  On the GPU it is the wall time, the GPU waited for at both ends. S1 runs on the GPU only for
  this. The timing runs with nothing else on the GPU, and only from a commit that is pushed, with
  no tracked file modified and no file of the code left out of git, as the searches do;
  `timing.json` records that commit and the core the CPU's timing ran on.

### 7 December 2026: S2's gate and OODGuard, its fit's record, and what the numbers refuse

Set in the code that sets S2's gate and OODGuard and writes its fit's record
(`studies/surrogates/s2gate.py`, and `foam_surrogate.s2ensemble`'s `Guards`), written and tested
on made-up members before S2 predicts the validation set, but for the 6 December entry's trials on
its first three cases, and before any judged prediction or search. It fixes what the text above
and the earlier entries leave to that code; no rule of theirs changes. S2's training code is
unchanged from `e88d7aa`.

- **S2's validation predictions and its gate.** S2 predicts each of the 50 validation cases on the
  GPU as it predicts a judged case (the 6 December entry): the case's fine grid built in memory from
  its manifest row, as `s2fit.py` built it for training; its points and inputs from that grid and
  its set-up alone; each member's Cl and Cd integrated from its prediction at the faces. The
  prediction is the members' mean, σ their standard deviation (ddof = 1), and d the case's distance
  to the training set, as for S0 and S1. The gate's thresholds come from these by the rule that set
  S0's and S1's (`fit.py`'s `gate_record`), and `gate-S2.json` holds them as `gate.json` holds
  theirs. A validation prediction, or a training or validation case's latent, that is not finite
  stops the run before any file is written, since neither the rule nor the guards have a place for
  one; that would be reported here before anything else is done.
- **The OODGuard.** Each member's guard is filled by `collect()` with that member's latents of the
  500 training cases, in the manifest's order, each case predicted on the GPU as a validation case
  is. A latent is the mean over the case's points, taken in float64, of the features at the input of
  `ln_mlp2` in the forward pass's precision (bf16 autocast); the guard keeps it in its own buffer's
  type, float32, as it is built. The guards are held, and score, on the CPU, where PhysicsNeMo's
  nearest-neighbour search is SciPy's exact one (on the GPU it would be cuML's or PyTorch's).
  PhysicsNeMo scales each latent to unit length by dividing it by its length plus 1e-8, which is how
  question 3's "scaled to unit length" is read. Each member's threshold is its guard's own, from
  `compute_threshold()`; a case's score is the mean over the members of `score_geometry()`, and it
  is flagged when that exceeds the mean of the five thresholds. `guards-S2.pt` holds the five
  guards, each one's latents and threshold, with knn_k and sensitivity, and is read back only if its
  SHA-256 is the one its record names and its settings are these. `gate-S2.json` gives how many
  validation cases the OODGuard flags beside the gate's counts; `validation-S2.csv` holds S2's
  validation predictions, each member's Cl and Cd among them, and each case's OODGuard score and
  flag.
- **S2's fit's record.** `fits-S2.json` is S2's fit as the search, the timing and the numbers read
  it: each member's file and SHA-256 as `members.json` names them, with the recipe, size and scaling
  they were trained with; the guards' file, SHA-256, constructor and thresholds; the SHA-256s of the
  search's record and of the members' run; S2's cost; and the commit, versions and times of the run
  that wrote it. It is written only for the members of the recorded recipe trained whole:
  `members.json` and `run.json` one run's records, from a commit with nothing of the code modified,
  of members 0 to 4 in turn, each from its own file and trained the recipe's epochs with every loss
  finite, on the training cases and the cache that the committed `search-S2.json` (by its SHA-256)
  searched on, with the recipe, size and scaling it chose. Each record is read once, so what is
  checked is what is recorded. The cost the break-even counts is S2's tuning and training: the
  recipe search's CPU time and the members' run's, as `search-S2.json` and `members.json` record
  them, with their GPU time beside; this run's own time, its predictions for the gate and the
  guards, is not counted. It runs only on the GPU, from a pushed commit with nothing of the code
  modified or left out, which it records as it starts, one run at a time, and only where none of its
  outputs is there yet: S2's gate is set once. It writes into a staging folder and moves the files
  into place once every check has passed, `fits-S2.json` last.
- **The timing's fits.** `timing.json` names each fit it times by its file and that file's SHA-256:
  S0's and S1's in `fits/`, and `fits-S2.json`, which names its members' SHA-256s. A fit's file that
  is not the same after the timing as before it stops the timing before `timing.json` is written.
- **What the numbers refuse.** `judge.py` reads the manifest's design and flow as it reads any
  number (finite, written in decimal, the Reynolds number above zero), with m and p empty exactly
  for the 230xx cases, whose mean line the designation fixes. It refuses a file that lacks a column
  it reads, a `manifest-caps.csv` whose cases are not the manifest's in its order, a re-run row that
  is no candidate's solve or whose design (m, p, t, α and Re) is not that candidate's, and a record
  of a search that prereg.md does not run (a gated search whose surrogate's gate file has a gate on
  neither lift nor drag), even when it is the only record there. These only refuse files; a file it
  reads is worked out as before.

### 8 December 2026: the judged predictions, S2's field errors, the first table and the figure

Set in the code that makes the judged predictions and works out S2's field errors
(`studies/surrogates/predict.py`), draws the field figure (`figure.py`) and writes the top README's
first table (`table.py`), written after the freeze (`aa6fa11`, pushed on 8 December) and tested on
made-up fits and on the validation set, before any judged case is predicted. Neither this code nor
its tests nor its author's probes read a judged label. Three older tests read the judged rows of
the manifests, as they have since November, each to check numbers published from them, and none
feeds a fit, a gate or a prediction: `tests/test_dataset_study.py` recounts both manifests'
summaries; `tests/test_top_readme.py` works out the top README's numbers from every case of both,
among them the medians and maxima of the lift's and drag's error bars; and `tests/test_prereg.py`
the counts the pinned text gives of each set's flagged cases, of its cases without U_num or φ_ext,
of the values without a u_it ratio and of the cases checked. No fit, rule or code of the freeze
changes, and neither `judge.py` nor the searches read these files.

- **One prediction of each judged case, from the freeze.** `predict.py predictions` runs only on the
  GPU, from a pushed commit with nothing of the code modified, which it records as it starts, and
  once. It will not start unless the freeze is in that commit and nothing it fixed that the
  predictions are made from has changed since: the code in `src/`, `pyproject.toml`, `uv.lock` and
  `.python-version`, `design.csv` and `manifest.csv`, the fits, gates, guards and validation
  predictions, and every study script the freeze holds. Every fit predicts every judged case from
  its row of `design.csv`, which holds no label. S0 and S1, each with the six fits `fits.json`
  names, predict each judged set in one batch on the CPU, on 8 threads with PyTorch's deterministic
  algorithms, each fit's file refused unless its SHA-256 is the one `fits.json` names. S2 predicts
  one case at a time on the GPU, from the members and guards `fits-S2.json` names, as it predicted
  the validation cases, each member once for each case. `predictions/` holds one file per fit with
  the columns `judge.py` reads, and `predictions.json` names the commit, the freeze, each fit and
  each file written by its SHA-256. A run stopped after its first judged prediction keeps its
  staging folder, and no command predicts a judged case again: a run that had written its record is
  finished by moving its folders into place; after any other, what is done would be a change after
  training, reported here.
- **The validation cases first, to the bit.** Before any judged case, the same code predicts the
  50 validation cases, and nothing is predicted or written unless they are the frozen ones, to the
  bit: the fine-trained S0's and S1's means and spreads (`validation.csv`), and S2's members' Cl
  and Cd, their means and spreads, and the OODGuard's scores and flags (`validation-S2.csv`). On 8
  December, on the validation cases alone, they were, with the NVIDIA driver 620.70.10. The
  coarse-, medium- and prefix-trained fits, and S1's members, have no frozen validation
  predictions: what ties them to the freeze is the check above, that nothing they are made from
  has changed since it.
- **S2's members, published with the predictions** ("The freeze"). The five members' files, which
  `fits-S2.json` names by SHA-256 and git does not hold (75 MB), are attached to a GitHub release
  at the commit of the predictions, as they are pushed.
- **What is kept of S2's test predictions.** For each test case, the members' mean at every point
  S2 is evaluated on (u, v, p and ν_t at the box cells; p and the wall shear stress's x and y at the
  faces) and each member's at the faces are kept outside git, in `build/s2/predicted/` (about 6 MB
  a case), each file named in `predictions.json` by its SHA-256. The field errors and the figure
  read them; no test case is predicted again.
- **The field errors, once the predictions are pushed.** `predict.py fields` reads the test cases'
  solutions only once `predictions/` is committed and pushed as `predictions` wrote it (each file
  by its SHA-256), and every kept prediction is the one `predictions.json` names. For each test
  case and field, it takes the L2 norm of S − φ1 over S2's points over that of φ1
  (`judge.relative_l2`), with S the kept mean and φ1 the case's fine level of record at the same
  points (`fields.load`, checked against the manifest). The errors go into
  `predictions/S2-fine-500-fields.csv`, with its record `fields.json`.
- **What is not finite.** A prediction that is not finite is written as it is and named in
  `predictions.json`, and `judge.py` then stops on it (the 2 December entry). A kept field that is
  not finite is named there too, and `predict.py fields` then refuses before it reads any solution,
  so S2's field errors are not worked out. Either would be reported here before anything else is
  done. A case whose S2 latents are not all finite has no OODGuard score (NaN, on which the count
  stops too) and is not flagged.
- **The figure's case.** The test cases are ordered by S2's error in the pressure in the box
  (`box_p`), ties in the manifest's order, and the lower of the two middle ones, the 75th of the
  150, is drawn. The figure shows the pressure coefficient around the section from the CFD, from
  S2 (the members' mean) and their difference, and along the section from the CFD, S2 and each
  member. It reads the field errors only as `fields.json` names them, made from the committed
  predictions, with a row for each test case in order.
- **The first table** gives question 1 on the test set for S0, S1 and S2, as `results.json` holds
  it. For each quantity it shows the cases within the tolerance, those within U of the cases that
  have one, the median of |E|/U with its 95% interval and the answer, and beside them the median
  and the answer over the unflagged cases. A median or bound whose three significant figures would
  hide which side of 1 it lies on is given to as many more as show it.
- **The order of the commits.** This code is reviewed, committed and pushed before anything
  predicts a judged case. The predictions are committed and pushed, and S2's members published,
  before any judged label is read, by the field errors or by `judge.py`. Then come
  `results.json`, the table and the figure.

### 9 December 2026: every number of questions 1 to 3, written out

Set in `studies/surrogates/table.py`, which now also writes `studies/surrogates/results.md`, after
`results.json` was committed on 8 December. It changes no metric, rule or number, and works none
out anew: `results.md` gives every number that `results.json` holds for questions 1 to 3 and for
"Also reported", and each gate's thresholds and validation counts as `gate.json` and
`gate-S2.json` hold them, over all of a set's cases and over its unflagged ones, with the cases
each number takes and those it leaves out.

- **Rounding.** Three significant figures, or as many more as show which side of 1 a ratio of |E|
  to U or a rank correlation lies on, of 0.5 an AUROC, or of its nearest whole number a
  break-even; from 1,000 up, the whole number; a negative zero is written as 0. A share is its
  count of the cases it counts, with its Wilson interval in per cent. A number with no value is
  still given with its cases.
- **No answer, and why.** Question 3 says why a set has none: fewer than 5 failing predictions or
  5 others, or no gate. The numbers of question 2 that the text above gives without an answer (the
  medium-trained fits, and every fit on the out-of-range sets) are marked "not asked".
- **Units** as `results.json` holds them: lift in Cl, drag in Cd, drag's U in per cent of the fine
  grid's value, and the cost in hours, core-hours and seconds.
- **Words for what the numbers are.** The column beside question 1's median is the 95th percentile
  of |E|/U (the maximum below 20 cases with a U), not the largest |E|/U. C_case, `judge.py`'s
  `case_core_hours`, is a case's three grids at their caps together, averaged over the 790 cases,
  as the 2 December entry's 4,511 core-seconds is. The break-even is the continuous N =
  C_up/(C_case − C_inf), given to as many figures as show which side of a whole number it lies
  on: a surrogate costs less than the CFD from the first whole number of predictions above it.
  S2's GPU hours count its recipe search and its members' training. The text above's
  qualifications are repeated where the numbers are given: one test case (test-049) lies just
  outside the training set's camber, and S0's kernel and S1's point were chosen with the fine
  grid's validation values for question 2's coarse fits too.
- **What it refuses.** A number over other cases than its row's, or than its set's in the
  dataset's manifest (and the gates' counts than the validation set's); an answer the text above
  does not ask for, or one that does not follow from the number or interval it is read from (the
  median of |E|/U, the intervals of question 2, that of g's AUROC); a 95th percentile of |E|/U
  over fewer than 20 cases, or a maximum over 20 or more; a gate where `gate.json` or
  `gate-S2.json` has none, or none where it has one; a catch or false-alarm rate where no
  prediction fails or passes, or none where some do; an AUROC where fewer than 5 predictions fail
  or pass, or none, or one without its interval, where enough do; S2 without its OODGuard, or
  another surrogate with one; and an ensemble without its 5 members. `table.py` writes neither
  the README nor `results.md` if it refuses either.

### 9 December 2026: the figures of questions 1 to 3

Set in `studies/surrogates/headline.py`, after `results.json` was committed on 8 December. It
changes no metric, rule or number, and works none out anew: each figure draws `results.json`'s
numbers, and the numbers on each case that it needs come through the readers `judge.py` worked
them out with (`judge.Inputs`) and the package's rules (`scalar.fails`, the gate's `score` and
`flags`), tested to summarise to `results.json`'s.

- **Question 1** (`question1.png`): for each fine-trained surrogate, quantity and judged set, the
  median of |E|/U with its 95% interval, the number the answer is read from, over the set's cases
  with a U and over its unflagged ones, on a log axis against the line at 1, with the cases each
  takes beside it and the set's own beside its name.
- **Question 2** (`question2.png`): S0 and S1 trained on the coarse grid's values, on the test
  set, where the text above asks the question: on each case with a φ_ext, e_S against e_C, in lift
  and in drag, with the mean ± the standard deviation of each, and the numbers and intervals the
  answer and the hypothesis are read from, with the answer and the hypothesis over the unflagged
  cases beside them (the text above, "Which cases enter each number"). The medium-trained fits and
  the out-of-range sets, which the text above gives without an answer, are in `results.md` and are
  not drawn.
- **Question 3** (`question3.png`): on each case of each judged set, each fine-trained
  surrogate's gate score g against |E| over the engineering tolerance, in lift and in drag, on log
  axes, with the gate's threshold and the tolerance as lines at 1; above each panel, the set's
  failing predictions, those the gate catches, its false alarms, the AUROC of g with its interval,
  and the answer or why there is none, with the answer over the unflagged cases beside it (the
  text above, "Which cases enter each number").
- **Populations.** In figures 2 and 3 every case is drawn, a case the dataset flags hollow, and a
  number written in them is over all of a set's cases, the headline; `results.md` gives each over
  the unflagged ones too.
- **Rounding** as in `results.md` (the entry above): three significant figures, or as many more
  as show which side of 0.5 an AUROC lies on.
- **The numbers, again.** A test works `results.json` out again from the committed files with the
  frozen `judge.py` and compares the two: every count, answer and text exactly, and each float to
  within 1e-12 of itself. On the machine that made it they agree exactly, on Python 3.11 (numpy
  2.4.6) as on 3.12 and 3.13 (numpy 2.5.4).

### 9 December 2026: the README's results

Set in `studies/surrogates/table.py` and the top README, after `results.json` was committed on 8
December. It changes no metric, rule or number, and works none out anew.

- **The tables.** `table.py` writes three tables into the README, each between its own two marker
  lines, in place of the first table of 8 December (question 1 on the test set, whose counts are in
  `results.md`): for each surrogate and quantity, a row over all of a set's cases and one over its
  unflagged ones, and a column for each judged set. Question 1: the median of |E|/U and the answer
  read from it, with the cases it takes and those without a U where some have none. Question 2,
  where the text above asks it (the coarse-trained fits on the test set), with the cases each row
  takes and those without a φ_ext: the interval of mean |e_S| − mean |e_C| and the answer, and the
  intervals of the difference of the standard deviations and of the means and the hypothesis.
  Question 3: the interval of the AUROC of g and the answer, or, where there is none, the set's
  failing predictions (or no gate).
- **Checked first.** `table.py` now makes every check that the entry "every number of questions 1
  to 3, written out" lists, and more (each count of `results.json` and of the gates' files a whole
  number within the cases it counts, each interval with its value, and S2's OODGuard there and not
  null), before it makes either file, on copies of the results that it then writes from. Until now
  the checks ran as `results.md` was made, after the README's table, though before either file was
  written.
- **The answers in words.** The README states every answer of questions 1 to 3, in range and out,
  over all of a set's cases, and the answers over the unflagged cases where they differ. A test
  checks each stated answer against `results.json`, each number written in digits in the README's
  results against its committed file, and each rule the README restates against the text above.
- **A reading beside the answers.** The text above ranks no surrogate against another. Added on 9
  December, after the results, the README gives a reading of the reported numbers, marked as not
  one of the answers: on the test set S0's medians of |E|/U are the smallest of the three, in lift
  and in drag, with the intervals of S0's below S1's, beside how often each surrogate's band
  S ± 1.96σ holds the fine grid's value; out of range no surrogate is ahead everywhere, S2's median
  in lift being the smallest on the 230xx set, where its band holds the fine grid's lift on most of
  the cases and those of S0 and S1 on none. It decides nothing, and nothing was chosen by it.
- **Rounding** as in `results.md`.

### 11 December 2026: `table.py` in three files

Set in `studies/surrogates/table.py`, `readme_tables.py` and `layout.py`. It changes no metric,
rule, check or number, and no line of the README or of `results.md`.

- **Moved, not changed.** The README's tables of questions 1 to 3, and `written()`, which puts
  them between their marker lines, are in `readme_tables.py`; how the tables of both documents
  are laid out (the surrogates, quantities, judged sets and populations their rows are given for,
  in their order, question 2's fits, the grids they are trained on and where it is asked, and how
  a number, an interval, an answer, a surrogate's name and a Markdown table are written) is in
  `layout.py`. Each definition is as `table.py` had it, character for character. `table.py`
  imports both, checks the results first as before (`checked()`), and is still the one command
  that writes the README's tables and `results.md`, both only once both are made.

### 12 December 2026: the candidates' predictions and the re-run

Set in the code that makes the fine-trained surrogates' predictions of question 4's candidates
(`studies/surrogates/candidates.py`, built on `predict.py`) and runs the re-run
(`studies/surrogates/rerun.py`), written and tested on made-up candidates before any search runs,
so that none of it is shaped by a candidate. It changes no rule above and reads one, the 2 December
entry's "in one batch" (below); it changes no file the freeze holds: the re-run reads the dataset's
`generate.py` unchanged, and will not start if it, the code in `src/`, the dataset's manifest or
the locked dependencies changed after the predictions were made.

- **The candidates' predictions.** After the searches, and so before any solve, each fine-trained
  surrogate predicts every candidate once, in `candidates.csv`'s order: S0's and S1's fine-trained
  fits in one batch on the CPU as `fit.py` predicted the validation set (8 threads, PyTorch's
  deterministic algorithms), each fit's file refused unless its SHA-256 is the one `fits.json`
  names; S2 one candidate at a time on the GPU, from the members and guards `fits-S2.json` names,
  as it predicts a judged case, from the candidate's fine grid built in memory by the dataset's
  generator at Re = 3 million and the candidate's α. The 2 December entry's "in one batch" is read
  as one run, from one commit, that predicts every candidate before any is solved: S2 predicts a
  case on its own grid, so it takes the candidates one at a time in that run. A candidate whose
  grid the generator refuses (`cgrid.generate`, then `polymesh.build`) is one S2 cannot predict,
  its Cl and Cd both empty (the 6 December entry); no other error is taken for that. Before any
  candidate, the 50 validation cases are predicted again, and nothing is written unless they are
  the frozen ones, to the bit, as for the judged predictions (the 8 December entry). It starts
  only from a commit that is pushed, with no tracked file modified, no file of the code left out
  of git, the freeze's data, fits and code unchanged since it, and `candidates.csv` committed and
  the runs' candidates as `search.py` writes them from their records, each record its own run's
  (as `judge.py` holds them to be); and once: a run stopped once the candidates' predictions have
  begun keeps what it wrote, and no run predicts them again (what is done then is a change after
  training). It writes `predictions/S0-fine-500-candidates.csv`, S1's and S2's alike (each
  candidate's name, Cl and Cd), and `predictions/candidates.json`: the commit, `candidates.csv` by
  its SHA-256, each fit, each file written and kept by its SHA-256, any prediction that is not
  finite (written as it is, and `judge.py` then stops on it, as on a judged one) and each
  candidate S2 could not predict, with why. S2's prediction at each candidate's faces, the
  members' mean and each member's, is kept outside git for question 4's figure.
- **The re-run.** Each candidate whose solve is its own is solved, in `candidates.csv`'s order, at
  its design and Re = 3 million as a 4-digit section, by the dataset's own case writer, runner and
  manifest code: on its three grids at the dataset's caps (4,000, 3,000 and 3,000 iterations), 12
  at once. Once every chain has ended, each solved candidate is assessed at its caps, a coarse or
  medium level that misses the stop rule runs on once, to twice its cap, in a copy beside it, and
  further passes run on as in the dataset; fine levels do not run on, and there are no check cases.
  A candidate whose grid the generator refuses on any level is a failed solve, found before anything
  runs: the runner records no result for a level whose set-up raises, so the stop rule would wait
  on it for ever. A level of its chain that fails for good (the mesh check refuses it, or the
  solver fails) makes its candidate's solve a failed one too; a run-on that fails for good leaves
  its level at its cap, as in the dataset, and the solve stands. A failed solve's candidate is not
  verified.
- **What the re-run writes.** `rerun/manifest.csv`: a row for every solve, in `candidates.csv`'s
  order and the columns of the dataset's manifest, named by its candidate; a solved one's as the
  dataset's manifest has a case's at its levels of record, a failed one's its inputs alone, so its
  fine values are empty. Beside it, `rerun/summary.json`: the solves, why each failed solve failed,
  the dataset's counts of the solved ones (as `generate.py` counts a manifest's, fine levels
  included) and what the verdicts are worked out with. The re-run starts only from a commit that
  is pushed, with no tracked file modified and no file of the code left out of git, that holds
  the candidates and the three surrogates' predictions of them with their record, each file the
  one the record names by its SHA-256, the record of these candidates and these three files, and
  each file each candidate's Cl and Cd in their order, so that every prediction predates every
  solve and is of these candidates; with the solver (`src/`, the dataset's `generate.py` and
  manifest, the locked dependencies) unchanged since the commit the predictions were made from;
  and once, not where `rerun/manifest.csv` is there. Its cases go under `build/rerun/`, where,
  before its first level is set up, it records the SHA-256 of each file it starts from; it refuses
  a start from other files, or on levels with no such record, so every solve it keeps is of these
  candidates, after these predictions. Started again after a stop, it goes on where it stopped. A
  smoke run, at one cap for every level, takes a folder of its own, apart from `build/rerun/` and
  `rerun/`, and writes its manifest there.

### 14 December 2026: `table.py`'s checks in a file of their own

Set in `studies/surrogates/table.py`, `checks.py` and `layout.py`, before question 4's part of
`results.md` is added to `table.py`, which would otherwise pass 1,000 lines. It changes no metric,
rule, check or number, and no line of the README or of `results.md`.

- **Moved, not changed.** The checks `checked()` makes of the results and of the gates' files
  before anything is written from them (every count a whole number of cases, and in each of
  questions 1 to 3 and in what is reported beside them, each number over its cases, each count
  within them, each interval with its value, each answer the one its number or interval gives,
  a gate exactly where the gates' files have one, each AUROC where enough predictions fail and
  pass, S2's OODGuard and each ensemble's members), with question 3's two answers and why a set
  has none, are in `checks.py`; the fits what is reported beside the answers is given for, S2's
  fields and S0's kernels are in `layout.py`. Each definition is as `table.py` had it, character
  for character. `table.py` imports both, checks the results first as before (`checked()`), and
  is still the one command that writes the README's tables and `results.md`, both only once both
  are made.

### 14 December 2026: question 4's tables

Set in `studies/surrogates/table.py`, `readme_tables.py`, `checks.py` and `layout.py`, and in the
top README, before question 4's searches run, so that what is written of their results, and the
checks made of them first, are fixed before there are any. Without question 4 in `results.json`,
`results.md` is unchanged; the README gains its section.

- **In `results.md`, once `results.json` has question 4.** As "Question 4" lists it: for each
  surrogate and search, plain against gated, the candidates, the solves, how many survive and how
  many are not verified, and the unflagged numbers (candidates, solves and survivors); each run's
  attempts as its record gives them, and whether it gave a candidate; for each candidate, in the
  order they are solved, the solve it takes, its predicted Cl, Cd and L/D, its band, its verified
  Cl and Cd with their U (in Cl and in Cd) and its verified L/D, its re-run's flag and whether it
  survives; each fine-trained surrogate's predictions of every candidate beside its verified values
  ("Also reported"); and the training case it is compared with. A search with a run missing has no
  counts, and before the re-run a search has no survivors and a candidate no verified values; each
  is written so.
- **In the README.** A section of its own, `### Does its optimum survive a re-run in CFD?`, with a
  table between its own two marker lines: for each surrogate and search, its candidates, their
  solves, how many survive and how many are not verified, and how many of the unflagged ones
  survive. Until `results.json` has question 4 the table is a note that it is not there yet, so
  that the session that commits the searches' results writes the table and changes no code.
- **How its numbers are written.** A verified L/D and the ends of its band have three significant
  figures, or all as many more as show, as written, which side of each end the L/D lies on, or
  that it meets it, so that what is written shows whether the candidate survives; the L/D is
  written so beside the other surrogates' predictions too. Every other number of question 4 is
  written as those of questions 1 to 3 are, three significant figures, and from 1,000 up, the whole
  number, a break-even apart.
- **What is checked first.** `checked()` refuses a question 4 that `results.json` says is not
  there; searches other than the prereg's, by the gates' files (a gated search exactly where its
  surrogate has a gate on lift or on drag), or runs other than seeds 0, 1 and 2, in order;
  candidates other than the runs' that gave one, each named for its run, in the order they are
  solved; a solve that is not a candidate's own or that of an earlier candidate whose solve is its
  own; counts where a run is missing, or none where each run is there; the re-run's numbers where
  `results.json` says the re-runs are missing, or none where it does not; a count that is not a
  whole number, or not its candidates' as `judge.py` counts them, over all of a search's candidates
  or over its unflagged ones; a band that is not the one about its prediction, verified values that
  are not those of the solve a candidate takes, an L/D that is not its lift over its drag, and an
  answer that does not follow from the verified L/D and the band.

### 18 December 2026: question 4's figure and the README's answer

Set in `studies/surrogates/surfaces.py` and `headline.py`, and in the top README, after the re-run's
results were committed (`b08b0af`) and read, so neither the figure nor the README's words on
question 4 are blind to them; they change no number, rule or answer of it, which `judge.py` and
`table.py` wrote before.

- **The surfaces.** Question 4's figure, for which the 12 December entry keeps S2's faces (each
  candidate's shape and Cp, predicted against verified), needs each candidate's surface from the CFD
  and from S2, and neither is in git. `surfaces.py` writes them once into `rerun/surfaces.csv`, face
  by face in the section's order, Cp = 2p with the freestream at unit speed and pressure 0: the
  CFD's from each candidate's fine level of record, refused unless it is the manifest's case and
  mesh with its iterations, Cl and Cd; S2's from its prediction kept at the faces by
  `candidates.py`, refused unless its SHA-256 is the one `candidates.json` names and its pressure is
  finite. It refuses unless the re-run's solves are the candidates, each its own solve, in their
  order, as all twelve are: a candidate that took an earlier one's solve would have the CFD's
  surface of another section. `headline.py` draws the figure from that file and `results.json`, from
  committed files alone, as it draws the others.
- **The figure.** Every candidate, a row a search and a column a seed, none chosen: Cp around its
  section from the CFD and from S2's members' mean, the section's shape below it at its true aspect,
  and above it its finder's predicted L/D, its band, its verified L/D and whether it survives, as
  `table.py` writes them in the candidate's row of `results.md`, and "flagged" where its re-run is
  flagged. S2's Cp is drawn on S0's candidates too, since S2 alone predicts a surface; S0 and S1
  predict Cl and Cd only.
- **The README.** Under question 4's table, its answer in words, each number and answer from
  `results.json`, and the one flag's reason from the re-run's manifest, held to them by
  `tests/test_top_readme.py` like every other answer, then the figure. Its limits no longer say
  question 4 is not answered, and say what its answer is not; what broke gains the searches' sizing.

### 19 December 2026: the 5-digit series' other mean lines, and the grid's bend for the 210 and 220

Set in `src/foam_surrogate/geometry.py` and `cgrid.py` after questions 1 to 4 were answered, for a
study of camber lines the surrogates were not trained on, whose cases take the 5-digit series'
four other mean lines. It changes no section, grid, number, rule or answer of questions 1 to 4:
every grid built so far is the same to the bit.

- **The mean lines.** `geometry.Naca5` takes its mean line, one of the five simple ones of the
  5-digit series (210, 220, 230, 240 and 250), the 230 by default, so `Naca5(t)` and "23012" are
  the 230 as before. Each line's r and k1 are those of NACA Report 537 (Table I), and each line is
  NACA's table of it in NACA Report 824 to one unit of the table's last digit, but for five values
  (heights or slopes) at four stations near the noses of the 210, 220 and 250, which depart from
  the equations by between one and three units of that digit, as a test checks. A section's
  `curvature_radius` is now the smallest radius on its mean line wherever it lies: the 210's, 0.072
  chords, lies just behind its nose; the others' lie at the nose, the 220's 0.191 chords and the
  230's 0.354 as before.
- **The grid's bend.** The grid generator wraps the straightened plane onto the extended mean line
  in full out to 0.15 chords from it, then fades the bend out. Lines parallel to a curved mean line
  cross at its centre of curvature: the 210's grid folds 0.072 chords below its mean line, and
  about as close ahead of its nose, where the extension turns back to the chord line, and the
  220's bend falls to a Jacobian of 0.083, against the 0.4 the grid tests ask. A 5-digit mean line
  more curved than 0.3 chords, the 210's and the 220's, is now bent in full only inside the
  parabola that osculates the section's leading edge, which holds the section and the wake cut,
  and the bend fades out in a layer beyond it, thinnest at the nose. The 4-digit sections and the
  230, 240 and 250 are bent as before. All five lines build valid grids on the three levels at 8%
  and 18% thickness, every cell convex, the bend's Jacobian 0.42 or more and the wall on the
  section as the 230's is. The parabola widens with the thickness: around the 210 the bend's
  Jacobian stays above 0.4 up to 20% and is negative from 32%, where the generator refuses the
  grid. It now also refuses a grid with a node that is not a finite number, which its check for
  folds let through.
- **Nothing built has moved.** Hashed before the change and after it, the 2,559 grids the studies
  and the grid tests build (the dataset's 790 designs and question 4's 12 candidates among them,
  each on its three levels) are the same to the bit; and each of the 2,876 meshes the grid
  generator wrote under the studies' build folders, rebuilt from its case, has the points of the
  mesh on disk, to the bit.
- **The once-only commands refuse.** `predict.py`'s freeze, `rerun.py`'s solver and the searches'
  records each hold all of `src`, so from this commit on they find it changed since the commit
  they record and refuse to run. Each has run, and its outputs are committed; none of them changes.

### 19 December 2026: the camber study's rule, its new inputs and its commands

Set in `studies/camber/` and `src/foam_surrogate/thin_airfoil.py` after questions 1 to 4 were
answered, for the study of the 5-digit series' other mean lines (`studies/camber/README.md`). It
changes no section, grid, number, rule or answer of questions 1 to 4, and no committed fit, gate or
prediction.

- **The rule.** The study's question, cases, models, answer and limits are in its README, whose
  text above its "Files" heading is held to its SHA-256 by `studies/camber/design.py`. The README
  also lists what was known when the rule was written: the 230 probe of 18 December, and the same
  probe's model on the test and 230xx sets in question 1's terms, both on sets already judged.
- **The design.** 32 cases, 8 on each of the 210, 220, 240 and 250 lines, drawn once as the
  dataset drew its sets: one scrambled Sobol sequence, seed 7, over t, α and Re in the dataset's
  in-distribution ranges, cut into four blocks of 8 in sequence order.
- **The new inputs.** `thin_airfoil` works out a mean line's zero-lift angle, its moment about the
  quarter chord and its design lift by thin-airfoil theory, with Gauss-Legendre quadrature on each
  smooth piece of the line. It also gives each 5-digit line its own peak as m and p for the
  committed S0, where `scalar.inputs` gives every row without m and p the 230's. For the 230xx
  set the two are the same, to the bit.
- **The new model.** S0-thin is S0's recipe on the zero-lift angle, the moment, t, α and log10 Re.
  `fit_thin.py` fits it to the 500 training cases' fine values and sets its gate from the 50
  validation cases by S0's rule, with `fit.py`'s own code, unchanged. No judged set enters it. A
  fit that fails or is stopped before its record is in place counts for nothing and runs again;
  once its record is there, it refuses to run.
- **The predictions.** `predict_design.py` predicts the design once with S0, as committed, and
  with S0-thin. It first reproduces each model's recorded validation predictions to the bit, and
  starts only from the pushed commit S0-thin was fitted from. Both commands refuse a commit that is
  not pushed, and a modified file of the code, the rule or the design. A prediction run stopped
  once its checks have passed and its marker is written, just before its first prediction of the
  design, leaves its staging folder, and no run predicts the design again.

### 19 December 2026: the camber study's run and its numbers

Set in `studies/camber/` after both models' predictions of the camber study's design were
committed and pushed, before any case of the design is solved. It changes no section, grid,
number, rule or answer of questions 1 to 4, and no committed fit, gate or prediction; the study's
rule, its README's text above "Files", is unchanged.

- **The run.** `run.py` solves the design's 32 cases as the dataset's cases were solved: the
  dataset's grid family around each case's own mean line, the section both models were told, and
  the dataset's case files, caps, runner and manifest code; then the dataset's stop rule as
  question 4's re-run applied it, without check cases, the coarse and medium levels that miss it
  running on once, to twice their cap, and the fine levels not. It writes the study's
  `manifest.csv` in the dataset manifest's columns. It starts only from a pushed commit, with no
  tracked file modified, that holds the rule, the design and both models' predictions with their
  record, which names them by their SHA-256, and only while the solver is unchanged since the
  commit the predictions were made from. With its folder held, it refuses code that is not at the
  commit it started from, so that every case is solved from one commit, and it names that commit
  and those files in its summary.
- **The numbers.** `answer.py` works out the study's numbers by its rule, for lift and for drag:
  question 1 for each model, the comparison of the two models' mean |E|, read as question 2 reads
  its own, and the answer, over all the solved cases, each line's and the unflagged ones, with the
  shares within the tolerance and the error bar, each model's gate, the coverage of its spread and
  the moment beside them. It refuses the rule, the design, the predictions and their record where
  any is not the one the run started from, a gate other than the one the predictions' record
  names, and a manifest solved from another commit. It reads the manifest's cells as `judge.py`
  reads the dataset's, so a value this file's rules refuse (a fine-grid drag that is not above
  zero) stops its count, as it stops this file's. It puts its text into the study's README below
  the rule.

### 20 December 2026: the camber study's answer

Set in `studies/camber/` once the camber study's run, from the pushed commit `5129343` with CI
green, had solved the design's 32 cases on 19 December. It changes no section, grid, number, rule
or answer of questions 1 to 4, and no committed fit, gate or prediction; the study's rule, its
README's text above "Files", is unchanged.

- **The run.** All 32 cases were solved from that commit, with no tracked file modified, each on its
  own mean line as the design gives it, and none failed. 11 coarse and medium levels ran on, to
  twice their caps, and the stop rule flags 10 of the 32. The run's manifest and summary were
  checked against the rule apart from the code, before they were committed and again, more widely,
  after: the files the run started from; the commit and the design on every row; every level's
  record; every file of each level's set-up against the dataset's at the same level, byte for byte
  but for the lines that carry the case's angle of attack and Reynolds number (the inflow velocity,
  the viscosity, the turbulence variables and the lift and drag directions), each of those worked
  out again from the case's; each mesh rebuilt from its section, its points to the bit and its
  faces, owners, neighbours and boundary exactly; and each value against the forces it was read
  from.
- **The answer, by the rule:** no, in lift and in drag. In lift S0-thin's error is bigger than the
  CFD's, though S0-thin is better than the committed S0 and every one of its 32 predictions is
  within 0.01, where none of the committed S0's is. In drag neither model's error is bigger than
  the CFD's, and no difference between them is shown. `studies/camber/results.md` gives every
  number.
- **Set after the result was read:** the study's figure (`figure.py`, `lift.png`) and the words
  under its result, and the sentence on it in the top README. The rule names no figure. They change
  no number, rule or answer.
- The 230xx set is not judged again. Neither this entry nor the study's words under its result give
  a number of S0-thin on a judged set; those words name two of the probe's readings on the 230xx
  set, as seen before the rule.

### 20 December 2026: S0-thin's predictions of the judged sets, after the fact

Set in `studies/camber/` after the camber study's answer, once S0-thin was chosen, on 20 December,
to stand in the committed S0's place from here on. To show it beside the committed S0 where that
model was judged, `predict_judged.py` predicted the dataset's 240 judged cases with S0-thin's
committed fit, once, read from the files the camber study's design was predicted from, after both
models' validation predictions came out as recorded, to the bit; `families.py` draws them in the top
README, beside the committed S0's predictions of the same cases and both models' of the camber
study's 32.

- **No result.** The four judged sets had been judged before, and S0-thin's inputs were chosen once
  the 230 probe had read them, before the study's rule (the study's README, "What was known when
  this was written"). These predictions answer no question, enter no rule and are judged by none,
  and the figure marks the four sets as seen before the rule; the 230xx set is not judged again. The
  entry above, "the camber study's answer", gave no number of S0-thin on a judged set; this one
  commits such numbers, after the fact, and draws them, and states none in words.
- **Nothing else changes:** no section, grid, fit, gate or committed prediction, no number, rule or
  answer of questions 1 to 4 or of the camber study, and no word of the study's rule.
