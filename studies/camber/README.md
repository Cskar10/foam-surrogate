# Camber lines the surrogates were not trained on

The surrogates were trained on NACA 4-digit sections. Their one set of 5-digit sections, the 230xx
set, was judged out of range, and there the committed S0's lift error was 50 times the CFD's error
bar (the median of |E|/U, question 1). This study asks whether S0's recipe does better when it is
told the camber line in thin-airfoil terms, and tests that on the four mean lines of the 5-digit
series that no case of the project has used: the 210, 220, 240 and 250.

This README, down to [Files](#files), is the rule. It was committed and pushed before the new model
was fitted and before either model predicted a case of the design. Its text above the heading
"Files" is held to its SHA-256 by `design.py` (`RULE`), and the commands that fit and predict refuse
to run under another. What changes after the rule is listed at the end, with the reason.

## The question

Does S0, told the camber line by its zero-lift angle and its quarter-chord moment, predict lift and
drag on camber lines it was not trained on, where the committed S0 does not?

## The cases

32 cases, 8 on each of the 210, 220, 240 and 250 mean lines (`design.py`, `design.csv`). Each line
is a cubic from the nose to r and a straight line behind it, with r and k1 from NACA Report 537's
Table I (`geometry.Naca5`). The design is drawn as the dataset drew its sets, the 230xx set among
them: one scrambled Sobol sequence (scipy's, seed 7) over the thickness, the angle of attack and
the Reynolds number, each over the dataset's in-distribution range (t from 0.08 to 0.18, α from -4
to 10 degrees, Re from 2 to 6 million). Its 32 points are cut into four blocks of 8 in sequence
order, one block for each line in the order 210, 220, 240, 250. Each block falls one case in each
eighth of each input's range, and every case lies inside the training cases' range of each input.
A case is named for its line's set (`210xx-001` to `250xx-008`), and like the 230xx cases it has
no m or p: its family names its line.

Each case is run as the dataset's cases are: the same three-level grid family, solver settings,
stop rule and assessment ([studies/dataset](../dataset/README.md)). The 210 and 220 are more
curved than any section before them, and their grids are bent in a layer near the nose (prereg.md,
19 December). All 96 grids of the design, three levels for each case, build without a fold.

The lines in thin-airfoil theory, worked out from each mean line alone
(`foam_surrogate.thin_airfoil`): the peak is the height and position of the mean line's highest
point; the zero-lift angle, the moment about the quarter chord and the design lift are the theory's
integrals of the mean line's slope. The 230 is the line of the dataset's 230xx set, given for
comparison.

| Line | Peak | At | Zero-lift angle | Moment, c/4 | Design lift |
|---|--:|--:|--:|--:|--:|
| 210 | 1.11% | 5.0% | -0.626° | -0.0038 | 0.308 |
| 220 | 1.53% | 10.0% | -0.882° | -0.0081 | 0.302 |
| 230 | 1.84% | 15.0% | -1.094° | -0.0128 | 0.300 |
| 240 | 2.08% | 20.0% | -1.292° | -0.0183 | 0.300 |
| 250 | 2.26% | 25.0% | -1.483° | -0.0244 | 0.300 |

## The models

Both are S0's recipe (prereg.md, "The surrogates": a Gaussian process for each quantity, with the
same kernel, constructor and settings). They differ in their inputs.

- **S0, as committed.** The fine-trained S0 on the 500 training cases, as `studies/surrogates`
  committed it, unchanged, with its gate. Its inputs are m, p, t, α and log10 Re. A 5-digit case
  has no m or p, so it takes its own line's peak (`thin_airfoil.peak_inputs`). The committed code,
  `scalar.inputs`, gives every case without m and p the 230's peak, which would describe each line
  as the 230; for the 230xx cases the two are the same.
- **S0-thin.** Its inputs are the mean line's zero-lift angle in degrees and its moment about the
  quarter chord in place of m and p, then t, α and log10 Re (`thin_airfoil.inputs`). Each input is
  mapped to [0, 1] by its extremes over the 500 training cases, without clipping, as S0's are. It
  is fitted (`fit_thin.py`) to the fine-grid Cl, Cd and Cm of the 500 training cases, on the CPU
  with the BLAS on 8 threads, as S0 was, and one fit counts ("The work, in order", item 2). Its
  gate is set from its predictions of the 50 validation cases by the rule that set S0's (prereg.md,
  question 3), with d worked out on its own inputs. No judged set enters its fit or its gate.

Each model predicts the 32 cases once, in one batch (`predict_design.py`). Before that, the same
code predicts the 50 validation cases with each model and stops unless they match the recorded ones
to the bit. The predictions are committed and pushed before any case of the design is solved.

The gate's distance d, for each line's 8 cases, on each model's own inputs, and how many of each
line's cases lie beyond the committed S0's d95 (0.321, for lift and drag alike). S0-thin's d95 is
set by its fit.

| Line | d, committed S0 | Beyond 0.321 | d, S0-thin |
|---|--:|--:|--:|
| 210 | 0.513 to 0.608 | 8 | 0.152 to 0.256 |
| 220 | 0.402 to 0.476 | 8 | 0.178 to 0.223 |
| 240 | 0.236 to 0.372 | 1 | 0.158 to 0.253 |
| 250 | 0.235 to 0.314 | 0 | 0.166 to 0.232 |

In the committed inputs, the peaks of the 210, 220 and 240 lie forward of every training section's
(p from 0.201 to 0.600), and the 250's lies inside that range. In the thin-airfoil inputs, every
line lies inside the training sections' range: zero-lift angles from -7.43° to -0.003°, moments
from -0.2135 to -0.00007.

## What was known when this was written

- **The 230 probe (18 December).** S0's recipe was fitted again with m and p replaced by the same
  two numbers (B), and judged beside the committed S0 (A) on the four sets the dataset had judged.
  Two other models were tried in lift: the committed inputs, with thin-airfoil theory's lift taken
  out of the lift the model learns (C), and that and the two numbers together (D). How many cases
  each came within the tolerance (0.01 in lift, 2% in drag), and its median error:

  | Set | Lift, A | Lift, B | Lift, C | Lift, D |
  |---|--:|--:|--:|--:|
  | test | 150 of 150, 0.0001 | 150 of 150, 0.0004 | 150 of 150, 0.0001 | 150 of 150, 0.0004 |
  | thick | 29 of 30, 0.0016 | 29 of 30, 0.0010 | 28 of 30, 0.0015 | 28 of 30, 0.0012 |
  | high-alpha | 27 of 30, 0.0011 | 26 of 30, 0.0038 | 26 of 30, 0.0022 | 24 of 30, 0.0054 |
  | 230xx | 0 of 30, 0.0482 | 30 of 30, 0.0013 | 20 of 30, 0.0084 | 30 of 30, 0.0011 |

  | Set | Drag, A | Drag, B |
  |---|--:|--:|
  | test | 150 of 150, 0.0291% | 150 of 150, 0.0426% |
  | thick | 29 of 30, 0.1777% | 27 of 30, 0.3012% |
  | high-alpha | 24 of 30, 0.3581% | 24 of 30, 0.6019% |
  | 230xx | 29 of 30, 0.9177% | 30 of 30, 0.4382% |

  B's median d was 0.195 on the 230xx set and 0.200 on the test set. A third change kept the
  committed S0's inputs and kernels and added k of the 230xx cases to its training set; judged on
  the other 30 - k, in 20 random draws for each k, its lift came within the tolerance on 2% of the
  rest with k = 1 (0% in the worst draw, median error 0.0405), 7% with k = 2 (0%, 0.0319), 26%
  with k = 5 (8%, 0.0183) and 64% with k = 10 (25%, 0.0079). B was taken; C, D and the added cases
  were not. All four sets had been judged before, and the inputs were chosen knowing the 230xx
  set's errors. That probe is why this study exists, and it is no result.
- **The same in question 1's terms (19 December, before this rule was fixed).** The probe's model,
  fitted again, its two inputs worked out by the trapezoidal rule on 4,001 points rather than by
  `thin_airfoil`'s quadrature, on the two sets already judged:

  | Set | Quantity | Model | Median of \|E\|/U (95% interval) | Within U | Within the tolerance |
  |---|---|---|--:|--:|--:|
  | test | lift | S0, as committed | 0.0701 (0.0458 to 0.0955) | 134 of 148 | 150 of 150 |
  | test | lift | S0-thin | 0.353 (0.293 to 0.444) | 117 of 148 | 150 of 150 |
  | 230xx | lift | S0, as committed | 50.1 (39 to 95.3) | 0 of 28 | 0 of 30 |
  | 230xx | lift | S0-thin | 1.11 (0.663 to 3.79) | 13 of 28 | 30 of 30 |
  | test | drag | S0, as committed | 0.0243 (0.0153 to 0.0295) | 146 of 150 | 150 of 150 |
  | test | drag | S0-thin | 0.0318 (0.0268 to 0.0471) | 148 of 150 | 150 of 150 |
  | 230xx | drag | S0, as committed | 0.562 (0.505 to 0.77) | 24 of 30 | 29 of 30 |
  | 230xx | drag | S0-thin | 0.325 (0.269 to 0.383) | 26 of 30 | 30 of 30 |

  Under question 1's rule alone, S0-thin's lift on the 230xx set reads "bigger" than the CFD's,
  though all 30 of its cases are within 0.01: the error bar is much smaller than the tolerance (on
  the training set, lift's median U is about a ninth of 0.01). That is why the rule below adds a
  direct comparison of the two models.
- **The sizing (18 December).** The lines' thin-airfoil numbers and distances above, from the
  standard table's r and k1 (session 6 read them at the source), and the cost: the 230xx set took
  6,228 core-seconds a case, so the 32 cases need about 55 core-hours.
- **The family.** The four lines have the 230's own form, a cubic nose and a straight tail, and
  differ from it only in r and k1. The study tests a near family of the 230, not camber lines of
  any shape.
- No case of the design has been predicted or solved. Its grids were built, to check that they
  build.

## How the answer is decided

For lift and for drag, over the 32 cases, with φ1 a case's fine-grid value, U its error bar
(prereg.md, "The error bar"), S a model's prediction and E = S - φ1:

1. **Question 1, for each model.** The median of |E|/U over the cases with a U, with its 95%
   interval. A model's error is bigger than the CFD's if the median exceeds 1, and not bigger
   otherwise. The answer is read from the median itself, with its interval beside it.
2. **The comparison.** The mean |E| of S0-thin less the mean |E| of the committed S0, over the cases
   with a φ1, with its 95% interval, the two models' errors resampled together, case by case.
   S0-thin is better if the interval lies below zero and worse if it lies above; otherwise no
   difference is shown. An interval that ends at zero lies on neither side. This is how question 2
   decides whether a surrogate beats the coarse CFD (`judge.compared`).
3. **The answer.** Yes, if S0-thin's error is not bigger than the CFD's and S0-thin is better than
   the committed S0; no otherwise. The question's "where the committed S0 does not" is read from
   the comparison alone: a yes says that S0-thin's errors are smaller than the committed S0's,
   whether the committed S0's own error is bigger than the CFD's or not. The answer is given with
   the three readings it is made of (each model's under question 1, and the comparison), so a no
   says which part failed.

The intervals are the prereg's bootstrap: 10,000 resamples of the cases, drawn by numpy's
`default_rng(2026)`, and the 2.5th and 97.5th percentiles of the resampled values (prereg.md, "How
the intervals are worked out"). A case whose run fails for good has no φ1: it is left out of every
number and counted beside. A number that needs a U (for the moment's ratio, a U_num) leaves out
the cases without one and counts them beside. A reading with no case to take has no value; then
the answer is not given, and the README says why. Each model predicts every case once; if any of
a model's predictions is not finite (its mean, its spread or its d; `predictions.json` names
them), that model has no numbers, and the answer is not given.

The answer over all 32 cases is the headline, and the only answer. The same three readings over
each line's 8 cases, and over the unflagged cases (`flagged` False in the run's manifest), are
given beside it as descriptions: any of them whose readings would make another answer, or none, is
named in the sentence that gives the answer.

## What is reported beside it

For each model and quantity, over all the cases, over each line and over the unflagged cases:

- The share within the engineering tolerance, |E| ≤ 0.01 in lift and |E| ≤ 0.02 |φ1| in drag, with
  its Wilson interval, and the share within the error bar, |E| ≤ U.
- The 95th percentile of |E|/U (its maximum, where fewer than 20 cases have a U) and U's median, as
  question 1 gives them.
- The gate: how many cases each model's own gate flags, and how many of the cases it flags, and
  of those it passes, fail the tolerance.
- The coverage of S ± 1.96σ: the share of cases with |E| ≤ 1.96σ.
- The moment, without an answer: the median |E| in Cm and the median of |E|/U_num, as the prereg
  reports it.

## Limits

- 8 cases a line make a line's interval wide. A line's numbers describe it; they do not answer the
  question for that line.
- A yes says that S0-thin carries over within one family of mean lines, the 230's. It says nothing
  of reflexed lines or of other families.
- The thin-airfoil inputs were chosen after the 230 probe had looked at judged sets. This study
  tests that choice on lines no case has used. It does not test the choices that were not made.
- The thin-airfoil numbers come from the mean line alone. Thickness reaches S0-thin through t, as
  it reaches S0.
- The 210 and 220 grids are bent in a layer that no training case's grid has. Their CFD is new in
  that respect, and each case's U comes from its own grid study.
- Only S0's recipe is fitted again. S1 and S2 are not.

## The work, in order

1. This rule, the design and the code (the thin-airfoil numbers, the fit and the predictions),
   reviewed, committed and pushed.
2. From that pushed commit: `fit_thin.py` fits S0-thin and sets its gate, and `predict_design.py`
   predicts the design with both models. Their outputs are committed and pushed, with nothing else.
   A fit that fails or is stopped before its record is in place counts for nothing, and is run
   again from the same commit; once its record is in place, it is not fitted again. A prediction
   run stopped once its checks have passed and its marker is written, just before its first
   prediction of the design, is not run again. Either is reported under the changes after the
   rule, below.
3. The command that runs the cases and the code that works out the numbers, tested on made-up
   results and reviewed. Then the run, from a pushed commit that holds the rule, the design and the
   predictions, each by its SHA-256.
4. The answer: the numbers, the table, this README's result and the prereg's entry, whatever the
   answer is.

## Files

- `design.py` draws the design, and holds the rule's SHA-256. `design.csv` is the design.
- `fit_thin.py` fits S0-thin and sets its gate. It writes `fits/s0-thin-fine-500.json` (the fit),
  `validation.csv` (its validation predictions), `gate.json` and `fits.json` (the record).
- `predict_design.py` predicts the design with both models. It writes `predictions.csv` and
  `predictions.json` (the record).
- `run.py` solves the design's cases ([The run](#the-run)). It writes `manifest.csv`, a row for
  every case in the dataset manifest's columns, and `summary.json`, its counts and why any case
  failed.
- `answer.py` works out the numbers by the rule from the run's manifest and both models'
  predictions. It writes `results.json` (every number) and `results.md` (the answer and its
  tables), and puts `results.md` under [The result](#the-result).

## The run

The 32 cases run as one systemd user unit, from the pushed commit that holds this rule, the design
and both models' predictions:

```bash
systemd-run --user --unit=foam-surrogate-camber --property=KillMode=mixed \
    --property=TimeoutStopSec=120 --working-directory="$PWD" \
    "$PWD/.venv/bin/python" studies/camber/run.py
systemctl --user stop foam-surrogate-camber   # loses only the levels in flight
```

Each case runs as the dataset's cases ran ([studies/dataset](../dataset/README.md)): its three
levels coarse to fine, each starting from the solution of the one below, at the dataset's caps
(4,000 iterations on the coarse grid, 3,000 on the medium and on the fine), 12 at once. Then the
stop rule, as question 4's re-run applied it: a coarse or medium level that misses the rule runs on
once, to twice its cap, with further passes as in the dataset, and fine levels do not run on. The
dataset also ran on every level of its 10 cases nearest zero lift, to check the stop rule itself;
none of them was a 230xx case, and this run, like the re-run, has no such cases. A case whose grid
the generator refuses, or whose level fails for good, is a failed case, which the rule counts beside
its numbers. At the 230xx set's cost, as the rule sizes it, the run takes about 5 hours.

`run.py` starts only from a pushed commit with no tracked file modified that holds this rule, the
design, both models' predictions and their record, `predictions.json`, which must name this rule,
this design and its cases, and the predictions by their SHA-256; and only while the solver (`src`,
the dataset's `generate.py` and manifest, the locked dependencies) is unchanged since the commit the
predictions were made from. It records the commit and the files it started from beside its cases,
under `build/`, and in its summary. With that folder held, it refuses code that is not at that
commit or has a tracked file modified, and a folder whose levels were set up from another commit,
from other files or with other caps. Started again with the same command, it goes on where it
stopped. Stopped, it ends cleanly: with the status 0, or, between two queues, by the stop signal
itself, which systemd counts as clean. Waiting on a level or a run-on that ended without a result,
it exits with 1. `--root` and `--iterations` give a smoke run, in a folder of its own. Before the
commit that added it, `run.py` was smoke-run on the design in a scratch copy of the repository, at a
few iterations a level, stopped part-way and started again; its results were thrown away.

## The result

`answer.py` works out the numbers by the rule above, from `manifest.csv` and both models'
predictions, and writes `results.json` and `results.md`. The text between the two markers below is
`results.md`, put here by the script; `make camber` writes them again from the committed files,
without a solver. Until the run has written its manifest, it says so. It refuses the rule, the
design, both models' predictions and their record where any is not the one the run started from
(the run's summary names each by its SHA-256), a gate other than the one the record names, and a
manifest solved from another commit. It reads the manifest's cells as `judge.py` reads the
dataset's, so a value the prereg refuses, such as a fine-grid drag that is not above zero, stops
the count, and no number is given.

<!-- results.md: begin -->

Not run yet: `run.py` has not written `manifest.csv`. Once it has, `answer.py` writes the answer and
its tables here, by the rule above.

<!-- results.md: end -->

## Changes after the rule

None.
