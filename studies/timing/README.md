# Timing study: the stop rule and the size of the dataset

Five cases across the planned design space, each solved on the three levels of the mesh family,
settle two things before the dataset is built: when a run stops, and how many cases the laptop
can afford.

**Result.**

1. **The iteration caps stay, and each run is judged after it.** Coarse 4,000, medium 3,000 and
   fine 3,000 iterations, as in the NACA 0012 check. On every level, lift and drag must pass
   foam-verify's iterative check (u_it at most 1/100 of U_num, its ASME V&V 20 default) and must
   have moved by at most 1/10 of U_num over the last third of the run. A level that misses is
   run on once, to twice its cap, and the case is flagged if it still misses. All five cases
   pass at the caps.
2. **N = 790 cases**, the plan's target: training 500, validation 50, test 150, out of
   distribution 90. With 12 runs at once a case costs about 3,680 core-seconds at its caps and the
   laptop finishes 11.7 cases an hour, so the 790 need 74 hours of laptop time with a 10% margin.
   The plan's 60 hours would hold 640; the budget was raised on 13 November so that the training
   set is not cut.
3. **Twelve runs at once, not twenty.** Of the numbers of runs at once tested (4 to 20), 12
   finishes the most cases an hour: 9% more than 10, and 14% more than 20. Both tests at 12 agree
   to 0.3%.

The tables at the end come from `generate.py summary` (`make timing`) and are regenerated from the
committed runs without a solver.

## The cases

| Case | Camber | Its position | Thickness | Angle | Re |
|---|---|---|---|---|---|
| t08-am4-re2 | 0 | - | 8% | -4 deg | 2 million |
| 2412-a4-re3 | 2% | 0.4 | 12% | 4 deg | 3 million |
| 4412-a10-re6 | 4% | 0.4 | 12% | 10 deg | 6 million |
| 6218-a8-re4 | 6% | 0.2 | 18% | 8 deg | 4 million |
| 6610-a10-re2 | 6% | 0.6 | 10% | 10 deg | 2 million |

Corners and middle of the in-distribution design space (camber 0-6%, its position 0.2-0.6,
thickness 8-18%, angle -4 to 10 degrees, Re 2-6 million), including the hard corners: high camber
with a high angle, thin with a high angle. Same set-up as the NACA 0012 check: simpleFoam,
Spalart-Allmaras, second order, each level starting from the one below it. Four cases ran on
10 November beside the NACA 0012 runs; `6218-a8-re4` ran on 11 November, alone, after its mesh
was corrected (commit `7592ffd`).

## The stop rule

**Why a fixed cap, judged afterwards.** U_num, which says how far a run must have settled, is
known only once all three levels are done. And a fixed cap makes the cost of the dataset known
before it is run, which is what sets N. Stopping a run as soon as it looked settled could save
part of its iterations, at the price of both.

**Why these caps.** At the caps every lift and drag history of the five cases passes both tests
with room to spare: u_it is at most 0.0044 of U_num (the limit is 0.01) and the change over the
last third at most 0.036 of it (the limit is 0.1). The NACA 0012 runs at 10 and 15 degrees pass
too (at most 0.0036 and 0.034).

**Why the second test, and what it does not do.** foam-verify's u_it is half the range over the
last tenth of a run, which a slow creep hardly moves. The change over the last third sees more of
it. At the NACA 0012's first stop at zero angle, where drag crept for tens of thousands of
iterations (`../naca0012/README.md`), the coarse level misses both tests (u_it 0.020 of U_num, last
third 0.19), so the rule runs it on to 8,000 iterations, where it passes (0.007 and 0.07). The
extrapolated drag is then within 0.05 U_num (0.02%) of the value after the long continuation to
12,000, 18,000 and 24,000 iterations.

What the second test does not bound is the creep still to come. At zero angle it was 1.3, 4.5 and
5.8 times the last-third change on the coarse, medium and fine levels (counted to the end of the
continuation, which was still creeping, so if anything more). A level just inside the limit could
therefore still have about half of U_num to come, and the medium level, at 0.026 of U_num over its
last third, had 0.12 of it still to come with nothing in its ratios to show it. There the levels
crept together, so the extrapolated drag hardly moved; U_num at the first stop was 8% smaller than
after the continuation (0.42% of drag against 0.46%). That is one case. Week 2 can check it on the
dataset itself: run the cases nearest zero lift on, where the creep was, and report how far their
extrapolated values and U_num move.

The ratio of the last third's change to the third before it does not separate creep from noise:
on the settled histories here the changes are noise and their ratio takes any value from -8 to
+0.7, while the creeping ones gave +0.3 to +0.85. It is not part of the rule.

**What the run-on costs.** Running the coarse level on to 8,000 iterations costs about 14% of a
case; all three levels to twice their caps, about one more case. In the eight grid studies so far
(five here, three in the NACA 0012 check) one level missed: drag on the coarse level at zero angle
(lift there is zero by symmetry and has no grid study). At that rate run-ons take about 2% of the
budget, inside the 10% margin. The out-of-distribution set
at 10-14 degrees, towards stall, is not timed here and may need more.

**Flags are counted.** A judged quantity whose grid study gives no U_num (divergent, for example)
cannot be measured against it; it is flagged "no U_num", like a miss, not dropped. The summary
counts the verdicts.

**Pitching moment is reported, not judged.** No question of the project uses it, and its grid
study is not a clean pass on any of the five cases: oscillatory on two, divergent on one, an
observed order above 4 on one, and on the fifth its coarse level misses the iterative check (as
it does on two of the others). The dataset carries Cm with foam-verify's verdict and nothing more.

**Grid studies.** Lift and drag are monotonic and clean passes in foam-verify on every case except
the lift of `6218-a8-re4`, whose observed order of 5.5 is above foam-verify's limit of 4, so it
uses the factor of safety 3: a wider band, not a failure. Drag's U_num is 1.0-4.0% of drag, lift's
0.14-0.21% of lift.

## What a case costs

**Times are CPU seconds, and here also wall-clock seconds.** OpenFOAM's ExecutionTime is the
solver's CPU time. Each run had a core of its own: in the committed runs the solver's own wall
clock (ClockTime) agrees with it to the second, and the container's wall time is at most 7 seconds
longer (start-up and the mesh check), there and in every throughput test up to 20 at once.

**The committed runs show how many ran at once.** On 10 November the four cases ran with about 10
solver runs at once, not the 17-24 noted in the plan: the others were the NACA 0012 runs on both
grid sets. During the cases' fine levels those were runs of a similar size (the NACA 0012 fine
level and TMR's 897 x 257 grid), and for their last 10-15 minutes one to three runs on TMR's
1793 x 513 grid, with 3.7 times the cells; whether a larger neighbour slows a run more than one of
the same size was not measured. (The first run of `6218-a8-re4`, on its folded mesh, also ran
during the coarse levels and has since been replaced, so those levels shared the laptop with one
more run than the table shows.) The rerun of `6218-a8-re4` alone took 0.19 s per fine iteration;
with about 10 at once the fine levels took 0.60-0.73 s.

## How many runs at once

**The throughput test.** K copies of one level ran together for a few hundred iterations (250 on the
fine level, 300 on the medium, 500 on the coarse), for K = 4, 10, 16 and 20, then 10 again, 6, 8 and
12, then 12 again. Cases per hour rise from 8.01 at K = 4 to 10.68 at K = 12 and then fall, to 8.46
at 16 and 9.35 at 20. The two tests at K = 10 agree to 0.5% and the two at K = 12 to 0.3%; the
second K = 10 ran straight after K = 20, so the laptop had not slowed as it warmed up. K = 13 to 15
were not tested, and why 16 does worse than 20 is not known.

**Why more runs do not finish more.** Every run shares the memory bus, one 36 MB cache and the
laptop's power limit, which lowers every core's clock as more of them are busy; and the 24 cores
are 8 performance and 16 efficiency cores, so beyond 8 runs some run on slower cores. Which of
these sets the limit was not measured; the throughput was.

**So twelve at once.** It is the best of those tested, twice over, and leaves half the cores free.
The dataset's own runs, a far larger sample, record their seconds too; if they show a different
rate, the number of training cases moves (see the run order under The size of the dataset).

**Which cost sets N.** At K = 10 the test puts a case at 3,675 core-seconds, 10% more than the
3,336 of the four full-length runs at about the same concurrency. The test's runs are short, and
a run's early iterations are its slowest: `6218-a8-re4`, alone, took 8-9% longer per iteration over
iterations 30-250 than over iterations 30 to the end, on every level (read from its full solver
log, which is not committed). That accounts for most of the difference. So the full-length runs
set the cost, and the test only carries it from 10 runs at once to 12, by its own ratio between
the two (+10.3%): 3,678 core-seconds a case at 12. At the test's own cost for 12 at once, the same
budget would hold 710 cases.

## The size of the dataset

The plan's rule: about 60 hours of laptop time (nights and a weekend); the target 790 (training
500, validation 50, test 150, three out-of-distribution sets of 30); if fewer than 400 cases fit,
fix Re at 3 million and cut the out-of-distribution sets to 20 each. The 400 counts every case,
as the plan's N does; read as in-distribution cases only, it gives the same answer here. A margin
of 10% is held back for run-ons, reruns, set-up and the laptop's other use: a choice, not a
measurement. In 60 hours that leaves 640 cases.

When the budget falls short, the validation and test sets keep their sizes, because the questions
are scored on them (a test set of 150 puts a pass rate near 50% within about ±8 points at 95%),
and so do the out-of-distribution sets; the training set takes the cut, which in 60 hours would
leave it 350 cases. AirfRANS's "scarce" regime trains on 200 (Bonnet et al. 2022). So the budget
was raised on 13 November to the 74 hours that the 790 planned need, and the dataset keeps its
target. `HOURS` in `generate.py` is the budget.

**Run order** (decided on 13 November): the test, validation and out-of-distribution cases first,
then the training cases in Sobol order, so a laptop slower or faster than this estimate only
moves where the training set ends.

## Deviations from the plan

- The plan assumed about 20 runs at once; the dataset runs 12 (How many runs at once).
- The plan's budget was about 60 hours of laptop time; it is 74, so the 790 planned fit (The size
  of the dataset).
- The throughput test, the 10% margin, and the rule that the training set takes the cut are not
  in the plan.
- The plan's stop rule was foam-verify's iterative check alone; the last-third test and the
  run-on are added (The stop rule).

## Limits

- Five cases in the in-distribution space, and the NACA 0012 at 0, 10 and 15 degrees. The
  out-of-distribution sets (thick sections, angles towards stall, the 230xx family) are not timed
  and may need longer runs; the rule runs them on and counts them.
- One laptop, plugged in. The throughput depends on what else runs on it.
- The throughput test ran copies of one level at a time; a dataset run mixes the three.

## Reproduce

```bash
make timing                                            # this README's tables, no solver
uv run python studies/timing/generate.py setup         # the five cases, under build/
uv run python studies/timing/generate.py run           # about an hour, five at a time
uv run python studies/timing/generate.py collect       # what is committed, beside this file
uv run python studies/timing/generate.py throughput    # the throughput test (needs build/)
```

`throughput.json` was made on 12 November with a draft of `generate.py throughput` (the same
copies, iterations, start fields and runner) in three batches: the first ran K = 4, 10, 16 and
20 and was stopped as a K = 24 test began, which is not reported; the second ran K = 10, 6, 8 and
12 straight after it; the third repeated K = 12. The draft kept the solver's CPU time at every
iteration; it is thinned here to every tenth.

<!-- timings.md: begin -->

Written by `generate.py summary` from the committed runs and `throughput.json`.

### The stop rule on the five cases

Caps: coarse 4,000, medium 3,000, fine 3,000 iterations. Ratios are coarse / medium / fine, as fractions of U_num. The rule: u_it at most 0.01 of U_num and the change over the last third at most 0.1 of it, on every level, for Cd and Cl. Verdicts on Cd and Cl: 10 pass.

| Case | Quantity | Fine | U_num | Order | Grid study | u_it / U | Last third / U | Rule |
|---|---|---|---|---|---|---|---|---|
| t08-am4-re2 | Cd | 0.00961086 | 0.99% | 2.22 | monotonic convergence | 0.001 / 0.000 / 0.001 | 0.007 / 0.002 / 0.005 | pass |
| t08-am4-re2 | Cl | -0.437228 | 0.15% | 1.89 | monotonic convergence | 0.003 / 0.001 / 0.002 | 0.022 / 0.005 / 0.005 | pass |
| t08-am4-re2 | Cm | -0.00122491 | 1.27% | 5.88 | oscillatory convergence | 0.028 / 0.007 / 0.021 | 0.227 / 0.039 / 0.028 | not judged |
| 2412-a4-re3 | Cd | 0.0102962 | 1.27% | 2.30 | monotonic convergence | 0.000 / 0.000 / 0.000 | 0.001 / 0.001 / 0.002 | pass |
| 2412-a4-re3 | Cl | 0.652574 | 0.21% | 1.59 | monotonic convergence | 0.004 / 0.001 / 0.001 | 0.036 / 0.003 / 0.004 | pass |
| 2412-a4-re3 | Cm | -0.0447761 | none | none | divergence | none / none / none | none / none / none | not judged |
| 4412-a10-re6 | Cd | 0.0150918 | 3.96% | 2.19 | monotonic convergence | 0.000 / 0.000 / 0.000 | 0.002 / 0.000 / 0.003 | pass |
| 4412-a10-re6 | Cl | 1.4816 | 0.14% | 2.45 | monotonic convergence | 0.004 / 0.000 / 0.001 | 0.033 / 0.000 / 0.009 | pass |
| 4412-a10-re6 | Cm | -0.0867537 | 0.05% | 4.78 | monotonic convergence | 0.032 / 0.004 / 0.009 | 0.300 / 0.009 / 0.035 | not judged |
| 6218-a8-re4 | Cd | 0.0180053 | 2.81% | 3.00 | monotonic convergence | 0.000 / 0.000 / 0.000 | 0.005 / 0.001 / 0.002 | pass |
| 6218-a8-re4 | Cl | 1.36587 | 0.21% | 5.52 | monotonic convergence | 0.004 / 0.001 / 0.001 | 0.029 / 0.021 / 0.021 | pass |
| 6218-a8-re4 | Cm | -0.0669504 | 1.15% | 18.53 | oscillatory convergence | 0.003 / 0.001 / 0.001 | 0.021 / 0.013 / 0.014 | not judged |
| 6610-a10-re2 | Cd | 0.0217765 | 3.13% | 2.13 | monotonic convergence | 0.000 / 0.000 / 0.000 | 0.001 / 0.000 / 0.005 | pass |
| 6610-a10-re2 | Cl | 1.70248 | 0.16% | 2.03 | monotonic convergence | 0.004 / 0.000 / 0.000 | 0.034 / 0.006 / 0.017 | pass |
| 6610-a10-re2 | Cm | -0.173188 | 0.10% | 1.36 | monotonic convergence | 0.012 / 0.000 / 0.001 | 0.107 / 0.016 / 0.033 | not judged |

### What the runs cost

Core-seconds of each level at its cap (one core per run), and the number of solver runs that were active at the same time, from the committed run records.

| Case | Coarse | Medium | Fine | Case | Runs at once |
|---|---|---|---|---|---|
| t08-am4-re2 | 500 | 820 | 2,194 | 3,515 | 9.5-10.0 |
| 2412-a4-re3 | 492 | 919 | 1,789 | 3,200 | 9.5-10.0 |
| 4412-a10-re6 | 461 | 912 | 1,962 | 3,336 | 9.5-10.0 |
| 6218-a8-re4 | 168 | 259 | 564 | 991 | 1.0-1.0 |
| 6610-a10-re2 | 466 | 872 | 1,957 | 3,295 | 9.5-10.0 |

### Throughput

Seconds per iteration with K copies of one level running at once (mean over the copies), what a case costs at the caps, and how many cases the laptop finishes per hour and in 74 hours. Test is the order the tests ran in.

| K | Test | Coarse | Medium | Fine | Seconds per case | Cases per hour | Cases in 74 h |
|---|---|---|---|---|---|---|---|
| 4 | 1 | 0.061 | 0.146 | 0.372 | 1,798 | 8.01 | 593 |
| 6 | 6 | 0.075 | 0.196 | 0.526 | 2,469 | 8.75 | 648 |
| 8 | 7 | 0.092 | 0.243 | 0.664 | 3,088 | 9.33 | 690 |
| 10 | 2 | 0.115 | 0.299 | 0.769 | 3,665 | 9.82 | 727 |
| 10 | 5 | 0.115 | 0.303 | 0.772 | 3,684 | 9.77 | 723 |
| 12 | 8 | 0.127 | 0.329 | 0.850 | 4,045 | 10.68 | 790 |
| 12 | 9 | 0.126 | 0.330 | 0.854 | 4,058 | 10.65 | 788 |
| 16 | 3 | 0.220 | 0.555 | 1.421 | 6,810 | 8.46 | 626 |
| 20 | 4 | 0.243 | 0.587 | 1.655 | 7,698 | 9.35 | 692 |

### Dataset size

A case costs 3,336 core-seconds at its caps with about 10 runs at once: the mean of the 4 cases run for their full length on 10 November. The throughput test puts a case +10.3% dearer at 12 at once than at 10, so at 12 it is taken to cost 3,678. At 12 at once the laptop finishes 11.74 cases an hour. In 74 hours, less a margin of 10%: 790 cases (rounded down to tens), against a target of 790, which would need 74 hours.

**N = 790**: training 500, validation 50, test 150, out of distribution 90.

At the throughput test's cost for 12 at once (4,051 core-seconds a case, 10.66 cases an hour), the same budget holds 710.

<!-- timings.md: end -->
