# The dataset

790 airfoil cases, each solved on the three levels of the mesh family, so that every case carries
its own grid study: the data the surrogates learn from and are judged on. This folder holds the
design (`design.csv`), the driver that runs it (`generate.py`), and the manifests: `manifest.csv`,
one row per case with its grid study and the stop rule's verdicts at the levels of record, and
`manifest-caps.csv`, the same at the caps. Their counts are in `summary.json` and
`summary-caps.json`, and in words in `summary.md`; `plot.py` draws `uncertainty.png` from the
manifest.

```bash
uv run --group design python studies/dataset/generate.py design   # check design.csv against a new draw
uv run python studies/dataset/generate.py run                     # every case that runs, 12 at once
uv run python studies/dataset/generate.py run --run-on coarse,medium,fine   # fine misses too
uv run python studies/dataset/generate.py run --root /tmp/smoke --iterations 50 test-001 test-002
uv run python studies/dataset/generate.py manifest                # the manifests and counts (needs build/)
uv run python studies/dataset/generate.py summary                 # the counts' text, from the manifests
```

## The design

`design.csv` is the dataset's definition; everything downstream reads it. Each set is its own
scrambled Sobol sequence (scipy's `qmc.Sobol`, seeded), scaled linearly to its ranges and kept in
sequence order. The test set is fixed from the commit that adds the table, and no surrogate is
trained on it.

| Set | Cases | Seed | Out of range | Inputs drawn |
|---|---|---|---|---|
| train | 500 | 1 | nothing | m, p, t, α, Re |
| validation | 50 | 2 | nothing | m, p, t, α, Re |
| test | 150 | 3 | nothing | m, p, t, α, Re |
| thick | 30 | 4 | thickness 18-24% | m, p, t, α, Re |
| high-alpha | 30 | 5 | angle of attack 10-14° | m, p, t, α, Re |
| 230xx | 30 | 6 | the section family: NACA 230xx | t, α, Re |

The in-distribution design space: maximum camber m 0-6% of the chord at p 0.2-0.6 chords,
thickness t 8-18%, angle of attack α -4° to 10°, Reynolds number Re 2-6 million. Each
out-of-distribution set takes one thing out of that space and keeps every other input inside it.
The 230xx set's mean line is fixed by its designation (design lift coefficient 0.3, maximum camber
at 15% of the chord), so its rows leave `m` and `p` empty. Its sections (`geometry.Naca5`) take
the 230 mean line, which a test checks against NACA's table of it (NACA Report 824), and the
4-digit thickness, closed as NASA TMR closes its NACA 0012. Their mean line is most curved at
the leading edge (radius 0.354 chords, against the 6218's 0.333), and the grid generator's bend
shrinks with that radius as for the 4-digit sections.

- **Any prefix of the training set fills the space.** A Sobol sequence's first 2^k points put one
  value of each input into each of 2^k equal bins; the 500 training cases are the first 500 of a
  512-point sequence, and a test checks the property up to 256. The training cases run last, in
  this order, so wherever they stop, the ones that ran cover the space.
- **The test and validation sets sample the space evenly and without bias**: each point of a
  scrambled Sobol set is uniformly distributed over the ranges.
- **Every section meshes.** The three grids of all 790 sections, the 230xx set's included,
  generate without an inverted or non-convex cell (a test).
- Values are written exactly (the shortest form that reads back as the same double). scipy 1.15.3,
  1.17.1 and 1.18.1 draw the same table; `generate.py design` checks the table against a new draw
  and never writes over it, since another scipy may scramble differently.

## The run

- **Order**: thick, high-alpha, test, validation, 230xx, then the training cases in sequence
  order. The out-of-distribution, test and validation cases come before the training cases
  (decided 13 Nov), so a laptop slower or faster than the estimate only moves where the training
  set ends. The two sets no timing run has tried go first, so a problem with them shows in the
  first five hours. The 230xx set got its section class after the run had started (16 Nov) and
  runs ahead of the training cases.
- **Each case is one chain**, coarse, medium and fine, each level starting from the solution of
  the one below, 12 cases at once and each level to the timing study's cap (coarse 4,000, medium
  3,000, fine 3,000 iterations; [studies/timing](../timing/README.md)). Each level is written just
  before it runs, with `case.json` beside it: the row, the level, its cap, the commit the driver
  ran from and whether tracked files differed from it. Every level stops at its cap; the stop rule
  is applied after the solves.
- **The run survives being stopped** (`runner.run_queue`). A level whose `run.json` records a run
  that ended with a result (solved, mesh refused, solver failed) is not run again; any other level
  is deleted and written again before it runs. That includes a level whose solver was killed from
  outside, by the out-of-memory killer or by a shutdown, which sends every process of a container
  SIGTERM: neither is a solver failure. On SIGTERM the driver
  starts nothing new and kills its running containers; started again, it removes any containers an
  earlier driver left behind (one killed outright leaves them solving). Only one driver runs on a
  root at a time: a second one refuses to start. A root holds levels of one set-up only: the
  driver refuses a root holding levels set up with other inputs or caps, such as a smoke run's,
  which would otherwise pass for finished. Progress goes to the unit's journal and to `queue.log`
  beside the cases.
- **Then the stop rule** (`foam_surrogate.assess`, the timing study's rule:
  [studies/timing](../timing/README.md)). Once every case's chain has ended (each level solved, or
  the case failed for good; a level stopped or left without a result makes it wait for the next
  start), the driver assesses each solved case at its caps (`study-caps.toml` in the case folder)
  and runs levels on to twice their caps: first every level of the ten cases nearest zero lift
  (the stop-rule check, below), then each level that missed the rule, all coarse levels before
  the medium ones and those before the fine ones, so a run stopped part-way has the cheapest
  run-ons done. `--run-on` says which levels' misses run on: coarse and medium unless it says
  otherwise (decided 27 Nov, below); the check runs on every level. A level that passed at its
  cap can miss once another level of its case has run on and moved U_num, so the driver then
  assesses every case at its levels of record (`study.toml`: each level's run-on copy once it ran
  on, else the level) and runs on, in a further pass, the coarsest level of `--run-on` in each
  case that misses there and has not run on; passes repeat until none is left. A pass takes one
  level of a case, assessed again before the next, and starts only once every run-on before it has
  ended, solved or failed, so the run-ons are the same wherever a run is stopped. A level runs on
  once, in a copy beside it (`<case>/runon/<level>`, resumed from its last iteration), so the level
  at its cap stays as it was; a copy that never ended its run-on is set up again at the next start,
  and one whose run-on failed stays failed and leaves the level at its cap. A run-on that ends
  without a result (killed, or an engine error) leaves the stop rule waiting: the driver exits with
  status 1, and the next start runs it again. Once every run-on has ended, the driver writes
  `manifest.csv` and `summary.json`, at the levels of record, beside the cases. A case is
  flagged when lift or drag still misses, or has no U_num. The driver holds the root from its
  first solve to the manifest, and a stop during the run-ons starts nothing after them.
- **The stop-rule check**: every level of the ten solved cases nearest zero lift (the fine
  level's lift at its cap), where the NACA 0012's drag crept, runs on to twice its cap whatever
  the rule found. `manifest-caps.csv` holds their values at the caps, so how far φ_ext and U_num
  moved is read against it (the check, under "The result").
- **What is committed per case: its row of the manifests.** The two manifests (one row per case,
  at the caps and at the levels of record: the inputs, the values on each level, the grid study,
  the stop rule's verdicts, the levels that miss and why a case is flagged, core-seconds, CPU,
  image and the commits its levels were set up at) are built from each level's `case.json`,
  `run.json` and force history by `generate.py manifest`, and committed with their counts. The
  case folders themselves, those files included, stay in `build/` (ignored by git) and go out
  with the dataset at release: the timing study's committed subset, about 0.5 MB a run, would put
  over 1 GB into git for the 2,370 runs.

It runs as one systemd user unit, so it outlives the terminal it was started from:

```bash
systemd-run --user --unit=foam-surrogate-dataset --property=KillMode=mixed \
    --property=TimeoutStopSec=120 --working-directory="$PWD" \
    "$PWD/.venv/bin/python" studies/dataset/generate.py run
systemctl --user stop foam-surrogate-dataset   # loses only the levels in flight
```

A transient unit does not come back after a reboot: started again with the same command, the
driver goes on where it stopped. The fine misses are not run on (decided 27 Nov, under "The
result"); `--run-on coarse,medium,fine` would add them.

### Interruptions

- **13 Nov, 23:09**: a shutdown stopped the run during the high-alpha set. The code then
  (`2f19d93`) recorded the levels solving at the time as failed solvers (return code 13,
  `Terminated` in `log.container`, no solver error in the log), which a restart would have kept;
  they were moved aside by hand and redone. A solver sent SIGTERM now records 143, which is
  redone. Restarted 16 Nov at 09:03 on `2f19d93` (760 cases, no 230xx set), and again on the
  commit that adds this entry, with the 230xx set ahead of the training cases.

## The result

`generate.py manifest` assesses every case twice from `build/`: at the caps (`manifest-caps.csv`,
`summary-caps.json`), the state the run-ons started from, and at the levels of record
(`manifest.csv`, `summary.json`). It refuses a root without every designed case, and writes nothing
until it has worked everything out. The counts below are `summary.md`, which `generate.py summary`
writes again from the two manifests alone; tests check that each summary counts its manifest and
that the text is the one the manifests give. Each flagged case says why in the manifest's
`flag_reason` column, and its levels that miss are in `missed`. `summary.json` records what the
verdicts were worked out with (`assessed_with`: foam-verify's version and the commit it was
installed from, and the stop rule's parameters); the manifests are written by the code of the
commit that adds them.

The decisions behind the run-ons (27 Nov):

- **The coarse and medium levels that miss at their caps run on, and the check cases on every
  level.** Running every miss on would have cost far more laptop time than the plan allowed, most
  of it on the fine levels (the counts below), so `--run-on` is coarse and medium unless it says
  otherwise.
- **A level that begins to miss after another level's run-on runs on too** (decided 27 Nov).
  The first run-ons were planned once, from the caps, and left 13 coarse and medium levels that
  passed at their caps and missed once another level of their case had run on; the further passes
  run such levels on.
- **The fine misses do not run on.** In the stop-rule check (below), running every level on moved
  drag's φ_ext by a small fraction of its U_num, and lift's by less than its U_num at the caps.
  Measured against the U_num of record, lift's move grew where the run-on shrank U_num, past that
  U_num for train-124, whose medium and fine values came close together. Lift's U_num changed by
  large factors either way, and no check case cleared. The cases flagged by their fine level stay
  in the dataset, flagged.
- **No settings-consistency verdict is reported.** Each finer level starts from the coarser one's
  solution, interpolated into its `0/`, which foam-verify's settings check counts as a difference
  between the levels; the settings are otherwise those of one case writer on every level.

![The numerical uncertainty of drag and lift across the design space](uncertainty.png)

`plot.py` draws it from `manifest.csv`: drag's U_num as a share of drag, lift's as a value
(lift passes through zero in the design space), against the angle of attack and coloured by
thickness. An open marker is a case whose quantity misses the stop rule; a quantity with no U_num
is left out.

<!-- summary.md: begin -->

Written by `generate.py summary` (which `generate.py manifest` runs too) from `manifest-caps.csv` and `manifest.csv`, with the size from the timing study's `timings.json`.

### At the caps

Every level at its cap, before any run-on:

| Quantity | pass | miss | no U_num |
|---|---|---|---|
| Cd | 643 | 146 | 1 |
| Cl | 456 | 307 | 27 |

346 of the 790 cases are flagged: 27 have no U_num on lift or drag (16 of them also miss on a level), and 319 more miss on a level. The levels that miss: coarse 237, medium 141, fine 238. Running each on to twice its cap costs about its solver seconds again: 22.7 hours at 12 at once (coarse 3.2, medium 3.9, fine 15.6).

### The run-ons

394 levels ran on (coarse 241, medium 143, fine 10): every level of the 10 check cases, forecast at 1.13 hours, and the coarse and medium levels of the others that missed at the caps, 6.70 hours; 7.83 hours in all. They took 7.50 hours (their own solver seconds at 12 at once), and none failed.

### At the levels of record

Each level at its run-on copy once that ran on, else at its cap:

| Quantity | pass | miss | no U_num |
|---|---|---|---|
| Cd | 663 | 126 | 1 |
| Cl | 542 | 219 | 29 |

266 of the 790 cases are flagged (346 at the caps): 80 cleared and none newly flagged. Of the 266, 29 have no U_num on lift or drag (14 of them also miss on a level). Of the other 237, 13 miss on a coarse or medium level that did not run on (8 of them also still miss on a level that ran on); of the rest, 131 still miss on a level that ran on and 93 miss on the fine level alone, which did not run on.

The levels that miss and have not run on: coarse 9 (0.1 hours), medium 4 (0.1 hours), fine 227 (14.9 hours). With the default `--run-on`, the coarse and medium ones are left for the next `generate.py run`; 13 of the 13 passed at the caps and missed once another level of their case had run on and moved U_num.

| Set | Cases | Flagged at the caps | Flagged |
|---|---|---|---|
| train | 500 | 217 | 167 |
| validation | 50 | 24 | 19 |
| test | 150 | 65 | 50 |
| thick | 30 | 28 | 19 |
| high-alpha | 30 | 1 | 0 |
| 230xx | 30 | 11 | 11 |

### The stop-rule check

The 10 cases nearest zero lift, every level run on to twice its cap whatever the rule found: 10 of them flagged at the caps and 10 at the levels of record. For each, the rule's verdict at the caps and at the levels of record, the change in φ_ext over the U_num at the caps and over the U_num of record, the U_num of record over the one at the caps, and the observed order at the caps and of record:

**Drag (Cd)**

| Case | Rule | φ_ext change / U_num at the caps | φ_ext change / U_num of record | U_num of record / at the caps | Observed order |
|---|---|---|---|---|---|
| train-124 | pass → pass | 0.01 | 0.01 | 1.01 | 3.0 → 3.0 |
| train-144 | pass → pass | 0.01 | 0.01 | 0.99 | 2.8 → 2.8 |
| train-204 | pass → pass | 0.01 | 0.01 | 1.00 | 2.8 → 2.8 |
| train-418 | pass → pass | 0.02 | 0.02 | 1.01 | 2.6 → 2.6 |
| train-428 | pass → pass | 0.00 | 0.00 | 1.02 | 2.8 → 2.8 |
| train-433 | pass → pass | 0.01 | 0.01 | 1.01 | 3.1 → 3.0 |
| validation-032 | pass → pass | 0.01 | 0.01 | 1.00 | 3.0 → 3.0 |
| test-009 | pass → pass | 0.00 | 0.00 | 1.01 | 2.8 → 2.8 |
| test-020 | pass → pass | 0.00 | 0.00 | 1.01 | 3.0 → 3.0 |
| test-134 | miss → miss | 0.01 | 0.01 | 1.03 | 3.5 → 3.5 |

**Lift (Cl)**

| Case | Rule | φ_ext change / U_num at the caps | φ_ext change / U_num of record | U_num of record / at the caps | Observed order |
|---|---|---|---|---|---|
| train-124 | miss → miss | 0.71 | 15.95 | 0.04 | 8.3 → 17.9 |
| train-144 | miss → miss | 0.17 | 0.16 | 1.10 | 2.6 → 2.4 |
| train-204 | miss → miss | 0.10 | 0.19 | 0.55 | 4.3 → 3.6 |
| train-418 | miss → miss | 0.05 | 0.05 | 1.01 | 2.5 → 2.6 |
| train-428 | no U_num (divergence) → miss (oscillatory convergence) | none | none | none | none → none |
| train-433 | miss → miss | 0.42 | 0.77 | 0.54 | 1.4 → 2.0 |
| validation-032 | miss → miss | 0.47 | 0.37 | 1.25 | 2.5 → 1.9 |
| test-009 | miss → miss | 0.36 | 0.13 | 2.72 | 3.9 → 4.1 |
| test-020 | miss → miss | 0.01 | 0.01 | 1.01 | 1.9 → 2.0 |
| test-134 | miss → miss | 0.24 | 0.34 | 0.70 | 0.8 → 1.1 |

Across them, φ_ext moved by at most 0.02 of drag's U_num at the caps (train-418) and 0.71 of lift's (train-124); against the U_num of record, by at most 0.02 of drag's (train-418) and 15.95 of lift's (train-124).

Lift has a φ_ext at the caps and of record on 9 of the 10 (not train-428).

### Cost

A case cost 4,511 core-seconds at its caps (the solver seconds of its three levels, the mean of the 790), against the 3,678 the dataset was sized on at 12 at once (`timings.json`): 23% more. In all, 990 core-hours at the caps and 90 more for the run-ons.

<!-- summary.md: end -->

### Smoke run (13 Nov)

Three cases (thick-001, high-alpha-001, test-001) at 60 iterations a level, through this driver
and the pinned container, in a root of their own:

- stopped with `systemctl --user stop` during the fine levels: no container or solver was left,
  and the three fine levels recorded return code 137; started again, the driver ran only those
  three;
- killed outright (SIGKILL) during the fine levels, which left its three containers solving;
  started again, it removed them and redid the fine levels;
- a second driver started on the same root while the first ran refused to start, and the first
  went on; the full caps on the smoke run's root were refused.

All nine levels ended at 60 iterations, each finer level started from the one below.
