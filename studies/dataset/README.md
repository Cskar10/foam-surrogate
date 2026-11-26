# The dataset

790 airfoil cases, each solved on the three levels of the mesh family, so that every case carries
its own grid study: the data the surrogates learn from and are judged on. This folder holds the
design (`design.csv`), the driver that runs it (`generate.py`), and the manifest (`manifest.csv`,
one row per case with its grid study and the stop rule's verdicts; the counts in `summary.json`).

```bash
uv run --group design python studies/dataset/generate.py design   # check design.csv against a new draw
uv run python studies/dataset/generate.py run                     # every case that runs, 12 at once
uv run python studies/dataset/generate.py run --run-on coarse,medium,fine   # fine misses too
uv run python studies/dataset/generate.py run --root /tmp/smoke --iterations 50 test-001 test-002
uv run python studies/dataset/generate.py manifest                # manifest.csv and summary.json, here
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
  otherwise (decided 27 Nov, below); the check runs on every level. A level runs on once, in a
  copy beside it (`<case>/runon/<level>`, resumed from its last iteration), so the level at its
  cap stays as it was; a copy that never ended its run-on is set up again at the next start, and
  one whose run-on failed stays failed and leaves the level at its cap. Then the driver assesses
  every case again at its levels of record (`study.toml`: each level's run-on copy once it ran
  on, else the level) and writes `manifest.csv` and `summary.json` beside the cases. A case is
  flagged when lift or drag still misses, or has no U_num. The driver holds the root from its
  first solve to the manifest, and a stop during the run-ons starts nothing after them.
- **The stop-rule check**: every level of the ten solved cases nearest zero lift (the fine
  level's lift at its cap), where the NACA 0012's drag crept, runs on to twice its cap whatever
  the rule found. The manifest committed before the run-ons holds their values at the caps, so
  how far φ_ext and U_num moved can be read against it.
- **What is committed per case: its row of the manifest.** The manifest (one row per case: the
  inputs, the values on each level, the grid study, the stop rule's verdicts, core-seconds, CPU,
  image and commit) is built from each level's `case.json`, `run.json` and force history by
  `generate.py manifest`, and it is committed with its counts. The case folders themselves, those
  files included, stay in `build/` (ignored by git) and go out with the dataset at release: the
  timing study's committed subset, about 0.5 MB a run, would put over 1 GB into git for the
  2,370 runs.

It runs as one systemd user unit, so it outlives the terminal it was started from:

```bash
systemd-run --user --unit=foam-surrogate-dataset --property=KillMode=mixed \
    --property=TimeoutStopSec=120 --working-directory="$PWD" \
    "$PWD/.venv/bin/python" studies/dataset/generate.py run
systemctl --user stop foam-surrogate-dataset   # loses only the levels in flight
```

A transient unit does not come back after a reboot: started again with the same command, the
driver goes on where it stopped. To run the fine misses on as well, add
`--run-on coarse,medium,fine` to the command.

### Interruptions

- **13 Nov, 23:09**: a shutdown stopped the run during the high-alpha set. The code then
  (`2f19d93`) recorded the levels solving at the time as failed solvers (return code 13,
  `Terminated` in `log.container`, no solver error in the log), which a restart would have kept;
  they were moved aside by hand and redone. A solver sent SIGTERM now records 143, which is
  redone. Restarted 16 Nov at 09:03 on `2f19d93` (760 cases, no 230xx set), and again on the
  commit that adds this entry, with the 230xx set ahead of the training cases.

### The stop rule at the caps (27 Nov)

From `summary.json` as first committed, with every level at its cap and nothing run on yet:

| Quantity | pass | miss | no U_num |
|---|---|---|---|
| Cd | 643 | 146 | 1 |
| Cl | 456 | 307 | 27 |

346 of the 790 cases are flagged: 335 miss on lift or drag, and 11 more have no U_num for lift.
By set: thick 28 of 30, train 217 of 500, test 65 of 150, validation 24 of 50, 230xx 11 of 30 and
high-alpha 1 of 30. The levels that miss: 237 coarse, 141 medium and 238 fine. The timing study's
five cases all passed at these caps with room to spare; the dataset spans more of the space.

Running a level on to twice its cap costs about its solver seconds again. For every missed level
that is 22.7 hours of laptop time at 12 at once (coarse 3.2, medium 3.9, fine 15.6, from the
levels' solver seconds in `manifest.csv`), against the three or so the plan allowed. So the
run-ons are the check cases' 30 levels (1.1 hours) and the other coarse and medium misses (6.7
hours): 394 levels, about 7.8 hours (decided 27 Nov). The fine misses wait for what the check
cases show.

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
