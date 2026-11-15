# The dataset

790 airfoil cases, each solved on the three levels of the mesh family, so that every case carries
its own grid study: the data the surrogates learn from and are judged on. This folder holds the
design (`design.csv`) and the driver that runs it (`generate.py`). The manifest, with each case's
grid study and the stop rule's verdicts, follows once the cases are assessed.

```bash
uv run --group design python studies/dataset/generate.py design   # check design.csv against a new draw
uv run python studies/dataset/generate.py run                     # every case that runs, 12 at once
uv run python studies/dataset/generate.py run --root /tmp/smoke --iterations 50 test-001 test-002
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
  ran from and whether tracked files differed from it. Until the stop rule is in the driver, every
  level stops at its cap.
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
- **What is committed per case: its row of the manifest.** The manifest (one row per case: the
  inputs, the values on each level, the grid study, the stop rule's verdicts, core-seconds, CPU,
  image and commit) is built from each level's `case.json`, `run.json` and force history, and it
  is committed with every summary. The case folders themselves, those files included, stay in
  `build/` (ignored by git) and go out with the dataset at release: the timing study's committed
  subset, about 0.5 MB a run, would put over 1 GB into git for the 2,370 runs.

It runs as one systemd user unit, so it outlives the terminal it was started from:

```bash
systemd-run --user --unit=foam-surrogate-dataset --property=KillMode=mixed \
    --property=TimeoutStopSec=120 --working-directory="$PWD" \
    "$PWD/.venv/bin/python" studies/dataset/generate.py run
systemctl --user stop foam-surrogate-dataset   # loses only the levels in flight
```

A transient unit does not come back after a reboot: started again with the same command, the
driver goes on where it stopped.

### Interruptions

- **13 Nov, 23:09**: a shutdown stopped the run during the high-alpha set. The code then
  (`2f19d93`) recorded the levels solving at the time as failed solvers (return code 13,
  `Terminated` in `log.container`, no solver error in the log), which a restart would have kept;
  they were moved aside by hand and redone. A solver sent SIGTERM now records 143, which is
  redone. Restarted 16 Nov at 09:03 on `2f19d93` (760 cases, no 230xx set), and again on the
  commit that adds this entry, with the 230xx set ahead of the training cases.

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
