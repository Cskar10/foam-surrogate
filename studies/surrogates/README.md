# S0 and S1, S2's data, recipe search and members, and the code that judges them

The two scalar surrogates of the pre-registration ([prereg.md](../../prereg.md), "The
surrogates"), fitted from the training and validation cases alone: S0, a Gaussian process per
quantity, and S1, an ensemble of five MLPs. Both predict lift, drag and moment from five inputs:
the maximum camber m, its position p, the thickness t, the angle of attack and log10 of the
Reynolds number, each mapped to [0, 1] by its extremes over the training cases and not clipped
(`foam_surrogate.scalar`).

```bash
make setup-ml     # PyTorch and scikit-learn, with PhysicsNeMo (several GB)
make surrogates   # uv run --extra ml python studies/surrogates/fit.py
```

## What is fitted

- **S0**: scikit-learn's `GaussianProcessRegressor` per quantity, with the prereg's kernel (a
  constant times a Matérn 5/2 kernel with one length scale per input, plus white noise), its
  bounds, `normalize_y=True`, 10 restarts and `random_state=0`.
- **S1**: each of the 24 configurations of the prereg's grid, five members each (seeds 0 to 4,
  full-batch Adam for 5,000 epochs on the standardised outputs), fitted to the fine grid's values.
  The validation set picks one: the lowest mean of lift's and drag's RMSE in training standard
  deviations, a configuration with a member whose loss is not finite left out and a tie going to
  the first in order (`foam_surrogate.scalar.pick`).
- Then each again, S1 in the configuration chosen on the fine grid's values: on the coarse and the
  medium grid's values of the 500 training cases (question 2), and on the fine grid's values of
  the first 64, 128 and 256 (the learning curve; the training set is a Sobol sequence, so each
  prefix fills the space).

Only the fine-trained fits on all 500 cases predict anything here, and only the 50 validation
cases, from which the trust gate takes its thresholds. No case of the test, thick, high-alpha or
230xx set enters a fit or a prediction: `fit.py` parses only the training and validation rows that
head the design and the manifest, checking each one's name and set, and stops there. Each
surrogate predicts the judged sets once, after the freeze ([prereg.md](../../prereg.md), "The
freeze"), with `predict.py` (below).

## Files

- `fit.py`: the fits, and every file below.
- `fits/`: each fit's parameters, named by surrogate, labels and number of training cases
  (`s0-fine-500.json`, `s1-coarse-500.pt`, `s1-fine-064.pt` and so on).
  - S0's are JSON: each quantity's fitted kernel and its hyperparameters as scikit-learn's
    log-scaled `theta`. With the training cases they fix the posterior, which `fit.py`'s
    `predict_s0` rebuilds without optimising again.
  - S1's are PyTorch files (`torch.load(path, weights_only=True)`): the configuration, the five
    members' weights and final losses, and the mean and standard deviation that standardise the
    outputs.
- `fits.json`: each fit's file, SHA-256, CPU and wall time and any warning it raised; the CPU time
  that made each fine-trained surrogate, which the break-even's C_up adds (S0's fit, and S1's
  whole grid, whose run of the chosen configuration trained its members); the inputs' scaling; the
  settings, the versions and the CPU. A CPU time is the process's, summed over its 8 threads with
  their waiting included, so it is an upper bound on what a fit needs.
- `s1-grid.csv`: each configuration of S1's grid, its members' final training losses (the mean
  squared error of the standardised outputs), its validation score, whether it was chosen and its
  CPU time.
- `validation.csv`: each validation case's distance d to the training set (question 3), and the
  fine-trained S0's and S1's predictions of lift, drag and moment, each with its spread σ.
- `gate.json`: the trust gate's thresholds σ_95 and d_95 for each fine-trained surrogate and
  quantity, how many validation predictions fail the engineering tolerance, and how many the gate,
  σ alone and d alone flag: over all the validation cases and, with the same gate, over the
  unflagged ones.
- `summary.md`: S1's configuration, S0's kernels, the thresholds and the time, in words.

Every prediction in these files comes from the files in `fits/` read back, after a check that they
predict as the fits in memory did. A run writes everything into a staging folder beside them and
moves it into place only after every check has passed, so a run that fails or is stopped before
then leaves the last complete set. A run stopped during that move, or killed, leaves a folder
behind, and the next run will not start until it is removed.

## Reproducing

`fit.py` fixes what it can: S0's restarts draw from `random_state=0`, S1's members are seeded 0 to
4, and PyTorch and numpy's and SciPy's BLAS run on 8 threads, with PyTorch's deterministic
algorithms. How a matrix product is split among threads changes its sums in the last bits, so a
refit can match to the bit only with that thread count, on the same kind of CPU. On the machine
that made them, `fit.py` ran three times, on 30 November and twice on 1 December, and each run gave
the same fitted parameters and validation predictions to the bit; whether a run elsewhere does has
not been checked.

S0 and S1 each predict a set in one batch, in the manifest's order: one case at a time moves a
prediction slightly (on the validation set, S1's lift by up to about 2e-7, S0's by up to about
3e-10 and S0's spread by up to about 7e-6 of itself).

## The numbers and the searches, after the freeze

Two more scripts, committed before the freeze ([prereg.md](../../prereg.md), "The freeze"), run
only after it, each once:

- `judge.py` works out every number of `prereg.md`, its four questions with their intervals and
  answers and the numbers reported without an answer, over all of each judged set's cases and over
  its unflagged ones, into `results.json`. The rules are `foam_surrogate.judge`'s: the error bar,
  Wilson's interval for a share, and the bootstrap, a fresh `numpy.random.default_rng(2026)` for
  each interval drawing 10,000 resamples in turn. It reads the predictions from `predictions/`:
  - one file per fit, named surrogate-labels-cases (`S0-fine-500.csv`, `S1-coarse-500.csv`,
    `S0-fine-064.csv`), with a row for every judged case in the manifest's order, the learning
    curve's prefixes included: its name, Cl and Cd with their spreads (`Cl_sigma`, `Cd_sigma`),
    Cm for S0 and S1, each member's Cl and Cd for an ensemble (`Cl_member_0` to `Cd_member_4`),
    and S2's OODGuard score and flag (`ood_score`, `ood_flag`);
  - each fine-trained surrogate's predictions of question 4's candidates
    (`S0-fine-500-candidates.csv`, in `candidates.csv`'s order), a candidate's Cl and Cd both
    empty where the surrogate could not predict it (S2, for a design whose grid cannot be built);
  - S2's field errors on the test cases (`S2-fine-500-fields.csv`, one column per field).

  The costs come from `fits.json` (S0 and S1), `fits-S2.json` and `timing.json`, the searches'
  candidates from `search/` and their solves from `rerun/manifest.csv`. It stops at an empty cell
  where a case must have a value, a number that is not finite or not written in decimal, a U_num or
  a drag that is not above zero, a spread, ratio, time or field error below zero, a flag that is not
  `True` or `False`, a missing column, a case whose m and p are there or not against its family
  (empty exactly for the 230xx cases), a `candidates.csv` that is not what the runs' records give, a
  solve with two re-run rows, a re-run row that is no candidate's solve or whose design (m, p, t, α
  and Re) is not its candidate's, a gated run whose surrogate's gate file is not there to check it
  by, a record of a gated search whose surrogate's gate file has no gate on lift or drag (a search
  prereg.md does not run), even alone, or a `manifest-caps.csv` whose cases are not the manifest's.
  The manifest's design and flow are read as every number is. A file not yet there leaves its
  numbers out, and `missing` names it; a run's record too, whose search then gives no count.
- `search.py` runs question 4's searches on the fine-trained S0 and on S2, each plain and gated,
  with seeds 0, 1 and 2 (`foam_surrogate.search`): SciPy 1.18's
  `differential_evolution(f, bounds, rng=seed)`, maximising the predicted lift over the predicted
  drag at Re = 3 million, one design at a time. S0 is rebuilt from its committed file. S2's Cl
  and Cd are judged (its integration check passed and its five members stayed finite), so it is
  searched: its members are read onto the GPU, each from the bytes of its file whose SHA-256 is
  the one `fits-S2.json` names (`foam_surrogate.s2ensemble`), and for each design the dataset's
  generator builds its fine grid in memory, from which S2 predicts as it predicts a case: the
  members' mean Cl and Cd, σ their standard deviation, and the design's distance d. A design whose
  grid or mesh the generator refuses has f = +∞ and is not predicted; a member whose prediction
  at the faces is not finite gives no Cl or Cd, as on a validation case, so S2's drag is not
  finite and f = +∞ too. Each gated search takes its surrogate's gate from `gate.json` or
  `gate-S2.json`, read as `judge.py` reads it (`foam_surrogate.search.gate_of`); a surrogate with
  no gate on lift or drag has none. Both surrogates are built, S2 on the device named (`S2Search`
  and `s2ensemble.load` take none by default, and refuse members found on another), and both gates
  read before any run is written, so a file of theirs that is refused stops the searches before they
  start.
  Into `search/` go each attempt's log (`S0-plain-0-attempt-1.csv`), every design it tried with
  its prediction and f, and each run's record (`S0-plain-0.json`), with its attempts, its
  candidate and the commit it was made from; then `candidates.csv`, the candidates of the runs
  this start wrote or kept, in the order they are solved, each with the earlier candidate whose
  solve it takes if it lies within 0.001 of one in every scaled input. An attempt that ends
  without a result is followed by one more. One whose ending was not recorded, its process
  ended, is found by the next start from `S0-plain-0.attempts.json`, recorded as stopped
  part-way and searched again. A run written before is kept only if it is the same run (seed,
  gate, call, bounds, fit and versions) with every call in its logs, made with nothing modified
  from a commit, named by its full id, that is an ancestor of HEAD, none of what the searches read
  having changed since (`READS`: the code, the dataset's design and manifest, the fits and gates;
  `foam_surrogate.guard`): so committing the records, the candidates or the judged predictions
  does not stop the searches, and changing their code does. Each attempt records its code too,
  and a start that finds a run's attempts recorded before goes on only if each is this code's.
  A second process writing in `search/` at the same time is refused. It starts only after the
  freeze: from a commit that holds the freeze's fits, gates and code, S2's among them, is pushed,
  and has no tracked file modified and no file of the code left out of git.

Their tests run on made-up data: hand-worked numbers for the rules (`tests/test_judge.py`), the
search on made-up surrogates whose optimum is known (`tests/test_search.py`), and `judge.py` end to
end on a made-up manifest of 17 cases with every file it reads (`tests/test_judge_study.py`).
Neither script has run on a surrogate's judged predictions or searched a surrogate.
`tests/test_search_study.py` checks that S0, rebuilt for the search, predicts the validation
cases one at a time as its fit did; that a made-up S2 of five tiny members predicts a design as
it predicts a case of the same section and angle at Re = 3 million, its mesh built once, and
gives no Cl or Cd where a member's prediction is not finite, its members read from the bytes it
checked, onto the device named, and refused on another; and that `search.py` runs made-up S0 and S2
in a throwaway repository, each run with its seed and its surrogate's gate, on the device it found,
writes the candidates of those runs alone, keeps its runs after a commit of their records and
refuses them after a change to the code, and refuses to start before the freeze, with another SciPy,
or with a gate or members of S2's that it refuses, before any run is written. `tests/test_guard.py`
checks the guard on throwaway repositories.

## The timing of the predictions

`timing.py` times each fine-trained surrogate's predictions for the cost (prereg.md, its 6 December
entry), into `timing.json`, which `judge.py` reads: each surrogate predicts each of the 50
validation cases alone, in the manifest's order, after one untimed prediction of the first, and its
seconds per prediction are their mean, each case's kept beside it. On the CPU every thread of the
process, its libraries' worker threads among them, is held to one core, with one thread for each
library's pool, from before the surrogates are built there, and a prediction's time is the process's
CPU time; on the GPU (S1 and S2), the wall time with the GPU waited for. S2's prediction of a case
starts from its design and set-up: its grid, its points and inputs, the five members and the
integration. It runs with nothing else on the GPU, once S2's fit is written, and only from a commit
that is pushed, with no tracked file modified and no file of the code left out of git, as the
searches do (`foam_surrogate.guard`); `timing.json` records that commit, the core the CPU's timing
ran on, and each fit it timed by its file and SHA-256 (`fits-S2.json` names S2's members'), and is
not written if one of those files is not the same after the timing as before it.
`tests/test_surrogate_timing.py` checks its rules on made-up surrogates whose clocks only their
predictions move, each thread given its own cores back afterwards, and each surrogate built on the
device it is timed on.

## S2's data, and the integration check

`fields.py` reads the fine level of each training and validation case: the rows that head the
dataset's `manifest.csv`, each checked by name and set, and not a line after them, so no judged
case's label or solution is read before the freeze. A case is read at its fine level of record,
as the manifest is: the run-on copy where that ran on to the end (train-124, 144, 204, 418, 428
and 433, and validation-032, to 6000 iterations), else the level at its cap. It is refused
unless it is the level the manifest was made from: its `case.json` must be the row's case; its
written mesh (`points`, `faces`, `owner`, `neighbour` and `boundary`), the one rebuilt in memory
from the row, exactly; its fields whole and finite; and its last iteration and `forceCoeffs`'
last Cl and Cd there, the manifest's `fine_iterations`, `Cl_fine` and `Cd_fine`, exactly. The
reading and the integration are `foam_surrogate.solution`'s.

```bash
uv run python studies/surrogates/fields.py check   # integration.csv and .json, 8 min
uv run python studies/surrogates/fields.py cache   # build/fields/: 550 files, 6.6 GB, 9 min
```

- **The check** (prereg.md, "The surrogates"): before S2 is trained, the integration that will
  give S2's Cl and Cd, applied to each training case's own fine-level fields, must give
  `forceCoeffs`' Cl and Cd to within 0.01% of the value or 0.000001, whichever is larger, the
  ends included. The force is the pressure times each face's area vector, less each face's area
  times the shear, along the directions the solver was given; a face's pressure is its wall
  cell's (the wall is zeroGradient), its shear the `wallShearStress` function object's. All 500
  training cases are within: the largest differences are 7.7e-13 in Cl (train-487) and 1.2e-13 in
  Cd (train-195), and the largest share of a tolerance is 7.8e-8 (Cd, train-195). So S2's Cl and
  Cd are judged. `integration.csv` has a row per case, `integration.json` the count and the
  largest differences.
- **The cache**, `build/fields/<case>.npz` (not committed): for each of the 550 cases, the centre,
  velocity (u and v), pressure and nut of its 249,600 cells in OpenFOAM's order, and the area
  vector, centre, pressure and shear of the section's 600 faces, with `forceCoeffs`' Cl and Cd, all
  in float64. A run writes them into a folder beside it and swaps that in only when every case is
  written, so the folder holds one whole run; a swap stopped part-way is finished by the next run
  before it writes anything. A run holds a lock beside the folder, which a search holds shared while
  it reads the cache, so neither runs under the other. A cell's centre is its quadrilateral's
  centroid, where OpenFOAM puts it: on one case (train-002), the solver's own centres (`postProcess
  -func writeCellCentres`, written to 12 significant digits) are within 5.0e-12 chords of these in
  the box [-1, 2] x [-1, 1] around the section and within 5.0e-10 over the whole domain, where the
  mean of each cell's corners is up to 7.1e-4 chords off in that box.

Their tests: `tests/test_solution.py` (the integration on hand-worked faces, the centroids, the
section, and the reader on a level written as the solver leaves one, with its refusals),
`tests/test_mesh_files.py` (a written mesh compared with the mesh, file by file) and
`tests/test_fields_study.py` (the script end to end on a made-up dataset: its rule at its ends,
the manifest read no further than the validation cases, a level refused, run-ons, the cache).

## S2: its inputs, its training, its recipe search and its members

S2 is an ensemble of five Transolvers (PhysicsNeMo's, at the size of the paper's AirfRANS model:
8 blocks, width 256, 8 heads, 32 slices and an MLP ratio of 2). What the prereg leaves to the
code is fixed in its entry of 3 December; in short:

- **Its points** (`foam_surrogate.s2`): a case's cells whose centres lie in the box, in
  OpenFOAM's order, then its section's 600 faces, all from the fine grid built in memory from the
  case's design. Each point's position is the Transolver's embedding, and its features are its
  exact distance to the wall, cos α, sin α, log10 Re, the wall's unit normal into the flow (zero
  at a cell) and a flag that is 1 at a face. Nothing comes from the solution, so a judged case or
  a design of question 4's search gets its points the same way.
- **What it predicts:** u, v, p and ν_t at each cell; p and the wall shear stress's x and y at
  each face, from which its Cl and Cd are integrated as the integration check above was.
- **Its training** (`foam_surrogate.s2train`): inputs and outputs standardised over the 500
  training cases' points; one case a step, with a sample of its cells and every face; the mean
  squared error of the cells' outputs plus that of the faces'; Adam under PyTorch's one-cycle
  schedule, as in the authors' AirfRANS code but taken to its end (theirs is given a step a case
  more than it takes); member m seeded with m; a checkpoint after every epoch, so a run stopped
  and started again ends as one run straight through. A point's inputs are rounded to float32,
  standardised and rounded again, by one path for training, validation and every prediction.

```bash
make setup-ml
uv run --extra ml python studies/surrogates/s2fit.py search    # build/s2/search/, about 4 h
uv run --extra ml python studies/surrogates/s2fit.py record    # search-S2.json, seconds
uv run --extra ml python studies/surrogates/s2fit.py members   # build/s2/members/, about 16 h
```

The recipe search trains member 0 of five candidates for 100 epochs each on the GPU and scores each
on the 50 validation cases as S1's grid is scored: the base recipe (AirfRANS's box [-2, 4] x [-1.5,
1.5], 32,768 cells a step, a peak learning rate of 0.001, bfloat16), then the box [-5, 10] x [-5,
5], 16,384 cells a step, a peak learning rate of 0.0003, and TensorFloat-32, each on its own. The
lowest score picks the recipe of S2's five members, which train for 400 epochs. A candidate whose
loss, or whose Cl or Cd on a validation case, is not finite is left out, and the others go on. The
search runs only on the GPU, from a pushed commit with no tracked file modified and no file of the
code left out of it. It is one run: its commit, machine and libraries, the cache it reads (each
file's SHA-256, checked as the file is read, the cache's lock held throughout), its cases and its
candidates are in `run.json`, and each candidate's start, checkpoint, member and record names the
run. Every candidate's files, and every box the candidates left to train need, are checked before
any is trained. It resumes only as the same run; a candidate already searched is read back only if
its member is the one its record names. Each candidate's folder holds its log, its member and
`record.json` (its scaling, losses, validation Cl and Cd, score and the member's SHA-256);
`attempts/` holds the CPU, wall and GPU seconds of each invocation that trains, noted after every
epoch; `choice.json` holds the scores, the choice, the run and the cost summed. On the GPU (an RTX
5090 laptop), a step of the base recipe takes 56 ms, an epoch of the 500 training cases 28 s, and a
member of 400 epochs about 3.1 hours.

The search ran on 3 December from `a5647ea` (17:46 to 21:42) and chose the base recipe: base 0.370,
tf32 0.480, lr-0.0003 0.508, wide-box 0.721, cells-16384 0.808. `record` reads the finished search
back as a search run again would (every candidate's member, history, validation and score; the
choice by the rule; the cost, its attempts') and writes it into `search-S2.json`, committed before
the members train, with each candidate's history and validation Cl and Cd. `members` trains members
0 to 4 of the recorded recipe for 400 epochs. It refuses unless the committed record is, byte for
byte, the one `record` writes of the search, the cache the one the search read and the training
cases' scaling the chosen candidate's; its official run takes none of a smoke run's settings; every
member trained already is read back, with that scaling, before any trains; and it is one run as the
search is: `run.json`, each member's folder (its log, checkpoint, member and `record.json`),
`attempts/` and, at the end, `members.json` with each member's file and SHA-256, the scaling and the
cost. Both settle PyTorch to one CPU thread and the GPU to blocking sync (`s2train.settle`): the
search's default threads kept 3.25 cores busy beside the GPU, nearly all of it waiting, where one
thread and a blocking wait keep about half a core busy, with the same results to the bit (prereg.md,
4 December). What they write reaches the disk before its name does, so that a crash of the machine,
like a kill, leaves each file whole.

A smoke run trains on a few cases, in a folder outside the repository; its options go with
`--smoke` alone:

```bash
uv run --extra ml python studies/surrogates/s2fit.py search --smoke /tmp/s2-smoke \
    --train 64 --validation 4 --epochs 6 --candidates base
uv run --extra ml python studies/surrogates/s2fit.py members --smoke /tmp/s2-members \
    --train 64 --epochs 4 --members 2
```

Their tests: `tests/test_s2.py` (the points, the distance to the wall, the targets and their
refusals, the scaling and the rule; numpy only, so CI runs them), `tests/test_s2_training.py` (the
model, the loss, training against a loop written from the prereg's words in bf16 and tf32, a stop
and a resume, prediction in the training's precision, one CPU thread) and
`tests/test_s2fit_study.py` (the search end to end on a made-up dataset, a candidate that is not
finite, its resume, lock and cost, its refusals of another run's files or cache, and its guard; the
record and its refusals; the members end to end, their inputs' scaling, their resume and their
refusals of a record, cache or scaling that is not the search's). The last two need the `ml` extra,
which CI does not install.

## S2's gate, its OODGuard and its fit

```bash
uv run --extra ml python studies/surrogates/s2gate.py   # with nothing else on the GPU, ~10 min
```

`s2gate.py` sets S2's gate and OODGuard from its five members and writes S2's fit's record
(prereg.md, question 3, and its 7 December entry). On the GPU, S2 predicts each of the 50
validation cases as it predicts a judged case, from the case's fine grid built in memory and its
set-up alone, and each of the 500 training cases for its latents. The gate's thresholds come from
the validation predictions by `fit.py`'s rule, as S0's and S1's did. Each member's `OODGuard`
(PhysicsNeMo's, knn_k 10, sensitivity 1.5) is filled with that member's latents of the training
cases and held on the CPU (`foam_surrogate.s2ensemble.Guards`): a case's score is the members'
mean `score_geometry`, flagged above the mean of their thresholds. It writes, in this order and only
once every check has passed:

- `guards-S2.pt`: the five guards, each one's latents and threshold;
- `validation-S2.csv`: each validation case's name, flag and d, S2's Cl and Cd with their spreads,
  each member's Cl and Cd, and the OODGuard's score and flag;
- `gate-S2.json`: the gate's thresholds on lift and drag with its counts, as `gate.json` holds
  S0's and S1's, and how many cases the OODGuard flags;
- `summary-S2.md`: the gate, the guards and the cost in words;
- `fits-S2.json`, last: S2's fit as the search, the timing and the numbers read it (each member's
  file and SHA-256, the recipe, size and scaling; the guards' file, SHA-256 and thresholds; the
  search record's and the members' run's SHA-256s; the cost the break-even counts, the recipe
  search's and the members' CPU and GPU seconds), and this run's commit, versions and times.

It refuses members that are not the recorded search's recipe trained whole (`members.json` and
`run.json` one run's records, from a commit with nothing of the code modified, of members 0 to 4,
each from its own file and trained the recipe's epochs with every loss finite, on the training cases
and the cache that `search-S2.json`, by its SHA-256, searched on, with the recipe, size and scaling
it chose), reads each record once and each member from the bytes whose SHA-256 `members.json` names,
reads no row of the manifest past the validation cases, and stops at a validation prediction or a
latent that is not finite. It runs only on the GPU, from a pushed commit with nothing of the code
modified or left out, which it records as it starts, one run at a time, and only where none of its
outputs is there yet: S2's gate is set once. A run stopped part-way leaves its staging folder
(`.s2gate-*`), and the next will not start until it, and any file moved from it, is removed.
`tests/test_s2gate_study.py` runs it end to end on five tiny made-up members: the predictions, the
gate by the rule, each guard against PhysicsNeMo's own and the flag on the members' mean, the fit's
record, and its refusals.

## The judged predictions, S2's field errors, the figure and the tables

```bash
uv run --extra ml python studies/surrogates/predict.py predictions   # nothing else on the GPU
```

Then commit and push `predictions/` as it was written, and attach S2's five member files to a
GitHub release at that commit. Only then:

```bash
uv run --extra ml python studies/surrogates/predict.py fields \
  && uv run python studies/surrogates/judge.py \
  && uv run --extra ml --group plots python studies/surrogates/figure.py \
  && uv run python studies/surrogates/table.py
```

`predict.py predictions` makes the judged predictions once (prereg.md, "The freeze", and its
8 December entry). Every fit predicts every judged case from its row of `design.csv`, which holds no
label: S0 and S1, each with its six fits in `fits.json`, each judged set in one batch on the CPU as
`fit.py` predicted the validation set; S2, from the members and guards `fits-S2.json` names, one
case at a time on the GPU as `s2gate.py` predicted the validation cases, each member predicting a
case once. Each fit's file, member and guard is read from bytes whose SHA-256 is the one its record
names. Before any judged case, the same code predicts the 50 validation cases, and the run stops
unless they are the frozen ones, to the bit: the fine-trained S0's and S1's means and spreads
(`validation.csv`) and S2's members, means, spreads, scores and flags (`validation-S2.csv`). The
other fits have no frozen validation predictions; the run ties them, like everything else it reads,
to the freeze: it will not start unless the freeze (`aa6fa11`) is in HEAD and nothing it fixed that
the predictions are made from (the code and its Python version, the data, the fits, gates and
guards, the validation predictions) has changed since. It writes:

- `predictions/`, one file per fit (`S0-fine-500.csv`, `S1-coarse-500.csv`, `S0-fine-064.csv`,
  `S2-fine-500.csv` and so on): a row for every judged case in the manifest's order, with the
  columns `judge.py` reads (above);
- `predictions/predictions.json`: the commit, the freeze, the cases, each fit's file and SHA-256,
  each file written and kept by its SHA-256, any prediction or kept field that is not finite, the
  machine and the time;
- `build/s2/predicted/`, outside git: for each test case, the members' mean at S2's points (u, v,
  p and ν_t at the box cells, p and the wall shear stress's x and y at the faces) and each member's
  at the faces, for the field errors and the figure.

A case whose S2 latents are not all finite gets no OODGuard score (NaN) and no flag. A run stopped
after its first judged prediction keeps its staging folder (`.predict-*`, with a
`judged-predictions-started` file in it), and no later run predicts a judged case: each says what to
do with what a stopped run left, and how to finish one that had written its record but was stopped
before its folders were in place.

`predict.py fields` starts only once `predictions/` is committed and pushed as it was written, each
file by its SHA-256, and every kept prediction is the one `predictions.json` names; then it reads
the test cases' solutions: for each case and field, the L2 norm of S − φ1 over S2's points over that
of φ1 (`judge.relative_l2`), with S the kept mean and φ1 the case's fine level of record at the same
points (`fields.load`). It writes `predictions/S2-fine-500-fields.csv`, which `judge.py` reads, and
`predictions/fields.json`. Where a kept field is not finite (`predictions.json` names it), it
refuses before it reads any solution. Each command runs from a pushed commit with nothing of the
code modified, which it records as it starts, one at a time and once: it will not start where any of
its outputs, or a staging folder left by a stopped run, is there.

`figure.py` draws `s2-fields.png`: the CFD against S2 on the test case whose S2 error in the
pressure in the box is the median of the 150 (the lower of the two middle cases, ties in the
manifest's order), with the pressure coefficient around the section and along it, S2's members
beside their mean. It reads the field errors only as `fields.json` names them (SHA-256), made from
the committed predictions, a row for each test case in order; a colour bar whose tick labels would
overlap at the saved size loses every other tick until they do not. `table.py` first checks copies
of the gates' files and of `results.json`'s questions 1 to 4 and what is reported beside them
(`checked()`): each count for a whole number of cases, each number's cases against the set's size in
the dataset's manifest, each count against the cases it counts, each interval for its value, and
each answer against the number or interval it is read from; in question 4, its searches and runs
against the prereg's (a gated search exactly where its surrogate has a gate), its candidates against
the runs that gave one, each solve against the candidates', each search's counts against its
candidates, each band, L/D and verified value against the prediction and the solve it comes from,
and the re-run's numbers against whether `results.json` holds the re-runs; it writes nothing if it
refuses (or if a record lacks a key it reads), and writes everything from the copies it checked.
Into the top README, each between its two marker lines (all eight looked at first), it writes a
table of each of questions 1 to 4, for every surrogate, quantity and judged set over all of a set's
cases and over its unflagged ones: question 1's median of |E|/U, with the cases it takes where some
have no U, question 2's intervals where the prereg asks it (the coarse-trained fits on the test
set), with the cases each row takes, and question 3's interval of the AUROC of g, or the failing
predictions where there is no answer, each with the answer read from it; and question 4's
candidates, solves, survivors and candidates not verified for each surrogate and search, with the
unflagged ones that survive (until `results.json` has question 4, a note). `readme_tables.py` makes
these tables, `checks.py` holds the checks `checked()` makes, and `layout.py` holds how the tables
of both documents are laid out (the surrogates, quantities, judged sets and populations their rows
are given for, and how a number is written); `table.py` imports the three, and is the one command
that writes. It also writes [results.md](results.md) whole: every number of questions 1 to 3, of
question 4 once `results.json` has it (each search, run and candidate, each fine-trained surrogate's
predictions of the candidates beside their verified values, and the training case they are compared
with) and of what is reported beside them, over all of a set's cases and over its unflagged ones,
with the cases each takes and leaves out, and why a set has no answer where it has none. Each number
has three significant figures, or as many more as show which side of 1 a ratio of |E| to U or a rank
correlation lies on, of 0.5 an AUROC, or of its nearest whole number a break-even; in question 4 a
verified L/D and the ends of its band all as many as show, as written, which side of each end it
lies on; from 1,000 up, the whole number, except a break-even. `tests/test_predict_study.py` runs
`predict.py` end to end on a made-up root (the gate's tiny members and a quick run of `fit.py`):
every fit's predictions against `fit.py`'s and the members' own, each member called once a case, the
validation check moved by one unit in a last place, the field errors on hand-worked arrays, the
figure's Cp, and the scripts' refusals; `tests/test_table_study.py` checks the top README's tables
on made-up results (each cell from its own surrogate, quantity, set and population) and the numbers'
formatting, `tests/test_results_md_study.py` checks `results.md` on made-up results and that the
committed `results.md` is the one `table.py` writes from the committed files, with every number of
`results.json` in it, `tests/test_results_md_refusals_study.py` checks the results `checked()`
refuses (among them each count set wrong in turn; and, on the committed results too, each answer,
hypothesis and name of question 1's highest |E|/U given otherwise, each record question 3 may hold
or not held otherwise, each gate of the gates' files taken out and each ensemble one member short or
over, each refused by the rule it is there for), `tests/test_question4_tables_study.py` checks
question 4's part of `results.md`, its README table and its checks on results the frozen `judge.py`
works out on a made-up repository (with its re-run, before it, with a run missing, near the ends of
two bands, and with predictions a surrogate could not make or of a drag of zero), every count set
wrong in turn, and nothing of it written without question 4, and `tests/test_top_readme.py` that the
top README holds the tables as `table.py` writes them, with every number written in digits in its
results sections backed by a committed file, and that the result so far, but for the data's
sub-section, says nothing besides sentences it holds word for word, each number and answer in them
written from the committed files, its answers in their order. `tests/test_table_command_study.py`
runs `table.py` as its one command, from a folder of its own with nothing on `PYTHONPATH`, on a copy
of what it reads (`table.py`, the modules it imports beside it, and its files) whose tables are
blanked and whose `results.md` is absent, and finds both files as committed; it also checks that
`layout.py` imports no script of the study, that `readme_tables.py` imports `layout.py` and takes
`table.py` for the type checker alone, and that `checks.py` imports `layout.py` and no other script
of the study.

## Question 4's candidates: their predictions and the re-run

Once the searches have ended and `search/` is committed and pushed:

```bash
uv run --extra ml python studies/surrogates/candidates.py   # nothing else on the GPU
```

Then commit and push the candidates' predictions, with `results.json`, `results.md` and the
README's tables written again from them, and only then, for about 2 to 3 hours:

```bash
systemd-run --user --unit=foam-surrogate-rerun --property=KillMode=mixed \
    --property=TimeoutStopSec=120 --working-directory="$PWD" \
    "$PWD/.venv/bin/python" studies/surrogates/rerun.py
systemctl --user stop foam-surrogate-rerun   # loses only the levels in flight
```

`candidates.py`, built on `predict.py`, makes each fine-trained surrogate's predictions of question
4's candidates once, in `candidates.csv`'s order (prereg.md, its 2 and 6 December entries): S0's and
S1's fine-trained fits, every candidate in one batch on the CPU as `fit.py` predicted the validation
set; S2, one candidate at a time on the GPU from the members `fits-S2.json` names, as it predicts a
case, from the candidate's fine grid built in memory by the dataset's generator. A candidate whose
grid the generator refuses is one S2 cannot predict: its Cl and Cd are both empty, and the record
says why. As `predict.py predictions` does, it first predicts the 50 validation cases and stops
unless they are the frozen ones, to the bit; it starts only as `predict.py`'s commands start (from a
pushed commit with nothing of the code modified and the freeze's data, fits and code unchanged),
with `search/candidates.csv` committed and the runs' candidates as `search.py` writes them from
their records, each its own run's, and once: not where any of its outputs is there. A run stopped
once the candidates' predictions have begun keeps its staging folder, marked, and no run predicts
them again. It writes:

- `predictions/S0-fine-500-candidates.csv`, and S1's and S2's alike: each candidate's name, Cl and
  Cd, as `judge.py` reads them;
- `predictions/candidates.json`: the commit, the candidates by their file's SHA-256 and their
  names, each fit's file and SHA-256, each file written and kept by its SHA-256, any prediction
  that is not finite, the candidates S2 could not predict and why, the machine and the time;
- `build/s2/candidates/`, outside git: S2's prediction at each candidate's faces (the members' mean
  of p and of the wall shear stress's x and y, and each member's), for question 4's figure.

`rerun.py` solves each candidate whose solve is its own, in the candidates' order, at its design and
Re = 3 million, on the dataset's three grids at its caps, with `generate.py`'s case writer, runner
and manifest code, which the freeze holds and which it reads unchanged; then the dataset's stop
rule without its check cases: a coarse or medium level that misses it runs on once, to twice its
cap, and fine levels do not. A candidate whose grid the generator refuses, or a level of whose chain
fails for good, is a failed solve, and so not verified; a run-on that fails for good leaves its
level at its cap, as in the dataset. It starts only from a pushed commit with nothing of the code
modified that holds the candidates and their predictions, each file the one their record names by
its SHA-256, the record of these candidates and the three files, and each file each candidate's
Cl and Cd in their order; with the solver (`src/`, the dataset's `generate.py` and manifest, the
locked dependencies) unchanged since the commit the predictions were made from; and once: not
where `rerun/manifest.csv` is there. Its cases go under `build/rerun/`, with `held.json`, the
SHA-256 of each file it started from: a start from other files, or on levels with no such record,
is refused. Started again, it goes on where it stopped, and it exits with 1 while the stop rule
waits on a level or a run-on with no result. It writes `rerun/manifest.csv`, a row for each solve
in the dataset's manifest's columns, named by its candidate and holding only its inputs where it
failed, and `rerun/summary.json`: the solves, why each failed one failed, the dataset's counts of
the solved ones (fine levels included, as `generate.py` counts) and what the verdicts were worked
out with. `--iterations N` gives every level a cap of N for a smoke run, which needs a `--root` of
its own, apart from `build/rerun/` and `rerun/`, and writes its manifest and summary there.

`tests/test_candidates_study.py` runs `candidates.py` end to end on the made-up root of
`tests/test_predict_study.py`, with made-up candidates of which one is at a design whose grid folds:
each surrogate's predictions against `fit.py`'s and the members' own, what each is asked to predict
and in what order, the kept faces, the record, its refusals, a run stopped after its first
candidate, and its files read back by `judge.py`. `tests/test_rerun_study.py` runs `rerun.py` on
the runner's stand-in for podman with made-up assessments: which candidates are solved, the
run-ons without check cases, a failed solve's row, a start that goes on where the last one stopped,
the record of what a root's levels were set up from, its refusals, a smoke run and the re-run at
the dataset's caps, and its manifest read back by `judge.py`.

`surfaces.py` then writes, once, what question 4's figure draws: `rerun/surfaces.csv`, a row for
each face of each candidate's section, in the candidates' order and the section's (the order S2
predicts its faces in), with the face's centre and Cp = 2p from the CFD (the pressure of the wall
cell beside it, as `solution.read` takes it) and from S2 (the members' mean), the freestream at unit
speed and pressure 0. It reads each candidate's fine level of record in `build/rerun/`, refused
unless it is the manifest's case on the mesh its design builds with the manifest's iterations, Cl
and Cd at its last time (as `fields.load` checks a dataset case's), and S2's kept prediction in
`build/s2/candidates/`, refused unless its SHA-256 is the one `candidates.json` names, checked
before numpy reads it, and its pressure finite (`solution.read` refuses the CFD's fields where they
are not). It refuses unless the re-run's solves are the candidates, each its own solve in their
order, as all twelve are (a candidate that took an earlier one's solve would have the CFD's surface
of another section), and where the file is there already; it needs only the base dependencies:

```bash
uv run python studies/surrogates/surfaces.py   # rerun/surfaces.csv, about 10 s
```

`tests/test_surfaces_study.py` runs it end to end on a made-up root, each candidate's fine level
solved with known pressures and S2's kept prediction made up beside its record: every face's centre,
the CFD's Cp and S2's in order, and its refusals: the re-run's solves not the candidates, each its
own in their order; a kept file that is not its record's, whether numpy reads it or not; a kept
pressure not finite; a level that is not its manifest row's case or does not hold its iterations, Cl
or Cd; and the file already there.

## The headline figures of questions 1 to 4

```bash
uv run --group plots python studies/surrogates/headline.py   # or make plots
```

`headline.py` draws four figures from the committed files alone, once `results.json` and
`rerun/surfaces.csv` are there, and works none of the prereg's numbers out anew:

- `question1.png`: for S0, S1 and S2, in lift and in drag, on each judged set, the median of
  |E|/U with its 95% interval, over the set's cases with a U (filled) and over its unflagged ones
  (hollow), on a log axis against the line at 1, beyond which the surrogate's error is bigger than
  the CFD's; beside each row the cases its two medians take, and beside each set's name its cases
  and its unflagged ones.
- `question2.png`: on each test case with a φ_ext, the error of S0 and of S1 trained on the coarse
  grid's values, e_S = S − φ_ext, against the coarse grid's own, e_C = φ3 − φ_ext, in lift and in
  drag, with the line e_S = e_C, the mean of each (the bias) ± its standard deviation (the
  scatter), and below each panel the numbers question 2's answer and hypothesis are read from,
  with the answer and the hypothesis over the unflagged cases beside them.
- `question3.png`: on each case of each judged set, for S0, S1 and S2 in lift and in drag, the
  gate's score g against |E| over the engineering tolerance, on log axes, with the gate's
  threshold (g = 1) and the tolerance as lines, the failing predictions in red, and above each
  panel the set's failing predictions, those the gate catches and its false alarms, the AUROC of g
  with its interval, and the answer or why there is none, with the answer over the set's unflagged
  cases beside it.
- `question4.png`: each of question 4's candidates, a row a search (S0's and S2's, plain and gated)
  and a column a seed: Cp around its section from the re-run in CFD and from S2 (its members' mean)
  against x, with the section's shape below it at its true aspect, from `rerun/surfaces.csv`; and
  above it its finder's predicted L/D, its band, its verified L/D and whether it survives, as
  `table.py` writes them in the candidate's row of `results.md`, and "flagged" where its re-run is
  flagged.

In figures 2 and 3 every case is drawn, a case the dataset flags hollow, and a number written in
them is `results.json`'s over all of a set's cases, the headline; [results.md](results.md) gives
each over the unflagged cases too. Every number is rounded as `table.py` rounds it. The numbers on
each case that figures 2 and 3 draw come through `judge.py`'s own readers (`judge.Inputs`) and the
package's rules (`scalar.fails`, and the gate's `score` and `flags`), and the script refuses a
value it could not draw on a log axis. `tests/test_headline_study.py` checks that the numbers on
each case summarise to `results.json`'s (question 2's means, standard deviations, closer count and
paired differences with their bootstrap intervals; question 3's failures, catches, false alarms
and AUROC of g with its interval, g against the gates' thresholds, and |E| over the tolerance,
times the tolerance over U, to question 1's median; over all of a set's cases and over its
unflagged ones) and, where matplotlib is installed, that each figure drawn again from the
committed files is its committed PNG byte for byte, with no two of its texts overlapping and each
inside it, and that figures 2 and 3 give the answer over the unflagged cases as `results.json` has
it; and, without matplotlib, that each of their panels reads all its lines from its own records
(`errors_lines`, `scored_title`): the answer over the unflagged cases, or why there is none, and
the count of cases it is over from the unflagged record, which the test cuts to what that line
reads, and the rest from the headline's, with one panel of each figure written out in full.
`tests/test_results_json_study.py` checks that `judge.py` gives the committed `results.json` again
from the committed files: every count, answer and text exactly, and each float to within 1e-12 of
itself.
