# S0 and S1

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
freeze"), which waits for S2.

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
