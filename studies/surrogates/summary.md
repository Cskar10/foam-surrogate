# S0 and S1: the fits

Written by `fit.py` from the training and validation cases: no case of a judged set
enters a fit or a prediction. The rules are `prereg.md`'s; what each file holds is in the
README.

## S1's configuration

Picked on the validation set from 24: 3 hidden layers 128 wide, a learning rate of 0.001 and a weight decay of 0.0. Its score, the mean of lift's and drag's validation RMSE in training standard deviations, is 0.0063. Configurations left out because a member's loss was not finite: 0. Every configuration's score is in `s1-grid.csv`.

## S0's kernels, fitted to the fine grid's values of the 500 training cases

- Cl: `6.91**2 * Matern(length_scale=[9.19, 9.74, 16.8, 4.97, 27.6], nu=2.5) + WhiteKernel(noise_level=1e-10)`
- Cd: `31.6**2 * Matern(length_scale=[8.17, 10.1, 12.8, 4.01, 24.7], nu=2.5) + WhiteKernel(noise_level=1e-10)`
- Cm: `31.6**2 * Matern(length_scale=[15, 15, 24.9, 16, 100], nu=2.5) + WhiteKernel(noise_level=1e-10)`

## The trust gate's thresholds, from the validation predictions that do not fail

Each count cell gives the cases, then of their predictions those that fail the
engineering tolerance, those the gate flags, and those spread alone and distance alone
flag: over all the validation cases, then over the unflagged ones, with the same gate.

| Surrogate | Quantity | sigma_95 | d_95 | All cases | Unflagged cases |
|---|---|--:|--:|---|---|
| S0 | Cl | 0.000919 | 0.321 | 50: 0, 5, 3, 3 | 31: 0, 2, 2, 0 |
| S0 | Cd | 3.06e-05 | 0.321 | 50: 0, 5, 3, 3 | 31: 0, 2, 2, 0 |
| S1 | Cl | 0.00142 | 0.321 | 50: 0, 5, 3, 3 | 31: 0, 2, 2, 0 |
| S1 | Cd | 1.56e-05 | 0.321 | 50: 0, 5, 3, 3 | 31: 0, 2, 2, 0 |

## Time

The CPU time that made each fine-trained surrogate: S0, 426 CPU-seconds; S1, 2764 (its grid, which made the chosen members; 346 s on 8 threads). Each fit's own times are in `fits.json`.
