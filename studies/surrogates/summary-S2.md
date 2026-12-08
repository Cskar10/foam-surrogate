# S2: the gate and the OODGuard

Written by `s2gate.py` from S2's five members and the training and validation cases: no
case of a judged set enters a prediction. The rules are `prereg.md`'s; what each file
holds is in the README.

## The trust gate's thresholds, from the validation predictions that do not fail

Each count cell gives the cases, then of their predictions those that fail the
engineering tolerance, those the gate flags, and those spread alone and distance alone
flag: over all the validation cases, then over the unflagged ones, with the same gate.

| Quantity | sigma_95 | d_95 | All cases | Unflagged cases |
|---|--:|--:|---|---|
| Cl | 0.0087 | 0.321 | 50: 0, 4, 3, 3 | 31: 0, 1, 1, 0 |
| Cd | 0.000834 | 0.327 | 50: 30, 8, 8, 2 | 31: 18, 5, 5, 0 |

## The OODGuard

Each member's threshold: 0.0483, 0.0623, 0.0542, 0.0460, 0.0589; their mean, which a case's score must exceed to be flagged: 0.0539. It flags 0 of the 50 validation cases, and 0 of the 31 unflagged ones.

## Cost

S2's tuning and training, the recipe search's and the members': 20.12 GPU-hours and 20.91 CPU core-hours, which the break-even counts. This run's own time is in `fits-S2.json`, and is not counted.
