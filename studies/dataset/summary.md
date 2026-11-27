# The dataset's counts

Written by `generate.py summary` (which `generate.py manifest` runs too) from `manifest-caps.csv` and `manifest.csv`, with the size from the timing study's `timings.json`.

## At the caps

Every level at its cap, before any run-on:

| Quantity | pass | miss | no U_num |
|---|---|---|---|
| Cd | 643 | 146 | 1 |
| Cl | 456 | 307 | 27 |

346 of the 790 cases are flagged: 27 have no U_num on lift or drag (16 of them also miss on a level), and 319 more miss on a level. The levels that miss: coarse 237, medium 141, fine 238. Running each on to twice its cap costs about its solver seconds again: 22.7 hours at 12 at once (coarse 3.2, medium 3.9, fine 15.6).

## The run-ons

394 levels ran on (coarse 241, medium 143, fine 10): every level of the 10 check cases, forecast at 1.13 hours, and the coarse and medium levels of the others that missed at the caps, 6.70 hours; 7.83 hours in all. They took 7.50 hours (their own solver seconds at 12 at once), and none failed.

## At the levels of record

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

## The stop-rule check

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

## Cost

A case cost 4,511 core-seconds at its caps (the solver seconds of its three levels, the mean of the 790), against the 3,678 the dataset was sized on at 12 at once (`timings.json`): 23% more. In all, 990 core-hours at the caps and 90 more for the run-ons.
