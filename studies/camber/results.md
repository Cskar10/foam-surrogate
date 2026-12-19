# The camber study's result

Written by `answer.py` from the run's manifest (`manifest.csv`) and both models' predictions
(`predictions.csv`), by the rule in this study's [README](README.md): for lift and for drag, over
the cases with a fine-grid value, all of them, each line's and the unflagged ones, with each 95%
interval. A failed case is left out of every number and counted beside it, in each table's Cases. E
is a model's prediction less the fine-grid value, and U is the fine-grid value's error bar.

The run solved 32 of the design's 32 cases, from commit 5129343, with no tracked file modified when
its queue started; none failed. Levels ran on: 5 coarse and 6 medium. The stop rule flags 10 of the
solved cases (210xx-002, 210xx-004, 210xx-006, 210xx-008, 220xx-004, 220xx-008, 240xx-006,
240xx-008, 250xx-004, 250xx-008).

## The answer

**Lift: no.** S0-thin's error is bigger than the CFD's: the median of its |E|/U is 2.7 (1.71 to
4.27). The committed S0's error is bigger than the CFD's: the median of its |E|/U is 41.1 (37.2 to
74.4). S0-thin is better than the committed S0: its mean |E| less the committed S0's is -0.0419
(-0.0454 to -0.0381).

**Drag: no.** S0-thin's error is not bigger than the CFD's: the median of its |E|/U is 0.442 (0.179
to 0.693). The committed S0's error is not bigger than the CFD's: the median of its |E|/U is 0.695
(0.61 to 0.88). No difference between S0-thin and the committed S0 is shown: its mean |E| less the
committed S0's is -3.61e-05 (-7.04e-05 to 3.67e-06). Over the 240's and the 250's cases the readings
would make yes.

## Question 1, for each model

| Cases | Quantity | Model | Median of \|E\|/U (95% interval) | Against the CFD | Within U | 95th percentile of \|E\|/U (95% interval) | U's median | Within the tolerance (95% interval) |
|---|---|---|--:|---|--:|--:|--:|--:|
| all (32) | lift | S0 | 41.1 (37.2 to 74.4) | bigger | 0 of 29, 3 without a U | 144 (99.3 to 162) | 0.000871 (0.000669 to 0.00122) | 0 of 32 (0% to 11%) |
| all (32) | lift | S0-thin | 2.7 (1.71 to 4.27) | bigger | 6 of 29, 3 without a U | 8.33 (5.59 to 14.7) | 0.000871 (0.000669 to 0.00122) | 32 of 32 (89% to 100%) |
| 210 (8) | lift | S0 | 31.9 (24.9 to 48.5) | bigger | 0 of 7, 1 without a U | 79.2 (the largest) | 0.000871 (0.000601 to 0.00119) | 0 of 8 (0% to 32%) |
| 210 (8) | lift | S0-thin | 2.81 (1.69 to 4.27) | bigger | 1 of 7, 1 without a U | 4.46 (the largest) | 0.000871 (0.000601 to 0.00119) | 8 of 8 (68% to 100%) |
| 220 (8) | lift | S0 | 41.1 (26.1 to 107) | bigger | 0 of 7, 1 without a U | 133 (the largest) | 0.00101 (0.000351 to 0.00147) | 0 of 8 (0% to 32%) |
| 220 (8) | lift | S0-thin | 1.13 (0.914 to 4.55) | bigger | 3 of 7, 1 without a U | 8.47 (the largest) | 0.00101 (0.000351 to 0.00147) | 8 of 8 (68% to 100%) |
| 240 (8) | lift | S0 | 58 (29.6 to 101) | bigger | 0 of 8 | 118 (the largest) | 0.000977 (0.000518 to 0.00165) | 0 of 8 (0% to 32%) |
| 240 (8) | lift | S0-thin | 3.01 (0.851 to 6.9) | bigger | 2 of 8 | 8.12 (the largest) | 0.000977 (0.000518 to 0.00165) | 8 of 8 (68% to 100%) |
| 250 (8) | lift | S0 | 65.1 (37.2 to 150) | bigger | 0 of 7, 1 without a U | 162 (the largest) | 0.000863 (0.000364 to 0.00143) | 0 of 8 (0% to 32%) |
| 250 (8) | lift | S0-thin | 2.61 (2.33 to 7.42) | bigger | 0 of 7, 1 without a U | 14.7 (the largest) | 0.000863 (0.000364 to 0.00143) | 8 of 8 (68% to 100%) |
| unflagged (22) | lift | S0 | 40 (29.7 to 52.7) | bigger | 0 of 22 | 131 (65.1 to 162) | 0.00112 (0.000787 to 0.0014) | 0 of 22 (0% to 15%) |
| unflagged (22) | lift | S0-thin | 2.43 (1.49 to 3.51) | bigger | 5 of 22 | 7.39 (4.27 to 8.47) | 0.00112 (0.000787 to 0.0014) | 22 of 22 (85% to 100%) |
| all (32) | drag | S0 | 0.695 (0.61 to 0.88) | not bigger | 24 of 32 | 1.53 (1.03 to 2.59) | 1.05% (0.677% to 1.51%) | 31 of 32 (84% to 99%) |
| all (32) | drag | S0-thin | 0.442 (0.179 to 0.693) | not bigger | 25 of 32 | 1.35 (1.07 to 1.76) | 1.05% (0.677% to 1.51%) | 31 of 32 (84% to 99%) |
| 210 (8) | drag | S0 | 0.514 (0.15 to 1.41) | not bigger | 6 of 8 | 2.59 (the largest) | 1.03% (0.496% to 2.47%) | 8 of 8 (68% to 100%) |
| 210 (8) | drag | S0-thin | 0.692 (0.594 to 1.07) | not bigger | 6 of 8 | 1.1 (the largest) | 1.03% (0.496% to 2.47%) | 7 of 8 (53% to 98%) |
| 220 (8) | drag | S0 | 0.78 (0.529 to 0.88) | not bigger | 8 of 8 | 0.964 (the largest) | 1.16% (0.487% to 1.97%) | 8 of 8 (68% to 100%) |
| 220 (8) | drag | S0-thin | 0.398 (0.371 to 1.23) | not bigger | 6 of 8 | 1.76 (the largest) | 1.16% (0.487% to 1.97%) | 8 of 8 (68% to 100%) |
| 240 (8) | drag | S0 | 0.781 (0.582 to 1.15) | not bigger | 5 of 8 | 1.43 (the largest) | 1.12% (0.381% to 2.81%) | 8 of 8 (68% to 100%) |
| 240 (8) | drag | S0-thin | 0.161 (0.105 to 1.17) | not bigger | 6 of 8 | 1.49 (the largest) | 1.12% (0.381% to 2.81%) | 8 of 8 (68% to 100%) |
| 250 (8) | drag | S0 | 0.857 (0.61 to 1.02) | not bigger | 5 of 8 | 1.64 (the largest) | 0.976% (0.495% to 2.46%) | 7 of 8 (53% to 98%) |
| 250 (8) | drag | S0-thin | 0.148 (0.0544 to 0.975) | not bigger | 7 of 8 | 1.08 (the largest) | 0.976% (0.495% to 2.46%) | 8 of 8 (68% to 100%) |
| unflagged (22) | drag | S0 | 0.695 (0.596 to 0.88) | not bigger | 18 of 22 | 1.14 (0.964 to 1.64) | 1.47% (1.14% to 2.47%) | 21 of 22 (78% to 99%) |
| unflagged (22) | drag | S0-thin | 0.374 (0.148 to 0.583) | not bigger | 18 of 22 | 1.47 (0.706 to 1.76) | 1.47% (1.14% to 2.47%) | 21 of 22 (78% to 99%) |

## The comparison

| Cases | Quantity | Mean \|E\|, S0 (95% interval) | Mean \|E\|, S0-thin (95% interval) | S0-thin's less S0's (95% interval) | S0-thin |
|---|---|--:|--:|--:|---|
| all (32) | lift | 0.0444 (0.0406 to 0.0479) | 0.00251 (0.00199 to 0.00307) | -0.0419 (-0.0454 to -0.0381) | better |
| 210 (8) | lift | 0.0293 (0.0287 to 0.0297) | 0.00266 (0.00127 to 0.00434) | -0.0266 (-0.0283 to -0.0247) | better |
| 220 (8) | lift | 0.0403 (0.0391 to 0.0415) | 0.00158 (0.000815 to 0.00247) | -0.0387 (-0.0402 to -0.037) | better |
| 240 (8) | lift | 0.0526 (0.0508 to 0.0545) | 0.00266 (0.00197 to 0.00345) | -0.05 (-0.0516 to -0.0484) | better |
| 250 (8) | lift | 0.0553 (0.0532 to 0.057) | 0.00312 (0.00241 to 0.0039) | -0.0521 (-0.0543 to -0.0498) | better |
| unflagged (22) | lift | 0.0458 (0.0416 to 0.0497) | 0.00271 (0.00213 to 0.0034) | -0.043 (-0.0471 to -0.0386) | better |
| all (32) | drag | 0.0001 (7.45e-05 to 0.000126) | 6.39e-05 (4.25e-05 to 9.24e-05) | -3.61e-05 (-7.04e-05 to 3.67e-06) | no difference shown |
| 210 (8) | drag | 5.82e-05 (3.16e-05 to 9.04e-05) | 0.000114 (4.77e-05 to 0.000204) | 5.6e-05 (-1.08e-05 to 0.000158) | no difference shown |
| 220 (8) | drag | 0.000103 (5.56e-05 to 0.000153) | 7.12e-05 (4.19e-05 to 0.000104) | -3.15e-05 (-6.08e-05 to 2.24e-06) | no difference shown |
| 240 (8) | drag | 0.000124 (6.9e-05 to 0.000181) | 3.78e-05 (2.04e-05 to 5.62e-05) | -8.61e-05 (-0.000131 to -3.77e-05) | better |
| 250 (8) | drag | 0.000115 (6.17e-05 to 0.000174) | 3.26e-05 (1.63e-05 to 5.13e-05) | -8.28e-05 (-0.000151 to -1.46e-05) | better |
| unflagged (22) | drag | 0.000127 (9.68e-05 to 0.000158) | 7.59e-05 (4.62e-05 to 0.000116) | -5.16e-05 (-9.76e-05 to 5.27e-06) | no difference shown |

## The gate and the coverage

| Cases | Quantity | Model | Flagged by its gate | Failing, of the flagged | Failing, of the passed | Within 1.96σ (95% interval) |
|---|---|---|--:|--:|--:|--:|
| all (32) | lift | S0 | 17 | 17 | 15 | 0 of 32 (0% to 11%) |
| all (32) | lift | S0-thin | 25 | 0 | 0 | 17 of 32 (36% to 69%) |
| 210 (8) | lift | S0 | 8 | 8 | 0 | 0 of 8 (0% to 32%) |
| 210 (8) | lift | S0-thin | 8 | 0 | 0 | 5 of 8 (31% to 86%) |
| 220 (8) | lift | S0 | 8 | 8 | 0 | 0 of 8 (0% to 32%) |
| 220 (8) | lift | S0-thin | 8 | 0 | 0 | 7 of 8 (53% to 98%) |
| 240 (8) | lift | S0 | 1 | 1 | 7 | 0 of 8 (0% to 32%) |
| 240 (8) | lift | S0-thin | 6 | 0 | 0 | 3 of 8 (14% to 69%) |
| 250 (8) | lift | S0 | 0 | 0 | 8 | 0 of 8 (0% to 32%) |
| 250 (8) | lift | S0-thin | 3 | 0 | 0 | 2 of 8 (7% to 59%) |
| unflagged (22) | lift | S0 | 10 | 10 | 12 | 0 of 22 (0% to 15%) |
| unflagged (22) | lift | S0-thin | 18 | 0 | 0 | 10 of 22 (27% to 65%) |
| all (32) | drag | S0 | 17 | 0 | 1 | 15 of 32 (31% to 64%) |
| all (32) | drag | S0-thin | 8 | 1 | 0 | 21 of 32 (48% to 80%) |
| 210 (8) | drag | S0 | 8 | 0 | 0 | 8 of 8 (68% to 100%) |
| 210 (8) | drag | S0-thin | 3 | 1 | 0 | 4 of 8 (22% to 78%) |
| 220 (8) | drag | S0 | 8 | 0 | 0 | 5 of 8 (31% to 86%) |
| 220 (8) | drag | S0-thin | 4 | 0 | 0 | 5 of 8 (31% to 86%) |
| 240 (8) | drag | S0 | 1 | 0 | 0 | 2 of 8 (7% to 59%) |
| 240 (8) | drag | S0-thin | 1 | 0 | 0 | 6 of 8 (41% to 93%) |
| 250 (8) | drag | S0 | 0 | 0 | 1 | 0 of 8 (0% to 32%) |
| 250 (8) | drag | S0-thin | 0 | 0 | 0 | 6 of 8 (41% to 93%) |
| unflagged (22) | drag | S0 | 10 | 0 | 1 | 8 of 22 (20% to 57%) |
| unflagged (22) | drag | S0-thin | 7 | 1 | 0 | 12 of 22 (35% to 73%) |

## The moment

| Cases | Model | Median \|E\| (95% interval) | Median \|E\|/U_num (95% interval) |
|---|---|--:|--:|
| all (32) | S0 | 0.0155 (0.0126 to 0.0183) | 237 (21.8 to 372), 12 without a U_num |
| all (32) | S0-thin | 0.0031 (0.00267 to 0.00348) | 44 (4.03 to 78.6), 12 without a U_num |
| 210 (8) | S0 | 0.00828 (0.00793 to 0.00886) | 170 (4.48 to 2,307), 4 without a U_num |
| 210 (8) | S0-thin | 0.00173 (0.00139 to 0.00231) | 32.6 (0.307 to 564), 4 without a U_num |
| 220 (8) | S0 | 0.0128 (0.0125 to 0.0132) | 359 (10 to 772), 3 without a U_num |
| 220 (8) | S0-thin | 0.00279 (0.00256 to 0.0031) | 72.3 (1.68 to 196), 3 without a U_num |
| 240 (8) | S0 | 0.018 (0.0178 to 0.0186) | 218 (10.8 to 386), 1 without a U_num |
| 240 (8) | S0-thin | 0.00371 (0.0035 to 0.00387) | 44.3 (2.32 to 84.9), 1 without a U_num |
| 250 (8) | S0 | 0.0193 (0.019 to 0.0199) | 51.7 (7.86 to 975), 4 without a U_num |
| 250 (8) | S0-thin | 0.00336 (0.00311 to 0.00366) | 9.83 (1.53 to 159), 4 without a U_num |
| unflagged (22) | S0 | 0.0177 (0.013 to 0.0185) | 178 (10 to 386), 8 without a U_num |
| unflagged (22) | S0-thin | 0.00319 (0.00267 to 0.0035) | 29.7 (1.92 to 84.9), 8 without a U_num |
