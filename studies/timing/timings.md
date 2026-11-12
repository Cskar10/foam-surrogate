# Timing study

Written by `generate.py summary` from the committed runs and `throughput.json`.

## The stop rule on the five cases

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

## What the runs cost

Core-seconds of each level at its cap (one core per run), and the number of solver runs that were active at the same time, from the committed run records.

| Case | Coarse | Medium | Fine | Case | Runs at once |
|---|---|---|---|---|---|
| t08-am4-re2 | 500 | 820 | 2,194 | 3,515 | 9.5-10.0 |
| 2412-a4-re3 | 492 | 919 | 1,789 | 3,200 | 9.5-10.0 |
| 4412-a10-re6 | 461 | 912 | 1,962 | 3,336 | 9.5-10.0 |
| 6218-a8-re4 | 168 | 259 | 564 | 991 | 1.0-1.0 |
| 6610-a10-re2 | 466 | 872 | 1,957 | 3,295 | 9.5-10.0 |

## Throughput

Seconds per iteration with K copies of one level running at once (mean over the copies), what a case costs at the caps, and how many cases the laptop finishes per hour and in 60 hours. Test is the order the tests ran in.

| K | Test | Coarse | Medium | Fine | Seconds per case | Cases per hour | Cases in 60 h |
|---|---|---|---|---|---|---|---|
| 4 | 1 | 0.061 | 0.146 | 0.372 | 1,798 | 8.01 | 480 |
| 6 | 6 | 0.075 | 0.196 | 0.526 | 2,469 | 8.75 | 525 |
| 8 | 7 | 0.092 | 0.243 | 0.664 | 3,088 | 9.33 | 560 |
| 10 | 2 | 0.115 | 0.299 | 0.769 | 3,665 | 9.82 | 589 |
| 10 | 5 | 0.115 | 0.303 | 0.772 | 3,684 | 9.77 | 586 |
| 12 | 8 | 0.127 | 0.329 | 0.850 | 4,045 | 10.68 | 641 |
| 12 | 9 | 0.126 | 0.330 | 0.854 | 4,058 | 10.65 | 639 |
| 16 | 3 | 0.220 | 0.555 | 1.421 | 6,810 | 8.46 | 508 |
| 20 | 4 | 0.243 | 0.587 | 1.655 | 7,698 | 9.35 | 561 |

## Dataset size

A case costs 3,336 core-seconds at its caps with about 10 runs at once: the mean of the 4 cases run for their full length on 10 November. The throughput test puts a case +10.3% dearer at 12 at once than at 10, so at 12 it is taken to cost 3,678. At 12 at once the laptop finishes 11.74 cases an hour. In 60 hours, less a margin of 10%: 640 cases (rounded down to tens), against a target of 790, which would need 74 hours.

**N = 640**: training 350, validation 50, test 150, out of distribution 90.

At the throughput test's cost for 12 at once (4,051 core-seconds a case, 10.66 cases an hour), the same budget holds 580.
