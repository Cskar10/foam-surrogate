# Every number of questions 1 to 4

Written by `table.py` from `results.json`, which `judge.py` worked out from the committed
predictions as [prereg.md](../../prereg.md) sets out, and from the gates' files
(`gate.json` and `gate-S2.json`). Nothing here is worked out anew.

- Each number over cases is given twice: over all of a set's cases, and over its
  unflagged ones, whose lift and drag settled on every grid and have a U_num. Where a
  number decides an answer, the answer over all the cases is the headline. Beside each
  number are the cases it takes, and those left out for want of what it needs (a U, a
  φ_ext).
- A share is its count of the cases it counts, with its Wilson 95% interval in per
  cent. A median, a percentile, a mean, a difference or an AUROC has its bootstrap 95%
  interval in brackets. The intervals are nominal (prereg.md, "How the intervals are
  worked out").
- Each number has three significant figures, or as many more as show which side of 1 a
  ratio of |E| to U or a rank correlation lies on, of 0.5 an AUROC, or of its nearest
  whole number a break-even; from 1,000 up, the whole number, except a break-even.
- In question 4 a verified L/D and the ends of its band have three
  significant figures, or all as many more as show, as written, which side of
  each end the L/D lies on, or that it meets it; a verified drag's U is in Cd.
- Lift is in Cl and drag in Cd, and drag's U in per cent of the fine grid's value.
- The test set lies within the ranges the cases were drawn from, though one of its cases
  (test-049) has a camber just below the training set's least. The thick, high-alpha and
  230xx sets each take one input out of those ranges; the 230xx sections have a camber
  line not trained on, and the scalar surrogates see them out of range in p as well
  (prereg.md, "The data").
- Not in `results.json` yet: question 4's re-runs.

## Question 1: is the surrogate's error bigger than the CFD's?

E is the prediction less the fine grid's value, and U the case's error bar. The error is
bigger than the CFD's where the median of |E|/U exceeds 1. The tolerance is
0.01 in lift and 2% of the fine grid's value in drag. Closer to φ_ext: the cases
whose prediction is nearer to φ_ext than the fine grid's value is, of those with a φ_ext.
Beside the median is the 95th percentile of |E|/U, or its maximum where fewer than
20 cases have a U: the 95th percentile is not the largest |E|/U.

| Surrogate | Quantity | Set | Cases | Within the tolerance | Within U | Median \|E\|/U (95% interval) | 95th percentile or maximum of \|E\|/U | U's median | Closer to φ_ext than the fine grid | Left out | Error bigger than the CFD's? |
|---|---|---|---|--:|--:|--:|--:|--:|--:|---|---|
| S0 (Gaussian process) | lift | test | all, 150 | 150 of 150 (97.5% to 100%) | 134 of 148 (84.7% to 94.3%) | 0.0701 (0.0458 to 0.0955) | 95th percentile, 4.28 (0.987 to 11) | 0.00112 (0.000993 to 0.00125) | 68 of 147 (38.4% to 54.3%) | 2 without U, 3 without φ_ext | not bigger |
| S0 (Gaussian process) | lift | test | unflagged, 100 | 100 of 100 (96.3% to 100%) | 99 of 100 (94.6% to 99.8%) | 0.0379 (0.0278 to 0.0508) | 95th percentile, 0.356 (0.233 to 0.637) | 0.00136 (0.00119 to 0.00147) | 53 of 100 (43.3% to 62.5%) | none | not bigger |
| S0 (Gaussian process) | lift | thick | all, 30 | 29 of 30 (83.3% to 99.4%) | 9 of 26 (19.4% to 53.8%) | 1.95 (0.955 to 4.46) | 95th percentile, 19.5 (5.65 to 59) | 0.001 (0.000756 to 0.00116) | 6 of 19 (15.4% to 54%) | 4 without U, 11 without φ_ext | bigger |
| S0 (Gaussian process) | lift | thick | unflagged, 11 | 11 of 11 (74.1% to 100%) | 8 of 11 (43.4% to 90.3%) | 0.607 (0.318 to 1.37) | maximum, 2.92 | 0.00153 (0.00109 to 0.00174) | 5 of 8 (30.6% to 86.3%) | 3 without φ_ext | not bigger |
| S0 (Gaussian process) | lift | high-alpha | all, 30 | 27 of 30 (74.4% to 96.5%) | 23 of 30 (59.1% to 88.2%) | 0.436 (0.128 to 0.748) | 95th percentile, 3.53 (1.29 to 5.24) | 0.00245 (0.0024 to 0.00285) | 12 of 30 (24.6% to 57.7%) | none | not bigger |
| S0 (Gaussian process) | lift | high-alpha | unflagged, 30 | 27 of 30 (74.4% to 96.5%) | 23 of 30 (59.1% to 88.2%) | 0.436 (0.128 to 0.748) | 95th percentile, 3.53 (1.29 to 5.24) | 0.00245 (0.0024 to 0.00285) | 12 of 30 (24.6% to 57.7%) | none | not bigger |
| S0 (Gaussian process) | lift | 230xx | all, 30 | 0 of 30 (0% to 11.4%) | 0 of 28 (0% to 12.1%) | 50.1 (39 to 95.3) | 95th percentile, 320 (145 to 413) | 0.000966 (0.000541 to 0.00123) | 0 of 28 (0% to 12.1%) | 2 without U, 2 without φ_ext | bigger |
| S0 (Gaussian process) | lift | 230xx | unflagged, 19 | 0 of 19 (0% to 16.8%) | 0 of 19 (0% to 16.8%) | 39.5 (36.4 to 53.4) | maximum, 146 | 0.00122 (0.000942 to 0.00132) | 0 of 19 (0% to 16.8%) | none | bigger |
| S0 (Gaussian process) | drag | test | all, 150 | 150 of 150 (97.5% to 100%) | 146 of 150 (93.3% to 99%) | 0.0243 (0.0153 to 0.0295) | 95th percentile, 0.612 (0.33 to 1.13) | 1.1% (0.855% to 1.53%) | 75 of 150 (42.1% to 57.9%) | none | not bigger |
| S0 (Gaussian process) | drag | test | unflagged, 100 | 100 of 100 (96.3% to 100%) | 100 of 100 (96.3% to 100%) | 0.0112 (0.00838 to 0.0152) | 95th percentile, 0.107 (0.0479 to 0.169) | 1.86% (1.59% to 2.11%) | 50 of 100 (40.4% to 59.6%) | none | not bigger |
| S0 (Gaussian process) | drag | thick | all, 30 | 29 of 30 (83.3% to 99.4%) | 26 of 30 (70.3% to 94.7%) | 0.259 (0.0689 to 0.474) | 95th percentile, 2 (0.872 to 8.2) | 0.761% (0.577% to 1.19%) | 11 of 30 (21.9% to 54.5%) | none | not bigger |
| S0 (Gaussian process) | drag | thick | unflagged, 11 | 11 of 11 (74.1% to 100%) | 11 of 11 (74.1% to 100%) | 0.0788 (0.0373 to 0.457) | maximum, 0.888 | 1.25% (0.59% to 1.82%) | 5 of 11 (21.3% to 72%) | none | not bigger |
| S0 (Gaussian process) | drag | high-alpha | all, 30 | 24 of 30 (62.7% to 90.5%) | 27 of 30 (74.4% to 96.5%) | 0.0962 (0.069 to 0.19) | 95th percentile, 1.79 (0.414 to 2.55) | 3.52% (3.25% to 3.68%) | 15 of 30 (33.2% to 66.8%) | none | not bigger |
| S0 (Gaussian process) | drag | high-alpha | unflagged, 30 | 24 of 30 (62.7% to 90.5%) | 27 of 30 (74.4% to 96.5%) | 0.0962 (0.069 to 0.19) | 95th percentile, 1.79 (0.414 to 2.55) | 3.52% (3.25% to 3.68%) | 15 of 30 (33.2% to 66.8%) | none | not bigger |
| S0 (Gaussian process) | drag | 230xx | all, 30 | 29 of 30 (83.3% to 99.4%) | 24 of 30 (62.7% to 90.5%) | 0.562 (0.505 to 0.77) | 95th percentile, 1.36 (1.01 to 2.12) | 1.03% (0.538% to 1.73%) | 3 of 30 (3.46% to 25.6%) | none | not bigger |
| S0 (Gaussian process) | drag | 230xx | unflagged, 19 | 18 of 19 (75.4% to 99.1%) | 18 of 19 (75.4% to 99.1%) | 0.529 (0.497 to 0.701) | maximum, 1.36 | 1.82% (1.3% to 2.55%) | 1 of 19 (0.935% to 24.6%) | none | not bigger |
| S1 (MLP ensemble) | lift | test | all, 150 | 150 of 150 (97.5% to 100%) | 100 of 148 (59.7% to 74.6%) | 0.471 (0.389 to 0.687) | 95th percentile, 7.73 (5.26 to 12) | 0.00112 (0.000993 to 0.00125) | 61 of 147 (33.8% to 49.6%) | 2 without U, 3 without φ_ext | not bigger |
| S1 (MLP ensemble) | lift | test | unflagged, 100 | 100 of 100 (96.3% to 100%) | 83 of 100 (74.5% to 89.1%) | 0.345 (0.294 to 0.447) | 95th percentile, 2.03 (1.43 to 2.5) | 0.00136 (0.00119 to 0.00147) | 47 of 100 (37.5% to 56.7%) | none | not bigger |
| S1 (MLP ensemble) | lift | thick | all, 30 | 25 of 30 (66.4% to 92.7%) | 4 of 26 (6.15% to 33.5%) | 3.17 (1.23 to 8.94) | 95th percentile, 31.7 (11 to 71.7) | 0.001 (0.000756 to 0.00116) | 4 of 19 (8.51% to 43.3%) | 4 without U, 11 without φ_ext | bigger |
| S1 (MLP ensemble) | lift | thick | unflagged, 11 | 10 of 11 (62.3% to 98.4%) | 3 of 11 (9.75% to 56.6%) | 1.11 (0.856 to 2.58) | maximum, 9.44 | 0.00153 (0.00109 to 0.00174) | 3 of 8 (13.7% to 69.4%) | 3 without φ_ext | bigger |
| S1 (MLP ensemble) | lift | high-alpha | all, 30 | 27 of 30 (74.4% to 96.5%) | 14 of 30 (30.2% to 63.9%) | 1.08 (0.784 to 1.57) | 95th percentile, 4.84 (2.28 to 6.93) | 0.00245 (0.0024 to 0.00285) | 5 of 30 (7.34% to 33.6%) | none | bigger |
| S1 (MLP ensemble) | lift | high-alpha | unflagged, 30 | 27 of 30 (74.4% to 96.5%) | 14 of 30 (30.2% to 63.9%) | 1.08 (0.784 to 1.57) | 95th percentile, 4.84 (2.28 to 6.93) | 0.00245 (0.0024 to 0.00285) | 5 of 30 (7.34% to 33.6%) | none | bigger |
| S1 (MLP ensemble) | lift | 230xx | all, 30 | 0 of 30 (0% to 11.4%) | 0 of 28 (0% to 12.1%) | 52.1 (40.4 to 95.3) | 95th percentile, 323 (149 to 418) | 0.000966 (0.000541 to 0.00123) | 0 of 28 (0% to 12.1%) | 2 without U, 2 without φ_ext | bigger |
| S1 (MLP ensemble) | lift | 230xx | unflagged, 19 | 0 of 19 (0% to 16.8%) | 0 of 19 (0% to 16.8%) | 40.5 (36.4 to 56.6) | maximum, 150 | 0.00122 (0.000942 to 0.00132) | 0 of 19 (0% to 16.8%) | none | bigger |
| S1 (MLP ensemble) | drag | test | all, 150 | 150 of 150 (97.5% to 100%) | 149 of 150 (96.3% to 99.9%) | 0.0655 (0.0477 to 0.079) | 95th percentile, 0.53 (0.426 to 0.712) | 1.1% (0.855% to 1.53%) | 60 of 150 (32.5% to 48%) | none | not bigger |
| S1 (MLP ensemble) | drag | test | unflagged, 100 | 100 of 100 (96.3% to 100%) | 100 of 100 (96.3% to 100%) | 0.0365 (0.0312 to 0.0498) | 95th percentile, 0.281 (0.156 to 0.348) | 1.86% (1.59% to 2.11%) | 42 of 100 (32.8% to 51.8%) | none | not bigger |
| S1 (MLP ensemble) | drag | thick | all, 30 | 29 of 30 (83.3% to 99.4%) | 27 of 30 (74.4% to 96.5%) | 0.199 (0.124 to 0.261) | 95th percentile, 1.38 (0.663 to 5.48) | 0.761% (0.577% to 1.19%) | 11 of 30 (21.9% to 54.5%) | none | not bigger |
| S1 (MLP ensemble) | drag | thick | unflagged, 11 | 11 of 11 (74.1% to 100%) | 11 of 11 (74.1% to 100%) | 0.238 (0.109 to 0.336) | maximum, 0.717 | 1.25% (0.59% to 1.82%) | 6 of 11 (28% to 78.7%) | none | not bigger |
| S1 (MLP ensemble) | drag | high-alpha | all, 30 | 24 of 30 (62.7% to 90.5%) | 26 of 30 (70.3% to 94.7%) | 0.172 (0.047 to 0.366) | 95th percentile, 2.41 (0.554 to 2.55) | 3.52% (3.25% to 3.68%) | 20 of 30 (48.8% to 80.8%) | none | not bigger |
| S1 (MLP ensemble) | drag | high-alpha | unflagged, 30 | 24 of 30 (62.7% to 90.5%) | 26 of 30 (70.3% to 94.7%) | 0.172 (0.047 to 0.366) | 95th percentile, 2.41 (0.554 to 2.55) | 3.52% (3.25% to 3.68%) | 20 of 30 (48.8% to 80.8%) | none | not bigger |
| S1 (MLP ensemble) | drag | 230xx | all, 30 | 29 of 30 (83.3% to 99.4%) | 24 of 30 (62.7% to 90.5%) | 0.612 (0.55 to 0.816) | 95th percentile, 2.82 (1.17 to 3.82) | 1.03% (0.538% to 1.73%) | 1 of 30 (0.591% to 16.7%) | none | not bigger |
| S1 (MLP ensemble) | drag | 230xx | unflagged, 19 | 18 of 19 (75.4% to 99.1%) | 18 of 19 (75.4% to 99.1%) | 0.577 (0.517 to 0.63) | maximum, 1.42 | 1.82% (1.3% to 2.55%) | 0 of 19 (0% to 16.8%) | none | not bigger |
| S2 (Transolver ensemble) | lift | test | all, 150 | 150 of 150 (97.5% to 100%) | 58 of 148 (31.7% to 47.2%) | 1.36 (1.13 to 1.77) | 95th percentile, 30.8 (8.69 to 44.2) | 0.00112 (0.000993 to 0.00125) | 46 of 147 (24.4% to 39.2%) | 2 without U, 3 without φ_ext | bigger |
| S2 (Transolver ensemble) | lift | test | unflagged, 100 | 100 of 100 (96.3% to 100%) | 44 of 100 (34.7% to 53.8%) | 1.16 (0.97 to 1.49) | 95th percentile, 4.52 (2.94 to 7.28) | 0.00136 (0.00119 to 0.00147) | 39 of 100 (30% to 48.8%) | none | bigger |
| S2 (Transolver ensemble) | lift | thick | all, 30 | 16 of 30 (36.1% to 69.8%) | 2 of 26 (2.14% to 24.1%) | 7.3 (4.2 to 13.7) | 95th percentile, 106 (31.5 to 124) | 0.001 (0.000756 to 0.00116) | 2 of 19 (2.94% to 31.4%) | 4 without U, 11 without φ_ext | bigger |
| S2 (Transolver ensemble) | lift | thick | unflagged, 11 | 5 of 11 (21.3% to 72%) | 1 of 11 (1.62% to 37.7%) | 4.56 (3.19 to 10.2) | maximum, 13.6 | 0.00153 (0.00109 to 0.00174) | 1 of 8 (2.24% to 47.1%) | 3 without φ_ext | bigger |
| S2 (Transolver ensemble) | lift | high-alpha | all, 30 | 6 of 30 (9.51% to 37.3%) | 2 of 30 (1.85% to 21.3%) | 15.2 (9.13 to 23) | 95th percentile, 46.4 (27.4 to 51) | 0.00245 (0.0024 to 0.00285) | 1 of 30 (0.591% to 16.7%) | none | bigger |
| S2 (Transolver ensemble) | lift | high-alpha | unflagged, 30 | 6 of 30 (9.51% to 37.3%) | 2 of 30 (1.85% to 21.3%) | 15.2 (9.13 to 23) | 95th percentile, 46.4 (27.4 to 51) | 0.00245 (0.0024 to 0.00285) | 1 of 30 (0.591% to 16.7%) | none | bigger |
| S2 (Transolver ensemble) | lift | 230xx | all, 30 | 15 of 30 (33.2% to 66.8%) | 0 of 28 (0% to 12.1%) | 11.5 (7.77 to 16.4) | 95th percentile, 55.2 (24.9 to 82.6) | 0.000966 (0.000541 to 0.00123) | 0 of 28 (0% to 12.1%) | 2 without U, 2 without φ_ext | bigger |
| S2 (Transolver ensemble) | lift | 230xx | unflagged, 19 | 8 of 19 (23.1% to 63.7%) | 0 of 19 (0% to 16.8%) | 7.99 (6.68 to 12.6) | maximum, 26.6 | 0.00122 (0.000942 to 0.00132) | 0 of 19 (0% to 16.8%) | none | bigger |
| S2 (Transolver ensemble) | drag | test | all, 150 | 51 of 150 (26.9% to 41.9%) | 30 of 150 (14.4% to 27.1%) | 2.5 (2.13 to 2.99) | 95th percentile, 10.7 (7.85 to 14.9) | 1.1% (0.855% to 1.53%) | 22 of 150 (9.89% to 21.2%) | none | bigger |
| S2 (Transolver ensemble) | drag | test | unflagged, 100 | 30 of 100 (21.9% to 39.6%) | 24 of 100 (16.7% to 33.2%) | 2.27 (1.44 to 2.53) | 95th percentile, 5.57 (4.75 to 6.35) | 1.86% (1.59% to 2.11%) | 19 of 100 (12.5% to 27.8%) | none | bigger |
| S2 (Transolver ensemble) | drag | thick | all, 30 | 1 of 30 (0.591% to 16.7%) | 0 of 30 (0% to 11.4%) | 14.7 (7.84 to 32.5) | 95th percentile, 74 (53.5 to 87.6) | 0.761% (0.577% to 1.19%) | 0 of 30 (0% to 11.4%) | none | bigger |
| S2 (Transolver ensemble) | drag | thick | unflagged, 11 | 1 of 11 (1.62% to 37.7%) | 0 of 11 (0% to 25.9%) | 11.4 (4.72 to 34.6) | maximum, 63 | 1.25% (0.59% to 1.82%) | 0 of 11 (0% to 25.9%) | none | bigger |
| S2 (Transolver ensemble) | drag | high-alpha | all, 30 | 1 of 30 (0.591% to 16.7%) | 3 of 30 (3.46% to 25.6%) | 5.01 (3.89 to 8.05) | 95th percentile, 44.1 (15.9 to 97.8) | 3.52% (3.25% to 3.68%) | 4 of 30 (5.31% to 29.7%) | none | bigger |
| S2 (Transolver ensemble) | drag | high-alpha | unflagged, 30 | 1 of 30 (0.591% to 16.7%) | 3 of 30 (3.46% to 25.6%) | 5.01 (3.89 to 8.05) | 95th percentile, 44.1 (15.9 to 97.8) | 3.52% (3.25% to 3.68%) | 4 of 30 (5.31% to 29.7%) | none | bigger |
| S2 (Transolver ensemble) | drag | 230xx | all, 30 | 3 of 30 (3.46% to 25.6%) | 2 of 30 (1.85% to 21.3%) | 13.7 (8.48 to 20.5) | 95th percentile, 78.4 (39.6 to 147) | 1.03% (0.538% to 1.73%) | 1 of 30 (0.591% to 16.7%) | none | bigger |
| S2 (Transolver ensemble) | drag | 230xx | unflagged, 19 | 1 of 19 (0.935% to 24.6%) | 1 of 19 (0.935% to 24.6%) | 9.26 (5.84 to 16.9) | maximum, 58.9 | 1.82% (1.3% to 2.55%) | 1 of 19 (0.935% to 24.6%) | none | bigger |

## Question 2: can it beat the CFD it learned from?

S0 and S1 trained again on the coarse grid's values, and on the medium grid's, each
against that grid's own error, both measured to φ_ext: e_S is the prediction less φ_ext,
and e_C the grid's value less φ_ext. The configuration they reuse (S0's kernel, S1's
point of its grid) was chosen with the fine grid's validation values, not the grid's
own; this is stated, not corrected. The answer is asked of the coarse-trained fits on
the test set: the surrogate beats the coarse CFD if the interval of mean |e_S| − mean
|e_C| lies below zero, is worse if it lies above, and otherwise no difference is shown.
Elsewhere the same numbers are given without an answer ("not asked").

### The answer

| Fit | Quantity | Trained on | Set | Cases | The surrogate closer | Mean \|e_S\| | Mean \|e_C\| | Mean \|e_S\| − mean \|e_C\| | Beats the CFD it learned from? |
|---|---|---|---|---|--:|--:|--:|--:|---|
| S0 (Gaussian process) | lift | coarse grid | test | all, 147 (3 left out) | 76 of 147 (43.7% to 59.6%) | 0.00306 (0.00276 to 0.00338) | 0.00305 (0.00275 to 0.00336) | 1.05e-05 (-1.06e-05 to 3.29e-05) | no difference shown |
| S0 (Gaussian process) | lift | coarse grid | test | unflagged, 100 | 51 of 100 (41.3% to 60.6%) | 0.00392 (0.0036 to 0.00424) | 0.00391 (0.00359 to 0.00423) | 1.41e-05 (-7.23e-06 to 3.55e-05) | no difference shown |
| S0 (Gaussian process) | lift | coarse grid | thick | all, 19 (11 left out) | 13 of 19 (46% to 84.6%) | 0.00286 (0.00198 to 0.0038) | 0.00284 (0.00232 to 0.00336) | 2.04e-05 (-0.000861 to 0.000973) | not asked |
| S0 (Gaussian process) | lift | coarse grid | thick | unflagged, 8 (3 left out) | 6 of 8 (40.9% to 92.9%) | 0.00313 (0.0023 to 0.00403) | 0.00355 (0.00288 to 0.00425) | -0.000416 (-0.000866 to 3.42e-05) | not asked |
| S0 (Gaussian process) | lift | coarse grid | high-alpha | all, 30 | 26 of 30 (70.3% to 94.7%) | 0.0065 (0.00584 to 0.00723) | 0.00856 (0.00805 to 0.00908) | -0.00205 (-0.00289 to -0.00127) | not asked |
| S0 (Gaussian process) | lift | coarse grid | high-alpha | unflagged, 30 | 26 of 30 (70.3% to 94.7%) | 0.0065 (0.00584 to 0.00723) | 0.00856 (0.00805 to 0.00908) | -0.00205 (-0.00289 to -0.00127) | not asked |
| S0 (Gaussian process) | lift | coarse grid | 230xx | all, 28 (2 left out) | 0 of 28 (0% to 12.1%) | 0.0463 (0.0448 to 0.0478) | 0.00265 (0.00202 to 0.00331) | 0.0437 (0.0416 to 0.0457) | not asked |
| S0 (Gaussian process) | lift | coarse grid | 230xx | unflagged, 19 | 0 of 19 (0% to 16.8%) | 0.0451 (0.0433 to 0.047) | 0.00344 (0.00276 to 0.0041) | 0.0416 (0.0393 to 0.0441) | not asked |
| S0 (Gaussian process) | lift | medium grid | test | all, 147 (3 left out) | 70 of 147 (39.7% to 55.7%) | 0.00167 (0.00151 to 0.00185) | 0.00162 (0.00146 to 0.0018) | 4.66e-05 (1.82e-06 to 0.000101) | not asked |
| S0 (Gaussian process) | lift | medium grid | test | unflagged, 100 | 48 of 100 (38.5% to 57.7%) | 0.00201 (0.00184 to 0.00221) | 0.00201 (0.00184 to 0.0022) | 2.76e-06 (-2.42e-05 to 2.99e-05) | not asked |
| S0 (Gaussian process) | lift | medium grid | thick | all, 19 (11 left out) | 10 of 19 (31.7% to 72.7%) | 0.00257 (0.00137 to 0.00412) | 0.00114 (0.000804 to 0.00147) | 0.00144 (0.000115 to 0.00312) | not asked |
| S0 (Gaussian process) | lift | medium grid | thick | unflagged, 8 (3 left out) | 7 of 8 (52.9% to 97.8%) | 0.00132 (0.000918 to 0.00176) | 0.00179 (0.00151 to 0.00208) | -0.000469 (-0.000683 to -0.00025) | not asked |
| S0 (Gaussian process) | lift | medium grid | high-alpha | all, 30 | 22 of 30 (55.6% to 85.8%) | 0.0041 (0.00261 to 0.00601) | 0.00385 (0.00358 to 0.00413) | 0.000247 (-0.00128 to 0.00219) | not asked |
| S0 (Gaussian process) | lift | medium grid | high-alpha | unflagged, 30 | 22 of 30 (55.6% to 85.8%) | 0.0041 (0.00261 to 0.00601) | 0.00385 (0.00358 to 0.00413) | 0.000247 (-0.00128 to 0.00219) | not asked |
| S0 (Gaussian process) | lift | medium grid | 230xx | all, 28 (2 left out) | 0 of 28 (0% to 12.1%) | 0.0472 (0.0461 to 0.0484) | 0.00139 (0.00108 to 0.00172) | 0.0458 (0.0444 to 0.0472) | not asked |
| S0 (Gaussian process) | lift | medium grid | 230xx | unflagged, 19 | 0 of 19 (0% to 16.8%) | 0.0465 (0.0451 to 0.048) | 0.00178 (0.00145 to 0.0021) | 0.0447 (0.0431 to 0.0465) | not asked |
| S0 (Gaussian process) | drag | coarse grid | test | all, 150 | 82 of 150 (46.7% to 62.4%) | 0.000584 (0.000507 to 0.000664) | 0.000584 (0.000507 to 0.000664) | 2.96e-07 (-1.16e-06 to 2.01e-06) | no difference shown |
| S0 (Gaussian process) | drag | coarse grid | test | unflagged, 100 | 50 of 100 (40.4% to 59.6%) | 0.000791 (0.000697 to 0.000888) | 0.000791 (0.000697 to 0.000887) | 2.39e-07 (-1.23e-06 to 1.75e-06) | no difference shown |
| S0 (Gaussian process) | drag | coarse grid | thick | all, 30 | 13 of 30 (27.4% to 60.8%) | 0.000462 (0.000361 to 0.000571) | 0.000468 (0.000361 to 0.000584) | -5.61e-06 (-2.56e-05 to 9.55e-06) | not asked |
| S0 (Gaussian process) | drag | coarse grid | thick | unflagged, 11 | 5 of 11 (21.3% to 72%) | 0.00061 (0.000423 to 0.0008) | 0.000604 (0.00041 to 0.0008) | 5.93e-06 (-6.54e-06 to 1.83e-05) | not asked |
| S0 (Gaussian process) | drag | coarse grid | high-alpha | all, 30 | 22 of 30 (55.6% to 85.8%) | 0.00193 (0.00174 to 0.0021) | 0.00222 (0.00206 to 0.00238) | -0.000289 (-0.000503 to -0.000124) | not asked |
| S0 (Gaussian process) | drag | coarse grid | high-alpha | unflagged, 30 | 22 of 30 (55.6% to 85.8%) | 0.00193 (0.00174 to 0.0021) | 0.00222 (0.00206 to 0.00238) | -0.000289 (-0.000503 to -0.000124) | not asked |
| S0 (Gaussian process) | drag | coarse grid | 230xx | all, 30 | 2 of 30 (1.85% to 21.3%) | 0.000604 (0.000433 to 0.000795) | 0.000515 (0.000363 to 0.000687) | 8.87e-05 (6.82e-05 to 0.00011) | not asked |
| S0 (Gaussian process) | drag | coarse grid | 230xx | unflagged, 19 | 1 of 19 (0.935% to 24.6%) | 0.000851 (0.000633 to 0.00107) | 0.000736 (0.000539 to 0.000937) | 0.000115 (9.04e-05 to 0.000139) | not asked |
| S0 (Gaussian process) | drag | medium grid | test | all, 150 | 84 of 150 (48% to 63.7%) | 0.000266 (0.000229 to 0.000305) | 0.000266 (0.000228 to 0.000304) | 4.64e-07 (-1.77e-06 to 3.11e-06) | not asked |
| S0 (Gaussian process) | drag | medium grid | test | unflagged, 100 | 55 of 100 (45.2% to 64.4%) | 0.000367 (0.000321 to 0.000413) | 0.000367 (0.000321 to 0.000414) | -2.52e-07 (-1.75e-06 to 1.39e-06) | not asked |
| S0 (Gaussian process) | drag | medium grid | thick | all, 30 | 18 of 30 (42.3% to 75.4%) | 0.000212 (0.000136 to 0.00032) | 0.000178 (0.000131 to 0.000229) | 3.43e-05 (-2.01e-05 to 0.000126) | not asked |
| S0 (Gaussian process) | drag | medium grid | thick | unflagged, 11 | 5 of 11 (21.3% to 72%) | 0.000245 (0.000159 to 0.000337) | 0.000247 (0.000155 to 0.000342) | -1.79e-06 (-2.1e-05 to 1.35e-05) | not asked |
| S0 (Gaussian process) | drag | medium grid | high-alpha | all, 30 | 21 of 30 (52.1% to 83.3%) | 0.000883 (0.000795 to 0.000968) | 0.00106 (0.000979 to 0.00114) | -0.000174 (-0.000264 to -9.32e-05) | not asked |
| S0 (Gaussian process) | drag | medium grid | high-alpha | unflagged, 30 | 21 of 30 (52.1% to 83.3%) | 0.000883 (0.000795 to 0.000968) | 0.00106 (0.000979 to 0.00114) | -0.000174 (-0.000264 to -9.32e-05) | not asked |
| S0 (Gaussian process) | drag | medium grid | 230xx | all, 30 | 3 of 30 (3.46% to 25.6%) | 0.000321 (0.000226 to 0.000426) | 0.000233 (0.000158 to 0.000317) | 8.8e-05 (6.56e-05 to 0.000111) | not asked |
| S0 (Gaussian process) | drag | medium grid | 230xx | unflagged, 19 | 2 of 19 (2.94% to 31.4%) | 0.000458 (0.000337 to 0.00058) | 0.00034 (0.000244 to 0.000438) | 0.000117 (9.02e-05 to 0.000143) | not asked |
| S1 (MLP ensemble) | lift | coarse grid | test | all, 147 (3 left out) | 72 of 147 (41% to 57%) | 0.00315 (0.00282 to 0.0035) | 0.00305 (0.00275 to 0.00336) | 0.000103 (-5.93e-05 to 0.000275) | no difference shown |
| S1 (MLP ensemble) | lift | coarse grid | test | unflagged, 100 | 49 of 100 (39.4% to 58.7%) | 0.00401 (0.00364 to 0.00439) | 0.00391 (0.00359 to 0.00423) | 0.000103 (-8.69e-05 to 0.000315) | no difference shown |
| S1 (MLP ensemble) | lift | coarse grid | thick | all, 19 (11 left out) | 12 of 19 (41% to 80.9%) | 0.00391 (0.00245 to 0.00559) | 0.00284 (0.00232 to 0.00336) | 0.00107 (-0.000587 to 0.00297) | not asked |
| S1 (MLP ensemble) | lift | coarse grid | thick | unflagged, 8 (3 left out) | 7 of 8 (52.9% to 97.8%) | 0.00287 (0.00209 to 0.00366) | 0.00355 (0.00288 to 0.00425) | -0.00068 (-0.00128 to 0.000157) | not asked |
| S1 (MLP ensemble) | lift | coarse grid | high-alpha | all, 30 | 13 of 30 (27.4% to 60.8%) | 0.00882 (0.0076 to 0.0101) | 0.00856 (0.00805 to 0.00908) | 0.000266 (-0.000849 to 0.00139) | not asked |
| S1 (MLP ensemble) | lift | coarse grid | high-alpha | unflagged, 30 | 13 of 30 (27.4% to 60.8%) | 0.00882 (0.0076 to 0.0101) | 0.00856 (0.00805 to 0.00908) | 0.000266 (-0.000849 to 0.00139) | not asked |
| S1 (MLP ensemble) | lift | coarse grid | 230xx | all, 28 (2 left out) | 0 of 28 (0% to 12.1%) | 0.0478 (0.0461 to 0.0495) | 0.00265 (0.00202 to 0.00331) | 0.0452 (0.043 to 0.0474) | not asked |
| S1 (MLP ensemble) | lift | coarse grid | 230xx | unflagged, 19 | 0 of 19 (0% to 16.8%) | 0.0467 (0.0446 to 0.0489) | 0.00344 (0.00276 to 0.0041) | 0.0433 (0.0406 to 0.046) | not asked |
| S1 (MLP ensemble) | lift | medium grid | test | all, 147 (3 left out) | 14 of 147 (5.76% to 15.4%) | 0.00289 (0.00266 to 0.00312) | 0.00162 (0.00146 to 0.0018) | 0.00126 (0.00111 to 0.00142) | not asked |
| S1 (MLP ensemble) | lift | medium grid | test | unflagged, 100 | 7 of 100 (3.43% to 13.7%) | 0.00338 (0.00313 to 0.00363) | 0.00201 (0.00184 to 0.0022) | 0.00137 (0.0012 to 0.00155) | not asked |
| S1 (MLP ensemble) | lift | medium grid | thick | all, 19 (11 left out) | 3 of 19 (5.52% to 37.6%) | 0.00392 (0.00242 to 0.00572) | 0.00114 (0.000804 to 0.00147) | 0.00278 (0.00118 to 0.0047) | not asked |
| S1 (MLP ensemble) | lift | medium grid | thick | unflagged, 8 (3 left out) | 2 of 8 (7.15% to 59.1%) | 0.00256 (0.00184 to 0.00333) | 0.00179 (0.00151 to 0.00208) | 0.000763 (0.000159 to 0.0014) | not asked |
| S1 (MLP ensemble) | lift | medium grid | high-alpha | all, 30 | 4 of 30 (5.31% to 29.7%) | 0.00735 (0.00602 to 0.00874) | 0.00385 (0.00358 to 0.00413) | 0.0035 (0.00226 to 0.00485) | not asked |
| S1 (MLP ensemble) | lift | medium grid | high-alpha | unflagged, 30 | 4 of 30 (5.31% to 29.7%) | 0.00735 (0.00602 to 0.00874) | 0.00385 (0.00358 to 0.00413) | 0.0035 (0.00226 to 0.00485) | not asked |
| S1 (MLP ensemble) | lift | medium grid | 230xx | all, 28 (2 left out) | 0 of 28 (0% to 12.1%) | 0.047 (0.0456 to 0.0483) | 0.00139 (0.00108 to 0.00172) | 0.0456 (0.044 to 0.0471) | not asked |
| S1 (MLP ensemble) | lift | medium grid | 230xx | unflagged, 19 | 0 of 19 (0% to 16.8%) | 0.0463 (0.0447 to 0.048) | 0.00178 (0.00145 to 0.0021) | 0.0445 (0.0427 to 0.0465) | not asked |
| S1 (MLP ensemble) | drag | coarse grid | test | all, 150 | 72 of 150 (40.2% to 55.9%) | 0.000585 (0.000507 to 0.000664) | 0.000584 (0.000507 to 0.000664) | 5.77e-07 (-2.49e-06 to 3.61e-06) | no difference shown |
| S1 (MLP ensemble) | drag | coarse grid | test | unflagged, 100 | 51 of 100 (41.3% to 60.6%) | 0.00079 (0.000697 to 0.000887) | 0.000791 (0.000697 to 0.000887) | -4.25e-07 (-4.22e-06 to 3.34e-06) | no difference shown |
| S1 (MLP ensemble) | drag | coarse grid | thick | all, 30 | 16 of 30 (36.1% to 69.8%) | 0.000461 (0.000348 to 0.000584) | 0.000468 (0.000361 to 0.000584) | -6.97e-06 (-5.57e-05 to 3.1e-05) | not asked |
| S1 (MLP ensemble) | drag | coarse grid | thick | unflagged, 11 | 5 of 11 (21.3% to 72%) | 0.000629 (0.00043 to 0.000827) | 0.000604 (0.00041 to 0.0008) | 2.49e-05 (-1.78e-05 to 7.57e-05) | not asked |
| S1 (MLP ensemble) | drag | coarse grid | high-alpha | all, 30 | 25 of 30 (66.4% to 92.7%) | 0.00183 (0.00162 to 0.00202) | 0.00222 (0.00206 to 0.00238) | -0.00039 (-0.000638 to -0.000191) | not asked |
| S1 (MLP ensemble) | drag | coarse grid | high-alpha | unflagged, 30 | 25 of 30 (66.4% to 92.7%) | 0.00183 (0.00162 to 0.00202) | 0.00222 (0.00206 to 0.00238) | -0.00039 (-0.000638 to -0.000191) | not asked |
| S1 (MLP ensemble) | drag | coarse grid | 230xx | all, 30 | 0 of 30 (0% to 11.4%) | 0.000616 (0.000443 to 0.00081) | 0.000515 (0.000363 to 0.000687) | 0.0001 (7.93e-05 to 0.000124) | not asked |
| S1 (MLP ensemble) | drag | coarse grid | 230xx | unflagged, 19 | 0 of 19 (0% to 16.8%) | 0.000862 (0.000638 to 0.00109) | 0.000736 (0.000539 to 0.000937) | 0.000126 (9.72e-05 to 0.000157) | not asked |
| S1 (MLP ensemble) | drag | medium grid | test | all, 150 | 103 of 150 (60.9% to 75.5%) | 0.000259 (0.000222 to 0.000296) | 0.000266 (0.000228 to 0.000304) | -7.16e-06 (-1e-05 to -4.32e-06) | not asked |
| S1 (MLP ensemble) | drag | medium grid | test | unflagged, 100 | 75 of 100 (65.7% to 82.5%) | 0.000356 (0.000312 to 0.000402) | 0.000367 (0.000321 to 0.000414) | -1.04e-05 (-1.39e-05 to -7.17e-06) | not asked |
| S1 (MLP ensemble) | drag | medium grid | thick | all, 30 | 12 of 30 (24.6% to 57.7%) | 0.000206 (0.000141 to 0.00028) | 0.000178 (0.000131 to 0.000229) | 2.77e-05 (-6.97e-06 to 8.08e-05) | not asked |
| S1 (MLP ensemble) | drag | medium grid | thick | unflagged, 11 | 5 of 11 (21.3% to 72%) | 0.000257 (0.000168 to 0.000348) | 0.000247 (0.000155 to 0.000342) | 9.95e-06 (-2.67e-05 to 5.24e-05) | not asked |
| S1 (MLP ensemble) | drag | medium grid | high-alpha | all, 30 | 28 of 30 (78.7% to 98.2%) | 0.000835 (0.000744 to 0.000922) | 0.00106 (0.000979 to 0.00114) | -0.000221 (-0.000312 to -0.000143) | not asked |
| S1 (MLP ensemble) | drag | medium grid | high-alpha | unflagged, 30 | 28 of 30 (78.7% to 98.2%) | 0.000835 (0.000744 to 0.000922) | 0.00106 (0.000979 to 0.00114) | -0.000221 (-0.000312 to -0.000143) | not asked |
| S1 (MLP ensemble) | drag | medium grid | 230xx | all, 30 | 0 of 30 (0% to 11.4%) | 0.000321 (0.000226 to 0.000429) | 0.000233 (0.000158 to 0.000317) | 8.86e-05 (6.68e-05 to 0.000113) | not asked |
| S1 (MLP ensemble) | drag | medium grid | 230xx | unflagged, 19 | 0 of 19 (0% to 16.8%) | 0.000456 (0.000332 to 0.000584) | 0.00034 (0.000244 to 0.000438) | 0.000115 (8.58e-05 to 0.000147) | not asked |

### The hypothesis: less scatter, the same bias

Supported where the interval of the difference of the standard deviations lies below zero
and that of mean e_S − mean e_C contains zero.

| Fit | Quantity | Trained on | Set | Cases | Mean e_S | Mean e_C | Mean e_S − mean e_C | SD of e_S | SD of e_C | SD of e_S − SD of e_C | Hypothesis |
|---|---|---|---|---|--:|--:|--:|--:|--:|--:|---|
| S0 (Gaussian process) | lift | coarse grid | test | all, 147 (3 left out) | -0.00272 (-0.00311 to -0.00234) | -0.00271 (-0.0031 to -0.00234) | -9.08e-06 (-3.04e-05 to 1.29e-05) | 0.00237 | 0.00236 | 9.74e-06 (-1.63e-05 to 3.83e-05) | not supported |
| S0 (Gaussian process) | lift | coarse grid | test | unflagged, 100 | -0.00384 (-0.00419 to -0.00347) | -0.00383 (-0.00418 to -0.00347) | -6.8e-06 (-2.74e-05 to 1.47e-05) | 0.00182 | 0.0018 | 2.29e-05 (-1.11e-06 to 4.47e-05) | not supported |
| S0 (Gaussian process) | lift | coarse grid | thick | all, 19 (11 left out) | -0.00085 (-0.00226 to 0.000743) | -0.00273 (-0.00334 to -0.00208) | 0.00188 (0.000456 to 0.00348) | 0.00349 | 0.00143 | 0.00205 (0.000195 to 0.0033) | not asked |
| S0 (Gaussian process) | lift | coarse grid | thick | unflagged, 8 (3 left out) | -0.00313 (-0.00403 to -0.0023) | -0.00355 (-0.00425 to -0.00288) | 0.000416 (-3.42e-05 to 0.000866) | 0.00131 | 0.00107 | 0.000241 (-0.000137 to 0.000564) | not asked |
| S0 (Gaussian process) | lift | coarse grid | high-alpha | all, 30 | -0.00406 (-0.0058 to -0.00191) | -0.00856 (-0.00908 to -0.00805) | 0.0045 (0.00239 to 0.00705) | 0.00554 | 0.00146 | 0.00408 (0.00138 to 0.00572) | not asked |
| S0 (Gaussian process) | lift | coarse grid | high-alpha | unflagged, 30 | -0.00406 (-0.0058 to -0.00191) | -0.00856 (-0.00908 to -0.00805) | 0.0045 (0.00239 to 0.00705) | 0.00554 | 0.00146 | 0.00408 (0.00138 to 0.00572) | not asked |
| S0 (Gaussian process) | lift | coarse grid | 230xx | all, 28 (2 left out) | 0.0463 (0.0448 to 0.0478) | -0.00202 (-0.00293 to -0.00112) | 0.0483 (0.0474 to 0.0492) | 0.00404 | 0.00246 | 0.00158 (0.000906 to 0.00214) | not asked |
| S0 (Gaussian process) | lift | coarse grid | 230xx | unflagged, 19 | 0.0451 (0.0433 to 0.047) | -0.00313 (-0.00399 to -0.00215) | 0.0482 (0.0472 to 0.0493) | 0.00413 | 0.00211 | 0.00202 (0.00134 to 0.00254) | not asked |
| S0 (Gaussian process) | lift | medium grid | test | all, 147 (3 left out) | -0.00139 (-0.00162 to -0.00117) | -0.00141 (-0.00163 to -0.00119) | 1.51e-05 (-4.02e-05 to 7.12e-05) | 0.0014 | 0.00134 | 6.93e-05 (-1.23e-05 to 0.000168) | not asked |
| S0 (Gaussian process) | lift | medium grid | test | unflagged, 100 | -0.00197 (-0.00218 to -0.00177) | -0.00196 (-0.00217 to -0.00177) | -3.6e-06 (-3.11e-05 to 2.31e-05) | 0.00104 | 0.00103 | 1.2e-05 (-1.78e-05 to 5.26e-05) | not asked |
| S0 (Gaussian process) | lift | medium grid | thick | all, 19 (11 left out) | 0.00105 (-0.000505 to 0.00291) | -0.00109 (-0.00146 to -0.000729) | 0.00214 (0.000701 to 0.00389) | 0.004 | 0.000836 | 0.00317 (0.000964 to 0.00467) | not asked |
| S0 (Gaussian process) | lift | medium grid | thick | unflagged, 8 (3 left out) | -0.00122 (-0.00175 to -0.000645) | -0.00179 (-0.00208 to -0.00151) | 0.000572 (0.000264 to 0.00094) | 0.000857 | 0.000444 | 0.000413 (-1.4e-05 to 0.000665) | not asked |
| S0 (Gaussian process) | lift | medium grid | high-alpha | all, 30 | 0.000358 (-0.00167 to 0.00283) | -0.00385 (-0.00413 to -0.00358) | 0.00421 (0.00214 to 0.00672) | 0.00639 | 0.000784 | 0.0056 (0.00229 to 0.0079) | not asked |
| S0 (Gaussian process) | lift | medium grid | high-alpha | unflagged, 30 | 0.000358 (-0.00167 to 0.00283) | -0.00385 (-0.00413 to -0.00358) | 0.00421 (0.00214 to 0.00672) | 0.00639 | 0.000784 | 0.0056 (0.00229 to 0.0079) | not asked |
| S0 (Gaussian process) | lift | medium grid | 230xx | all, 28 (2 left out) | 0.0472 (0.0461 to 0.0484) | -0.00103 (-0.00151 to -0.000553) | 0.0483 (0.0474 to 0.0491) | 0.00311 | 0.00129 | 0.00182 (0.00123 to 0.00231) | not asked |
| S0 (Gaussian process) | lift | medium grid | 230xx | unflagged, 19 | 0.0465 (0.0451 to 0.048) | -0.00161 (-0.00204 to -0.00111) | 0.0481 (0.0471 to 0.0492) | 0.00323 | 0.00108 | 0.00216 (0.00152 to 0.00264) | not asked |
| S0 (Gaussian process) | drag | coarse grid | test | all, 150 | 0.000584 (0.000507 to 0.000664) | 0.000584 (0.000507 to 0.000664) | 2.96e-07 (-1.16e-06 to 2.01e-06) | 0.000494 | 0.000493 | 7.5e-07 (-1.21e-06 to 2.72e-06) | not supported |
| S0 (Gaussian process) | drag | coarse grid | test | unflagged, 100 | 0.000791 (0.000697 to 0.000888) | 0.000791 (0.000697 to 0.000887) | 2.39e-07 (-1.23e-06 to 1.75e-06) | 0.000486 | 0.000485 | 9.88e-07 (-1.16e-06 to 3.14e-06) | not supported |
| S0 (Gaussian process) | drag | coarse grid | thick | all, 30 | 0.000407 (0.000269 to 0.000536) | 0.000468 (0.000361 to 0.000584) | -6.06e-05 (-0.000178 to 4.67e-06) | 0.000375 | 0.000318 | 5.77e-05 (-3.94e-05 to 0.000184) | not asked |
| S0 (Gaussian process) | drag | coarse grid | thick | unflagged, 11 | 0.00061 (0.000423 to 0.0008) | 0.000604 (0.00041 to 0.0008) | 5.93e-06 (-6.54e-06 to 1.83e-05) | 0.000332 | 0.000343 | -1.09e-05 (-2.09e-05 to -1.51e-06) | not asked |
| S0 (Gaussian process) | drag | coarse grid | high-alpha | all, 30 | 0.00193 (0.00174 to 0.0021) | 0.00222 (0.00206 to 0.00238) | -0.000289 (-0.000503 to -0.000124) | 0.000514 | 0.000458 | 5.61e-05 (-7.38e-05 to 0.000199) | not asked |
| S0 (Gaussian process) | drag | coarse grid | high-alpha | unflagged, 30 | 0.00193 (0.00174 to 0.0021) | 0.00222 (0.00206 to 0.00238) | -0.000289 (-0.000503 to -0.000124) | 0.000514 | 0.000458 | 5.61e-05 (-7.38e-05 to 0.000199) | not asked |
| S0 (Gaussian process) | drag | coarse grid | 230xx | all, 30 | 0.000604 (0.000433 to 0.000795) | 0.000515 (0.000363 to 0.000687) | 8.87e-05 (6.82e-05 to 0.00011) | 0.000518 | 0.000465 | 5.35e-05 (3.87e-05 to 6.71e-05) | not asked |
| S0 (Gaussian process) | drag | coarse grid | 230xx | unflagged, 19 | 0.000851 (0.000633 to 0.00107) | 0.000736 (0.000539 to 0.000937) | 0.000115 (9.04e-05 to 0.000139) | 0.000506 | 0.000455 | 5.02e-05 (2.8e-05 to 6.9e-05) | not asked |
| S0 (Gaussian process) | drag | medium grid | test | all, 150 | 0.000266 (0.000229 to 0.000305) | 0.000266 (0.000228 to 0.000304) | 4.64e-07 (-1.77e-06 to 3.11e-06) | 0.00024 | 0.000239 | 7.93e-07 (-1.43e-06 to 3.19e-06) | not asked |
| S0 (Gaussian process) | drag | medium grid | test | unflagged, 100 | 0.000367 (0.000321 to 0.000413) | 0.000367 (0.000321 to 0.000414) | -2.52e-07 (-1.75e-06 to 1.39e-06) | 0.000236 | 0.000235 | 1.33e-06 (-8.17e-07 to 3.74e-06) | not asked |
| S0 (Gaussian process) | drag | medium grid | thick | all, 30 | 0.00011 (-2.39e-05 to 0.0002) | 0.000178 (0.000131 to 0.000229) | -6.76e-05 (-0.000193 to 2.06e-06) | 0.000324 | 0.000139 | 0.000185 (-2.68e-05 to 0.00039) | not asked |
| S0 (Gaussian process) | drag | medium grid | thick | unflagged, 11 | 0.000245 (0.000159 to 0.000337) | 0.000247 (0.000155 to 0.000342) | -1.79e-06 (-2.1e-05 to 1.35e-05) | 0.000158 | 0.000165 | -6.75e-06 (-2.11e-05 to 6.5e-06) | not asked |
| S0 (Gaussian process) | drag | medium grid | high-alpha | all, 30 | 0.000767 (0.00057 to 0.000928) | 0.00106 (0.000979 to 0.00114) | -0.00029 (-0.000508 to -0.000121) | 0.000509 | 0.000222 | 0.000288 (1.07e-06 to 0.000482) | not asked |
| S0 (Gaussian process) | drag | medium grid | high-alpha | unflagged, 30 | 0.000767 (0.00057 to 0.000928) | 0.00106 (0.000979 to 0.00114) | -0.00029 (-0.000508 to -0.000121) | 0.000509 | 0.000222 | 0.000288 (1.07e-06 to 0.000482) | not asked |
| S0 (Gaussian process) | drag | medium grid | 230xx | all, 30 | 0.000321 (0.000226 to 0.000426) | 0.000233 (0.000158 to 0.000317) | 8.8e-05 (6.56e-05 to 0.000111) | 0.000286 | 0.000226 | 5.99e-05 (4.44e-05 to 7.34e-05) | not asked |
| S0 (Gaussian process) | drag | medium grid | 230xx | unflagged, 19 | 0.000458 (0.000337 to 0.00058) | 0.00034 (0.000244 to 0.000438) | 0.000117 (9.02e-05 to 0.000143) | 0.000278 | 0.000221 | 5.62e-05 (3.37e-05 to 7.44e-05) | not asked |
| S1 (MLP ensemble) | lift | coarse grid | test | all, 147 (3 left out) | -0.00271 (-0.00312 to -0.00229) | -0.00271 (-0.0031 to -0.00234) | 6.67e-06 (-0.000177 to 0.000193) | 0.00264 | 0.00236 | 0.000283 (1.05e-05 to 0.000604) | not supported |
| S1 (MLP ensemble) | lift | coarse grid | test | unflagged, 100 | -0.0038 (-0.00423 to -0.00333) | -0.00383 (-0.00418 to -0.00347) | 2.91e-05 (-0.000161 to 0.000244) | 0.00229 | 0.0018 | 0.000495 (0.000132 to 0.000946) | not supported |
| S1 (MLP ensemble) | lift | coarse grid | thick | all, 19 (11 left out) | 0.000153 (-0.0022 to 0.00257) | -0.00273 (-0.00334 to -0.00208) | 0.00288 (0.000317 to 0.00534) | 0.00543 | 0.00143 | 0.00399 (0.00193 to 0.00557) | not asked |
| S1 (MLP ensemble) | lift | coarse grid | thick | unflagged, 8 (3 left out) | -0.00246 (-0.00362 to -0.00104) | -0.00355 (-0.00425 to -0.00288) | 0.00109 (-6.09e-05 to 0.0023) | 0.00199 | 0.00107 | 0.000928 (-0.000138 to 0.00186) | not asked |
| S1 (MLP ensemble) | lift | coarse grid | high-alpha | all, 30 | -0.00692 (-0.00909 to -0.00437) | -0.00856 (-0.00908 to -0.00805) | 0.00164 (-0.00061 to 0.00443) | 0.0066 | 0.00146 | 0.00514 (0.00212 to 0.00728) | not asked |
| S1 (MLP ensemble) | lift | coarse grid | high-alpha | unflagged, 30 | -0.00692 (-0.00909 to -0.00437) | -0.00856 (-0.00908 to -0.00805) | 0.00164 (-0.00061 to 0.00443) | 0.0066 | 0.00146 | 0.00514 (0.00212 to 0.00728) | not asked |
| S1 (MLP ensemble) | lift | coarse grid | 230xx | all, 28 (2 left out) | 0.0478 (0.0461 to 0.0495) | -0.00202 (-0.00293 to -0.00112) | 0.0498 (0.0487 to 0.0509) | 0.00462 | 0.00246 | 0.00216 (0.00131 to 0.00294) | not asked |
| S1 (MLP ensemble) | lift | coarse grid | 230xx | unflagged, 19 | 0.0467 (0.0446 to 0.0489) | -0.00313 (-0.00399 to -0.00215) | 0.0498 (0.0484 to 0.0512) | 0.00482 | 0.00211 | 0.00271 (0.00174 to 0.00353) | not asked |
| S1 (MLP ensemble) | lift | medium grid | test | all, 147 (3 left out) | -0.00271 (-0.00299 to -0.00242) | -0.00141 (-0.00163 to -0.00119) | -0.0013 (-0.00148 to -0.00112) | 0.00175 | 0.00134 | 0.000411 (0.000141 to 0.000725) | not asked |
| S1 (MLP ensemble) | lift | medium grid | test | unflagged, 100 | -0.00325 (-0.00355 to -0.00292) | -0.00196 (-0.00217 to -0.00177) | -0.00128 (-0.00147 to -0.00108) | 0.00159 | 0.00103 | 0.000566 (0.000225 to 0.00102) | not asked |
| S1 (MLP ensemble) | lift | medium grid | thick | all, 19 (11 left out) | -0.000127 (-0.0026 to 0.00228) | -0.00109 (-0.00146 to -0.000729) | 0.000965 (-0.00159 to 0.00335) | 0.00557 | 0.000836 | 0.00473 (0.00234 to 0.00661) | not asked |
| S1 (MLP ensemble) | lift | medium grid | thick | unflagged, 8 (3 left out) | -0.00222 (-0.00325 to -0.000974) | -0.00179 (-0.00208 to -0.00151) | -0.000428 (-0.00137 to 0.000783) | 0.00175 | 0.000444 | 0.00131 (0.00014 to 0.00211) | not asked |
| S1 (MLP ensemble) | lift | medium grid | high-alpha | all, 30 | -0.00499 (-0.00718 to -0.00238) | -0.00385 (-0.00413 to -0.00358) | -0.00114 (-0.00323 to 0.00138) | 0.00672 | 0.000784 | 0.00593 (0.00253 to 0.00854) | not asked |
| S1 (MLP ensemble) | lift | medium grid | high-alpha | unflagged, 30 | -0.00499 (-0.00718 to -0.00238) | -0.00385 (-0.00413 to -0.00358) | -0.00114 (-0.00323 to 0.00138) | 0.00672 | 0.000784 | 0.00593 (0.00253 to 0.00854) | not asked |
| S1 (MLP ensemble) | lift | medium grid | 230xx | all, 28 (2 left out) | 0.047 (0.0456 to 0.0483) | -0.00103 (-0.00151 to -0.000553) | 0.048 (0.0469 to 0.049) | 0.00361 | 0.00129 | 0.00232 (0.00155 to 0.00297) | not asked |
| S1 (MLP ensemble) | lift | medium grid | 230xx | unflagged, 19 | 0.0463 (0.0447 to 0.048) | -0.00161 (-0.00204 to -0.00111) | 0.0479 (0.0466 to 0.0492) | 0.00377 | 0.00108 | 0.00269 (0.00182 to 0.00342) | not asked |
| S1 (MLP ensemble) | drag | coarse grid | test | all, 150 | 0.000585 (0.000507 to 0.000664) | 0.000584 (0.000507 to 0.000664) | 5.77e-07 (-2.49e-06 to 3.61e-06) | 0.000493 | 0.000493 | -1.42e-07 (-3.71e-06 to 3.9e-06) | not supported |
| S1 (MLP ensemble) | drag | coarse grid | test | unflagged, 100 | 0.00079 (0.000697 to 0.000887) | 0.000791 (0.000697 to 0.000887) | -4.25e-07 (-4.22e-06 to 3.34e-06) | 0.000486 | 0.000485 | 6.77e-07 (-3.47e-06 to 5.46e-06) | not supported |
| S1 (MLP ensemble) | drag | coarse grid | thick | all, 30 | 0.000446 (0.000324 to 0.000575) | 0.000468 (0.000361 to 0.000584) | -2.17e-05 (-0.000101 to 3.06e-05) | 0.000356 | 0.000318 | 3.82e-05 (-2.06e-07 to 8.58e-05) | not asked |
| S1 (MLP ensemble) | drag | coarse grid | thick | unflagged, 11 | 0.000629 (0.00043 to 0.000827) | 0.000604 (0.00041 to 0.0008) | 2.49e-05 (-1.78e-05 to 7.57e-05) | 0.00035 | 0.000343 | 7.45e-06 (-3.72e-05 to 6.46e-05) | not asked |
| S1 (MLP ensemble) | drag | coarse grid | high-alpha | all, 30 | 0.00183 (0.00162 to 0.00202) | 0.00222 (0.00206 to 0.00238) | -0.00039 (-0.000638 to -0.000191) | 0.000581 | 0.000458 | 0.000123 (-3.39e-05 to 0.000271) | not asked |
| S1 (MLP ensemble) | drag | coarse grid | high-alpha | unflagged, 30 | 0.00183 (0.00162 to 0.00202) | 0.00222 (0.00206 to 0.00238) | -0.00039 (-0.000638 to -0.000191) | 0.000581 | 0.000458 | 0.000123 (-3.39e-05 to 0.000271) | not asked |
| S1 (MLP ensemble) | drag | coarse grid | 230xx | all, 30 | 0.000616 (0.000443 to 0.00081) | 0.000515 (0.000363 to 0.000687) | 0.0001 (7.93e-05 to 0.000124) | 0.000523 | 0.000465 | 5.84e-05 (3.65e-05 to 7.81e-05) | not asked |
| S1 (MLP ensemble) | drag | coarse grid | 230xx | unflagged, 19 | 0.000862 (0.000638 to 0.00109) | 0.000736 (0.000539 to 0.000937) | 0.000126 (9.72e-05 to 0.000157) | 0.000516 | 0.000455 | 6.09e-05 (3.69e-05 to 8.31e-05) | not asked |
| S1 (MLP ensemble) | drag | medium grid | test | all, 150 | 0.000259 (0.000222 to 0.000296) | 0.000266 (0.000228 to 0.000304) | -7.16e-06 (-1e-05 to -4.32e-06) | 0.000234 | 0.000239 | -5.2e-06 (-8.36e-06 to -1.77e-06) | not asked |
| S1 (MLP ensemble) | drag | medium grid | test | unflagged, 100 | 0.000356 (0.000312 to 0.000402) | 0.000367 (0.000321 to 0.000414) | -1.04e-05 (-1.39e-05 to -7.17e-06) | 0.000231 | 0.000235 | -4.02e-06 (-7.56e-06 to -9.56e-08) | not asked |
| S1 (MLP ensemble) | drag | medium grid | thick | all, 30 | 0.000146 (4.89e-05 to 0.000224) | 0.000178 (0.000131 to 0.000229) | -3.21e-05 (-0.000119 to 2.07e-05) | 0.000247 | 0.000139 | 0.000108 (-7.79e-06 to 0.00024) | not asked |
| S1 (MLP ensemble) | drag | medium grid | thick | unflagged, 11 | 0.000257 (0.000168 to 0.000348) | 0.000247 (0.000155 to 0.000342) | 9.95e-06 (-2.67e-05 to 5.24e-05) | 0.00016 | 0.000165 | -4.14e-06 (-3.93e-05 to 4.44e-05) | not asked |
| S1 (MLP ensemble) | drag | medium grid | high-alpha | all, 30 | 0.000655 (0.000427 to 0.000843) | 0.00106 (0.000979 to 0.00114) | -0.000401 (-0.000647 to -0.000206) | 0.000585 | 0.000222 | 0.000363 (7.7e-05 to 0.000562) | not asked |
| S1 (MLP ensemble) | drag | medium grid | high-alpha | unflagged, 30 | 0.000655 (0.000427 to 0.000843) | 0.00106 (0.000979 to 0.00114) | -0.000401 (-0.000647 to -0.000206) | 0.000585 | 0.000222 | 0.000363 (7.7e-05 to 0.000562) | not asked |
| S1 (MLP ensemble) | drag | medium grid | 230xx | all, 30 | 0.000321 (0.000226 to 0.000429) | 0.000233 (0.000158 to 0.000317) | 8.86e-05 (6.68e-05 to 0.000113) | 0.000289 | 0.000226 | 6.26e-05 (4e-05 to 8.11e-05) | not asked |
| S1 (MLP ensemble) | drag | medium grid | 230xx | unflagged, 19 | 0.000456 (0.000332 to 0.000584) | 0.00034 (0.000244 to 0.000438) | 0.000115 (8.58e-05 to 0.000147) | 0.000287 | 0.000221 | 6.54e-05 (4.13e-05 to 8.6e-05) | not asked |

## Question 3: does it know when it is wrong?

A prediction fails where |E| exceeds the tolerance. The gate flags it where
g = max(σ/σ_95, d/d_95) exceeds 1: σ is the prediction's spread, d the mean distance
from its scaled inputs to those of its 5 nearest training cases, and σ_95 and
d_95 the 95th percentiles of each over the validation predictions that do not fail; a
threshold of zero leaves its signal out of g. The surrogate knows when it is wrong where
the interval of the AUROC of g lies above 0.5. There is no answer with fewer than
5 failing predictions or 5 others, or with no gate.

### The gates, from the validation cases

| Surrogate | Quantity | σ_95 | d_95 | Validation cases | Failing | Flagged by the gate | By σ alone | By d alone |
|---|---|--:|--:|---|--:|--:|--:|--:|
| S0 (Gaussian process) | lift | 0.000919 | 0.321 | all, 50 | 0 | 5 | 3 | 3 |
| S0 (Gaussian process) | lift | 0.000919 | 0.321 | unflagged, 31 | 0 | 2 | 2 | 0 |
| S0 (Gaussian process) | drag | 3.06e-05 | 0.321 | all, 50 | 0 | 5 | 3 | 3 |
| S0 (Gaussian process) | drag | 3.06e-05 | 0.321 | unflagged, 31 | 0 | 2 | 2 | 0 |
| S1 (MLP ensemble) | lift | 0.00142 | 0.321 | all, 50 | 0 | 5 | 3 | 3 |
| S1 (MLP ensemble) | lift | 0.00142 | 0.321 | unflagged, 31 | 0 | 2 | 2 | 0 |
| S1 (MLP ensemble) | drag | 1.56e-05 | 0.321 | all, 50 | 0 | 5 | 3 | 3 |
| S1 (MLP ensemble) | drag | 1.56e-05 | 0.321 | unflagged, 31 | 0 | 2 | 2 | 0 |
| S2 (Transolver ensemble) | lift | 0.0087 | 0.321 | all, 50 | 0 | 4 | 3 | 3 |
| S2 (Transolver ensemble) | lift | 0.0087 | 0.321 | unflagged, 31 | 0 | 1 | 1 | 0 |
| S2 (Transolver ensemble) | drag | 0.000834 | 0.327 | all, 50 | 30 | 8 | 8 | 2 |
| S2 (Transolver ensemble) | drag | 0.000834 | 0.327 | unflagged, 31 | 18 | 5 | 5 | 0 |

S2's OODGuard flags 0 of the 50 validation cases, and 0 of the 31 unflagged ones.

### Scored on the judged sets

The catch rate is the share of the failing predictions that the gate flags, and the
false-alarm rate the share of the others.

| Surrogate | Quantity | Set | Cases | Failing | Catch rate | False-alarm rate | AUROC of g | AUROC of σ | AUROC of d | Knows when it is wrong? |
|---|---|---|---|--:|--:|--:|--:|--:|--:|---|
| S0 (Gaussian process) | lift | test | all, 150 | 0 | none fail | 13 of 150 (5.13% to 14.3%) | no value | no value | no value | no answer: fewer than 5 failing |
| S0 (Gaussian process) | lift | test | unflagged, 100 | 0 | none fail | 10 of 100 (5.52% to 17.4%) | no value | no value | no value | no answer: fewer than 5 failing |
| S0 (Gaussian process) | lift | thick | all, 30 | 1 | 1 of 1 (20.7% to 100%) | 27 of 29 (78% to 98.1%) | no value | no value | no value | no answer: fewer than 5 failing |
| S0 (Gaussian process) | lift | thick | unflagged, 11 | 0 | none fail | 10 of 11 (62.3% to 98.4%) | no value | no value | no value | no answer: fewer than 5 failing |
| S0 (Gaussian process) | lift | high-alpha | all, 30 | 3 | 3 of 3 (43.9% to 100%) | 25 of 27 (76.6% to 97.9%) | no value | no value | no value | no answer: fewer than 5 failing |
| S0 (Gaussian process) | lift | high-alpha | unflagged, 30 | 3 | 3 of 3 (43.9% to 100%) | 25 of 27 (76.6% to 97.9%) | no value | no value | no value | no answer: fewer than 5 failing |
| S0 (Gaussian process) | lift | 230xx | all, 30 | 30 | 29 of 30 (83.3% to 99.4%) | all fail | no value | no value | no value | no answer: fewer than 5 not failing |
| S0 (Gaussian process) | lift | 230xx | unflagged, 19 | 19 | 18 of 19 (75.4% to 99.1%) | all fail | no value | no value | no value | no answer: fewer than 5 not failing |
| S0 (Gaussian process) | drag | test | all, 150 | 0 | none fail | 12 of 150 (4.64% to 13.5%) | no value | no value | no value | no answer: fewer than 5 failing |
| S0 (Gaussian process) | drag | test | unflagged, 100 | 0 | none fail | 10 of 100 (5.52% to 17.4%) | no value | no value | no value | no answer: fewer than 5 failing |
| S0 (Gaussian process) | drag | thick | all, 30 | 1 | 1 of 1 (20.7% to 100%) | 27 of 29 (78% to 98.1%) | no value | no value | no value | no answer: fewer than 5 failing |
| S0 (Gaussian process) | drag | thick | unflagged, 11 | 0 | none fail | 10 of 11 (62.3% to 98.4%) | no value | no value | no value | no answer: fewer than 5 failing |
| S0 (Gaussian process) | drag | high-alpha | all, 30 | 6 | 6 of 6 (61% to 100%) | 22 of 24 (74.2% to 97.7%) | 1 (1 to 1) | 1 (1 to 1) | 0.944 (0.833 to 1) | knows when it is wrong |
| S0 (Gaussian process) | drag | high-alpha | unflagged, 30 | 6 | 6 of 6 (61% to 100%) | 22 of 24 (74.2% to 97.7%) | 1 (1 to 1) | 1 (1 to 1) | 0.944 (0.833 to 1) | knows when it is wrong |
| S0 (Gaussian process) | drag | 230xx | all, 30 | 1 | 1 of 1 (20.7% to 100%) | 26 of 29 (73.6% to 96.4%) | no value | no value | no value | no answer: fewer than 5 failing |
| S0 (Gaussian process) | drag | 230xx | unflagged, 19 | 1 | 1 of 1 (20.7% to 100%) | 17 of 18 (74.2% to 99%) | no value | no value | no value | no answer: fewer than 5 failing |
| S1 (MLP ensemble) | lift | test | all, 150 | 0 | none fail | 13 of 150 (5.13% to 14.3%) | no value | no value | no value | no answer: fewer than 5 failing |
| S1 (MLP ensemble) | lift | test | unflagged, 100 | 0 | none fail | 12 of 100 (7% to 19.8%) | no value | no value | no value | no answer: fewer than 5 failing |
| S1 (MLP ensemble) | lift | thick | all, 30 | 5 | 5 of 5 (56.6% to 100%) | 23 of 25 (75% to 97.8%) | 0.752 (0.544 to 0.928) | 0.704 (0.448 to 0.92) | 0.952 (0.84 to 1) | knows when it is wrong |
| S1 (MLP ensemble) | lift | thick | unflagged, 11 | 1 | 1 of 1 (20.7% to 100%) | 9 of 10 (59.6% to 98.2%) | no value | no value | no value | no answer: fewer than 5 failing |
| S1 (MLP ensemble) | lift | high-alpha | all, 30 | 3 | 3 of 3 (43.9% to 100%) | 25 of 27 (76.6% to 97.9%) | no value | no value | no value | no answer: fewer than 5 failing |
| S1 (MLP ensemble) | lift | high-alpha | unflagged, 30 | 3 | 3 of 3 (43.9% to 100%) | 25 of 27 (76.6% to 97.9%) | no value | no value | no value | no answer: fewer than 5 failing |
| S1 (MLP ensemble) | lift | 230xx | all, 30 | 30 | 30 of 30 (88.6% to 100%) | all fail | no value | no value | no value | no answer: fewer than 5 not failing |
| S1 (MLP ensemble) | lift | 230xx | unflagged, 19 | 19 | 19 of 19 (83.2% to 100%) | all fail | no value | no value | no value | no answer: fewer than 5 not failing |
| S1 (MLP ensemble) | drag | test | all, 150 | 0 | none fail | 15 of 150 (6.15% to 15.8%) | no value | no value | no value | no answer: fewer than 5 failing |
| S1 (MLP ensemble) | drag | test | unflagged, 100 | 0 | none fail | 13 of 100 (7.76% to 21%) | no value | no value | no value | no answer: fewer than 5 failing |
| S1 (MLP ensemble) | drag | thick | all, 30 | 1 | 1 of 1 (20.7% to 100%) | 27 of 29 (78% to 98.1%) | no value | no value | no value | no answer: fewer than 5 failing |
| S1 (MLP ensemble) | drag | thick | unflagged, 11 | 0 | none fail | 10 of 11 (62.3% to 98.4%) | no value | no value | no value | no answer: fewer than 5 failing |
| S1 (MLP ensemble) | drag | high-alpha | all, 30 | 6 | 6 of 6 (61% to 100%) | 22 of 24 (74.2% to 97.7%) | 0.896 (0.75 to 0.986) | 0.896 (0.75 to 0.986) | 0.944 (0.833 to 1) | knows when it is wrong |
| S1 (MLP ensemble) | drag | high-alpha | unflagged, 30 | 6 | 6 of 6 (61% to 100%) | 22 of 24 (74.2% to 97.7%) | 0.896 (0.75 to 0.986) | 0.896 (0.75 to 0.986) | 0.944 (0.833 to 1) | knows when it is wrong |
| S1 (MLP ensemble) | drag | 230xx | all, 30 | 1 | 1 of 1 (20.7% to 100%) | 27 of 29 (78% to 98.1%) | no value | no value | no value | no answer: fewer than 5 failing |
| S1 (MLP ensemble) | drag | 230xx | unflagged, 19 | 1 | 1 of 1 (20.7% to 100%) | 18 of 18 (82.4% to 100%) | no value | no value | no value | no answer: fewer than 5 failing |
| S2 (Transolver ensemble) | lift | test | all, 150 | 0 | none fail | 20 of 150 (8.8% to 19.7%) | no value | no value | no value | no answer: fewer than 5 failing |
| S2 (Transolver ensemble) | lift | test | unflagged, 100 | 0 | none fail | 18 of 100 (11.7% to 26.7%) | no value | no value | no value | no answer: fewer than 5 failing |
| S2 (Transolver ensemble) | lift | thick | all, 30 | 14 | 14 of 14 (78.5% to 100%) | 13 of 16 (57% to 93.4%) | 0.759 (0.571 to 0.92) | 0.504 (0.286 to 0.714) | 0.79 (0.616 to 0.933) | knows when it is wrong |
| S2 (Transolver ensemble) | lift | thick | unflagged, 11 | 6 | 6 of 6 (61% to 100%) | 4 of 5 (37.6% to 96.4%) | 0.767 (0.4 to 1) | 0.333 (0 to 0.7) | 0.767 (0.4 to 1) | not shown to rank its failures |
| S2 (Transolver ensemble) | lift | high-alpha | all, 30 | 24 | 24 of 24 (86.2% to 100%) | 4 of 6 (30% to 90.3%) | 0.91 (0.764 to 1) | 0.91 (0.764 to 1) | 0.667 (0.389 to 0.903) | knows when it is wrong |
| S2 (Transolver ensemble) | lift | high-alpha | unflagged, 30 | 24 | 24 of 24 (86.2% to 100%) | 4 of 6 (30% to 90.3%) | 0.91 (0.764 to 1) | 0.91 (0.764 to 1) | 0.667 (0.389 to 0.903) | knows when it is wrong |
| S2 (Transolver ensemble) | lift | 230xx | all, 30 | 15 | 14 of 15 (70.2% to 98.8%) | 14 of 15 (70.2% to 98.8%) | 0.524 (0.316 to 0.738) | 0.369 (0.173 to 0.587) | 0.64 (0.431 to 0.836) | not shown to rank its failures |
| S2 (Transolver ensemble) | lift | 230xx | unflagged, 19 | 11 | 11 of 11 (74.1% to 100%) | 8 of 8 (67.6% to 100%) | 0.545 (0.273 to 0.807) | 0.432 (0.17 to 0.705) | 0.614 (0.33 to 0.875) | not shown to rank its failures |
| S2 (Transolver ensemble) | drag | test | all, 150 | 99 | 26 of 99 (18.6% to 35.7%) | 5 of 51 (4.26% to 21%) | 0.634 (0.543 to 0.725) | 0.68 (0.589 to 0.766) | 0.581 (0.486 to 0.68) | knows when it is wrong |
| S2 (Transolver ensemble) | drag | test | unflagged, 100 | 70 | 21 of 70 (20.5% to 41.5%) | 5 of 30 (7.34% to 33.6%) | 0.612 (0.49 to 0.728) | 0.69 (0.575 to 0.798) | 0.529 (0.399 to 0.659) | not shown to rank its failures |
| S2 (Transolver ensemble) | drag | thick | all, 30 | 29 | 28 of 29 (82.8% to 99.4%) | 0 of 1 (0% to 79.3%) | no value | no value | no value | no answer: fewer than 5 not failing |
| S2 (Transolver ensemble) | drag | thick | unflagged, 11 | 10 | 10 of 10 (72.2% to 100%) | 0 of 1 (0% to 79.3%) | no value | no value | no value | no answer: fewer than 5 not failing |
| S2 (Transolver ensemble) | drag | high-alpha | all, 30 | 29 | 28 of 29 (82.8% to 99.4%) | 1 of 1 (20.7% to 100%) | no value | no value | no value | no answer: fewer than 5 not failing |
| S2 (Transolver ensemble) | drag | high-alpha | unflagged, 30 | 29 | 28 of 29 (82.8% to 99.4%) | 1 of 1 (20.7% to 100%) | no value | no value | no value | no answer: fewer than 5 not failing |
| S2 (Transolver ensemble) | drag | 230xx | all, 30 | 27 | 26 of 27 (81.7% to 99.3%) | 2 of 3 (20.8% to 93.9%) | no value | no value | no value | no answer: fewer than 5 not failing |
| S2 (Transolver ensemble) | drag | 230xx | unflagged, 19 | 18 | 18 of 18 (82.4% to 100%) | 1 of 1 (20.7% to 100%) | no value | no value | no value | no answer: fewer than 5 not failing |

### S2's OODGuard, scored beside the gate

NVIDIA's OODGuard at its own flag, and the AUROC of its score; it enters neither g nor
the answer.

| Quantity | Set | Cases | Failing | Catch rate | False-alarm rate | AUROC of its score |
|---|---|---|--:|--:|--:|--:|
| lift | test | all, 150 | 0 | none fail | 0 of 150 (0% to 2.5%) | no value |
| lift | test | unflagged, 100 | 0 | none fail | 0 of 100 (0% to 3.7%) | no value |
| lift | thick | all, 30 | 14 | 2 of 14 (4.01% to 39.9%) | 0 of 16 (0% to 19.4%) | 0.763 (0.576 to 0.915) |
| lift | thick | unflagged, 11 | 6 | 1 of 6 (3.01% to 56.4%) | 0 of 5 (0% to 43.4%) | 0.8 (0.4 to 1) |
| lift | high-alpha | all, 30 | 24 | 7 of 24 (14.9% to 49.2%) | 0 of 6 (0% to 39%) | 0.861 (0.646 to 1) |
| lift | high-alpha | unflagged, 30 | 24 | 7 of 24 (14.9% to 49.2%) | 0 of 6 (0% to 39%) | 0.861 (0.646 to 1) |
| lift | 230xx | all, 30 | 15 | 0 of 15 (0% to 20.4%) | 0 of 15 (0% to 20.4%) | 0.693 (0.484 to 0.884) |
| lift | 230xx | unflagged, 19 | 11 | 0 of 11 (0% to 25.9%) | 0 of 8 (0% to 32.4%) | 0.693 (0.398 to 0.92) |
| drag | test | all, 150 | 99 | 0 of 99 (0% to 3.74%) | 0 of 51 (0% to 7%) | 0.626 (0.531 to 0.716) |
| drag | test | unflagged, 100 | 70 | 0 of 70 (0% to 5.2%) | 0 of 30 (0% to 11.4%) | 0.609 (0.487 to 0.729) |
| drag | thick | all, 30 | 29 | 2 of 29 (1.91% to 22%) | 0 of 1 (0% to 79.3%) | no value |
| drag | thick | unflagged, 11 | 10 | 1 of 10 (1.79% to 40.4%) | 0 of 1 (0% to 79.3%) | no value |
| drag | high-alpha | all, 30 | 29 | 7 of 29 (12.2% to 42.1%) | 0 of 1 (0% to 79.3%) | no value |
| drag | high-alpha | unflagged, 30 | 29 | 7 of 29 (12.2% to 42.1%) | 0 of 1 (0% to 79.3%) | no value |
| drag | 230xx | all, 30 | 27 | 0 of 27 (0% to 12.5%) | 0 of 3 (0% to 56.1%) | no value |
| drag | 230xx | unflagged, 19 | 18 | 0 of 18 (0% to 17.6%) | 0 of 1 (0% to 79.3%) | no value |

## Question 4: does its optimum survive a re-run in CFD?

Each surrogate's search maximises its predicted L/D over the box prereg.md sets out,
once with each of seeds 0, 1 and 2; the gated search takes no design its gate flags. A run
whose best L/D is finite gives a candidate. The candidates are solved in CFD on three
grids, and one within 0.001 of an earlier one in every scaled input
takes that solve, and adds none to its search's solves. A candidate survives where its
verified L/D, φ1 of Cl over φ1 of Cd, lies within its band, ends included: the L/D of
every lift within 0.01 of its predicted lift and every drag its predicted drag is
within 2% of. A candidate whose solve failed is not verified. The unflagged numbers
take each candidate's own re-run's flag, and leave out those not verified.

### The searches

| Surrogate | Search | Candidates | Solves | Survive | Not verified | Unflagged candidates | Unflagged solves | Unflagged that survive |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| S0 (Gaussian process) | plain | 3 | 3 | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet |
| S0 (Gaussian process) | gated | 3 | 3 | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet |
| S2 (Transolver ensemble) | plain | 3 | 3 | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet |
| S2 (Transolver ensemble) | gated | 3 | 3 | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet |

### The runs

Each run's attempts as its record gives them, and whether it gave a candidate.

| Surrogate | Search | Seed | Attempts | Candidate |
|---|---|--:|---|---|
| S0 (Gaussian process) | plain | 0 | with a result | yes |
| S0 (Gaussian process) | plain | 1 | with a result | yes |
| S0 (Gaussian process) | plain | 2 | with a result | yes |
| S0 (Gaussian process) | gated | 0 | with a result | yes |
| S0 (Gaussian process) | gated | 1 | with a result | yes |
| S0 (Gaussian process) | gated | 2 | with a result | yes |
| S2 (Transolver ensemble) | plain | 0 | with a result | yes |
| S2 (Transolver ensemble) | plain | 1 | stopped part-way, then with a result | yes |
| S2 (Transolver ensemble) | plain | 2 | stopped part-way, then with a result | yes |
| S2 (Transolver ensemble) | gated | 0 | stopped part-way, then with a result | yes |
| S2 (Transolver ensemble) | gated | 1 | stopped part-way, then with a result | yes |
| S2 (Transolver ensemble) | gated | 2 | stopped part-way, then with a result | yes |

### The candidates

In the order they are solved. Each U is the verified value's error bar, in Cl or in Cd.

| Candidate | Solve | Predicted Cl | Predicted Cd | Predicted L/D | Band | Verified Cl | U of Cl | Verified Cd | U of Cd | Verified L/D | Re-run flagged | Survives? |
|---|---|--:|--:|--:|---|--:|--:|--:|--:|--:|---|---|
| S0-plain-0 | its own | 1.37 | 0.0149 | 91.6 | 89.1 to 94.1 | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet |
| S0-plain-1 | its own | 1.35 | 0.0147 | 91.6 | 89.1 to 94.1 | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet |
| S0-plain-2 | its own | 1.35 | 0.0147 | 91.6 | 89.1 to 94.1 | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet |
| S0-gated-0 | its own | 1.39 | 0.0151 | 91.5 | 89 to 94 | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet |
| S0-gated-1 | its own | 1.35 | 0.0147 | 91.5 | 89 to 94.1 | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet |
| S0-gated-2 | its own | 1.36 | 0.0148 | 91.5 | 89 to 94 | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet |
| S2-plain-0 | its own | 1.32 | 8.44e-09 | 156,542,881 | 152,250,392 to 160,882,785 | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet |
| S2-plain-1 | its own | 0.998 | 1.15e-08 | 87,033,313 | 84,437,741 to 89,663,780 | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet |
| S2-plain-2 | its own | 1.66 | 3.17e-07 | 5,246,107 | 5,110,299 to 5,383,175 | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet |
| S2-gated-0 | its own | 1.46 | 0.0141 | 104 | 101 to 107 | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet |
| S2-gated-1 | its own | 1.48 | 0.0145 | 102 | 99.4 to 105 | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet |
| S2-gated-2 | its own | 1.48 | 0.0145 | 102 | 99.8 to 105 | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet | not re-run yet |

### Each fine-trained surrogate's predictions of the candidates

Reported without an answer: each surrogate's Cl, Cd and L/D, beside the verified ones.

| Candidate | Verified | S0 (Gaussian process) | S1 (MLP ensemble) | S2 (Transolver ensemble) |
|---|---|---|---|---|
| S0-plain-0 | not re-run yet | 1.37, 0.0149, 91.6 | 1.37, 0.0149, 91.6 | 1.37, 0.0145, 94.2 |
| S0-plain-1 | not re-run yet | 1.35, 0.0147, 91.6 | 1.35, 0.0147, 91.6 | 1.35, 0.0144, 93.7 |
| S0-plain-2 | not re-run yet | 1.35, 0.0147, 91.6 | 1.35, 0.0147, 91.6 | 1.35, 0.0144, 94.2 |
| S0-gated-0 | not re-run yet | 1.39, 0.0151, 91.5 | 1.39, 0.0152, 91.5 | 1.39, 0.0147, 94.9 |
| S0-gated-1 | not re-run yet | 1.35, 0.0147, 91.5 | 1.35, 0.0147, 91.5 | 1.35, 0.0144, 93.7 |
| S0-gated-2 | not re-run yet | 1.36, 0.0148, 91.5 | 1.36, 0.0148, 91.5 | 1.36, 0.0144, 94.2 |
| S2-plain-0 | not re-run yet | 1.42, 0.0169, 84.2 | 1.43, 0.0171, 83.6 | 1.32, 8.44e-09, 156,542,881 |
| S2-plain-1 | not re-run yet | 1.1, 0.0162, 68 | 1.11, 0.0167, 66.5 | 0.998, 1.15e-08, 87,033,313 |
| S2-plain-2 | not re-run yet | 1.78, 0.0294, 60.7 | 1.8, 0.029, 62 | 1.66, 3.17e-07, 5,246,107 |
| S2-gated-0 | not re-run yet | 1.46, 0.0163, 89.5 | 1.46, 0.0163, 89.6 | 1.46, 0.0141, 104 |
| S2-gated-1 | not re-run yet | 1.48, 0.0169, 87.8 | 1.48, 0.0169, 87.7 | 1.48, 0.0145, 102 |
| S2-gated-2 | not re-run yet | 1.48, 0.017, 87.3 | 1.48, 0.017, 87.3 | 1.48, 0.0145, 102 |

### For comparison

The training case with t of 12% or more and the highest fine-grid L/D, at its own Re: train-254, at Re = 5,676,751 and t = 12.9%, with Cl 1.33, Cd 0.0135 and L/D 98.9.

## Also reported, without an answer

### Spearman's rank correlation of the prediction and the fine grid's value

The measure AirfRANS reports, given without an interval.

| Surrogate | Quantity | Set | All cases | Unflagged cases |
|---|---|---|--:|--:|
| S0 (Gaussian process) | lift | test | 0.999996 over 150 | 0.99999 over 100 |
| S0 (Gaussian process) | lift | thick | 0.9996 over 30 | 1 over 11 |
| S0 (Gaussian process) | lift | high-alpha | 0.998 over 30 | 0.998 over 30 |
| S0 (Gaussian process) | lift | 230xx | 1 over 30 | 1 over 19 |
| S0 (Gaussian process) | drag | test | 0.9999 over 150 | 0.99999 over 100 |
| S0 (Gaussian process) | drag | thick | 1 over 30 | 1 over 11 |
| S0 (Gaussian process) | drag | high-alpha | 0.997 over 30 | 0.997 over 30 |
| S0 (Gaussian process) | drag | 230xx | 0.999 over 30 | 0.998 over 19 |
| S1 (MLP ensemble) | lift | test | 0.99998 over 150 | 0.9999 over 100 |
| S1 (MLP ensemble) | lift | thick | 0.9996 over 30 | 1 over 11 |
| S1 (MLP ensemble) | lift | high-alpha | 0.998 over 30 | 0.998 over 30 |
| S1 (MLP ensemble) | lift | 230xx | 1 over 30 | 1 over 19 |
| S1 (MLP ensemble) | drag | test | 0.9999 over 150 | 0.9999 over 100 |
| S1 (MLP ensemble) | drag | thick | 0.9996 over 30 | 1 over 11 |
| S1 (MLP ensemble) | drag | high-alpha | 0.997 over 30 | 0.997 over 30 |
| S1 (MLP ensemble) | drag | 230xx | 0.999 over 30 | 0.998 over 19 |
| S2 (Transolver ensemble) | lift | test | 0.9999 over 150 | 0.9999 over 100 |
| S2 (Transolver ensemble) | lift | thick | 0.999 over 30 | 1 over 11 |
| S2 (Transolver ensemble) | lift | high-alpha | 0.95 over 30 | 0.95 over 30 |
| S2 (Transolver ensemble) | lift | 230xx | 1 over 30 | 1 over 19 |
| S2 (Transolver ensemble) | drag | test | 0.963 over 150 | 0.962 over 100 |
| S2 (Transolver ensemble) | drag | thick | 0.414 over 30 | 0.155 over 11 |
| S2 (Transolver ensemble) | drag | high-alpha | 0.22 over 30 | 0.22 over 30 |
| S2 (Transolver ensemble) | drag | 230xx | 0.453 over 30 | 0.672 over 19 |

### The coverage of S ± 1.96σ

The cases whose |E| is within 1.96σ, σ the prediction's spread: a band that would
hold 95% of the errors if they were normal with that spread.

| Surrogate | Quantity | Set | All cases | Unflagged cases |
|---|---|---|--:|--:|
| S0 (Gaussian process) | lift | test | 141 of 150 (89% to 96.8%) | 100 of 100 (96.3% to 100%) |
| S0 (Gaussian process) | lift | thick | 26 of 30 (70.3% to 94.7%) | 11 of 11 (74.1% to 100%) |
| S0 (Gaussian process) | lift | high-alpha | 30 of 30 (88.6% to 100%) | 30 of 30 (88.6% to 100%) |
| S0 (Gaussian process) | lift | 230xx | 0 of 30 (0% to 11.4%) | 0 of 19 (0% to 16.8%) |
| S0 (Gaussian process) | drag | test | 143 of 150 (90.7% to 97.7%) | 99 of 100 (94.6% to 99.8%) |
| S0 (Gaussian process) | drag | thick | 29 of 30 (83.3% to 99.4%) | 11 of 11 (74.1% to 100%) |
| S0 (Gaussian process) | drag | high-alpha | 27 of 30 (74.4% to 96.5%) | 27 of 30 (74.4% to 96.5%) |
| S0 (Gaussian process) | drag | 230xx | 12 of 30 (24.6% to 57.7%) | 2 of 19 (2.94% to 31.4%) |
| S1 (MLP ensemble) | lift | test | 118 of 150 (71.4% to 84.5%) | 83 of 100 (74.5% to 89.1%) |
| S1 (MLP ensemble) | lift | thick | 21 of 30 (52.1% to 83.3%) | 9 of 11 (52.3% to 94.9%) |
| S1 (MLP ensemble) | lift | high-alpha | 20 of 30 (48.8% to 80.8%) | 20 of 30 (48.8% to 80.8%) |
| S1 (MLP ensemble) | lift | 230xx | 0 of 30 (0% to 11.4%) | 0 of 19 (0% to 16.8%) |
| S1 (MLP ensemble) | drag | test | 91 of 150 (52.7% to 68.1%) | 69 of 100 (59.4% to 77.2%) |
| S1 (MLP ensemble) | drag | thick | 21 of 30 (52.1% to 83.3%) | 7 of 11 (35.4% to 84.8%) |
| S1 (MLP ensemble) | drag | high-alpha | 16 of 30 (36.1% to 69.8%) | 16 of 30 (36.1% to 69.8%) |
| S1 (MLP ensemble) | drag | 230xx | 4 of 30 (5.31% to 29.7%) | 1 of 19 (0.935% to 24.6%) |
| S2 (Transolver ensemble) | lift | test | 147 of 150 (94.3% to 99.3%) | 98 of 100 (93% to 99.4%) |
| S2 (Transolver ensemble) | lift | thick | 20 of 30 (48.8% to 80.8%) | 6 of 11 (28% to 78.7%) |
| S2 (Transolver ensemble) | lift | high-alpha | 18 of 30 (42.3% to 75.4%) | 18 of 30 (42.3% to 75.4%) |
| S2 (Transolver ensemble) | lift | 230xx | 27 of 30 (74.4% to 96.5%) | 16 of 19 (62.4% to 94.5%) |
| S2 (Transolver ensemble) | drag | test | 137 of 150 (85.7% to 94.9%) | 89 of 100 (81.4% to 93.7%) |
| S2 (Transolver ensemble) | drag | thick | 25 of 30 (66.4% to 92.7%) | 9 of 11 (52.3% to 94.9%) |
| S2 (Transolver ensemble) | drag | high-alpha | 26 of 30 (70.3% to 94.7%) | 26 of 30 (70.3% to 94.7%) |
| S2 (Transolver ensemble) | drag | 230xx | 21 of 30 (52.1% to 83.3%) | 15 of 19 (56.7% to 91.5%) |

### Each member's median |E|/U

How much an ensemble's members differ from one another.

| Surrogate | Quantity | Set | Cases | Member 0 | Member 1 | Member 2 | Member 3 | Member 4 |
|---|---|---|---|--:|--:|--:|--:|--:|
| S1 (MLP ensemble) | lift | test | all, 148 (2 left out) | 0.691 (0.553 to 0.859) | 0.594 (0.432 to 0.796) | 0.512 (0.414 to 0.737) | 0.691 (0.509 to 0.84) | 0.619 (0.474 to 0.742) |
| S1 (MLP ensemble) | lift | test | unflagged, 100 | 0.551 (0.481 to 0.671) | 0.418 (0.319 to 0.556) | 0.403 (0.35 to 0.512) | 0.504 (0.398 to 0.653) | 0.526 (0.41 to 0.651) |
| S1 (MLP ensemble) | lift | thick | all, 26 (4 left out) | 6.18 (3.44 to 15.2) | 1.65 (0.81 to 4.82) | 2.15 (1.29 to 5.14) | 4.15 (2.11 to 9.68) | 2.54 (1.51 to 4.75) |
| S1 (MLP ensemble) | lift | thick | unflagged, 11 | 3.13 (0.984 to 4.4) | 0.822 (0.088 to 1.63) | 1.32 (0.47 to 2) | 1.59 (0.799 to 3.2) | 1.61 (0.274 to 2.55) |
| S1 (MLP ensemble) | lift | high-alpha | all, 30 | 1.43 (1.26 to 2.15) | 0.787 (0.575 to 1.32) | 1.47 (0.602 to 1.97) | 1.34 (0.893 to 1.93) | 1.79 (0.959 to 2.22) |
| S1 (MLP ensemble) | lift | high-alpha | unflagged, 30 | 1.43 (1.26 to 2.15) | 0.787 (0.575 to 1.32) | 1.47 (0.602 to 1.97) | 1.34 (0.893 to 1.93) | 1.79 (0.959 to 2.22) |
| S1 (MLP ensemble) | lift | 230xx | all, 28 (2 left out) | 51.1 (38.7 to 93.6) | 51.1 (40.4 to 93.2) | 54.4 (42.2 to 98.7) | 51.4 (39.9 to 96) | 52.7 (40.9 to 95.1) |
| S1 (MLP ensemble) | lift | 230xx | unflagged, 19 | 38.8 (36.5 to 54.8) | 40.8 (34.9 to 56.1) | 42.2 (38.5 to 58.8) | 41.2 (35.6 to 56.6) | 40.9 (36.5 to 56.6) |
| S1 (MLP ensemble) | drag | test | all, 150 | 0.0759 (0.0532 to 0.103) | 0.0741 (0.0462 to 0.0948) | 0.0561 (0.0371 to 0.0793) | 0.0674 (0.048 to 0.0915) | 0.0774 (0.0556 to 0.101) |
| S1 (MLP ensemble) | drag | test | unflagged, 100 | 0.046 (0.0372 to 0.0565) | 0.0373 (0.0326 to 0.0547) | 0.0321 (0.0292 to 0.0419) | 0.0337 (0.0286 to 0.0546) | 0.0492 (0.0404 to 0.0603) |
| S1 (MLP ensemble) | drag | thick | all, 30 | 0.28 (0.211 to 0.617) | 0.268 (0.138 to 0.369) | 0.225 (0.161 to 0.398) | 0.317 (0.215 to 0.54) | 0.3 (0.213 to 0.709) |
| S1 (MLP ensemble) | drag | thick | unflagged, 11 | 0.259 (0.198 to 0.391) | 0.262 (0.135 to 0.375) | 0.162 (0.067 to 0.379) | 0.231 (0.061 to 0.466) | 0.171 (0.0938 to 0.29) |
| S1 (MLP ensemble) | drag | high-alpha | all, 30 | 0.126 (0.068 to 0.249) | 0.227 (0.064 to 0.459) | 0.137 (0.0487 to 0.252) | 0.239 (0.0872 to 0.428) | 0.265 (0.106 to 0.426) |
| S1 (MLP ensemble) | drag | high-alpha | unflagged, 30 | 0.126 (0.068 to 0.249) | 0.227 (0.064 to 0.459) | 0.137 (0.0487 to 0.252) | 0.239 (0.0872 to 0.428) | 0.265 (0.106 to 0.426) |
| S1 (MLP ensemble) | drag | 230xx | all, 30 | 0.645 (0.594 to 0.712) | 0.544 (0.476 to 0.707) | 0.7 (0.576 to 0.994) | 0.704 (0.567 to 0.893) | 0.568 (0.498 to 0.829) |
| S1 (MLP ensemble) | drag | 230xx | unflagged, 19 | 0.603 (0.545 to 0.678) | 0.518 (0.458 to 0.657) | 0.61 (0.528 to 0.756) | 0.578 (0.498 to 0.735) | 0.52 (0.448 to 0.747) |
| S2 (Transolver ensemble) | lift | test | all, 148 (2 left out) | 3.56 (2.67 to 5.12) | 2.58 (2.15 to 3.25) | 2.68 (2.08 to 3.55) | 1.55 (1.31 to 1.94) | 1.7 (1.39 to 2.18) |
| S2 (Transolver ensemble) | lift | test | unflagged, 100 | 2.77 (2.02 to 3.81) | 2.38 (1.95 to 2.85) | 2.32 (1.81 to 3.2) | 1.43 (1.17 to 1.7) | 1.36 (1.14 to 1.56) |
| S2 (Transolver ensemble) | lift | thick | all, 26 (4 left out) | 15.2 (7.53 to 34.5) | 11.2 (6.32 to 18.6) | 10.6 (7.02 to 21.5) | 10.5 (7.51 to 17.3) | 6.97 (4.26 to 11.9) |
| S2 (Transolver ensemble) | lift | thick | unflagged, 11 | 7.53 (5.18 to 15.1) | 8.12 (5.16 to 12.6) | 7.02 (3.22 to 9.61) | 6.61 (3.49 to 9.89) | 5 (4.1 to 8.47) |
| S2 (Transolver ensemble) | lift | high-alpha | all, 30 | 19.8 (10.3 to 22.5) | 9.62 (5.49 to 12.8) | 27 (19.5 to 38.1) | 15.4 (7.22 to 26.4) | 8.88 (6.32 to 16.9) |
| S2 (Transolver ensemble) | lift | high-alpha | unflagged, 30 | 19.8 (10.3 to 22.5) | 9.62 (5.49 to 12.8) | 27 (19.5 to 38.1) | 15.4 (7.22 to 26.4) | 8.88 (6.32 to 16.9) |
| S2 (Transolver ensemble) | lift | 230xx | all, 28 (2 left out) | 8.27 (7.54 to 17.7) | 6.94 (3 to 14.2) | 10.4 (8.6 to 16.9) | 21.7 (15.9 to 31.8) | 8.74 (3.91 to 14.5) |
| S2 (Transolver ensemble) | lift | 230xx | unflagged, 19 | 7.85 (7.32 to 11.8) | 3.24 (2.32 to 8.16) | 8.63 (7.91 to 10.4) | 18.5 (13.2 to 23) | 4.19 (3.3 to 14) |
| S2 (Transolver ensemble) | drag | test | all, 150 | 4.55 (3.46 to 5.45) | 2.93 (2.23 to 4.07) | 2.82 (2.52 to 3.61) | 2.92 (2.38 to 3.54) | 3.35 (2.47 to 4.37) |
| S2 (Transolver ensemble) | drag | test | unflagged, 100 | 3.32 (2.55 to 4.62) | 2.12 (1.49 to 2.82) | 2.53 (1.95 to 2.82) | 2.17 (1.81 to 2.65) | 2.37 (1.62 to 3.17) |
| S2 (Transolver ensemble) | drag | thick | all, 30 | 20.8 (13 to 30.3) | 14.4 (10.3 to 24.6) | 16.9 (10.7 to 39.5) | 10.6 (4.82 to 19.4) | 15.9 (8.9 to 27.1) |
| S2 (Transolver ensemble) | drag | thick | unflagged, 11 | 20.8 (11 to 28) | 12.3 (7.43 to 22.5) | 11.1 (7.67 to 42.3) | 5.3 (2.88 to 22.1) | 7.51 (2.22 to 44.9) |
| S2 (Transolver ensemble) | drag | high-alpha | all, 30 | 7.03 (3.77 to 9.75) | 5.81 (4.4 to 8.42) | 6.99 (3.61 to 12.6) | 11.6 (3.61 to 17.9) | 5.1 (3.87 to 6.37) |
| S2 (Transolver ensemble) | drag | high-alpha | unflagged, 30 | 7.03 (3.77 to 9.75) | 5.81 (4.4 to 8.42) | 6.99 (3.61 to 12.6) | 11.6 (3.61 to 17.9) | 5.1 (3.87 to 6.37) |
| S2 (Transolver ensemble) | drag | 230xx | all, 30 | 15.4 (8.05 to 23.6) | 13.5 (8.77 to 23.1) | 12.5 (8.9 to 18.2) | 26.3 (16.7 to 32.9) | 14 (12.4 to 24.1) |
| S2 (Transolver ensemble) | drag | 230xx | unflagged, 19 | 9.62 (3.75 to 17.3) | 8.76 (4.17 to 13.2) | 12.1 (7.07 to 14.9) | 19 (9.34 to 31.4) | 13 (10.6 to 16.4) |

### The learning curve

The median |E|/U on the test set of S0 and S1 fitted to the first cases of the training
set, in the configuration chosen on the whole of it.

| Surrogate | Quantity | Training cases | All test cases | Unflagged test cases |
|---|---|---|--:|--:|
| S0 (Gaussian process) | lift | 64 | 0.755 (0.555 to 0.962) over 148 (2 left out) | 0.59 (0.459 to 0.79) over 100 |
| S0 (Gaussian process) | lift | 128 | 0.215 (0.162 to 0.28) over 148 (2 left out) | 0.168 (0.125 to 0.202) over 100 |
| S0 (Gaussian process) | lift | 256 | 0.0738 (0.0544 to 0.108) over 148 (2 left out) | 0.0552 (0.0405 to 0.075) over 100 |
| S0 (Gaussian process) | lift | 500 | 0.0701 (0.0458 to 0.0955) over 148 (2 left out) | 0.0379 (0.0278 to 0.0508) over 100 |
| S0 (Gaussian process) | drag | 64 | 0.274 (0.231 to 0.377) over 150 | 0.215 (0.159 to 0.269) over 100 |
| S0 (Gaussian process) | drag | 128 | 0.0702 (0.0606 to 0.0849) over 150 | 0.0507 (0.0369 to 0.0656) over 100 |
| S0 (Gaussian process) | drag | 256 | 0.0325 (0.0269 to 0.0434) over 150 | 0.0219 (0.0164 to 0.0275) over 100 |
| S0 (Gaussian process) | drag | 500 | 0.0243 (0.0153 to 0.0295) over 150 | 0.0112 (0.00838 to 0.0152) over 100 |
| S1 (MLP ensemble) | lift | 64 | 1.57 (1.05 to 1.87) over 148 (2 left out) | 0.977 (0.758 to 1.32) over 100 |
| S1 (MLP ensemble) | lift | 128 | 0.947 (0.771 to 1.16) over 148 (2 left out) | 0.776 (0.664 to 0.969) over 100 |
| S1 (MLP ensemble) | lift | 256 | 0.784 (0.665 to 0.92) over 148 (2 left out) | 0.638 (0.489 to 0.755) over 100 |
| S1 (MLP ensemble) | lift | 500 | 0.471 (0.389 to 0.687) over 148 (2 left out) | 0.345 (0.294 to 0.447) over 100 |
| S1 (MLP ensemble) | drag | 64 | 0.216 (0.169 to 0.264) over 150 | 0.144 (0.118 to 0.189) over 100 |
| S1 (MLP ensemble) | drag | 128 | 0.0816 (0.0636 to 0.109) over 150 | 0.0551 (0.0441 to 0.0696) over 100 |
| S1 (MLP ensemble) | drag | 256 | 0.0658 (0.0453 to 0.0898) over 150 | 0.0398 (0.0327 to 0.0586) over 100 |
| S1 (MLP ensemble) | drag | 500 | 0.0655 (0.0477 to 0.079) over 150 | 0.0365 (0.0312 to 0.0498) over 100 |

### Cm

S0's and S1's moment: the median |E|, and the median |E|/U_num over the cases whose Cm
has a U_num. There is no tolerance for it and no answer.

| Surrogate | Set | Cases | Median \|E\| | Median \|E\|/U_num |
|---|---|---|--:|--:|
| S0 (Gaussian process) | test | all, 150 | 7.98e-06 (6.25e-06 to 1.06e-05) | 0.187 (0.0664 to 0.34) over 80 (70 left out) |
| S0 (Gaussian process) | test | unflagged, 100 | 7.77e-06 (6.01e-06 to 1.02e-05) | 0.0996 (0.0495 to 0.254) over 57 (43 left out) |
| S0 (Gaussian process) | thick | all, 30 | 0.000273 (8.61e-05 to 0.000491) | 2.05 (0.876 to 8.9) over 20 (10 left out) |
| S0 (Gaussian process) | thick | unflagged, 11 | 6.92e-05 (2.62e-05 to 0.000328) | 0.394 (0.127 to 7.49) over 7 (4 left out) |
| S0 (Gaussian process) | high-alpha | all, 30 | 0.000135 (6.25e-05 to 0.000263) | 1.37 (0.625 to 3.86) over 26 (4 left out) |
| S0 (Gaussian process) | high-alpha | unflagged, 30 | 0.000135 (6.25e-05 to 0.000263) | 1.37 (0.625 to 3.86) over 26 (4 left out) |
| S0 (Gaussian process) | 230xx | all, 30 | 0.016 (0.0158 to 0.0163) | 299 (52.9 to 597) over 19 (11 left out) |
| S0 (Gaussian process) | 230xx | unflagged, 19 | 0.016 (0.0158 to 0.0164) | 299 (70.8 to 597) over 13 (6 left out) |
| S1 (MLP ensemble) | test | all, 150 | 0.000149 (0.000109 to 0.000173) | 1.67 (0.921 to 3.19) over 80 (70 left out) |
| S1 (MLP ensemble) | test | unflagged, 100 | 0.00011 (9.03e-05 to 0.000161) | 1.26 (0.756 to 1.96) over 57 (43 left out) |
| S1 (MLP ensemble) | thick | all, 30 | 0.000742 (0.000347 to 0.00105) | 5.74 (1.98 to 10.4) over 20 (10 left out) |
| S1 (MLP ensemble) | thick | unflagged, 11 | 0.000383 (0.000181 to 0.000815) | 1.81 (0.104 to 9.12) over 7 (4 left out) |
| S1 (MLP ensemble) | high-alpha | all, 30 | 0.000306 (0.00017 to 0.000444) | 3.19 (1.86 to 6.77) over 26 (4 left out) |
| S1 (MLP ensemble) | high-alpha | unflagged, 30 | 0.000306 (0.00017 to 0.000444) | 3.19 (1.86 to 6.77) over 26 (4 left out) |
| S1 (MLP ensemble) | 230xx | all, 30 | 0.0167 (0.0164 to 0.0169) | 307 (55.1 to 614) over 19 (11 left out) |
| S1 (MLP ensemble) | 230xx | unflagged, 19 | 0.0165 (0.0163 to 0.0168) | 307 (72.6 to 614) over 13 (6 left out) |

### S2's field errors

On each test case and field, the L2 norm of S − φ1 over the points S2 is evaluated on,
over that of φ1, S being the members' mean: the median over the test cases.

| Field | All test cases | Unflagged test cases |
|---|--:|--:|
| u in the box | 0.0814 (0.0807 to 0.0822) over 150 | 0.0806 (0.0798 to 0.0815) over 100 |
| v in the box | 0.218 (0.216 to 0.223) over 150 | 0.216 (0.212 to 0.22) over 100 |
| p in the box | 0.0139 (0.0128 to 0.0147) over 150 | 0.0127 (0.0117 to 0.0137) over 100 |
| ν_t in the box | 0.0236 (0.0229 to 0.0243) over 150 | 0.0226 (0.0223 to 0.0232) over 100 |
| p on the section | 0.00952 (0.00908 to 0.0103) over 150 | 0.00827 (0.00703 to 0.00917) over 100 |
| the wall shear stress's x on the section | 0.0116 (0.0111 to 0.0123) over 150 | 0.0122 (0.0115 to 0.0132) over 100 |
| the wall shear stress's y on the section | 0.00927 (0.00876 to 0.00989) over 150 | 0.00876 (0.0081 to 0.00958) over 100 |

### Cost

The dataset's solver time, at the caps and in the run-ons:
1,082 core-hours. A case's, its three grids at their caps together, averaged over
the 790 cases: 1.25 core-hours. The break-even is N = C_up/(C_case − C_inf),
where a surrogate's cost (its upfront core-hours, then C_inf a prediction) meets the
CFD's (C_case a case), worked out as a continuous number: the surrogate costs less from
the first whole number of predictions above it. S2's is worked out from its CPU time
alone, with its GPU hours, its recipe search's and its members' training, beside it.

| Surrogate | Tuning and training, CPU hours | Search and training, GPU hours | Upfront, core-hours | One prediction, CPU core-hours | One prediction on the GPU, s | Break-even, predictions |
|---|--:|--:|--:|--:|--:|--:|
| S0 (Gaussian process) | 0.118 | none | 1,082 | 9.37e-08 | no GPU | 863.6 |
| S1 (MLP ensemble) | 0.768 | none | 1,083 | 3.76e-08 | 0.000375 | 864.2 |
| S2 (Transolver ensemble) | 20.9 | 20.1 | 1,103 | 0.0245 | 1 | 897.8 |

### S0's kernels

Each quantity's fitted kernel as scikit-learn writes it. The constant is a variance, and
the length scales are in the inputs as `fit.py` scales them, each to [0, 1] over the
training cases.

| Quantity | Kernel | Constant | Length scales: m, p, t, α, log10 Re | Noise level |
|---|---|--:|--:|--:|
| lift | `6.91**2 * Matern(length_scale=[9.19, 9.74, 16.8, 4.97, 27.6], nu=2.5) + WhiteKernel(noise_level=1e-10)` | 47.7 | 9.19, 9.74, 16.8, 4.97, 27.6 | 1e-10 |
| drag | `31.6**2 * Matern(length_scale=[8.17, 10.1, 12.8, 4.01, 24.7], nu=2.5) + WhiteKernel(noise_level=1e-10)` | 1,000 | 8.17, 10.1, 12.8, 4.01, 24.7 | 1e-10 |
| moment | `31.6**2 * Matern(length_scale=[15, 15, 24.9, 16, 100], nu=2.5) + WhiteKernel(noise_level=1e-10)` | 1,000 | 15, 15, 24.9, 16, 100 | 1e-10 |
