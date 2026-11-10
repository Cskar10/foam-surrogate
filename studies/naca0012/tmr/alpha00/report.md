# Verification report: naca0012-alpha00-tmr

foam-verify 0.1.0, from `study.toml`: 3 levels, finest first; refined = mesh; grid sequence structured; refined directions d = 2; formal order 2.

## Verdict

**Not a clean pass.** 0 of 1 quantity of interest are clean passes.

| QoI | Finest grid | Relative U | Grid convergence | Clean pass |
|---|---|---|---|---|
| `Cd` | 0.00812386 +/- 0.00000786 | 0.097% | monotonic, p = 3.234 | no |

What stops a clean pass:

- `Cd`: level 897x257: u_it = 1.03e-07 is 0.0131 of the discretisation uncertainty U = 7.86e-06, more than 1/100 (ASME V&V 20, para. 2-4): iterative error may contaminate the grid study
- `Cd`: level 449x129: u_it = 3.77e-07 is 0.048 of the discretisation uncertainty U = 7.86e-06, more than 1/100 (ASME V&V 20, para. 2-4): iterative error may contaminate the grid study

## Levels

| Level | Folder | Cells | r to the next coarser |
|---|---|---|---|
| 1793x513 | `1793x513` | 917,504 | 2.000 |
| 897x257 | `897x257` | 229,376 | 2.000 |
| 449x129 | `449x129` | 57,344 |  |

## Settings consistency

**Pass.** No difference blocks a clean pass; the differences below are noted.

Compared on every level: `system/fvSchemes`, `system/fvSolution`, `constant/transportProperties`, `constant/turbulenceProperties`, `0/U`, `0/nuTilda`, `0/nut`, `0/p`, `system/controlDict`.

| File | Entry | 1793x513 | 897x257 | 449x129 | Blocks |
|---|---|---|---|---|---|
| `system/controlDict` | `endTime` | 3000 | 3000 | 4000 | no |
| `system/controlDict` | `writeInterval` | 3000 | 3000 | 4000 | no |
| `system/controlDict` | `functions/forces/writeInterval` | 3000 | 3000 | 4000 | no |

## `Cd`

**Not a clean pass.** 0.00812386 +/- 0.00000786 (GCI, 0.097%); band 0.00811599 to 0.00813172.

From `postProcessing/forceCoeffs/*/coefficient.dat`, column `Cd`, last value; window: the last 10% of the samples, at least 50.

| Check | Result | Detail |
|---|---|---|
| Grid convergence | pass | grids 1-3: convergence ratio R = 0.1063: monotonic convergence (0 < R < 1) |
| Refinement ratio | pass | r21 = 2.000, r32 = 2.000; at least 1.3 (Celik et al. 2008, step 2) |
| Observed order | pass | p = 3.234 (closed form, equal ratios), within [0.5, 4] for a formal order of 2; Fs = 1.25; U uses p = 2, the formal order (ASME V&V 20, Appendix C-4) |
| Asymptotic range | pass | GCI_32 / (r21^p GCI_21) = 0.9977, within [0.9, 1.1] |
| Coarser triplets | n/a | 3 grids: no coarser triplet |
| Iterative convergence | pass | converged on every level (tol 0.001) |
| Iterative error | fail | largest u_it / U = 0.048 (449x129), above 1/100 (ASME V&V 20, para. 2-4) |
| Settings consistency | pass | no difference blocks (9 files compared); noted: system/controlDict endTime, system/controlDict writeInterval, system/controlDict functions/forces/writeInterval |
| Refined directions | pass | dim = 2, with empty or wedge patches on every level: frontAndBack |
| Refinement scope | assumed | scope mesh: assumes every cell, near-wall layers included, was refined by the same ratio (Celik et al. 2008, step 2: systematic refinement, geometrically similar cells) |
| Grid sequence | assumed | grid sequence structured: the levels refine one base grid systematically (the base grid may itself be unstructured), so Fs = 1.25 with three or more grids (ASME V&V 20, para. 2-4.1) |

| Level | Value | Iterative | Window | Relative range | Relative drift | u_it | u_it / U |
|---|---|---|---|---|---|---|---|
| 1793x513 | 0.008123857 | converged | 300 of 3000, 2701 to 3000 | 6.2e-07 | 6.0e-07 | 2.5e-09 | 0.00032 |
| 897x257 | 0.008142729 | converged | 300 of 3000, 2701 to 3000 | 2.5e-05 | 2.5e-05 | 1.0e-07 | 0.013 |
| 449x129 | 0.008320324 | converged | 400 of 4000, 3601 to 4000 | 9.1e-05 | 9.1e-05 | 3.8e-07 | 0.048 |

Richardson extrapolation, grids 1-3 (at the observed order; U uses p = 2): phi_ext = 0.008121613, e_a = 0.23%, e_ext = 0.028%, GCI_fine = 0.035%, GCI_32 = 0.32%, Fs = 1.25.

Notes:

- observed order p = 3.234 is above the formal order 2, so the uncertainty uses p = 2 (ASME V&V 20, Appendix C-4); the Richardson numbers and the asymptotic-range check use the observed p

## Method

- Grid convergence after Celik et al. (2008), with the convergence types of Eça and Hoekstra (2014): Fs = 1.25 on three or more grids of a structured grid sequence, and 3 for an unstructured sequence (ASME V&V 20, para. 2-4.1), on two grids, or when p is outside [0.5, 4]; refinement ratios of at least 1.3; an asymptotic-range ratio within [0.9, 1.1]; with four or more grids, every coarser triplet converges monotonically too. Above the formal order, U uses the formal order (ASME V&V 20, Appendix C-4); the Richardson numbers and the checks keep the observed p. An oscillatory triplet gets a spread bound and never a clean pass (foam-verify docs/gci.md).
- Iterative convergence of each QoI from its own history over the window given with it: converged when its relative range and relative drift are within tol, and u_it is half the range. On the grids behind the result, u_it must be at most U/100 (ASME V&V 20, para. 2-4; docs/iterative.md).
- Settings consistency: the schemes, solver settings, physical properties, boundary conditions and near-wall layer settings of the levels, compared entry by entry (docs/consistency.md).
- U is the uncertainty of the finest-grid value, and the band is that value +/- U. A QoI is a clean pass only when no check fails (docs/report.md).
