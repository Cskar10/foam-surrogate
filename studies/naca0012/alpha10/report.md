# Verification report: naca0012-alpha10

foam-verify 0.1.0, from `study.toml`: 3 levels, finest first; refined = mesh; grid sequence structured; refined directions d = 2; formal order 2.

## Verdict

**Not a clean pass.** 2 of 3 quantities of interest are clean passes.

| QoI | Finest grid | Relative U | Grid convergence | Clean pass |
|---|---|---|---|---|
| `Cd` | 0.012655 +/- 0.000431 | 3.4% | monotonic, p = 2.137 | yes |
| `Cl` | 1.07531 +/- 0.00181 | 0.17% | monotonic, p = 2.045 | yes |
| `Cm` | 0.0061194 +/- 0.0000285 | 0.46% | oscillatory, R = -0.1683 | no |

What stops a clean pass:

- `Cm`: convergence ratio R = -0.1683: oscillatory convergence (-1 < R < 0)
- `Cm`: observed order p = 5.251 is outside [0.5, 4] for a formal order of 2, so Fs = 3 is used
- `Cm`: oscillatory convergence: the Richardson GCI assumes monotonic behaviour, so the uncertainty is a spread bound, 3 x (max - min)/(n - 1), and the Richardson numbers are shown for reference only
- `Cm`: level fine: u_it = 3.27e-07 is 0.0115 of the discretisation uncertainty U = 2.85e-05, more than 1/100 (ASME V&V 20, para. 2-4): iterative error may contaminate the grid study
- `Cm`: level coarse: u_it = 1.39e-06 is 0.0488 of the discretisation uncertainty U = 2.85e-05, more than 1/100 (ASME V&V 20, para. 2-4): iterative error may contaminate the grid study

## Levels

| Level | Folder | Cells | r to the next coarser |
|---|---|---|---|
| fine | `fine` | 249,600 | 1.429 |
| medium | `medium` | 122,304 | 1.400 |
| coarse | `coarse` | 62,400 |  |

## Settings consistency

**Pass.** No difference blocks a clean pass; the differences below are noted.

Compared on every level: `system/fvSchemes`, `system/fvSolution`, `constant/transportProperties`, `constant/turbulenceProperties`, `0/U`, `0/nuTilda`, `0/nut`, `0/p`, `system/controlDict`.

| File | Entry | fine | medium | coarse | Blocks |
|---|---|---|---|---|---|
| `system/controlDict` | `endTime` | 3000 | 3000 | 4000 | no |
| `system/controlDict` | `writeInterval` | 3000 | 3000 | 4000 | no |
| `system/controlDict` | `functions/forces/writeInterval` | 3000 | 3000 | 4000 | no |

## `Cd`

**Clean pass.** 0.012655 +/- 0.000431 (GCI, 3.4%); band 0.012224 to 0.013085.

From `postProcessing/forceCoeffs/*/coefficient.dat`, column `Cd`, last value; window: the last 10% of the samples, at least 50.

| Check | Result | Detail |
|---|---|---|
| Grid convergence | pass | grids 1-3: convergence ratio R = 0.5068: monotonic convergence (0 < R < 1.06) |
| Refinement ratio | pass | r21 = 1.429, r32 = 1.400; at least 1.3 (Celik et al. 2008, step 2) |
| Observed order | pass | p = 2.137 (fixed-point iteration, 9 steps), within [0.5, 4] for a formal order of 2; Fs = 1.25; U uses p = 2, the formal order (ASME V&V 20, Appendix C-4) |
| Asymptotic range | pass | GCI_32 / (r21^p GCI_21) = 0.9725, within [0.9, 1.1] |
| Coarser triplets | n/a | 3 grids: no coarser triplet |
| Iterative convergence | pass | converged on every level (tol 0.001) |
| Iterative error | pass | largest u_it / U = 0.00027 (coarse), within 1/100 (ASME V&V 20, para. 2-4) |
| Settings consistency | pass | no difference blocks (9 files compared); noted: system/controlDict endTime, system/controlDict writeInterval, system/controlDict functions/forces/writeInterval |
| Refined directions | pass | dim = 2, with empty or wedge patches on every level: frontAndBack |
| Refinement scope | assumed | scope mesh: assumes every cell, near-wall layers included, was refined by the same ratio (Celik et al. 2008, step 2: systematic refinement, geometrically similar cells) |
| Grid sequence | assumed | grid sequence structured: the levels refine one base grid systematically (the base grid may itself be unstructured), so Fs = 1.25 with three or more grids (ASME V&V 20, para. 2-4.1) |

| Level | Value | Iterative | Window | Relative range | Relative drift | u_it | u_it / U |
|---|---|---|---|---|---|---|---|
| fine | 0.01265470 | converged | 300 of 3000, 2701 to 3000 | 1.2e-05 | -1.2e-05 | 7.9e-08 | 0.00018 |
| medium | 0.01301316 | converged | 300 of 3000, 2701 to 3000 | 4.8e-07 | 4.5e-07 | 3.1e-09 | 7.3e-06 |
| coarse | 0.01372046 | converged | 400 of 4000, 3601 to 4000 | 1.7e-05 | 1.7e-05 | 1.2e-07 | 0.00027 |

Richardson extrapolation, grids 1-3 (at the observed order; U uses p = 2): phi_ext = 0.01234105, e_a = 2.8%, e_ext = 2.5%, GCI_fine = 3.1%, GCI_32 = 6.5%, Fs = 1.25.

Notes:

- observed order p = 2.137 is above the formal order 2, so the uncertainty uses p = 2 (ASME V&V 20, Appendix C-4); the Richardson numbers and the asymptotic-range check use the observed p

## `Cl`

**Clean pass.** 1.07531 +/- 0.00181 (GCI, 0.17%); band 1.07351 to 1.07712.

From `postProcessing/forceCoeffs/*/coefficient.dat`, column `Cl`, last value; window: the last 10% of the samples, at least 50.

| Check | Result | Detail |
|---|---|---|
| Grid convergence | pass | grids 1-3: convergence ratio R = 0.523: monotonic convergence (0 < R < 1.06) |
| Refinement ratio | pass | r21 = 1.429, r32 = 1.400; at least 1.3 (Celik et al. 2008, step 2) |
| Observed order | pass | p = 2.045 (fixed-point iteration, 9 steps), within [0.5, 4] for a formal order of 2; Fs = 1.25; U uses p = 2, the formal order (ASME V&V 20, Appendix C-4) |
| Asymptotic range | pass | GCI_32 / (r21^p GCI_21) = 1.001, within [0.9, 1.1] |
| Coarser triplets | n/a | 3 grids: no coarser triplet |
| Iterative convergence | pass | converged on every level (tol 0.001) |
| Iterative error | pass | largest u_it / U = 0.0036 (coarse), within 1/100 (ASME V&V 20, para. 2-4) |
| Settings consistency | pass | no difference blocks (9 files compared); noted: system/controlDict endTime, system/controlDict writeInterval, system/controlDict functions/forces/writeInterval |
| Refined directions | pass | dim = 2, with empty or wedge patches on every level: frontAndBack |
| Refinement scope | assumed | scope mesh: assumes every cell, near-wall layers included, was refined by the same ratio (Celik et al. 2008, step 2: systematic refinement, geometrically similar cells) |
| Grid sequence | assumed | grid sequence structured: the levels refine one base grid systematically (the base grid may itself be unstructured), so Fs = 1.25 with three or more grids (ASME V&V 20, para. 2-4.1) |

| Level | Value | Iterative | Window | Relative range | Relative drift | u_it | u_it / U |
|---|---|---|---|---|---|---|---|
| fine | 1.075314 | converged | 300 of 3000, 2701 to 3000 | 3.3e-06 | -3.4e-06 | 1.8e-06 | 0.00097 |
| medium | 1.073808 | converged | 300 of 3000, 2701 to 3000 | 1.5e-06 | 1.5e-06 | 7.9e-07 | 0.00043 |
| coarse | 1.070928 | converged | 400 of 4000, 3601 to 4000 | 1.2e-05 | 1.2e-05 | 6.6e-06 | 0.0036 |

Richardson extrapolation, grids 1-3 (at the observed order; U uses p = 2): phi_ext = 1.076716, e_a = 0.14%, e_ext = 0.13%, GCI_fine = 0.16%, GCI_32 = 0.34%, Fs = 1.25.

Notes:

- observed order p = 2.045 is above the formal order 2, so the uncertainty uses p = 2 (ASME V&V 20, Appendix C-4); the Richardson numbers and the asymptotic-range check use the observed p

## `Cm`

**Not a clean pass.** 0.0061194 +/- 0.0000285 (spread bound, 0.46%); band 0.0060909 to 0.0061478.

From `postProcessing/forceCoeffs/*/coefficient.dat`, column `CmPitch`, last value; window: the last 10% of the samples, at least 50.

| Check | Result | Detail |
|---|---|---|
| Grid convergence | fail | grids 1-3: convergence ratio R = -0.1683: oscillatory convergence (-1 < R < 0); U is a spread bound, not a Richardson GCI |
| Refinement ratio | pass | r21 = 1.429, r32 = 1.400; at least 1.3 (Celik et al. 2008, step 2) |
| Observed order | n/a | p = 5.251 (fixed-point iteration, 10 steps), outside [0.5, 4] for a formal order of 2; Fs = 3; for reference only |
| Asymptotic range | n/a | checked only for monotonic convergence |
| Coarser triplets | n/a | 3 grids: no coarser triplet |
| Iterative convergence | pass | converged on every level (tol 0.001) |
| Iterative error | fail | largest u_it / U = 0.049 (coarse), above 1/100 (ASME V&V 20, para. 2-4) |
| Settings consistency | pass | no difference blocks (9 files compared); noted: system/controlDict endTime, system/controlDict writeInterval, system/controlDict functions/forces/writeInterval |
| Refined directions | pass | dim = 2, with empty or wedge patches on every level: frontAndBack |
| Refinement scope | assumed | scope mesh: assumes every cell, near-wall layers included, was refined by the same ratio (Celik et al. 2008, step 2: systematic refinement, geometrically similar cells) |
| Grid sequence | assumed | grid sequence structured: the levels refine one base grid systematically (the base grid may itself be unstructured), so Fs = 1.25 with three or more grids (ASME V&V 20, para. 2-4.1) |

| Level | Value | Iterative | Window | Relative range | Relative drift | u_it | u_it / U |
|---|---|---|---|---|---|---|---|
| fine | 0.006119360 | converged | 300 of 3000, 2701 to 3000 | 0.00011 | 0.00011 | 3.3e-07 | 0.012 |
| medium | 0.006122554 | converged | 300 of 3000, 2701 to 3000 | 5.9e-05 | -6.0e-05 | 1.8e-07 | 0.0064 |
| coarse | 0.006103584 | converged | 400 of 4000, 3601 to 4000 | 0.00045 | -0.00045 | 1.4e-06 | 0.049 |

Richardson extrapolation, grids 1-3 (for reference only, not used for U): phi_ext = 0.006118781, e_a = 0.052%, e_ext = 0.0095%, GCI_fine = 0.028%, GCI_32 = 0.19%, Fs = 3.

## Method

- Grid convergence after Celik et al. (2008), with the convergence types of Eça and Hoekstra (2014): Fs = 1.25 on three or more grids of a structured grid sequence, and 3 for an unstructured sequence (ASME V&V 20, para. 2-4.1), on two grids, or when p is outside [0.5, 4]; refinement ratios of at least 1.3; an asymptotic-range ratio within [0.9, 1.1]; with four or more grids, every coarser triplet converges monotonically too. Above the formal order, U uses the formal order (ASME V&V 20, Appendix C-4); the Richardson numbers and the checks keep the observed p. An oscillatory triplet gets a spread bound and never a clean pass (foam-verify docs/gci.md).
- Iterative convergence of each QoI from its own history over the window given with it: converged when its relative range and relative drift are within tol, and u_it is half the range. On the grids behind the result, u_it must be at most U/100 (ASME V&V 20, para. 2-4; docs/iterative.md).
- Settings consistency: the schemes, solver settings, physical properties, boundary conditions and near-wall layer settings of the levels, compared entry by entry (docs/consistency.md).
- U is the uncertainty of the finest-grid value, and the band is that value +/- U. A QoI is a clean pass only when no check fails (docs/report.md).
