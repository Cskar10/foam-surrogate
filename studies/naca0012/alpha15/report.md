# Verification report: naca0012-alpha15

foam-verify 0.1.0, from `study.toml`: 3 levels, finest first; refined = mesh; grid sequence structured; refined directions d = 2; formal order 2.

## Verdict

**Not a clean pass.** 2 of 3 quantities of interest are clean passes.

| QoI | Finest grid | Relative U | Grid convergence | Clean pass |
|---|---|---|---|---|
| `Cd` | 0.021261 +/- 0.000860 | 4.0% | monotonic, p = 2.116 | yes |
| `Cl` | 1.53326 +/- 0.00340 | 0.22% | monotonic, p = 2.172 | yes |
| `Cm` | 0.0141333 +/- 0.0000225 | 0.16% | monotonic, p = 4.865 | no |

What stops a clean pass:

- `Cm`: observed order p = 4.865 is outside [0.5, 4] for a formal order of 2, so Fs = 3 is used
- `Cm`: level fine: u_it = 1.17e-06 is 0.0521 of the discretisation uncertainty U = 2.25e-05, more than 1/100 (ASME V&V 20, para. 2-4): iterative error may contaminate the grid study
- `Cm`: level medium: u_it = 3.48e-07 is 0.0154 of the discretisation uncertainty U = 2.25e-05, more than 1/100 (ASME V&V 20, para. 2-4): iterative error may contaminate the grid study
- `Cm`: level coarse: u_it = 5.29e-07 is 0.0235 of the discretisation uncertainty U = 2.25e-05, more than 1/100 (ASME V&V 20, para. 2-4): iterative error may contaminate the grid study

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

**Clean pass.** 0.021261 +/- 0.000860 (GCI, 4.0%); band 0.020401 to 0.022121.

From `postProcessing/forceCoeffs/*/coefficient.dat`, column `Cd`, last value; window: the last 10% of the samples, at least 50.

| Check | Result | Detail |
|---|---|---|
| Grid convergence | pass | grids 1-3: convergence ratio R = 0.5105: monotonic convergence (0 < R < 1.06) |
| Refinement ratio | pass | r21 = 1.429, r32 = 1.400; at least 1.3 (Celik et al. 2008, step 2) |
| Observed order | pass | p = 2.116 (fixed-point iteration, 9 steps), within [0.5, 4] for a formal order of 2; Fs = 1.25; U uses p = 2, the formal order (ASME V&V 20, Appendix C-4) |
| Asymptotic range | pass | GCI_32 / (r21^p GCI_21) = 0.9674, within [0.9, 1.1] |
| Coarser triplets | n/a | 3 grids: no coarser triplet |
| Iterative convergence | pass | converged on every level (tol 0.001) |
| Iterative error | pass | largest u_it / U = 0.00029 (fine), within 1/100 (ASME V&V 20, para. 2-4) |
| Settings consistency | pass | no difference blocks (9 files compared); noted: system/controlDict endTime, system/controlDict writeInterval, system/controlDict functions/forces/writeInterval |
| Refined directions | pass | dim = 2, with empty or wedge patches on every level: frontAndBack |
| Refinement scope | assumed | scope mesh: assumes every cell, near-wall layers included, was refined by the same ratio (Celik et al. 2008, step 2: systematic refinement, geometrically similar cells) |
| Grid sequence | assumed | grid sequence structured: the levels refine one base grid systematically (the base grid may itself be unstructured), so Fs = 1.25 with three or more grids (ASME V&V 20, para. 2-4.1) |

| Level | Value | Iterative | Window | Relative range | Relative drift | u_it | u_it / U |
|---|---|---|---|---|---|---|---|
| fine | 0.02126107 | converged | 300 of 3000, 2701 to 3000 | 2.3e-05 | -2.2e-05 | 2.5e-07 | 0.00029 |
| medium | 0.02197749 | converged | 300 of 3000, 2701 to 3000 | 2.3e-06 | -1.4e-06 | 2.5e-08 | 2.9e-05 |
| coarse | 0.02338087 | converged | 400 of 4000, 3601 to 4000 | 2.5e-06 | 2.2e-06 | 2.9e-08 | 3.4e-05 |

Richardson extrapolation, grids 1-3 (at the observed order; U uses p = 2): phi_ext = 0.02062531, e_a = 3.4%, e_ext = 3.1%, GCI_fine = 3.7%, GCI_32 = 7.7%, Fs = 1.25.

Notes:

- observed order p = 2.116 is above the formal order 2, so the uncertainty uses p = 2 (ASME V&V 20, Appendix C-4); the Richardson numbers and the asymptotic-range check use the observed p

## `Cl`

**Clean pass.** 1.53326 +/- 0.00340 (GCI, 0.22%); band 1.52985 to 1.53666.

From `postProcessing/forceCoeffs/*/coefficient.dat`, column `Cl`, last value; window: the last 10% of the samples, at least 50.

| Check | Result | Detail |
|---|---|---|
| Grid convergence | pass | grids 1-3: convergence ratio R = 0.5007: monotonic convergence (0 < R < 1.06) |
| Refinement ratio | pass | r21 = 1.429, r32 = 1.400; at least 1.3 (Celik et al. 2008, step 2) |
| Observed order | pass | p = 2.172 (fixed-point iteration, 9 steps), within [0.5, 4] for a formal order of 2; Fs = 1.25; U uses p = 2, the formal order (ASME V&V 20, Appendix C-4) |
| Asymptotic range | pass | GCI_32 / (r21^p GCI_21) = 1.002, within [0.9, 1.1] |
| Coarser triplets | n/a | 3 grids: no coarser triplet |
| Iterative convergence | pass | converged on every level (tol 0.001) |
| Iterative error | pass | largest u_it / U = 0.0021 (fine), within 1/100 (ASME V&V 20, para. 2-4) |
| Settings consistency | pass | no difference blocks (9 files compared); noted: system/controlDict endTime, system/controlDict writeInterval, system/controlDict functions/forces/writeInterval |
| Refined directions | pass | dim = 2, with empty or wedge patches on every level: frontAndBack |
| Refinement scope | assumed | scope mesh: assumes every cell, near-wall layers included, was refined by the same ratio (Celik et al. 2008, step 2: systematic refinement, geometrically similar cells) |
| Grid sequence | assumed | grid sequence structured: the levels refine one base grid systematically (the base grid may itself be unstructured), so Fs = 1.25 with three or more grids (ASME V&V 20, para. 2-4.1) |

| Level | Value | Iterative | Window | Relative range | Relative drift | u_it | u_it / U |
|---|---|---|---|---|---|---|---|
| fine | 1.533258 | converged | 300 of 3000, 2701 to 3000 | 9.2e-06 | -9.4e-06 | 7.1e-06 | 0.0021 |
| medium | 1.530423 | converged | 300 of 3000, 2701 to 3000 | 2.9e-06 | -2.9e-06 | 2.2e-06 | 0.00065 |
| coarse | 1.524761 | converged | 400 of 4000, 3601 to 4000 | 3.7e-06 | 3.7e-06 | 2.8e-06 | 0.00084 |

Richardson extrapolation, grids 1-3 (at the observed order; U uses p = 2): phi_ext = 1.535681, e_a = 0.18%, e_ext = 0.16%, GCI_fine = 0.20%, GCI_32 = 0.43%, Fs = 1.25.

Notes:

- observed order p = 2.172 is above the formal order 2, so the uncertainty uses p = 2 (ASME V&V 20, Appendix C-4); the Richardson numbers and the asymptotic-range check use the observed p

## `Cm`

**Not a clean pass.** 0.0141333 +/- 0.0000225 (GCI, 0.16%); band 0.0141108 to 0.0141558.

From `postProcessing/forceCoeffs/*/coefficient.dat`, column `CmPitch`, last value; window: the last 10% of the samples, at least 50.

| Check | Result | Detail |
|---|---|---|
| Grid convergence | pass | grids 1-3: convergence ratio R = 0.199: monotonic convergence (0 < R < 1.06) |
| Refinement ratio | pass | r21 = 1.429, r32 = 1.400; at least 1.3 (Celik et al. 2008, step 2) |
| Observed order | fail | p = 4.865 (fixed-point iteration, 9 steps), outside [0.5, 4] for a formal order of 2; Fs = 3; U uses p = 2, the formal order (ASME V&V 20, Appendix C-4) |
| Asymptotic range | pass | GCI_32 / (r21^p GCI_21) = 1.001, within [0.9, 1.1] |
| Coarser triplets | n/a | 3 grids: no coarser triplet |
| Iterative convergence | pass | converged on every level (tol 0.001) |
| Iterative error | fail | largest u_it / U = 0.052 (fine), above 1/100 (ASME V&V 20, para. 2-4) |
| Settings consistency | pass | no difference blocks (9 files compared); noted: system/controlDict endTime, system/controlDict writeInterval, system/controlDict functions/forces/writeInterval |
| Refined directions | pass | dim = 2, with empty or wedge patches on every level: frontAndBack |
| Refinement scope | assumed | scope mesh: assumes every cell, near-wall layers included, was refined by the same ratio (Celik et al. 2008, step 2: systematic refinement, geometrically similar cells) |
| Grid sequence | assumed | grid sequence structured: the levels refine one base grid systematically (the base grid may itself be unstructured), so Fs = 1.25 with three or more grids (ASME V&V 20, para. 2-4.1) |

| Level | Value | Iterative | Window | Relative range | Relative drift | u_it | u_it / U |
|---|---|---|---|---|---|---|---|
| fine | 0.01413329 | converged | 300 of 3000, 2701 to 3000 | 0.00017 | 0.00017 | 1.2e-06 | 0.052 |
| medium | 0.01412548 | converged | 300 of 3000, 2701 to 3000 | 4.9e-05 | 5.1e-05 | 3.5e-07 | 0.015 |
| coarse | 0.01408619 | converged | 400 of 4000, 3601 to 4000 | 7.5e-05 | -7.4e-05 | 5.3e-07 | 0.023 |

Richardson extrapolation, grids 1-3 (at the observed order; U uses p = 2): phi_ext = 0.01413497, e_a = 0.055%, e_ext = 0.012%, GCI_fine = 0.036%, GCI_32 = 0.20%, Fs = 3.

Notes:

- observed order p = 4.865 is above the formal order 2, so the uncertainty uses p = 2 (ASME V&V 20, Appendix C-4); the Richardson numbers and the asymptotic-range check use the observed p

## Method

- Grid convergence after Celik et al. (2008), with the convergence types of Eça and Hoekstra (2014): Fs = 1.25 on three or more grids of a structured grid sequence, and 3 for an unstructured sequence (ASME V&V 20, para. 2-4.1), on two grids, or when p is outside [0.5, 4]; refinement ratios of at least 1.3; an asymptotic-range ratio within [0.9, 1.1]; with four or more grids, every coarser triplet converges monotonically too. Above the formal order, U uses the formal order (ASME V&V 20, Appendix C-4); the Richardson numbers and the checks keep the observed p. An oscillatory triplet gets a spread bound and never a clean pass (foam-verify docs/gci.md).
- Iterative convergence of each QoI from its own history over the window given with it: converged when its relative range and relative drift are within tol, and u_it is half the range. On the grids behind the result, u_it must be at most U/100 (ASME V&V 20, para. 2-4; docs/iterative.md).
- Settings consistency: the schemes, solver settings, physical properties, boundary conditions and near-wall layer settings of the levels, compared entry by entry (docs/consistency.md).
- U is the uncertainty of the finest-grid value, and the band is that value +/- U. A QoI is a clean pass only when no check fails (docs/report.md).
