# Verification report: naca0012-alpha10-tmr

foam-verify 0.1.0, from `study.toml`: 3 levels, finest first; refined = mesh; grid sequence structured; refined directions d = 2; formal order 2.

## Verdict

**Not a clean pass.** 0 of 3 quantities of interest are clean passes.

| QoI | Finest grid | Relative U | Grid convergence | Clean pass |
|---|---|---|---|---|
| `Cd` | 0.01222 +/- 0.00213 | 17% | monotonic, p = 0.1740 | no |
| `Cl` | 1.078181 +/- 0.000309 | 0.029% | monotonic, p = 1.441 | no |
| `Cm` | 0.005871843 | n/a | divergence, R = 1.068 | no |

What stops a clean pass:

- `Cd`: observed order p = 0.174 is outside [0.5, 4] for a formal order of 2, so Fs = 3 is used
- `Cl`: level 1793x513: u_it = 8.4e-06 is 0.0272 of the discretisation uncertainty U = 0.000309, more than 1/100 (ASME V&V 20, para. 2-4): iterative error may contaminate the grid study
- `Cl`: level 449x129: u_it = 5.03e-06 is 0.0163 of the discretisation uncertainty U = 0.000309, more than 1/100 (ASME V&V 20, para. 2-4): iterative error may contaminate the grid study
- `Cm`: convergence ratio R = (phi2 - phi1)/(phi3 - phi2) = 1.068: |R| >= 1, monotonic divergence (Eca and Hoekstra 2014)
- `Cm`: the solution is not grid-converged, so no GCI is given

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

**Not a clean pass.** 0.01222 +/- 0.00213 (GCI, 17%); band 0.01009 to 0.01435.

From `postProcessing/forceCoeffs/*/coefficient.dat`, column `Cd`, last value; window: the last 10% of the samples, at least 50.

| Check | Result | Detail |
|---|---|---|
| Grid convergence | pass | grids 1-3: convergence ratio R = 0.8864: monotonic convergence (0 < R < 1) |
| Refinement ratio | pass | r21 = 2.000, r32 = 2.000; at least 1.3 (Celik et al. 2008, step 2) |
| Observed order | fail | p = 0.1740 (closed form, equal ratios), outside [0.5, 4] for a formal order of 2; Fs = 3 |
| Asymptotic range | pass | GCI_32 / (r21^p GCI_21) = 1.007, within [0.9, 1.1] |
| Coarser triplets | n/a | 3 grids: no coarser triplet |
| Iterative convergence | pass | converged on every level (tol 0.001) |
| Iterative error | pass | largest u_it / U = 0.00016 (897x257), within 1/100 (ASME V&V 20, para. 2-4) |
| Settings consistency | pass | no difference blocks (9 files compared); noted: system/controlDict endTime, system/controlDict writeInterval, system/controlDict functions/forces/writeInterval |
| Refined directions | pass | dim = 2, with empty or wedge patches on every level: frontAndBack |
| Refinement scope | assumed | scope mesh: assumes every cell, near-wall layers included, was refined by the same ratio (Celik et al. 2008, step 2: systematic refinement, geometrically similar cells) |
| Grid sequence | assumed | grid sequence structured: the levels refine one base grid systematically (the base grid may itself be unstructured), so Fs = 1.25 with three or more grids (ASME V&V 20, para. 2-4.1) |

| Level | Value | Iterative | Window | Relative range | Relative drift | u_it | u_it / U |
|---|---|---|---|---|---|---|---|
| 1793x513 | 0.01222202 | converged | 300 of 3000, 2701 to 3000 | 1.8e-05 | -1.8e-05 | 1.1e-07 | 5.2e-05 |
| 897x257 | 0.01213109 | converged | 300 of 3000, 2701 to 3000 | 5.6e-05 | 6.0e-05 | 3.4e-07 | 0.00016 |
| 449x129 | 0.01202851 | converged | 400 of 4000, 3601 to 4000 | 1.2e-05 | 1.2e-05 | 7.4e-08 | 3.5e-05 |

Richardson extrapolation, grids 1-3: phi_ext = 0.01293117, e_a = 0.74%, e_ext = 5.5%, GCI_fine = 17%, GCI_32 = 20%, Fs = 3.

## `Cl`

**Not a clean pass.** 1.078181 +/- 0.000309 (GCI, 0.029%); band 1.077871 to 1.078490.

From `postProcessing/forceCoeffs/*/coefficient.dat`, column `Cl`, last value; window: the last 10% of the samples, at least 50.

| Check | Result | Detail |
|---|---|---|
| Grid convergence | pass | grids 1-3: convergence ratio R = 0.3682: monotonic convergence (0 < R < 1) |
| Refinement ratio | pass | r21 = 2.000, r32 = 2.000; at least 1.3 (Celik et al. 2008, step 2) |
| Observed order | pass | p = 1.441 (closed form, equal ratios), within [0.5, 4] for a formal order of 2; Fs = 1.25 |
| Asymptotic range | pass | GCI_32 / (r21^p GCI_21) = 0.9996, within [0.9, 1.1] |
| Coarser triplets | n/a | 3 grids: no coarser triplet |
| Iterative convergence | pass | converged on every level (tol 0.001) |
| Iterative error | fail | largest u_it / U = 0.027 (1793x513), above 1/100 (ASME V&V 20, para. 2-4) |
| Settings consistency | pass | no difference blocks (9 files compared); noted: system/controlDict endTime, system/controlDict writeInterval, system/controlDict functions/forces/writeInterval |
| Refined directions | pass | dim = 2, with empty or wedge patches on every level: frontAndBack |
| Refinement scope | assumed | scope mesh: assumes every cell, near-wall layers included, was refined by the same ratio (Celik et al. 2008, step 2: systematic refinement, geometrically similar cells) |
| Grid sequence | assumed | grid sequence structured: the levels refine one base grid systematically (the base grid may itself be unstructured), so Fs = 1.25 with three or more grids (ASME V&V 20, para. 2-4.1) |

| Level | Value | Iterative | Window | Relative range | Relative drift | u_it | u_it / U |
|---|---|---|---|---|---|---|---|
| 1793x513 | 1.078181 | converged | 300 of 3000, 2701 to 3000 | 1.6e-05 | 1.6e-05 | 8.4e-06 | 0.027 |
| 897x257 | 1.078605 | converged | 300 of 3000, 2701 to 3000 | 3.6e-06 | -2.8e-06 | 1.9e-06 | 0.0062 |
| 449x129 | 1.079758 | converged | 400 of 4000, 3601 to 4000 | 9.3e-06 | 9.3e-06 | 5.0e-06 | 0.016 |

Richardson extrapolation, grids 1-3: phi_ext = 1.077933, e_a = 0.039%, e_ext = 0.023%, GCI_fine = 0.029%, GCI_32 = 0.078%, Fs = 1.25.

## `Cm`

**Not a clean pass.** 0.005871843, with no uncertainty estimate.

From `postProcessing/forceCoeffs/*/coefficient.dat`, column `CmPitch`, last value; window: the last 10% of the samples, at least 50.

| Check | Result | Detail |
|---|---|---|
| Grid convergence | fail | grids 1-3: convergence ratio R = (phi2 - phi1)/(phi3 - phi2) = 1.068: \|R\| >= 1, monotonic divergence (Eca and Hoekstra 2014); the solution is not grid-converged, so no GCI is given |
| Refinement ratio | pass | r21 = 2.000, r32 = 2.000; at least 1.3 (Celik et al. 2008, step 2) |
| Observed order | n/a | not defined: divergence, R = 1.068 |
| Asymptotic range | n/a | checked only for monotonic convergence |
| Coarser triplets | n/a | 3 grids: no coarser triplet |
| Iterative convergence | pass | converged on every level (tol 0.001) |
| Iterative error | n/a | no discretisation uncertainty U to compare with |
| Settings consistency | pass | no difference blocks (9 files compared); noted: system/controlDict endTime, system/controlDict writeInterval, system/controlDict functions/forces/writeInterval |
| Refined directions | pass | dim = 2, with empty or wedge patches on every level: frontAndBack |
| Refinement scope | assumed | scope mesh: assumes every cell, near-wall layers included, was refined by the same ratio (Celik et al. 2008, step 2: systematic refinement, geometrically similar cells) |
| Grid sequence | assumed | grid sequence structured: the levels refine one base grid systematically (the base grid may itself be unstructured), so Fs = 1.25 with three or more grids (ASME V&V 20, para. 2-4.1) |

| Level | Value | Iterative | Window | Relative range | Relative drift | u_it | u_it / U |
|---|---|---|---|---|---|---|---|
| 1793x513 | 0.005871843 | converged | 300 of 3000, 2701 to 3000 | 0.00044 | -0.00044 | 1.3e-06 |  |
| 897x257 | 0.005910067 | converged | 300 of 3000, 2701 to 3000 | 0.00010 | -5.8e-05 | 3.1e-07 |  |
| 449x129 | 0.005945861 | converged | 400 of 4000, 3601 to 4000 | 0.00036 | -0.00036 | 1.1e-06 |  |

## Method

- Grid convergence after Celik et al. (2008), with the convergence types of Eça and Hoekstra (2014): Fs = 1.25 on three or more grids of a structured grid sequence, and 3 for an unstructured sequence (ASME V&V 20, para. 2-4.1), on two grids, or when p is outside [0.5, 4]; refinement ratios of at least 1.3; an asymptotic-range ratio within [0.9, 1.1]; with four or more grids, every coarser triplet converges monotonically too. Above the formal order, U uses the formal order (ASME V&V 20, Appendix C-4); the Richardson numbers and the checks keep the observed p. An oscillatory triplet gets a spread bound and never a clean pass (foam-verify docs/gci.md).
- Iterative convergence of each QoI from its own history over the window given with it: converged when its relative range and relative drift are within tol, and u_it is half the range. On the grids behind the result, u_it must be at most U/100 (ASME V&V 20, para. 2-4; docs/iterative.md).
- Settings consistency: the schemes, solver settings, physical properties, boundary conditions and near-wall layer settings of the levels, compared entry by entry (docs/consistency.md).
- U is the uncertainty of the finest-grid value, and the band is that value +/- U. A QoI is a clean pass only when no check fails (docs/report.md).
