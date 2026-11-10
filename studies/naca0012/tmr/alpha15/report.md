# Verification report: naca0012-alpha15-tmr

foam-verify 0.1.0, from `study.toml`: 3 levels, finest first; refined = mesh; grid sequence structured; refined directions d = 2; formal order 2.

## Verdict

**Not a clean pass.** 0 of 3 quantities of interest are clean passes.

| QoI | Finest grid | Relative U | Grid convergence | Clean pass |
|---|---|---|---|---|
| `Cd` | 0.02047704 | n/a | divergence, R = -19.76 | no |
| `Cl` | 1.53738 +/- 0.00191 | 0.12% | oscillatory, R = -0.6482 | no |
| `Cm` | 0.0139075 +/- 0.0000165 | 0.12% | monotonic, p = 1.965 | no |

What stops a clean pass:

- `Cd`: convergence ratio R = (phi2 - phi1)/(phi3 - phi2) = -19.76: |R| >= 1, oscillatory divergence (Eca and Hoekstra 2014)
- `Cd`: the solution is not grid-converged, so no GCI is given
- `Cl`: convergence ratio R = -0.6482: oscillatory convergence (-1 < R < 0)
- `Cl`: oscillatory convergence: the Richardson GCI assumes monotonic behaviour, so the uncertainty is a spread bound, 3 x (max - min)/(n - 1), and the Richardson numbers are shown for reference only
- `Cl`: level 1793x513: u_it = 3.83e-05 is 0.0201 of the discretisation uncertainty U = 0.00191, more than 1/100 (ASME V&V 20, para. 2-4): iterative error may contaminate the grid study
- `Cl`: level 897x257: u_it = 2.2e-05 is 0.0116 of the discretisation uncertainty U = 0.00191, more than 1/100 (ASME V&V 20, para. 2-4): iterative error may contaminate the grid study
- `Cm`: level 1793x513: u_it = 4.11e-06 is 0.249 of the discretisation uncertainty U = 1.65e-05, more than 1/100 (ASME V&V 20, para. 2-4): iterative error may contaminate the grid study
- `Cm`: level 897x257: u_it = 3.35e-06 is 0.203 of the discretisation uncertainty U = 1.65e-05, more than 1/100 (ASME V&V 20, para. 2-4): iterative error may contaminate the grid study
- `Cm`: level 449x129: u_it = 1.27e-06 is 0.077 of the discretisation uncertainty U = 1.65e-05, more than 1/100 (ASME V&V 20, para. 2-4): iterative error may contaminate the grid study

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

**Not a clean pass.** 0.02047704, with no uncertainty estimate.

From `postProcessing/forceCoeffs/*/coefficient.dat`, column `Cd`, last value; window: the last 10% of the samples, at least 50.

| Check | Result | Detail |
|---|---|---|
| Grid convergence | fail | grids 1-3: convergence ratio R = (phi2 - phi1)/(phi3 - phi2) = -19.76: \|R\| >= 1, oscillatory divergence (Eca and Hoekstra 2014); the solution is not grid-converged, so no GCI is given |
| Refinement ratio | pass | r21 = 2.000, r32 = 2.000; at least 1.3 (Celik et al. 2008, step 2) |
| Observed order | n/a | not defined: divergence, R = -19.76 |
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
| 1793x513 | 0.02047704 | converged | 300 of 3000, 2701 to 3000 | 0.00015 | -0.00015 | 1.5e-06 |  |
| 897x257 | 0.02030791 | converged | 300 of 3000, 2701 to 3000 | 6.5e-05 | 5.0e-05 | 6.6e-07 |  |
| 449x129 | 0.02031647 | converged | 400 of 4000, 3601 to 4000 | 3.6e-05 | 8.8e-06 | 3.6e-07 |  |

## `Cl`

**Not a clean pass.** 1.53738 +/- 0.00191 (spread bound, 0.12%); band 1.53547 to 1.53928.

From `postProcessing/forceCoeffs/*/coefficient.dat`, column `Cl`, last value; window: the last 10% of the samples, at least 50.

| Check | Result | Detail |
|---|---|---|
| Grid convergence | fail | grids 1-3: convergence ratio R = -0.6482: oscillatory convergence (-1 < R < 0); U is a spread bound, not a Richardson GCI |
| Refinement ratio | pass | r21 = 2.000, r32 = 2.000; at least 1.3 (Celik et al. 2008, step 2) |
| Observed order | n/a | p = 0.6255 (closed form, equal ratios), within [0.5, 4] for a formal order of 2; Fs = 1.25; for reference only |
| Asymptotic range | n/a | checked only for monotonic convergence |
| Coarser triplets | n/a | 3 grids: no coarser triplet |
| Iterative convergence | pass | converged on every level (tol 0.001) |
| Iterative error | fail | largest u_it / U = 0.020 (1793x513), above 1/100 (ASME V&V 20, para. 2-4) |
| Settings consistency | pass | no difference blocks (9 files compared); noted: system/controlDict endTime, system/controlDict writeInterval, system/controlDict functions/forces/writeInterval |
| Refined directions | pass | dim = 2, with empty or wedge patches on every level: frontAndBack |
| Refinement scope | assumed | scope mesh: assumes every cell, near-wall layers included, was refined by the same ratio (Celik et al. 2008, step 2: systematic refinement, geometrically similar cells) |
| Grid sequence | assumed | grid sequence structured: the levels refine one base grid systematically (the base grid may itself be unstructured), so Fs = 1.25 with three or more grids (ASME V&V 20, para. 2-4.1) |

| Level | Value | Iterative | Window | Relative range | Relative drift | u_it | u_it / U |
|---|---|---|---|---|---|---|---|
| 1793x513 | 1.537378 | converged | 300 of 3000, 2701 to 3000 | 5.0e-05 | 5.0e-05 | 3.8e-05 | 0.020 |
| 897x257 | 1.538201 | converged | 300 of 3000, 2701 to 3000 | 2.9e-05 | -3.1e-05 | 2.2e-05 | 0.012 |
| 449x129 | 1.536931 | converged | 400 of 4000, 3601 to 4000 | 8.1e-06 | 6.9e-06 | 6.2e-06 | 0.0033 |

Richardson extrapolation, grids 1-3 (for reference only, not used for U): phi_ext = 1.535861, e_a = 0.054%, e_ext = 0.099%, GCI_fine = 0.12%, GCI_32 = 0.19%, Fs = 1.25.

## `Cm`

**Not a clean pass.** 0.0139075 +/- 0.0000165 (GCI, 0.12%); band 0.0138910 to 0.0139240.

From `postProcessing/forceCoeffs/*/coefficient.dat`, column `CmPitch`, last value; window: the last 10% of the samples, at least 50.

| Check | Result | Detail |
|---|---|---|
| Grid convergence | pass | grids 1-3: convergence ratio R = 0.2561: monotonic convergence (0 < R < 1) |
| Refinement ratio | pass | r21 = 2.000, r32 = 2.000; at least 1.3 (Celik et al. 2008, step 2) |
| Observed order | pass | p = 1.965 (closed form, equal ratios), within [0.5, 4] for a formal order of 2; Fs = 1.25 |
| Asymptotic range | pass | GCI_32 / (r21^p GCI_21) = 0.9973, within [0.9, 1.1] |
| Coarser triplets | n/a | 3 grids: no coarser triplet |
| Iterative convergence | pass | converged on every level (tol 0.001) |
| Iterative error | fail | largest u_it / U = 0.25 (1793x513), above 1/100 (ASME V&V 20, para. 2-4) |
| Settings consistency | pass | no difference blocks (9 files compared); noted: system/controlDict endTime, system/controlDict writeInterval, system/controlDict functions/forces/writeInterval |
| Refined directions | pass | dim = 2, with empty or wedge patches on every level: frontAndBack |
| Refinement scope | assumed | scope mesh: assumes every cell, near-wall layers included, was refined by the same ratio (Celik et al. 2008, step 2: systematic refinement, geometrically similar cells) |
| Grid sequence | assumed | grid sequence structured: the levels refine one base grid systematically (the base grid may itself be unstructured), so Fs = 1.25 with three or more grids (ASME V&V 20, para. 2-4.1) |

| Level | Value | Iterative | Window | Relative range | Relative drift | u_it | u_it / U |
|---|---|---|---|---|---|---|---|
| 1793x513 | 0.01390749 | converged | 300 of 3000, 2701 to 3000 | 0.00059 | -0.00059 | 4.1e-06 | 0.25 |
| 897x257 | 0.01394583 | converged | 300 of 3000, 2701 to 3000 | 0.00048 | 0.00051 | 3.3e-06 | 0.20 |
| 449x129 | 0.01409550 | converged | 400 of 4000, 3601 to 4000 | 0.00018 | -0.00014 | 1.3e-06 | 0.077 |

Richardson extrapolation, grids 1-3: phi_ext = 0.01389429, e_a = 0.28%, e_ext = 0.095%, GCI_fine = 0.12%, GCI_32 = 0.46%, Fs = 1.25.

## Method

- Grid convergence after Celik et al. (2008), with the convergence types of Eça and Hoekstra (2014): Fs = 1.25 on three or more grids of a structured grid sequence, and 3 for an unstructured sequence (ASME V&V 20, para. 2-4.1), on two grids, or when p is outside [0.5, 4]; refinement ratios of at least 1.3; an asymptotic-range ratio within [0.9, 1.1]; with four or more grids, every coarser triplet converges monotonically too. Above the formal order, U uses the formal order (ASME V&V 20, Appendix C-4); the Richardson numbers and the checks keep the observed p. An oscillatory triplet gets a spread bound and never a clean pass (foam-verify docs/gci.md).
- Iterative convergence of each QoI from its own history over the window given with it: converged when its relative range and relative drift are within tol, and u_it is half the range. On the grids behind the result, u_it must be at most U/100 (ASME V&V 20, para. 2-4; docs/iterative.md).
- Settings consistency: the schemes, solver settings, physical properties, boundary conditions and near-wall layer settings of the levels, compared entry by entry (docs/consistency.md).
- U is the uncertainty of the finest-grid value, and the band is that value +/- U. A QoI is a clean pass only when no check fails (docs/report.md).
