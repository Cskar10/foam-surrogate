# Verification report: naca0012-alpha00

foam-verify 0.1.0, from `study.toml`: 3 levels, finest first; refined = mesh; grid sequence structured; refined directions d = 2; formal order 2.

## Verdict

**Clean pass.** 1 of 1 quantity of interest is a clean pass.

| QoI | Finest grid | Relative U | Grid convergence | Clean pass |
|---|---|---|---|---|
| `Cd` | 0.0082067 +/- 0.0000374 | 0.46% | monotonic, p = 2.892 | yes |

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
| `system/controlDict` | `endTime` | 12000 | 18000 | 24000 | no |
| `system/controlDict` | `writeInterval` | 12000 | 18000 | 24000 | no |
| `system/controlDict` | `functions/forces/writeInterval` | 12000 | 18000 | 24000 | no |

## `Cd`

**Clean pass.** 0.0082067 +/- 0.0000374 (GCI, 0.46%); band 0.0081693 to 0.0082441.

From `postProcessing/forceCoeffs/*/coefficient.dat`, column `Cd`, last value; window: the last 10% of the samples, at least 50.

| Check | Result | Detail |
|---|---|---|
| Grid convergence | pass | grids 1-3: convergence ratio R = 0.3909: monotonic convergence (0 < R < 1.06) |
| Refinement ratio | pass | r21 = 1.429, r32 = 1.400; at least 1.3 (Celik et al. 2008, step 2) |
| Observed order | pass | p = 2.892 (fixed-point iteration, 9 steps), within [0.5, 4] for a formal order of 2; Fs = 1.25; U uses p = 2, the formal order (ASME V&V 20, Appendix C-4) |
| Asymptotic range | pass | GCI_32 / (r21^p GCI_21) = 0.9962, within [0.9, 1.1] |
| Coarser triplets | n/a | 3 grids: no coarser triplet |
| Iterative convergence | pass | converged on every level (tol 0.001) |
| Iterative error | pass | largest u_it / U = 0.0024 (medium), within 1/100 (ASME V&V 20, para. 2-4) |
| Settings consistency | pass | no difference blocks (9 files compared); noted: system/controlDict endTime, system/controlDict writeInterval, system/controlDict functions/forces/writeInterval |
| Refined directions | pass | dim = 2, with empty or wedge patches on every level: frontAndBack |
| Refinement scope | assumed | scope mesh: assumes every cell, near-wall layers included, was refined by the same ratio (Celik et al. 2008, step 2: systematic refinement, geometrically similar cells) |
| Grid sequence | assumed | grid sequence structured: the levels refine one base grid systematically (the base grid may itself be unstructured), so Fs = 1.25 with three or more grids (ASME V&V 20, para. 2-4.1) |

| Level | Value | Iterative | Window | Relative range | Relative drift | u_it | u_it / U |
|---|---|---|---|---|---|---|---|
| fine | 0.008206702 | converged | 1200 of 12000, 10801 to 12000 | 2.0e-05 | 2.0e-05 | 8.0e-08 | 0.0021 |
| medium | 0.008237837 | converged | 1800 of 18000, 16201 to 18000 | 2.2e-05 | 2.2e-05 | 8.9e-08 | 0.0024 |
| coarse | 0.008317475 | converged | 2400 of 24000, 21601 to 24000 | 2.0e-05 | 2.0e-05 | 8.4e-08 | 0.0023 |

Richardson extrapolation, grids 1-3 (at the observed order; U uses p = 2): phi_ext = 0.008189456, e_a = 0.38%, e_ext = 0.21%, GCI_fine = 0.26%, GCI_32 = 0.73%, Fs = 1.25.

Notes:

- observed order p = 2.892 is above the formal order 2, so the uncertainty uses p = 2 (ASME V&V 20, Appendix C-4); the Richardson numbers and the asymptotic-range check use the observed p

## Method

- Grid convergence after Celik et al. (2008), with the convergence types of Eça and Hoekstra (2014): Fs = 1.25 on three or more grids of a structured grid sequence, and 3 for an unstructured sequence (ASME V&V 20, para. 2-4.1), on two grids, or when p is outside [0.5, 4]; refinement ratios of at least 1.3; an asymptotic-range ratio within [0.9, 1.1]; with four or more grids, every coarser triplet converges monotonically too. Above the formal order, U uses the formal order (ASME V&V 20, Appendix C-4); the Richardson numbers and the checks keep the observed p. An oscillatory triplet gets a spread bound and never a clean pass (foam-verify docs/gci.md).
- Iterative convergence of each QoI from its own history over the window given with it: converged when its relative range and relative drift are within tol, and u_it is half the range. On the grids behind the result, u_it must be at most U/100 (ASME V&V 20, para. 2-4; docs/iterative.md).
- Settings consistency: the schemes, solver settings, physical properties, boundary conditions and near-wall layer settings of the levels, compared entry by entry (docs/consistency.md).
- U is the uncertainty of the finest-grid value, and the band is that value +/- U. A QoI is a clean pass only when no check fails (docs/report.md).
