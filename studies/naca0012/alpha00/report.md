# Verification report: naca0012-alpha00

foam-verify 0.1.0, from `study.toml`: 3 levels, finest first; refined = mesh; grid sequence structured; refined directions d = 2; formal order 2.

## Verdict

**Not a clean pass.** 0 of 1 quantity of interest are clean passes.

| QoI | Finest grid | Relative U | Grid convergence | Clean pass |
|---|---|---|---|---|
| `Cd` | 0.0082050 +/- 0.0000346 | 0.42% | monotonic, p = 2.967 | no |

What stops a clean pass:

- `Cd`: level coarse: u_it = 6.88e-07 is 0.0199 of the discretisation uncertainty U = 3.46e-05, more than 1/100 (ASME V&V 20, para. 2-4): iterative error may contaminate the grid study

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

**Not a clean pass.** 0.0082050 +/- 0.0000346 (GCI, 0.42%); band 0.0081704 to 0.0082395.

From `postProcessing/forceCoeffs/*/coefficient.dat`, column `Cd`, last value; window: the last 10% of the samples, at least 50.

| Check | Result | Detail |
|---|---|---|
| Grid convergence | pass | grids 1-3: convergence ratio R = 0.381: monotonic convergence (0 < R < 1.06) |
| Refinement ratio | pass | r21 = 1.429, r32 = 1.400; at least 1.3 (Celik et al. 2008, step 2) |
| Observed order | pass | p = 2.967 (fixed-point iteration, 9 steps), within [0.5, 4] for a formal order of 2; Fs = 1.25; U uses p = 2, the formal order (ASME V&V 20, Appendix C-4) |
| Asymptotic range | pass | GCI_32 / (r21^p GCI_21) = 0.9965, within [0.9, 1.1] |
| Coarser triplets | n/a | 3 grids: no coarser triplet |
| Iterative convergence | pass | converged on every level (tol 0.001) |
| Iterative error | fail | largest u_it / U = 0.020 (coarse), above 1/100 (ASME V&V 20, para. 2-4) |
| Settings consistency | pass | no difference blocks (9 files compared); noted: system/controlDict endTime, system/controlDict writeInterval, system/controlDict functions/forces/writeInterval |
| Refined directions | pass | dim = 2, with empty or wedge patches on every level: frontAndBack |
| Refinement scope | assumed | scope mesh: assumes every cell, near-wall layers included, was refined by the same ratio (Celik et al. 2008, step 2: systematic refinement, geometrically similar cells) |
| Grid sequence | assumed | grid sequence structured: the levels refine one base grid systematically (the base grid may itself be unstructured), so Fs = 1.25 with three or more grids (ASME V&V 20, para. 2-4.1) |

| Level | Value | Iterative | Window | Relative range | Relative drift | u_it | u_it / U |
|---|---|---|---|---|---|---|---|
| fine | 0.008204971 | converged | 300 of 3000, 2701 to 3000 | 1.0e-05 | 1.0e-05 | 4.2e-08 | 0.0012 |
| medium | 0.008233761 | converged | 300 of 3000, 2701 to 3000 | 3.0e-05 | 3.0e-05 | 1.2e-07 | 0.0036 |
| coarse | 0.008309329 | converged | 400 of 4000, 3601 to 4000 | 0.00017 | 0.00017 | 6.9e-07 | 0.020 |

Richardson extrapolation, grids 1-3 (at the observed order; U uses p = 2): phi_ext = 0.008189672, e_a = 0.35%, e_ext = 0.19%, GCI_fine = 0.23%, GCI_32 = 0.67%, Fs = 1.25.

Notes:

- observed order p = 2.967 is above the formal order 2, so the uncertainty uses p = 2 (ASME V&V 20, Appendix C-4); the Richardson numbers and the asymptotic-range check use the observed p

## Method

- Grid convergence after Celik et al. (2008), with the convergence types of Eça and Hoekstra (2014): Fs = 1.25 on three or more grids of a structured grid sequence, and 3 for an unstructured sequence (ASME V&V 20, para. 2-4.1), on two grids, or when p is outside [0.5, 4]; refinement ratios of at least 1.3; an asymptotic-range ratio within [0.9, 1.1]; with four or more grids, every coarser triplet converges monotonically too. Above the formal order, U uses the formal order (ASME V&V 20, Appendix C-4); the Richardson numbers and the checks keep the observed p. An oscillatory triplet gets a spread bound and never a clean pass (foam-verify docs/gci.md).
- Iterative convergence of each QoI from its own history over the window given with it: converged when its relative range and relative drift are within tol, and u_it is half the range. On the grids behind the result, u_it must be at most U/100 (ASME V&V 20, para. 2-4; docs/iterative.md).
- Settings consistency: the schemes, solver settings, physical properties, boundary conditions and near-wall layer settings of the levels, compared entry by entry (docs/consistency.md).
- U is the uncertainty of the finest-grid value, and the band is that value +/- U. A QoI is a clean pass only when no check fails (docs/report.md).
