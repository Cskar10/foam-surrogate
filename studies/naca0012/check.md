# NACA 0012 against NASA TMR: result

Written by `check.py` from the grid studies beside it, `compressibility.json`,
`tolerances.toml` and TMR's files under `reference/`. Lift is compared after the Mach
0.15 factor k; drag is compared as computed. U_num is foam-verify's uncertainty of the
fine-grid value. The grid studies are of the committed copies of the runs, whose `0/` is
each level's set-up template: the medium and fine runs started from the coarser level's
solution, which foam-verify's settings check would count as a difference between the
levels.

## The check

| Angle | Quantity | Coarse | Medium | Fine | U_num | Order | Extrapolated | Grid study | Compared | TMR | Difference | Tolerance | Result |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 deg | Cd | 0.0137205 | 0.0130132 | 0.0126547 | 3.4% | 2.14 | 0.012341 | monotonic, clean pass | 0.012341 | 0.012272 | +0.56% | 3% | pass |
| 10 deg | Cl | 1.07093 | 1.07381 | 1.07531 | 0.17% | 2.05 | 1.07672 | monotonic, clean pass | 1.08879 (k = 1.01121) | 1.0910 | -0.20% | 1% | pass |
| 0 deg | Cd | 0.00831748 | 0.00823784 | 0.0082067 | 0.46% | 2.89 | 0.00818946 | monotonic, clean pass | 0.00818946 | 0.0081925 | -0.04% | 4% | pass |
| 0 deg | Cl |  |  | 5.2e-06 |  |  |  | fine-grid value | 5.2e-06 | 0 | +5.2e-06 | 0.001 absolute | pass |
| 15 deg | Cd | 0.0233809 | 0.0219775 | 0.0212611 | 4.0% | 2.12 | 0.0206253 | monotonic, clean pass | 0.0206253 | 0.021237 | -2.88% | 6% | pass |
| 15 deg | Cl | 1.52476 | 1.53042 | 1.53326 | 0.22% | 2.17 | 1.53568 | monotonic, clean pass | 1.54859 (k = 1.00841) | 1.5461 | +0.16% | 2% | pass |

**Overall: pass.**

Lift factors:

- 10 deg: k = 1.01121 (rhoSimpleFoam at Mach 0.15 over simpleFoam, medium grid); without it lift is -1.31% from TMR.
- 15 deg: k = 1.00841 (rhoSimpleFoam at Mach 0.15 over simpleFoam, medium grid); without it lift is -0.67% from TMR.

Drag is not corrected in the check. For information, the same comparison after the
drag ratio of the two solvers on the medium grid:

- 10 deg: rhoSimpleFoam drag is 1.01190 times simpleFoam's (pressure drag 1.0328, viscous drag 0.9897); with it drag is +1.76% from TMR.
- 15 deg: rhoSimpleFoam drag is 1.03501 times simpleFoam's (pressure drag 1.0567, viscous drag 0.9689); with it drag is +0.52% from TMR.

## Pitching moment and the parts of drag (no tolerance)

The parts of drag are written once, at the last iteration, so they have the grid
arithmetic only: no iterative check and no verdict.

| Angle | Quantity | Coarse | Medium | Fine | U_num | Order | Extrapolated | Grid study |
|---|---|---|---|---|---|---|---|---|
| 10 deg | Cm | 0.00610358 | 0.00612255 | 0.00611936 | 0.46% | none | none | oscillatory, not a clean pass |
| 10 deg | pressure drag | 0.007400 | 0.006697 | 0.006333 | | 2.08 | 0.00600257 | monotonic |
| 10 deg | viscous drag | 0.006320 | 0.006316 | 0.006321 | |  |  | the levels agree within 0.082% |
| 0 deg | pressure drag | 0.001420 | 0.001349 | 0.001314 | | 2.20 | 0.00128508 | monotonic |
| 0 deg | viscous drag | 0.006898 | 0.006889 | 0.006892 | |  |  | the levels agree within 0.13% |
| 15 deg | Cm | 0.0140862 | 0.0141255 | 0.0141333 | 0.16% | 4.86 | 0.014135 | monotonic, not a clean pass |
| 15 deg | pressure drag | 0.017955 | 0.016547 | 0.015823 | | 2.09 | 0.0151716 | monotonic |
| 15 deg | viscous drag | 0.005426 | 0.005431 | 0.005438 | |  |  | the levels agree within 0.21% |

TMR at 10 deg on its finest family II grid (7169 x 2049): CFL3D Cm 0.00680, pressure drag 0.006066, viscous drag 0.006206; FUN3D Cm 0.00677, pressure drag 0.006068, viscous drag 0.006206; TAU Cm 0.00677, pressure drag 0.006067, viscous drag 0.006206.

## The same set-up on TMR's own grids (no tolerance, no uncertainty)

At 10 deg, against TMR's three codes on the same grids (family II, no point vortex):

| Grid | Iterations | Cl | k Cl | CFL3D | FUN3D | TAU | Cd | CFL3D | FUN3D | TAU |
|---|---|---|---|---|---|---|---|---|---|---|
| 449x129 | 4000 | 1.07976 | 1.09186 | 1.08903 | 1.09058 | 1.08911 | 0.012029 | 0.012875 | 0.012757 | 0.012551 |
| 897x257 | 3000 | 1.07861 | 1.09070 | 1.08958 | 1.09099 | 1.09051 | 0.012131 | 0.012403 | 0.012385 | 0.012333 |
| 1793x513 | 3000 | 1.07818 | 1.09027 | 1.09015 | 1.09090 | 1.09077 | 0.012222 | 0.012298 | 0.012299 | 0.012286 |

At 0 and 15 deg, against CFL3D on the 897 x 257 grid (TMR's validation case; its lifting
results include the point vortex):

| Angle | Grid | Iterations | Cl | k Cl | CFL3D | Cd | CFL3D |
|---|---|---|---|---|---|---|---|
| 0 deg | 897x257 | 3000 | 5.8e-07 |  | -6.9e-06 | 0.008143 | 0.008192 |
| 15 deg | 897x257 | 3000 | 1.53820 | 1.55113 | 1.54610 | 0.020308 | 0.021237 |

## How far the runs had settled

The change of each coefficient over the last third of a run's iterations, as a fraction
of the uncertainty of the grid study it belongs to (this project's grids), or of the
difference between the two finest grids (TMR's grids, which have no usable uncertainty).
foam-verify's own iterative check looks at the last tenth of each history.

| Grids | Angle | Quantity | Coarsest | Middle | Finest | Scale |
|---|---|---|---|---|---|---|
| this project | 10 deg | Cd | +0.002 | -0.000 | -0.003 | U_num = 4.31e-04 |
| this project | 10 deg | Cl | +0.030 | +0.001 | +0.006 | U_num = 1.81e-03 |
| this project | 0 deg | Cd | +0.019 | +0.020 | +0.016 | U_num = 3.74e-05 |
| this project | 15 deg | Cd | +0.007 | -0.000 | -0.008 | U_num = 8.60e-04 |
| this project | 15 deg | Cl | -0.034 | -0.011 | +0.030 | U_num = 3.40e-03 |
| TMR | 10 deg | Cd | +0.005 | +0.014 | -0.008 | finest minus middle = 9.09e-05 |
| TMR | 10 deg | Cl | +0.092 | +0.025 | +0.146 | finest minus middle = 4.25e-04 |
| TMR | 0 deg | Cd | +0.179 | +0.039 | +0.003 | finest minus middle = 1.89e-05 |
| TMR | 15 deg | Cd | +0.001 | +0.022 | -0.074 | finest minus middle = 1.69e-04 |
| TMR | 15 deg | Cl | +0.051 | -0.129 | +0.468 | finest minus middle = 8.23e-04 |

The 0 deg runs were continued from their first stop (coarse 4000, medium 3000, fine 3000 iterations) to coarse 24000, medium 18000, fine 12000. Stopped there, the grid study would have given:

- Cd: fine 0.008204971, U_num 0.42%, order 2.97, extrapolated 0.008189672; continued: fine 0.008206702, U_num 0.46%, order 2.89, extrapolated 0.008189456.
