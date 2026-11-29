# NACA 0012 against NASA TMR: the check on the data generator

The generator (geometry, mesh family, case set-up, solver settings) is checked on the one airfoil
for which NASA publishes verified answers: the NACA 0012 at Re = 6 million with the
Spalart-Allmaras model, from the [Turbulence Modeling Resource](https://tmbwg.github.io/turbmodels/naca0012numerics_val.html)
(TMR).

**Result: every tolerance is met.** At 10 degrees, where NASA's reference is grid-converged
across three codes, the extrapolated lift is 0.20% below it after the Mach 0.15 factor, and the
extrapolated drag 0.56% above. The numbers, and what they do not show, are under
[Result](#result) and [Reading the result](#reading-the-result).

The next three sections and `tolerances.toml` were committed before any solver run (commit
`49b9933`) and have not been changed since. What changed in the set-up after that commit is
listed under [Deviations after the tolerance commit](#deviations-after-the-tolerance-commit).

## What is compared

For each angle of attack, the lift and drag coefficients from this project's three-level mesh
family, assessed with foam-verify `v0.1.0`. The value compared with TMR is the Richardson
extrapolation `phi_ext` when foam-verify gives one, and the fine-grid value otherwise; the
verdict and the numerical uncertainty `U_num` are reported either way, and a failed tolerance is
reported as a failure, not tuned away.

| Angle | TMR reference | Cl | Cd | Tolerance on Cl | Tolerance on Cd |
|---|---|---|---|---|---|
| 10 deg | grid-converged, three codes, no point vortex | 1.0910 | 0.012272 | 1.0% | 3.0% |
| 0 deg | CFL3D, 897 x 257 grid | 0 | 0.0081925 | 0.001 absolute | 4.0% |
| 15 deg | CFL3D, 897 x 257 grid, point vortex on | 1.5461 | 0.021237 | 2.0% | 6.0% |

## Why these numbers

- **The 10 degree reference is the strong one.** On TMR's grid family II, FUN3D, TAU and CFL3D
  with second-order turbulence advection extrapolate to Cl = 1.09090 to 1.09104 and
  Cd = 0.0122703 to 0.0122725 (Celik's method on the finest three grids, up to 7169 x 2049).
  These are the results without the farfield point-vortex correction, which is the right
  comparison: this project's farfield is a plain freestream condition at about 500 chords, as
  TMR's grids are. TMR's own numbers put the effect of the correction at 0.03% in Cl and 0.4%
  in Cd at this angle.
- **The 0 and 15 degree references are weaker**, one code on one grid, so their tolerances are
  looser. On that grid level CFL3D's drag at 10 degrees is about 0.7% above its own
  grid-converged value, and the 15 degree value includes the point-vortex correction, worth
  about 0.5% in drag there (it scales with lift squared).
- **Compressibility.** TMR's codes run at Mach 0.15; simpleFoam is incompressible. Linear theory
  (Prandtl-Glauert) puts compressible lift 1.14% above incompressible at Mach 0.15, and the
  suction peak at 10 and 15 degrees makes the real figure somewhat larger. So lift is multiplied
  by a factor k before the comparison: the ratio of rhoSimpleFoam (Mach 0.15) to simpleFoam lift
  on the medium grid at the same angle, if that run passes the iterative check, and the
  Prandtl-Glauert factor 1.01144 otherwise. The report says which was used and gives the
  uncorrected lift beside it. Drag is compared uncorrected; the tolerance carries it.
- **What the tolerances allow for.** Besides compressibility: OpenFOAM's Spalart-Allmaras has no
  trip term and limits the modified vorticity differently from TMR's standard model; the fluid
  is constant-property; the farfield condition is not a Riemann invariant. None of these is
  expected to move lift by more than a few tenths of a percent or drag by more than a percent or
  two at these attached-flow conditions.

Pitching moment is reported without a tolerance: at 10 degrees it is 0.0068 about the quarter
chord, and TMR's three grid families differ by 10% in it.

## Also reported, without a tolerance

- The same solver set-up on TMR's own grids (family II), to separate the solver from the mesh
  generator.
- Ladson's tripped wind-tunnel data (NASA TM 4074, Re = 6 million, Mach 0.15) on the lift and
  drag plots.

## Result

`check.py` sets the committed runs against `tolerances.toml` and writes `check.json` and
`check.md`. The text between the two markers below is `check.md`, put here by the script, and a
test keeps the three in step with the data. `make naca0012` regenerates everything in this
section from the committed runs, without a solver.

<!-- check.md: begin -->

Written by `check.py` from the grid studies beside it, `compressibility.json`,
`tolerances.toml` and TMR's files under `reference/`. Lift is compared after the Mach
0.15 factor k; drag is compared as computed. U_num is foam-verify's uncertainty of the
fine-grid value. The grid studies are of the committed copies of the runs, whose `0/` is
each level's set-up template: the medium and fine runs started from the coarser level's
solution, which foam-verify's settings check would count as a difference between the
levels.

### The check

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

### Pitching moment and the parts of drag (no tolerance)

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

### The same set-up on TMR's own grids (no tolerance, no uncertainty)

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

### How far the runs had settled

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

<!-- check.md: end -->

![Lift, drag and their differences from NASA TMR](naca0012.png)

Left and middle: lift and drag against angle of attack, with Ladson's tripped wind-tunnel points
(NASA TM 4074, Re = 6 million, Mach 0.15) for context. Right: each difference from TMR inside
the tolerance set beforehand. A circle is a fine-grid value with its numerical uncertainty, a
cross the extrapolated value that the check compares.

`plot.py` also draws the right-hand panel alone, square and in larger type, to be read on a
phone: `naca0012-post.png`.

## Reading the result

Every tolerance is met. On this project's grids every grid study of lift and drag is a clean
pass in foam-verify: monotonic convergence at observed orders between 2.05 and 2.17 at 10 and
15 degrees, and 2.89 for drag at zero angle, for a second-order method. The clean passes are of
the committed copies of the runs, whose `0/` is each level's set-up template (`0.orig`): the
medium and fine runs started from the coarser level's solution, interpolated into `0/` (point 3
below), which foam-verify's settings check would count as a difference between the levels. The
tables say more than pass and fail:

- **The fine grid alone would have failed drag at 10 degrees.** Its 0.012655 is 3.1% above TMR,
  outside the 3% tolerance. The grid study says so itself: U_num is 3.4%, and the band 0.012224
  to 0.013085 contains TMR's 0.012272. The extrapolated value, which the rule set beforehand
  compares, is 0.56% above. For the dataset this is the reason for three levels: a fine-grid
  drag at this angle carries about 3% of discretisation error, and its U_num reports it.
- **Lift at 10 degrees differs by more than its numerical uncertainty.** After the factor the
  fine-grid lift is 1.0874 with a band from 1.0855 to 1.0892, and TMR's 1.0910 lies 0.17% above
  the band. The 0.2% is therefore not discretisation error alone. It is of the size the
  tolerance allowed for: the farfield condition, the Spalart-Allmaras variant, and a factor
  taken from one grid.
- **The 0.56% in drag is the sum of two larger differences.** Viscous drag is the same on all
  three levels to 0.1% (0.00632), which is 1.8% above TMR's 0.006206. Pressure drag falls with
  refinement and extrapolates to 0.00600, which is 1.1% below TMR's 0.006067.
- **Compressibility moves drag as well as lift.** On the medium grid `rhoSimpleFoam` at Mach
  0.15 gives 1.2% more drag than `simpleFoam` at 10 degrees (pressure drag 3.3% up, viscous
  drag 1.0% down) and 3.5% more at 15 degrees. The check compares drag as computed, as
  committed. With that ratio applied the differences would be +1.76% at 10 degrees and +0.52%
  at 15 degrees: inside the tolerances too, but at 10 degrees three times the check's own
  figure. Both are given so that the 0.56% is not read as the whole account.
- **The lift factor at 15 degrees is below linear theory**: 1.0084 against 1.0114 from
  Prandtl-Glauert, and 1.0112 at 10 degrees. "Why these numbers" expected it to be somewhat
  larger than linear theory; it is not.
- **The 15 degree reference is one code on one grid**, so its line says less than the 10 degree
  one. The fine-grid drag is 0.1% from it and the extrapolated drag 2.9% below it.
- **Zero angle.** Drag changes little with the grid here (1.3% from coarse to fine), so the
  iteration matters more than at the other angles. At their first stop all three runs were
  still creeping upward and foam-verify's iterative margin failed on the coarse level, so they
  were continued (deviation 5). Over the continuation drag rose by 0.10%, 0.05% and 0.02% of
  its value (coarse, medium, fine), and it was still rising at the end, by about 2% of U_num
  over the last third of each run. foam-verify's iterative check, which looks at the last tenth
  of a history, now passes on every level and the study is a clean pass. The comparison did
  not move: the extrapolated drag is 0.0081895 where the first stops gave 0.0081897, both
  within 0.04% of CFL3D's value on TMR's validation grid. How much is still to come cannot be
  read off these runs. The rates at the end suggest a few hundredths of a percent of the drag:
  small against its U_num of 0.46%, and negligible against the tolerance.
- **Pitching moment** is not a clean pass at either lifting angle and has no tolerance. At 10
  degrees it is 0.00612 against TMR's 0.00677 to 0.00680. The Mach 0.15 run on the medium grid
  gives 0.00706 where `simpleFoam` gives 0.00612, so most of that difference is compressibility.

On TMR's own grids, where the mesh generator plays no part:

- **Lift agrees grid for grid.** After the factor it is within 0.26% of each of TMR's three
  codes on every level, and within 0.06% on 1793 x 513.
- **Drag is below TMR's codes on the same grids and rises with refinement where theirs
  falls**: 4 to 7% below on 449 x 129, about 2% on 897 x 257, and 0.5 to 0.6% on 1793 x 513
  (with the drag ratio of the two solvers, 0.6% above).
- **These runs had not settled on the two finer grids** at 10 and 15 degrees. In its last
  1,000 iterations, lift on 1793 x 513 moved by 15% of the difference between the two finest
  grids at 10 degrees and by 47% at 15 degrees. So no grid-convergence result is drawn from
  them and they carry no uncertainty. foam-verify's reports on them are committed as they came
  out (`tmr/alpha*/report.md`); none is a clean pass. They have not been run on: 15,000
  iterations would take an estimated 5 to 6 hours on 9 cores, with no assurance that the runs
  would have settled by then.

## Set-up as run

- **Geometry.** The NACA 0012 as TMR closes it: the 4-digit thickness formula to
  x = 1.008930411365, scaled back to unit chord (`foam_surrogate.geometry`).
- **Mesh.** A structured C-grid from a closed-form mapping, parabolic coordinates bent onto the
  mean line (`foam_surrogate.cgrid`), written directly as a one-cell-thick `polyMesh`. The three
  levels sample one continuous grid: 480 x 130, 672 x 182 and 960 x 260 cells (62,400, 122,304
  and 249,600; refinement ratios 1.40 and 1.43). On the fine level there are 300 cells along
  each side of the section and 180 along each side of the wake cut; the first cell is 1.5e-6
  chords high all along the section (y+ about 0.2 on average and 0.76 at most) and the cells at
  the trailing edge are 1e-4 chords long. The domain reaches 500 chords upstream and downstream
  of the section and 1,000 to each side.
- **`checkMesh`.** On every level it reports one failed check, the aspect ratio of the wall and
  wake cells (up to 1.4 to 1.6 million), which a wall-resolved mesh at this Reynolds number has
  by design. Everything else passes: non-orthogonality at most 49, 40 and 31 degrees (coarse
  to fine), skewness at most 0.18. TMR's own grids fail the same single check through the same
  writer, with aspect ratios up to 36 to 40 million.
- **Solver.** `simpleFoam`, OpenFOAM v2512, in the image pinned by digest in
  `foam_surrogate.runner`. SIMPLEC, Spalart-Allmaras without the trip term, integrated to the
  wall; second-order upwind convection for momentum and for the turbulence variable; freestream
  turbulence variable three times the viscosity; `freestreamVelocity` and `freestreamPressure`
  on the outer boundary. Relaxation 0.9 on momentum and 0.5 on the turbulence variable.
- **Runs.** One serial solver per case. The coarse level starts from uniform flow and runs
  4,000 iterations; each finer level starts from the level below it, interpolated in index
  space (`foam_surrogate.fields`), and runs 3,000. No run reached the solver's residual
  targets, so each stops at its iteration count and its force histories decide convergence
  (foam-verify's iterative check, and the table "How far the runs had settled").
- **Mach 0.15.** `rhoSimpleFoam` on the medium grid at 10 and 15 degrees: air as a perfect gas
  with constant viscosity and an adiabatic wall, 6,000 iterations from the incompressible
  solution scaled to dimensional units (`compressibility.py`).
- **What is committed for each run.** `system/`, the initial `0/`, the physical properties, the
  mesh's `boundary` file and the header of its `owner` file (`generate.py setup` rebuilds the
  mesh), the force coefficients at every iteration, the solver's residuals at every tenth,
  surface pressure and wall shear at the last iteration, the first 80 and last 120 lines of
  each solver log, and `run.json` with the timings, the image and the CPU model.
- **Reference files.** `reference/` holds five small files from TMR, unchanged (a test checks
  their SHA-256): its three codes' results at 10 degrees on every grid, CFL3D's validation-case
  results, and Ladson's data. A test also reruns TMR's own grid-convergence analysis of its
  finest three grids with foam-verify and gets TMR's orders and extrapolated values.

## Deviations after the tolerance commit

1. **The mesh generator was corrected with TMR in view.** Its first version gave 32% too much
   drag at 10 degrees on the coarse level, while the same solver on TMR's 449 x 129 grid was
   within 3%. That put the fault in the mesh: the mapping left the wall cells at the leading
   edge ten times thinner than at the trailing edge. The first-cell height was made uniform
   along the section and the cell length at the leading edge tied to it
   (`GridFamily.le_spacing`). The generator in this repository is the corrected one and every
   run here uses it. The tolerances were not changed, but the check is not blind in this
   respect.
2. **Relaxation of the turbulence variable is 0.5.** With 0.9 the iteration settled into a
   two-iteration cycle in which drag flipped by 0.2% and whose mean was not the steady value.
   Found in the same trial runs.
3. **The starting field of a finer level is interpolated by this project's own code.**
   OpenFOAM's `mapFields` was stopped after four minutes without finishing on these meshes; the
   cause was not pursued. The starting field only shortens the iteration.
4. **The compressible run's pressure solver is limited to 20 iterations a step.** With pressure
   in pascals its residual reaches a round-off floor once the flow has converged, and the
   first 10 degree run then spent 1,000 solver iterations on every step. Both runs here were
   made again with the limit.
5. **The zero-angle runs were continued** from their first stop (4,000, 3,000 and 3,000
   iterations, coarse to fine) to 24,000, 18,000 and 12,000. Drag was still rising on every
   level and foam-verify's iterative margin failed on the coarse one. `generate.py extend`
   restarts each run from its last iteration; the committed histories hold both segments, and
   "How far the runs had settled" gives the grid study at the first stop beside the final one.
6. **The runs on TMR's grids carry no uncertainty**, because the two finer grids had not
   settled when they stopped (above).
7. **Reported without having been planned**: the drag ratio of the two solvers, and pressure
   and viscous drag. Neither has a tolerance.
8. **Against the first plan for the generator**, which the sections committed beforehand do not
   state: the mesh was to be made with `blockMesh` at a refinement ratio of sqrt(2), and
   `checkMesh` was to be clean on every level. The mesh is written directly instead, the ratios
   are 1.40 and 1.43 (cells in each direction in the proportion 5 : 7 : 10), and `checkMesh`
   fails the aspect-ratio check as described under "Set-up as run".

## Running it again

```bash
uv run python studies/naca0012/generate.py setup          # meshes and cases under build/
uv run python studies/naca0012/generate.py run            # 9 solver runs, 3 at a time
uv run python studies/naca0012/generate.py extend         # the zero-angle runs, continued
uv run python studies/naca0012/generate.py collect
uv run python studies/naca0012/compressibility.py setup   # needs the medium-level solutions
uv run python studies/naca0012/compressibility.py run
uv run python studies/naca0012/compressibility.py collect
make naca0012                                             # reports, lift factor, check, figure
```

The runs on TMR's grids take the same three `generate.py` commands with `tmr` added, and need
TMR's grid files (`generate.py` says where to get them). The solver runs need podman (docker, with
`ENGINE=docker`, is untried); `make naca0012` needs neither.
