# NACA 0012 against NASA TMR: the check on the data generator

The generator (geometry, mesh family, case set-up, solver settings) is checked on the one airfoil
for which NASA publishes verified answers: the NACA 0012 at Re = 6 million with the
Spalart-Allmaras model, from the [Turbulence Modeling Resource](https://tmbwg.github.io/turbmodels/naca0012numerics_val.html)
(TMR). **This file and `tolerances.toml` were committed before any solver run.** Changes to the
set-up after that commit are deviations and are listed at the end of this file.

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

## Deviations after the tolerance commit

None yet.
