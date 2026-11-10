# Reference files

Five files from the Turbulence Modeling Resource (TMR, https://tmbwg.github.io/turbmodels/,
until February 2026 at turbmodels.larc.nasa.gov), downloaded on 9 November 2026 and copied here
unchanged. `tests/test_naca0012_study.py` checks each SHA-256. The computed results are the ones
TMR posts for three codes: CFL3D and FUN3D (NASA) and TAU (DLR). The experiment is Ladson's,
NASA TM 4074 (1988).

| File | What it is | Source | SHA-256 |
|---|---|---|---|
| `cfl3d_results_sa_nopv_2ndorderturbadvection_withN.dat` | CFL3D, SA, 10 deg, grid family II, no point vortex, second-order turbulence advection: lift, drag and its parts, moment on six grids | https://tmbwg.github.io/turbmodels/NACA0012numerics_val/cfl3d_results_sa_nopv_2ndorderturbadvection_withN.dat | `85d6db8244beb8f566cdedf4a1b18c9afdd00fb062a87ee918ceaa3e4e327af4` |
| `fun3d_results_sa_nopv_withN.dat` | FUN3D, SA-neg, 10 deg, grid families I to III, no point vortex | https://tmbwg.github.io/turbmodels/NACA0012numerics_val/fun3d_results_sa_nopv_withN.dat | `77946088e15198667c81715ec76590503ed89bc34b6bfa52bb34e63b9cb224d8` |
| `tau_results_sa_nopv_withN.dat` | TAU, SA-neg, 10 deg, grid families I to III, no point vortex | https://tmbwg.github.io/turbmodels/NACA0012numerics_val/tau_results_sa_nopv_withN.dat | `3275620ca8684395230696947d78b417a9358d5495a769aeb0dcd10a3e5ca855` |
| `n0012clcd_cfl3d_sa.dat` | CFL3D, SA, 897 x 257 validation grid, 0, 10 and 15 deg, point vortex on for the lifting cases | https://tmbwg.github.io/turbmodels/NACA0012_validation/n0012clcd_cfl3d_sa.dat | `b07afec6ce3ae4bf2f2d1a1d53785fde0a5ca68481a0d4186aa92754d811944e` |
| `CLCD_Ladson_expdata.dat` | Ladson's wind-tunnel lift and drag, Re = 6 million, Mach 0.15, transition tripped with three grit sizes | https://tmbwg.github.io/turbmodels/NACA0012_validation/CLCD_Ladson_expdata.dat | `78cd2f6aa4968e80f44cbf6c96f699bd9c6e45681d958ec528a10cf72ed23357` |

The pages that explain them: the numerics case without the point vortex,
https://tmbwg.github.io/turbmodels/naca0012numerics_val_sa_withoutpv.html, and the validation
case, https://tmbwg.github.io/turbmodels/naca0012_val.html.
