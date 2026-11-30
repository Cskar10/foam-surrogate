# NACA 0012, 2412 and 4412 beside PALMO: the result

Written by `compare.py` from the nine cases beside it and PALMO's tables under `reference/`, by the
rule in this study's [README](README.md), at Re = 4 million. All 35 runs solved at their caps, from
commit 38f21c1 with no tracked file modified when their queue started: 27 `simpleFoam` levels and 8
`rhoSimpleFoam` runs, in 1.75 hours side by side and 14.2 hours of solver time. This project's
values are incompressible, and its lift is then multiplied by the case's factor. `U_num` is
foam-verify's uncertainty of the fine-grid value, given with the stop rule's verdict. PALMO's values
are at Mach 0.25, without an uncertainty. An offset is this project's value less PALMO's. As the
rule says, the NACA 0012's offsets (lift at 4 and 8 degrees, drag at all three) are the baseline
that the cambered sections' offsets at the same angles are read against, and neither the baseline
nor any offset is given a cause.

## Lift

| Section | Angle | This project | U_num | Stop rule | Factor | Times the factor | PALMO | Offset | Without the factor |
|---|--:|--:|--:|---|--:|--:|--:|--:|--:|
| [NACA 0012](../naca0012/README.md) | 0° | -3.1e-07 (fine grid) | none | no U_num | 1 (no lift to correct) | -3.1e-07 | 0.000432 | -0.0004 | -0.0004 |
| [NACA 0012](../naca0012/README.md) | 4° | 0.43931 (`phi_ext`) | 0.00104 | pass | 1.0325 (own) | 0.45358 | 0.415974 | +0.0376 | +0.0233 |
| [NACA 0012](../naca0012/README.md) | 8° | 0.86672 (`phi_ext`) | 0.00184 | pass | 1.0325 (own) | 0.89492 | 0.794973 | +0.0999 | +0.0717 |
| NACA 2412 | 0° | 0.21977 (`phi_ext`) | 0.00081 | miss | 1.0295 (own) | 0.22625 | 0.18708 | +0.0392 | +0.0327 |
| NACA 2412 | 4° | 0.65652 (`phi_ext`) | 0.00125 | pass | 1.0314 (own) | 0.67713 | 0.596329 | +0.0808 | +0.0602 |
| NACA 2412 | 8° | 1.07705 (`phi_ext`) | 0.00180 | pass | 1.0314 (own) | 1.11091 | 0.961428 | +0.1495 | +0.1156 |
| NACA 4412 | 0° | 0.43769 (`phi_ext`) | 0.00096 | miss | 1.0294 (own) | 0.45056 | 0.369686 | +0.0809 | +0.0680 |
| NACA 4412 | 4° | 0.87025 (`phi_ext`) | 0.00117 | pass | 1.0305 (own) | 0.89679 | 0.766107 | +0.1307 | +0.1041 |
| NACA 4412 | 8° | 1.28070 (`phi_ext`) | 0.00175 | pass | 1.0299 (own) | 1.31904 | 1.103224 | +0.2158 | +0.1775 |

## Drag

| Section | Angle | This project | U_num, % of the fine-grid value | Stop rule | PALMO | Offset, % of PALMO's | Drag ratio at Mach 0.25 |
|---|--:|--:|--:|---|--:|--:|--:|
| [NACA 0012](../naca0012/README.md) | 0° | 0.008704 (`phi_ext`) | 0.37% | miss | 0.00556 | +56.6% | none |
| [NACA 0012](../naca0012/README.md) | 4° | 0.009305 (`phi_ext`) | 1.04% | pass | 0.008431 | +10.4% | 1.0080 |
| [NACA 0012](../naca0012/README.md) | 8° | 0.011330 (`phi_ext`) | 2.47% | pass | 0.019653 | -42.3% | 1.0231 |
| NACA 2412 | 0° | 0.008839 (`phi_ext`) | 0.42% | pass | 0.006047 | +46.2% | 1.0045 |
| NACA 2412 | 4° | 0.009775 (`phi_ext`) | 1.35% | pass | 0.009454 | +3.4% | 1.0118 |
| NACA 2412 | 8° | 0.012144 (`phi_ext`) | 2.82% | pass | 0.02047 | -40.7% | 1.0277 |
| NACA 4412 | 0° | 0.009233 (`phi_ext`) | 0.56% | miss | 0.007578 | +21.8% | 1.0077 |
| NACA 4412 | 4° | 0.010543 (`phi_ext`) | 1.67% | pass | 0.011877 | -11.2% | 1.0177 |
| NACA 4412 | 8° | 0.013359 (`phi_ext`) | 3.09% | pass | 0.0244 | -45.2% | 1.0357 |

The drag ratio is the compressible run's drag over the medium level's, Cd(rhoSimpleFoam) /
Cd(simpleFoam) on the medium grid, each at its last iteration; it is given, not applied. A ratio is
marked where either drag history fails the iterative check: 0 of the 8 ratios are marked.

## The zero-lift angle of the 0–4° line

| Section | This project | PALMO | Offset | PALMO's tabulated crossing | Thin-airfoil theory | Flags carried |
|---|--:|--:|--:|--:|--:|---|
| [NACA 0012](../naca0012/README.md) | 2.7e-06° | -0.004° | +0.004° | -0.004° | 0.000° | no U_num at 0° |
| NACA 2412 | -2.007° | -1.829° | -0.179° | -1.787° | -2.077° | miss at 0° |
| NACA 4412 | -4.039° | -3.730° | -0.309° | -3.560° | -4.154° | miss at 0° |

## The grid studies

| Section | Angle | Quantity | Coarse | Medium | Fine | Observed order | `phi_ext` | Grid study |
|---|--:|---|--:|--:|--:|--:|--:|---|
| [NACA 0012](../naca0012/README.md) | 0° | Cl | -1.4e-08 | -1.5e-07 | -3.1e-07 | none | none | divergence |
| [NACA 0012](../naca0012/README.md) | 0° | Cd | 0.008814 | 0.008746 | 0.008719 | 2.89 | 0.008704 | monotonic convergence |
| [NACA 0012](../naca0012/README.md) | 4° | Cl | 0.43684 | 0.43785 | 0.43848 | 1.57 | 0.43931 | monotonic convergence |
| [NACA 0012](../naca0012/README.md) | 4° | Cd | 0.009622 | 0.009448 | 0.009366 | 2.38 | 0.009305 | monotonic convergence |
| [NACA 0012](../naca0012/README.md) | 8° | Cl | 0.86179 | 0.86398 | 0.86525 | 1.74 | 0.86672 | monotonic convergence |
| [NACA 0012](../naca0012/README.md) | 8° | Cd | 0.012244 | 0.011771 | 0.011534 | 2.17 | 0.011330 | monotonic convergence |
| NACA 2412 | 0° | Cl | 0.21861 | 0.21890 | 0.21913 | 0.85 | 0.21977 | monotonic convergence |
| NACA 2412 | 0° | Cd | 0.008968 | 0.008887 | 0.008856 | 2.91 | 0.008839 | monotonic convergence |
| NACA 2412 | 4° | Cl | 0.65352 | 0.65476 | 0.65552 | 1.59 | 0.65652 | monotonic convergence |
| NACA 2412 | 4° | Cd | 0.010205 | 0.009971 | 0.009860 | 2.33 | 0.009775 | monotonic convergence |
| NACA 2412 | 8° | Cl | 1.07171 | 1.07422 | 1.07561 | 1.89 | 1.07705 | monotonic convergence |
| NACA 2412 | 8° | Cd | 0.013266 | 0.012685 | 0.012394 | 2.17 | 0.012144 | monotonic convergence |
| NACA 4412 | 0° | Cl | 0.43602 | 0.43654 | 0.43692 | 1.12 | 0.43769 | monotonic convergence |
| NACA 4412 | 0° | Cd | 0.009407 | 0.009301 | 0.009258 | 2.78 | 0.009233 | monotonic convergence |
| NACA 4412 | 4° | Cl | 0.86693 | 0.86846 | 0.86932 | 1.83 | 0.87025 | monotonic convergence |
| NACA 4412 | 4° | Cd | 0.011117 | 0.010806 | 0.010658 | 2.32 | 0.010543 | monotonic convergence |
| NACA 4412 | 8° | Cl | 1.27510 | 1.27793 | 1.27939 | 2.09 | 1.28070 | monotonic convergence |
| NACA 4412 | 8° | Cd | 0.014712 | 0.014007 | 0.013656 | 2.19 | 0.013359 | monotonic convergence |

Flagged by the stop rule, as the dataset's cases are:

- [NACA 0012](../naca0012/README.md) at 0°: Cd unsettled on coarse; Cl no U_num (divergence).
- NACA 2412 at 0°: Cl unsettled on fine.
- NACA 4412 at 0°: Cd unsettled on fine; Cl unsettled on fine.

## Summary

- Lift, this project's times its factor less PALMO's: NACA 0012 +0.0376 to +0.0999 at 4 and 8
  degrees (its lift at 0 degrees, a residual, is -3.1e-07); NACA 2412 +0.0392 to +0.1495; NACA 4412
  +0.0809 to +0.2158.
- Drag, this project's less PALMO's, in per cent of PALMO's: NACA 0012 -42.3% to +56.6%; NACA 2412
  -40.7% to +46.2%; NACA 4412 -45.2% to +21.8%.
- 5 of the 18 values carry the stop rule's flag (3 lifts and 2 drags), all at 0 degrees. 8 lifts
  take their own factor and 0 Prandtl-Glauert's. No value is missing: every run solved.
