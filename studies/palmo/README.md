# NACA 0012, 2412 and 4412 beside NASA's PALMO

NASA's PALMO database (Cornelius, *PALMO: An OVERFLOW Machine Learning Airfoil Performance
Database*, NASA/TM-20240014546, 2024) holds 52,480 OVERFLOW runs with the Spalart-Allmaras model: 16
NACA 4-digit sections at 8 Reynolds numbers, 10 Mach numbers and 41 angles of attack. It is the open
database nearest to this project's in kind: the same turbulence model on NACA 4-digit sections. This
study runs three of its sections, the NACA 0012, 2412 and 4412, through this project's generator and
grid study at Re = 4 million and 0, 4 and 8 degrees, and sets the results beside PALMO's.

It is a comparison, not a check: no tolerance is set, and nothing here passes or fails. Why is under
[Reading the result](#reading-the-result).

This README, down to [The run](#the-run), was committed before the study's runs. Five smoke runs of
the queue came first, in scratch folders, to try the set-up: 28 runs at 30 iterations each (one
compressible run then); the same 28 at 400 iterations, stopped part-way and started again; and the
35 runs below at 30 iterations, three times (the last after the last change to the driver). Their
results were thrown away. The only forces looked at were the NACA 0012's lift and drag at 4 degrees
after 30 iterations, in both solvers, to see that the compressible run started from the
incompressible solution. Known when the rule was written: PALMO's values at the nine points, which
its tables give; roughly where this project's would fall, from the dataset's cases near them; and
that the values at 0 degrees will probably carry the stop rule's flag, since 15 of the dataset's 20
cases like these (4-digit sections 10% to 14% thick at Re = 3 to 5 million) within 1 degree of zero
angle miss it at these caps, where none of the 45 at 3 to 5 and 7 to 9 degrees does, and their lift
moved over the last third of a run by at most 0.17 of its `U_num`. The comparison takes the runs
only if every `case.json` names one commit that holds this README, with no tracked file modified;
the driver refuses to start otherwise. What changes in this README after the runs will be listed at
its end.

## What is compared

- **This project's values.** For each section and angle, the lift and drag coefficients from the
  three-level mesh family, assessed as the dataset's cases are
  ([studies/dataset](../dataset/README.md)). The value is foam-verify's Richardson extrapolation
  `phi_ext` where foam-verify extrapolated (a monotonic grid study, for which the assessment gives
  `phi_ext` and the observed order) and the observed order lies between 0.5 and 4, the range
  foam-verify itself trusts (outside it, it widens its factor of safety from 1.25 to 3); otherwise
  it is the fine-grid value. `U_num` is foam-verify's uncertainty of the incompressible fine-grid
  value, given with the stop rule's verdict; where a fine-grid value is exactly zero, no relative
  `U_num` is given. The table shows the three levels' values either way, and the observed order and
  `phi_ext` where the assessment gives them. The levels run at the dataset's caps (4,000, 3,000 and
  3,000 iterations) and are not run on: a value whose levels miss the stop rule is shown with its
  flag.
- **PALMO's values.** The same section, Reynolds number and angle at Mach 0.25, PALMO's lowest Mach
  number, from its tables in [reference/](reference/SOURCES.md). PALMO gives one value per point,
  without an uncertainty.
- **The Mach number.** This project's runs are incompressible, and Prandtl-Glauert puts lift at Mach
  0.25 3.3% higher (1/√(1 − 0.25²) = 1.0328). As the NACA 0012 check does at each of its lifting
  angles ([studies/naca0012](../naca0012/README.md)), each case with lift (all but the NACA 0012 at
  0 degrees) runs its medium grid again with `rhoSimpleFoam` at Mach 0.25, and its lift is
  multiplied by its own factor: `rhoSimpleFoam`'s lift over `simpleFoam`'s on that grid, each at its
  last iteration. The factor is used only if both lift histories, the compressible run's and the
  medium level's, pass foam-verify's iterative check (as `compressibility.py` applies it) and the
  medium level's lift is finite and not zero. Otherwise, and in a case whose compressible run
  failed, the case uses Prandtl-Glauert's 1.0328, and the table says so. The NACA 0012 at 0 degrees
  has no compressible run: its lift takes no factor (a factor of 1). The factor's own uncertainty is
  not estimated, and the table gives each lift offset without the factor too. Drag is compared as
  computed; the case's own drag ratio (the two solvers' drag on the medium grid) is given beside it,
  marked when either drag history fails the iterative check, and the NACA 0012 at 0 degrees has
  none.
- **The offsets.** Lift: this project's lift times its factor, less PALMO's, in units of Cl. Drag:
  this project's less PALMO's, in per cent of PALMO's. And the 0–4° line's zero-lift angle: where
  the straight line through the lift at 0 and 4 degrees crosses zero, −4° × Cl(0°) / (Cl(4°) −
  Cl(0°)), with each lift times its factor for this project and PALMO's as given; its offset in
  degrees. It is the line's angle, not the lift curve's: this project runs no negative angle, and
  the line's angle moves with the curve's bend between 0 and 4 degrees, so an offset in it mixes the
  zero-lift angle with a difference in that bend. It carries the flags of both lifts it is drawn
  from. Beside it the table gives where PALMO's own tabulated lift crosses zero (between the whole
  degrees either side, by a straight line).
- **Runs that end without a result.** A run stopped part-way (by a stop or a shutdown) has not
  ended: the queue runs it again, and the comparison waits for it. A run that fails for good (its
  mesh refused, or its solver failed) ends its chain, and the runs after it never run. A case with a
  level that failed has no value, and its row says so; it takes the zero-lift angle of its section
  with it only if it is the case at 0 or 4 degrees.
- **The summary.** Under the table, one line for lift and one for drag: the range of the signed
  offsets on each section, over every value present, flagged or not, lift's with the factor it takes
  (its own or Prandtl-Glauert's); the NACA 0012's lift range is over 4 and 8 degrees, its lift at 0
  degrees (a residual) given apart. Then how many values are flagged by the stop rule, how many
  lifts use Prandtl-Glauert's factor in place of their own, and how many values are missing.

## Reading the result

1. **No tolerance.** PALMO's NACA 0012 values do not agree with the report's own grid study at Re =
   4 million. At the same Reynolds number, Mach number and angle, Re = 4 million, Mach 0.7 and 5
   degrees, the database gives a lift of 0.539, and the grid study (the report's Table 2) 0.681 to
   0.684 on every grid; at Re = 125,000 the two agree (0.582 against 0.580 to 0.582). Near this
   study's Mach number the grid study has only Mach 0.3: there it gives, on every grid of its Tables
   2 to 4, a drag of 0.009 at 0 degrees, and a lift of 1.11 to 1.12 with a drag of 0.017 to 0.018 at
   10 degrees, where the database at Mach 0.25 gives 0.0056, 0.943 and 0.0326; Prandtl-Glauert puts
   the step from Mach 0.25 to 0.3 at 1.5% in lift. The report says its grids were refined until the
   predictions changed by less than 1% in the linear range of the lift curve; it gives no
   uncertainty for the database's values. Neither the report nor the journal paper on PALMO says
   whether its runs are fully turbulent. Agreement with PALMO inside some tolerance would therefore
   show nothing about this project, and nor would a miss.
2. **The NACA 0012 is the reference section.** It is the one section on which this project's set-up
   has been checked against verified answers: NASA's Turbulence Modeling Resource, at Re = 6 million
   and 10 degrees, where the extrapolated lift is 0.20% below TMR's and the drag 0.56% above
   ([studies/naca0012](../naca0012/README.md)). Its offsets from PALMO, angle by angle (lift at 4
   and 8 degrees, drag at all three), are the baseline that the cambered sections' offsets at the
   same angles are read against. Neither the baseline nor any offset is given a cause here: the TMR
   check is at another Reynolds number and angle. The NACA 0012's lift at 0 degrees and its
   zero-lift angle are zero by symmetry, and both are reported as computed, as a measure of residual
   asymmetry (PALMO's are 0.000432 and −0.004°).
3. **The camber line is checked by its geometry, not by this comparison.** A fault in this project's
   camber line would shift the 2412's and 4412's lift at every angle, most plainly at 0 degrees and
   in their zero-lift angles; but nothing anchors those, since whatever differs between the two
   set-ups in how camber becomes lift (the boundary layer, the trailing edge, the sections' shape)
   shows on the cambered sections too, as such a fault would. An offset there is also expected
   before the runs. PALMO's 0–4° line crosses zero at −1.83° for the 2412 and −3.73° for the 4412,
   while its tabulated lift crosses zero at −1.79° and −3.56°: its lift curve bends by that much
   between 0 and 4 degrees. Inviscid thin-airfoil theory gives −2.08° and −4.15° for the mean line
   both share. The table gives thin-airfoil theory's angles beside both codes' as context, not as a
   reference. So the comparison says nothing about the camber line either way. What does is a test
   that sets this project's 4-digit mean line against PALMO's coordinates of the 2412 and 4412, both
   with their maximum camber at 40% of the chord, with no solver (`tests/test_palmo_study.py`): the
   two agree within 2 × 10⁻⁶ of the chord between 2% and 98% of it. The sections themselves differ.
   PALMO's coordinate files add the thickness vertically at each x, where the NACA definition, and
   this project, add it at right angles to the mean line; and this project closes its trailing edge
   the way TMR does, which leaves its sections 11.9% thick against PALMO's 12%. The largest distance
   from a point of PALMO's sections to this project's is 0.0012 of the chord on the NACA 0012 and
   2412, at the trailing edge, and 0.0022 on the 4412, near its nose (the same test).
4. **Differences stated, not corrected.** PALMO's trailing edge is 0.25% of the chord thick, and
   this project's is closed. PALMO's documents do not say whether its runs are fully turbulent; this
   project's are (the Spalart-Allmaras model with no transition model and no trip). Mach 0.25
   against incompressible is taken up by each case's factor for lift, and drag is not corrected.
5. **What is said in public.** The numbers and these differences, and nothing about why PALMO
   differs unless its author explains it.

The result will be one table of this project's values with `U_num` and verdict against PALMO's, for
lift and drag, with the offsets, the factors, the 0–4° lines' zero-lift angles beside PALMO's
tabulated crossing and thin-airfoil theory's, then the summary; the NACA 0012's rows point to its
check against TMR (at Re = 6 million, so not as a column of the table).

## The run

Twenty-seven `simpleFoam` runs (three sections, three angles, three levels) and eight
`rhoSimpleFoam` runs, as one systemd user unit:

```bash
systemd-run --user --unit=foam-surrogate-palmo --property=KillMode=mixed \
    --property=TimeoutStopSec=120 --working-directory="$PWD" \
    "$PWD/.venv/bin/python" studies/palmo/generate.py run
systemctl --user stop foam-surrogate-palmo   # loses only the runs in flight
```

The nine cases run side by side, one core each, and within a case the levels run coarse to fine,
each starting from the one below; each compressible run comes last in its case's chain, started from
the medium level's solved fields. That should take about 1.6 hours: three levels at the dataset's
caps took 75 minutes on average there (`manifest-caps.csv`), and the NACA 0012 check's compressible
run of 6,000 iterations took 23 minutes. Started again with the same command, the queue goes on
where it stopped, and the runs that were in flight start over. `run` refuses to start unless every
file of this study is committed and no tracked file differs from the commit, and refuses a folder
holding ended runs from another commit or set-up; `--root` and `--iterations` give a smoke run in a
folder of its own, without the commit check. Then `generate.py collect`, once every chain has ended,
copies the committed part of each run here; it copies nothing unless every run was set up at the
study's caps from one commit with no file modified.

## The result

`compare.py` reads the committed runs by the rule above and writes `comparison.json` and
`comparison.md`. The text between the two markers below is `comparison.md`, put here by the
script, and a test keeps the three in step with the runs; `make palmo` writes them again from the
committed runs, without a solver. Nothing in it gives an offset a cause.

<!-- comparison.md: begin -->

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

### Lift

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

### Drag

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

### The zero-lift angle of the 0–4° line

| Section | This project | PALMO | Offset | PALMO's tabulated crossing | Thin-airfoil theory | Flags carried |
|---|--:|--:|--:|--:|--:|---|
| [NACA 0012](../naca0012/README.md) | 2.7e-06° | -0.004° | +0.004° | -0.004° | 0.000° | no U_num at 0° |
| NACA 2412 | -2.007° | -1.829° | -0.179° | -1.787° | -2.077° | miss at 0° |
| NACA 4412 | -4.039° | -3.730° | -0.309° | -3.560° | -4.154° | miss at 0° |

### The grid studies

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

### Summary

- Lift, this project's times its factor less PALMO's: NACA 0012 +0.0376 to +0.0999 at 4 and 8
  degrees (its lift at 0 degrees, a residual, is -3.1e-07); NACA 2412 +0.0392 to +0.1495; NACA 4412
  +0.0809 to +0.2158.
- Drag, this project's less PALMO's, in per cent of PALMO's: NACA 0012 -42.3% to +56.6%; NACA 2412
  -40.7% to +46.2%; NACA 4412 -45.2% to +21.8%.
- 5 of the 18 values carry the stop rule's flag (3 lifts and 2 drags), all at 0 degrees. 8 lifts
  take their own factor and 0 Prandtl-Glauert's. No value is missing: every run solved.

<!-- comparison.md: end -->

## Files

- `generate.py`: the set-up, the run and the collection.
- `compare.py`: the comparison, by the rule above, from the committed runs.
- `comparison.json` and `comparison.md`: its result, in full and as text.
- `<section>-a<angle>/`: each case's committed runs, its three levels and, in a case with lift,
  `mach025`, its compressible run; and its `study.toml`, foam-verify's description of its grid
  study. A run's copy is what `generate.py collect` keeps: its set-up, force histories, logs and
  record. Its `0/` is the run's set-up template: the coarse level started from it, the medium and
  fine levels from the coarser level's solution, and each compressible run from its medium level's,
  scaled to Mach 0.25. The header line of each file the project writes, "Unit chord, unit freestream
  speed.", is the incompressible runs': a compressible run's files carry it too, though its values
  are dimensional and its speed is `magUInf` in its `system/controlDict`. The mesh is not kept, only
  its `boundary` and the header of its `owner`, whose note names a `setup` command that this study's
  driver does not have: `generate.py run` makes the meshes again.
- `reference/`: PALMO's tables and the three sections' coordinates, gzipped, with
  [SOURCES.md](reference/SOURCES.md).

## Changes after the runs

- [The result](#the-result), `compare.py`, `comparison.json`, `comparison.md` and the cases'
  folders were added, and [Files](#files) lists them. Nothing above The result was changed: a test
  checks it against the commit the runs were made from.
- The result is set out in four tables, for lift, drag, the zero-lift angles and the grid studies,
  where the rule says one table: one table of them all would run to some thirty columns.
- `compare.py` reads only a complete set of runs, every one set up from `38f21c1` and solved at its
  cap, and refuses a set with a failed run rather than read it. Every run solved, so the rule's
  branches for a failed run did not arise.
