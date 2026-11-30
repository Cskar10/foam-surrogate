"""Set this project's NACA 0012, 2412 and 4412 beside NASA's PALMO, by the rule in ``README.md``.

    uv run python studies/palmo/compare.py

Reads the nine cases beside this file, each a grid study with its ``study.toml`` and, in each case
with lift, its compressible run, and PALMO's tables under ``reference/``; assesses each case as
the dataset's cases are (``foam_surrogate.assess``); writes ``comparison.json`` and
``comparison.md``, and puts the text of ``comparison.md`` into ``README.md`` between its two
markers. No solver runs.

It reads a complete set of runs only: every run set up as ``generate.py`` sets it up, from the
commit that holds the rule, and solved at its cap, as the committed set is. The rule's branches
for a run that fails (Prandtl-Glauert's factor in a case whose compressible run failed, no value
from a level that failed) did not arise, and this script refuses a set with a failed run rather
than read it. A level whose last lift or drag is not a finite number stops it too, in
foam-verify's assessment of the grid study.
"""

from __future__ import annotations

import json
import math
import sys
import textwrap
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from foam_verify.iterative import iterative_convergence

from foam_surrogate import assess, extract, palmo
from foam_surrogate.cgrid import LEVELS
from foam_surrogate.geometry import Naca4
from foam_surrogate.readme import readme_block, with_block

Json = dict[str, Any]
History = npt.NDArray[np.float64]

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "reference"
AIRFOILS = ("0012", "2412", "4412")
ALPHAS = (0, 4, 8)
#: Each case by its folder name, ``<airfoil>-a<alpha>``, as ``generate.py`` names it.
CASES = {f"{airfoil}-a{alpha:02d}": (airfoil, alpha) for airfoil in AIRFOILS for alpha in ALPHAS}
MACH_FOLDER = "mach025"
#: The iterations each run was set up for (``generate.py``'s caps).
CAPS = {"coarse": 4000, "medium": 3000, "fine": 3000, MACH_FOLDER: 6000}
#: The commit that holds the rule, pushed before the runs: every run must have been set up from it.
COMMIT = "38f21c18bd668562d5ecd64f42373caa5c3a11d8"

#: PALMO's lowest Mach number, at which the compressible runs are made, and Prandtl-Glauert's
#: factor on lift there: the fallback where a case's own factor fails the rule.
MACH = 0.25
PRANDTL_GLAUERT = 1.0 / math.sqrt(1.0 - MACH**2)
DRAG, LIFT = 1, 2  # columns of a force-coefficient history (extract.force_coefficients)
REYNOLDS = 4.0e6
#: The angles at which PALMO tabulates each section, in whole degrees.
PALMO_ANGLES = tuple(range(-20, 21))

#: The observed orders inside which foam-verify's extrapolation is taken: the range foam-verify
#: itself trusts (outside it, it widens its factor of safety from 1.25 to 3).
ORDERS = (0.5, 4.0)


def value(qoi: Json) -> tuple[float, str]:
    """The value compared and where it comes from: foam-verify's ``phi_ext`` where foam-verify
    extrapolated (the assessment gives the order and ``phi_ext`` only then) at an observed order of
    0.5 to 4, the fine-grid value otherwise."""
    order, extrapolated = qoi["observed_order"], qoi["phi_ext"]
    if extrapolated is not None and order is not None and ORDERS[0] <= order <= ORDERS[1]:
        return extrapolated, "phi_ext"
    return qoi["values"]["fine"], "fine"


def iterative(history: History, column: int) -> Json:
    """foam-verify's iterative check on one column of a history, as ``compressibility.py`` of the
    NACA 0012 check applies it: over the whole history, at the iterations given."""
    result = iterative_convergence(history[:, column].tolist(), history[:, 0].tolist())
    return {
        "verdict": str(result.verdict),
        "clean_pass": bool(result.clean_pass),
        "relative_range": result.relative_range,
        "u_it": result.uncertainty,
    }


def ratio(compressible: float, medium: float) -> float | None:
    """One solver's value over the other's, or none where that is not a finite number (the
    medium level's value zero or not finite, or the compressible run's not finite)."""
    if not (math.isfinite(medium) and medium != 0.0 and math.isfinite(compressible)):
        return None
    return float(compressible) / float(medium)


def lift_factor(compressible: History, medium: History) -> Json:
    """A case's factor on lift: ``rhoSimpleFoam``'s lift over ``simpleFoam``'s on the medium grid,
    each at its last iteration, used only if both lift histories pass the iterative check and
    the medium level's lift is finite and not zero; Prandtl-Glauert's factor otherwise."""
    checks = {"compressible": iterative(compressible, LIFT), "medium": iterative(medium, LIFT)}
    measured = ratio(compressible[-1, LIFT], medium[-1, LIFT])
    own = measured is not None and all(check["clean_pass"] for check in checks.values())
    return {
        "factor": measured if own else PRANDTL_GLAUERT,
        "from": "own" if own else "Prandtl-Glauert",
        "measured": measured,
        "iterative": checks,
    }


def drag_ratio(compressible: History, medium: History) -> Json:
    """The two solvers' drag on the medium grid, compressible over incompressible, each at its last
    iteration: given beside the drag, not applied to it, and marked where either drag history
    fails the iterative check."""
    checks = {"compressible": iterative(compressible, DRAG), "medium": iterative(medium, DRAG)}
    return {
        "ratio": ratio(compressible[-1, DRAG], medium[-1, DRAG]),
        "marked": not all(check["clean_pass"] for check in checks.values()),
        "iterative": checks,
    }


def point(airfoil: str, alpha: float) -> palmo.Point:
    """PALMO's point for a section at this study's Reynolds number and Mach number."""
    return palmo.Point(airfoil, REYNOLDS, MACH, float(alpha))


def line_zero_lift(lift_0: float, lift_4: float) -> float:
    """The 0-4 degree line's zero-lift angle, in degrees: where the straight line through the lift
    at 0 and 4 degrees crosses zero."""
    return -4.0 * lift_0 / (lift_4 - lift_0)


def tabulated_crossing(lift: Mapping[palmo.Point, float], airfoil: str) -> float:
    """Where PALMO's tabulated lift of a section first crosses zero, going up from its lowest
    angle, in degrees: by a straight line between the whole degrees either side."""
    curve = [lift[point(airfoil, alpha)] for alpha in PALMO_ANGLES]
    k = next(k for k in range(len(curve) - 1) if curve[k] < 0.0 <= curve[k + 1])
    return PALMO_ANGLES[k] - curve[k] / (curve[k + 1] - curve[k])


def thin_airfoil(airfoil: str) -> float:
    """Inviscid thin-airfoil theory's zero-lift angle of the section's mean line, in degrees: -1/pi
    times the integral over theta from 0 to pi of the mean line's slope times (cos theta - 1),
    at x = (1 - cos theta)/2, by the trapezoidal rule on 20,001 points."""
    theta = np.linspace(0.0, math.pi, 20001)
    _, slope = Naca4.from_designation(airfoil).camber(0.5 * (1.0 - np.cos(theta)))
    f = slope * (np.cos(theta) - 1.0)
    integral = float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(theta)))
    return -math.degrees(integral / math.pi) + 0.0  # + 0.0: a symmetric section's -0.0 is 0.0


def residual(airfoil: str, alpha: float) -> bool:
    """Whether the case's lift is a residual: a symmetric section at 0 degrees, whose lift is zero
    in any code."""
    return alpha == 0 and Naca4.from_designation(airfoil).symmetric


def summary(cases: Mapping[str, Json]) -> Json:
    """The summary fixed before the runs: the range of the signed offsets on each section, over
    every value present, flagged or not (a symmetric section's lift at 0 degrees, a residual,
    given apart), then how many values the stop rule flags, how many lifts take their own factor
    and how many Prandtl-Glauert's."""
    lift: dict[str, list[tuple[int, float]]] = {}
    drag: dict[str, list[tuple[int, float]]] = {}
    residuals: dict[str, float] = {}
    for row in cases.values():
        airfoil, alpha = row["airfoil"], row["alpha_deg"]
        drag.setdefault(airfoil, []).append((alpha, row["drag"]["offset_percent"]))
        if residual(airfoil, alpha):
            residuals[airfoil] = row["lift"]["with_factor"]
        else:
            lift.setdefault(airfoil, []).append((alpha, row["lift"]["offset"]))

    def ranges(offsets: dict[str, list[tuple[int, float]]]) -> Json:
        return {
            airfoil: {
                "low": min(o for _, o in pairs),
                "high": max(o for _, o in pairs),
                "angles": sorted(a for a, _ in pairs),
            }
            for airfoil, pairs in offsets.items()
        }

    flagged = [
        (quantity, row["alpha_deg"])
        for row in cases.values()
        for quantity in ("lift", "drag")
        if row[quantity]["rule"] != "pass"
    ]
    sources = [row["lift"]["factor_from"] for row in cases.values()]
    return {
        "lift": ranges(lift),
        "residuals": residuals,
        "drag": ranges(drag),
        "values": 2 * len(cases),
        "flagged": {
            "lift": sum(quantity == "lift" for quantity, _ in flagged),
            "drag": sum(quantity == "drag" for quantity, _ in flagged),
            "angles": sorted({alpha for _, alpha in flagged}),
        },
        "own_factor": sources.count("own"),
        "prandtl_glauert": sources.count("Prandtl-Glauert"),
    }


def expected(name: str, run: str) -> Json:
    """What a run's ``case.json`` must hold: its set-up as ``generate.py`` writes it (a
    compressible run's with the medium level's last time, which it started from), and the commit
    that holds the rule, with no tracked file modified when its queue started."""
    airfoil, alpha = CASES[name]
    out: Json = {"airfoil": airfoil, "alpha_deg": float(alpha), "reynolds": REYNOLDS}
    if run == MACH_FOLDER:
        out |= {"level": "medium", "mach": MACH, "start_from": f"{name}/medium/{CAPS['medium']}"}
    else:
        out |= {"level": run}
    return out | {"iterations": CAPS[run], "commit": COMMIT, "modified": False}


def recorded(name: str, run: str) -> Json:
    """What a run's ``run.json`` must hold: the run, its solver, the level a finer level started
    from (a compressible run's start is in its ``case.json``), a return code of 0 and its cap."""
    coarser = {"medium": "coarse", "fine": "medium"}.get(run)
    return {
        "case": f"{name}/{run}",
        "solver": "rhoSimpleFoam" if run == MACH_FOLDER else "simpleFoam",
        "start_from": None if coarser is None else f"{name}/{coarser}",
        "returncode": 0,
        "iterations": CAPS[run],
    }


def runs(root: Path = HERE) -> Json:
    """The runs under ``root``, refused unless every one was set up as ``generate.py`` sets it up
    from ``COMMIT``, started from the run it should and solved at its cap; with how long they
    took."""
    records: list[Json] = []
    refused: list[str] = []
    for name, (airfoil, alpha) in CASES.items():
        for run in CAPS:
            if run == MACH_FOLDER and residual(airfoil, alpha):
                continue  # no compressible run: no lift to correct
            folder = root / name / run
            if not (folder / "case.json").is_file() or not (folder / "run.json").is_file():
                refused.append(f"{name}/{run}")
                continue
            stamp = json.loads((folder / "case.json").read_text())
            record = json.loads((folder / "run.json").read_text())
            set_up, ran = expected(name, run), recorded(name, run)
            if {key: stamp.get(key) for key in set_up} != set_up or {
                key: record.get(key) for key in ran
            } != ran:
                refused.append(f"{name}/{run}")
            records.append(record)
    if refused:
        raise ValueError(
            "compare.py reads only runs set up as generate.py sets them up, from commit"
            f" {COMMIT[:7]} with no tracked file modified, started from the runs they should and"
            f" solved at their caps: these are not, or are missing: {', '.join(refused)}"
        )
    start = min(record["started_unix"] for record in records)
    end = max(record["started_unix"] + record["wall_seconds"] for record in records)
    return {
        "commit": COMMIT,
        "solvers": dict(sorted(Counter(record["solver"] for record in records).items())),
        "hours": (end - start) / 3600.0,
        "solver_hours": math.fsum(record["solver_seconds"] for record in records) / 3600.0,
    }


def lift_offsets(lift: float, factor: float, palmo_lift: float) -> Json:
    """This project's lift times its factor, and its offsets from PALMO's lift in units of Cl,
    with the factor and without it."""
    with_factor = lift * factor
    return {
        "with_factor": with_factor,
        "offset": with_factor - palmo_lift,
        "offset_without_factor": lift - palmo_lift,
    }


def drag_offset(drag: float, palmo_drag: float) -> float:
    """This project's drag less PALMO's, in per cent of PALMO's."""
    return 100.0 * (drag - palmo_drag) / palmo_drag


def case_result(
    name: str, lift_table: Mapping[palmo.Point, float], drag_table: Mapping[palmo.Point, float]
) -> Json:
    """One case: its grid study, assessed as the dataset's cases are, its factor and drag ratio,
    PALMO's values and the offsets."""
    airfoil, alpha = CASES[name]
    folder = HERE / name
    assessment = assess.assess(folder / "study.toml")
    lift, drag = assessment["qoi"]["Cl"], assessment["qoi"]["Cd"]
    lift_value, lift_from = value(lift)
    drag_value, drag_from = value(drag)
    if residual(airfoil, alpha):  # no compressible run: no lift to correct
        factor: Json = {"factor": 1.0, "from": "none", "measured": None, "iterative": None}
        cd_ratio: Json = {"ratio": None, "marked": False, "iterative": None}
    else:
        compressible = extract.force_coefficients(folder / MACH_FOLDER)
        medium = extract.force_coefficients(folder / "medium")
        factor, cd_ratio = lift_factor(compressible, medium), drag_ratio(compressible, medium)
    lift_palmo, drag_palmo = lift_table[point(airfoil, alpha)], drag_table[point(airfoil, alpha)]
    offsets = lift_offsets(lift_value, factor["factor"], lift_palmo)
    return {
        "airfoil": airfoil,
        "alpha_deg": alpha,
        "lift": {
            "value": lift_value,
            "from": lift_from,
            "u_num": lift["u_num"],
            "rule": lift["rule"],
            "factor": factor["factor"],
            "factor_from": factor["from"],
            "measured_factor": factor["measured"],
            "iterative": factor["iterative"],
            "with_factor": offsets["with_factor"],
            "palmo": lift_palmo,
            "offset": offsets["offset"],
            "offset_without_factor": offsets["offset_without_factor"],
        },
        "drag": {
            "value": drag_value,
            "from": drag_from,
            "u_num": drag["u_num"],
            "u_num_relative": drag["u_num_relative"],
            "rule": drag["rule"],
            "palmo": drag_palmo,
            "offset_percent": drag_offset(drag_value, drag_palmo),
            "ratio": cd_ratio["ratio"],
            "ratio_marked": cd_ratio["marked"],
            "iterative": cd_ratio["iterative"],
        },
        "flag_reason": assess.flag_reason(assessment),
        "assessment": assessment,
    }


def zero_lift(cases: Mapping[str, Json], lift_table: Mapping[palmo.Point, float]) -> Json:
    """Each section's 0-4 degree line's zero-lift angle, this project's (each lift times its
    factor) and PALMO's, with PALMO's tabulated crossing, thin-airfoil theory's angle and the
    flags of the two lifts the line is drawn from."""
    out: Json = {}
    for airfoil in AIRFOILS:
        lifts = {alpha: cases[f"{airfoil}-a{alpha:02d}"]["lift"] for alpha in (0, 4)}
        ours = line_zero_lift(lifts[0]["with_factor"], lifts[4]["with_factor"])
        theirs = line_zero_lift(lift_table[point(airfoil, 0)], lift_table[point(airfoil, 4)])
        out[airfoil] = {
            "this_project": ours,
            "palmo": theirs,
            "offset": ours - theirs,
            "palmo_tabulated": tabulated_crossing(lift_table, airfoil),
            "thin_airfoil": thin_airfoil(airfoil),
            "flags": [
                [alpha, lift["rule"]] for alpha, lift in lifts.items() if lift["rule"] != "pass"
            ],
        }
    return out


def evaluate() -> tuple[Json, str]:
    """The comparison of the committed runs with PALMO, and its text."""
    lift_table = palmo.read_table(REFERENCE / "PALMO_NACA_4_series_cl.txt.gz").values
    drag_table = palmo.read_table(REFERENCE / "PALMO_NACA_4_series_cd.txt.gz").values
    provenance = runs()
    cases = {name: case_result(name, lift_table, drag_table) for name in CASES}
    result: Json = {
        "reynolds": REYNOLDS,
        "mach": MACH,
        "prandtl_glauert": PRANDTL_GLAUERT,
        "runs": provenance,
        "cases": cases,
        "zero_lift": zero_lift(cases, lift_table),
        "summary": summary(cases),
    }
    return result, markdown(result)


def fixed(x: float | None, digits: int, sign: bool = False) -> str:
    """A number to ``digits`` decimals, in e-notation if it rounds to zero there; "none" for
    none."""
    if x is None:
        return "none"
    if x != 0.0 and round(x, digits) == 0.0:
        return f"{x:+.1e}" if sign else f"{x:.1e}"
    return f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}"


def section(airfoil: str) -> str:
    """A section's name; the NACA 0012's points to its check against NASA TMR."""
    name = f"NACA {airfoil}"
    return f"[{name}](../naca0012/README.md)" if airfoil == "0012" else name


def wrapped(text: str, indent: str = "") -> str:
    """A paragraph or list item wrapped at 100 columns, as the README is."""
    return textwrap.fill(
        text, 100, subsequent_indent=indent, break_long_words=False, break_on_hyphens=False
    )


def joined(items: list[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def counted(n: int, thing: str) -> str:
    return f"{n} {thing}" if n == 1 else f"{n} {thing}s"


FROM = {"phi_ext": "`phi_ext`", "fine": "fine grid"}


def markdown(result: Json) -> str:
    cases, runs_, summary_ = result["cases"], result["runs"], result["summary"]
    solvers = runs_["solvers"]
    intro = (
        "Written by `compare.py` from the nine cases beside it and PALMO's tables under"
        " `reference/`, by the rule in this study's [README](README.md), at Re ="
        f" {result['reynolds'] / 1e6:g} million. All {sum(solvers.values())} runs solved at"
        f" their caps, from commit {runs_['commit'][:7]} with no tracked file modified when"
        f" their queue started: {solvers['simpleFoam']} `simpleFoam` levels and"
        f" {solvers['rhoSimpleFoam']} `rhoSimpleFoam` runs, in {runs_['hours']:.2f} hours side by"
        f" side and {runs_['solver_hours']:.1f} hours of solver time. This project's values are"
        " incompressible, and its lift is then multiplied by the case's factor. `U_num` is"
        " foam-verify's uncertainty of the fine-grid value, given with the stop rule's verdict."
        f" PALMO's values are at Mach {result['mach']:g}, without an uncertainty. An offset is"
        " this project's value less PALMO's. As the rule says, the NACA 0012's offsets (lift at"
        " 4 and 8 degrees, drag at all three) are the baseline that the cambered sections'"
        " offsets at the same angles are read against, and neither the baseline nor any offset"
        " is given a cause."
    )
    lines = [
        "# NACA 0012, 2412 and 4412 beside PALMO: the result",
        "",
        wrapped(intro),
        "",
        "## Lift",
        "",
        "| Section | Angle | This project | U_num | Stop rule | Factor | Times the factor | PALMO "
        "| Offset | Without the factor |",
        "|---|--:|--:|--:|---|--:|--:|--:|--:|--:|",
    ]
    for case in cases.values():
        lift = case["lift"]
        factor = (
            "1 (no lift to correct)"
            if lift["factor_from"] == "none"
            else f"{lift['factor']:.4f} ({lift['factor_from']})"
        )
        cells = [
            section(case["airfoil"]),
            f"{case['alpha_deg']}°",
            f"{fixed(lift['value'], 5)} ({FROM[lift['from']]})",
            fixed(lift["u_num"], 5),
            lift["rule"],
            factor,
            fixed(lift["with_factor"], 5),
            f"{lift['palmo']:.7g}",
            fixed(lift["offset"], 4, sign=True),
            fixed(lift["offset_without_factor"], 4, sign=True),
        ]
        lines.append(f"| {' | '.join(cells)} |")
    ratios = [case["drag"] for case in cases.values() if case["drag"]["iterative"] is not None]
    marked = sum(drag["ratio_marked"] for drag in ratios)
    lines += [
        "",
        "## Drag",
        "",
        "| Section | Angle | This project | U_num, % of the fine-grid value | Stop rule | PALMO "
        "| Offset, % of PALMO's | Drag ratio at Mach 0.25 |",
        "|---|--:|--:|--:|---|--:|--:|--:|",
    ]
    for case in cases.values():
        drag = case["drag"]
        relative = drag["u_num_relative"]
        given = "none" if drag["ratio"] is None else f"{drag['ratio']:.4f}"
        cells = [
            section(case["airfoil"]),
            f"{case['alpha_deg']}°",
            f"{fixed(drag['value'], 6)} ({FROM[drag['from']]})",
            "none" if relative is None else f"{fixed(100.0 * relative, 2)}%",
            drag["rule"],
            f"{drag['palmo']:.7g}",
            f"{fixed(drag['offset_percent'], 1, sign=True)}%",
            given + (" (marked)" if drag["ratio_marked"] else ""),
        ]
        lines.append(f"| {' | '.join(cells)} |")
    lines += [
        "",
        wrapped(
            "The drag ratio is the compressible run's drag over the medium level's,"
            " Cd(rhoSimpleFoam) / Cd(simpleFoam) on the medium grid, each at its last iteration;"
            " it is given, not applied. A ratio is marked where either drag history fails the"
            f" iterative check: {marked} of the {len(ratios)} ratios"
            f" {'is' if marked == 1 else 'are'} marked."
        ),
        "",
        "## The zero-lift angle of the 0–4° line",
        "",
        "| Section | This project | PALMO | Offset | PALMO's tabulated crossing "
        "| Thin-airfoil theory | Flags carried |",
        "|---|--:|--:|--:|--:|--:|---|",
    ]
    for airfoil, angle in result["zero_lift"].items():
        flags = "; ".join(f"{rule} at {alpha}°" for alpha, rule in angle["flags"]) or "none"
        cells = [
            section(airfoil),
            f"{fixed(angle['this_project'], 3)}°",
            f"{fixed(angle['palmo'], 3)}°",
            f"{fixed(angle['offset'], 3, sign=True)}°",
            f"{fixed(angle['palmo_tabulated'], 3)}°",
            f"{fixed(angle['thin_airfoil'], 3)}°",
            flags,
        ]
        lines.append(f"| {' | '.join(cells)} |")
    lines += [
        "",
        "## The grid studies",
        "",
        "| Section | Angle | Quantity | Coarse | Medium | Fine | Observed order | `phi_ext` "
        "| Grid study |",
        "|---|--:|---|--:|--:|--:|--:|--:|---|",
    ]
    for case in cases.values():
        for quantity, digits in (("Cl", 5), ("Cd", 6)):
            qoi = case["assessment"]["qoi"][quantity]
            cells = [
                section(case["airfoil"]),
                f"{case['alpha_deg']}°",
                quantity,
                *(fixed(qoi["values"][level], digits) for level in LEVELS),
                fixed(qoi["observed_order"], 2),
                fixed(qoi["phi_ext"], digits),
                qoi["verdict"].replace("_", " "),
            ]
            lines.append(f"| {' | '.join(cells)} |")
    flagged = [case for case in cases.values() if case["flag_reason"]]
    lines += ["", "Flagged by the stop rule, as the dataset's cases are:", ""]
    lines += [
        wrapped(
            f"- {section(case['airfoil'])} at {case['alpha_deg']}°: {case['flag_reason']}.", "  "
        )
        for case in flagged
    ] or ["- none."]
    lift_parts: list[str] = []
    for airfoil, span in summary_["lift"].items():
        part = f"NACA {airfoil} {fixed(span['low'], 4, True)} to {fixed(span['high'], 4, True)}"
        if airfoil in summary_["residuals"]:
            angles = joined([str(alpha) for alpha in span["angles"]])
            part += (
                f" at {angles} degrees (its lift at 0 degrees, a residual, is "
                f"{fixed(summary_['residuals'][airfoil], 5)})"
            )
        lift_parts.append(part)
    drag_parts = [
        f"NACA {airfoil} {fixed(span['low'], 1, True)}% to {fixed(span['high'], 1, True)}%"
        for airfoil, span in summary_["drag"].items()
    ]
    counts = summary_["flagged"]
    flags = f"{counts['lift'] + counts['drag']} of the {summary_['values']} values carry the stop"
    flags += " rule's flag"
    if counts["angles"]:
        angles = [str(alpha) for alpha in counts["angles"]]
        where = f"all at {angles[0]}" if len(angles) == 1 else f"at {joined(angles)}"
        flags += (
            f" ({counted(counts['lift'], 'lift')} and {counted(counts['drag'], 'drag')}),"
            f" {where} degrees"
        )
    lines += [
        "",
        "## Summary",
        "",
        wrapped(
            "- Lift, this project's times its factor less PALMO's: " + "; ".join(lift_parts) + ".",
            "  ",
        ),
        wrapped(
            "- Drag, this project's less PALMO's, in per cent of PALMO's: "
            + "; ".join(drag_parts)
            + ".",
            "  ",
        ),
        wrapped(
            f"- {flags}. {summary_['own_factor']} lifts take their own factor and"
            f" {summary_['prandtl_glauert']} Prandtl-Glauert's. No value is missing: every run"
            " solved.",
            "  ",
        ),
    ]
    return "\n".join(lines) + "\n"


def write_studies() -> None:
    """Each case's ``study.toml``: foam-verify's description of its grid study."""
    for name in CASES:
        (HERE / name / "study.toml").write_text(assess.study_toml(name))


def main() -> int:
    write_studies()
    result, text = evaluate()
    (HERE / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (HERE / "comparison.md").write_text(text)
    readme = HERE / "README.md"
    readme.write_text(with_block(readme.read_text(), "comparison.md", readme_block(text)))
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
