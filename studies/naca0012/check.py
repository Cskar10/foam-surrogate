"""Set the NACA 0012 grid studies against NASA TMR, under the tolerances committed beforehand.

    uv run python studies/naca0012/check.py

Reads ``tolerances.toml``, the grid studies beside this file (``alpha00``, ``alpha10``,
``alpha15`` and the same under ``tmr/``), ``compressibility.json`` and TMR's own result files
under ``reference/``; assesses each study with foam-verify; writes ``check.json`` and
``check.md``, and puts the text of ``check.md`` into ``README.md`` between its two markers.
Exits 1 if any tolerance is missed.
"""

from __future__ import annotations

import json
import math
import sys
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
from foam_verify.gci import grid_convergence
from foam_verify.report import build_report
from foam_verify.study import assess_study, load_study

from foam_surrogate import extract, tecplot

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "reference"
QUANTITIES = {"Cd": 1, "Cl": 2, "Cm": 3}  # columns of the force-coefficient history
#: The part of each history, at its end, over which its last change is measured. A fixed
#: number of iterations would hide the slow creep of a long run.
TAIL = 1.0 / 3.0

#: TMR's results at 10 degrees on grid family II without the point vortex: file under
#: ``reference/`` for each code (the three run with second-order turbulence advection).
TMR_CODES = {
    "CFL3D": "cfl3d_results_sa_nopv_2ndorderturbadvection_withN.dat",
    "FUN3D": "fun3d_results_sa_nopv_withN.dat",
    "TAU": "tau_results_sa_nopv_withN.dat",
}
#: Family II levels used here: cells (CFL3D counts cells) and nodes (FUN3D and TAU count nodes).
TMR_GRIDS = {
    "449x129": (57344, 57921),
    "897x257": (229376, 230529),
    "1793x513": (917504, 919809),
}
TMR_FINEST = (14680064, 14689281)  # 7169 x 2049

#: README.md carries the text of check.md between these two lines.
BEGIN, END = "<!-- check.md: begin -->", "<!-- check.md: end -->"

Json = dict[str, Any]


def folder(alpha: float) -> str:
    return f"alpha{alpha:02.0f}"


def two_solvers(alpha: float) -> Json | None:
    """The rhoSimpleFoam and simpleFoam results on the medium grid at one angle, if run."""
    path = HERE / "compressibility.json"
    if path.is_file():
        for row in json.loads(path.read_text())["angles"]:
            if row["alpha_deg"] == alpha:
                return row
    return None


def lift_factor(alpha: float, fallback: float) -> tuple[float, str]:
    """The factor on lift, and where it comes from (see the README's rule)."""
    row = two_solvers(alpha)
    if row is not None and row["iterative_check_passed"]:
        return row["cl_ratio"], "rhoSimpleFoam at Mach 0.15 over simpleFoam, medium grid"
    return fallback, "Prandtl-Glauert at Mach 0.15"


def assess(study: Path) -> Json:
    """foam-verify's grid study of one angle, with how each level's history ended."""
    definition = load_study(study)
    result = assess_study(definition)
    verdicts = {v.name: v for v in build_report(definition, result).qois}
    names = [level.name for level in result.levels]
    out: Json = {
        "study": str(study.relative_to(HERE)),
        "levels": {},
        "consistent_settings": None
        if result.consistency is None
        else result.consistency.clean_pass,
        "qoi": {},
    }
    for level in result.levels:
        history = extract.force_coefficients(study / level.path)
        tail = round(TAIL * history.shape[0])
        record = json.loads((study / level.path / "run.json").read_text())
        first = record["segments"][0]["iterations"] if "segments" in record else None
        out["levels"][level.name] = {
            "cells": level.cells,
            "iterations": int(history[-1, 0]),
            "first_stop": first,
            # The value after the last iteration, at the first stop of a run that was
            # continued, and the change over the last third of the iterations.
            "last": {q: history[-1, c] for q, c in QUANTITIES.items()},
            "at_first_stop": None
            if first is None
            else {q: history[first - 1, c] for q, c in QUANTITIES.items()},
            "tail_iterations": tail,
            "tail_change": {
                q: history[-1, c] - history[-1 - tail, c] for q, c in QUANTITIES.items()
            },
        }
    for qoi in result.qois:
        gci = qoi.gci
        rich = gci.richardson
        phi_ext = rich.phi_ext if rich is not None and gci.richardson_used else None
        out["qoi"][qoi.name] = {
            "values": dict(zip(names, qoi.values, strict=True)),
            "verdict": str(gci.verdict),
            # foam-verify's verdict on the quantity: the grid study, the iterative margin on
            # every level and the consistency of the levels' settings.
            "clean_pass": verdicts[qoi.name].clean_pass,
            "blocking": list(verdicts[qoi.name].blocking),
            "observed_order": None if rich is None else rich.p,
            "order_used": gci.order_used,
            "phi_ext": phi_ext,
            "u_num": gci.uncertainty,
            "method": str(gci.method),
            "compared": qoi.values[0] if phi_ext is None else phi_ext,
            "compared_is": "fine" if phi_ext is None else "phi_ext",
            "iterative": [
                {
                    "level": name,
                    "verdict": str(it.verdict),
                    "u_it": it.uncertainty,
                    "relative_range": it.relative_range,
                }
                for name, it in zip(names, qoi.iterative, strict=True)
            ],
            "iterative_margin_ok": None
            if qoi.contamination is None
            else qoi.contamination.clean_pass,
        }
    # Pressure and viscous drag on each level, from the forces written at the last iteration.
    # They have no history, so foam-verify's grid arithmetic is all that is applied to them.
    alpha = math.radians(float(study.name.removeprefix("alpha")))
    drag = np.array([math.cos(alpha), math.sin(alpha), 0.0])
    for level in result.levels:
        parts = extract.forces(study / level.path)
        out["levels"][level.name]["last"] |= {
            "Cd_pressure": float(2.0 * parts["pressure"] @ drag),
            "Cd_viscous": float(2.0 * parts["viscous"] @ drag),
        }
    out["drag_parts"] = {}
    for key in ("Cd_pressure", "Cd_viscous"):
        gci = grid_convergence(
            [out["levels"][name]["last"][key] for name in names],
            cells=[level.cells for level in result.levels],
            dim=2,
        )
        rich = gci.richardson
        out["drag_parts"][key] = {
            "verdict": str(gci.verdict),
            "observed_order": None if rich is None else rich.p,
            "phi_ext": rich.phi_ext if rich is not None and gci.richardson_used else None,
        }
    return out


def first_stop_study(study: Json) -> Json | None:
    """The grid study the first stops would have given, for runs that were continued."""
    levels = study["levels"]
    if any(level["at_first_stop"] is None for level in levels.values()):
        return None
    cells = [level["cells"] for level in levels.values()]
    out: Json = {
        "iterations": {name: level["first_stop"] for name, level in levels.items()},
        "qoi": {},
    }
    for name in study["qoi"]:
        values = [level["at_first_stop"][name] for level in levels.values()]
        gci = grid_convergence(values, cells=cells, dim=2)
        rich = gci.richardson
        out["qoi"][name] = {
            "values": dict(zip(levels, values, strict=True)),
            "verdict": str(gci.verdict),
            "observed_order": None if rich is None else rich.p,
            "phi_ext": rich.phi_ext if rich is not None and gci.richardson_used else None,
            "u_num": gci.uncertainty,
        }
    return out


def tmr_codes() -> Json:
    """TMR's own results at 10 degrees on family II: per level, and on its finest grid."""
    out: Json = {}
    for code, name in TMR_CODES.items():
        names, zones = tecplot.read_zones(REFERENCE / name)
        (table,) = (rows for title, rows in zones.items() if "Family II," in title)
        n = tecplot.column(names, table, "N")
        rows: Json = {}
        for level, counts in {**TMR_GRIDS, "finest": TMR_FINEST}.items():
            (index,) = np.flatnonzero(np.isin(n, counts))
            rows[level] = {
                key: float(tecplot.column(names, table, key)[index])
                for key in ("CL", "CD", "CDp", "CDv", "CMy")
            }
        out[code] = rows
    return out


def validation_case() -> dict[float, Json]:
    """TMR's CFL3D results on the 897 x 257 validation grid, by angle of attack."""
    names, zones = tecplot.read_zones(REFERENCE / "n0012clcd_cfl3d_sa.dat")
    (table,) = zones.values()
    return {
        float(row[0]): dict(zip(names[1:], (float(v) for v in row[1:]), strict=True))
        for row in table
    }


def evaluate() -> tuple[Json, str]:
    """The result of the check as data and as the text of ``check.md``."""
    tolerances = tomllib.loads((HERE / "tolerances.toml").read_text())
    prandtl_glauert = tolerances["compressibility"]["prandtl_glauert"]
    checks: list[Json] = []
    studies: list[Json] = []
    for check in tolerances["check"]:
        alpha = check["alpha_deg"]
        study = assess(HERE / folder(alpha))
        study["alpha_deg"] = alpha
        k, k_source = lift_factor(alpha, prandtl_glauert)
        study["lift_factor"] = {"value": k, "source": k_source}
        study["first_stop"] = first_stop_study(study)

        cd = study["qoi"]["Cd"]
        deviation = 100.0 * (cd["compared"] - check["cd_ref"]) / check["cd_ref"]
        drag_check: Json = {
            "alpha_deg": alpha,
            "quantity": "Cd",
            "compared": cd["compared"],
            "compared_is": cd["compared_is"],
            "reference": check["cd_ref"],
            "deviation_percent": deviation,
            "tolerance": f"{check['cd_tolerance_percent']:g}%",
            "passed": bool(abs(deviation) <= check["cd_tolerance_percent"]),
        }
        solvers = two_solvers(alpha)
        if solvers is not None:
            # Not part of the check, which compares drag as computed: the same comparison
            # after the drag ratio of the two solvers.
            ratio = solvers["cd_ratio"]
            drag_check["drag_ratio"] = ratio
            drag_check["pressure_drag_ratio"] = solvers["cd_pressure_ratio"]
            drag_check["viscous_drag_ratio"] = solvers["cd_viscous_ratio"]
            drag_check["deviation_with_drag_ratio_percent"] = (
                100.0 * (ratio * cd["compared"] - check["cd_ref"]) / check["cd_ref"]
            )
        checks.append(drag_check)
        if "cl_tolerance_absolute" in check:
            value = study["levels"]["fine"]["last"]["Cl"]
            checks.append(
                {
                    "alpha_deg": alpha,
                    "quantity": "Cl",
                    "compared": value,
                    "compared_is": "fine",
                    "reference": check["cl_ref"],
                    "deviation_absolute": value - check["cl_ref"],
                    "tolerance": f"{check['cl_tolerance_absolute']:g} absolute",
                    "passed": bool(abs(value - check["cl_ref"]) <= check["cl_tolerance_absolute"]),
                }
            )
        else:
            cl = study["qoi"]["Cl"]
            corrected = k * cl["compared"]
            deviation = 100.0 * (corrected - check["cl_ref"]) / check["cl_ref"]
            checks.append(
                {
                    "alpha_deg": alpha,
                    "quantity": "Cl",
                    "compared": corrected,
                    "compared_is": cl["compared_is"],
                    "lift_factor": k,
                    "uncorrected_deviation_percent": 100.0
                    * (cl["compared"] - check["cl_ref"])
                    / check["cl_ref"],
                    "reference": check["cl_ref"],
                    "deviation_percent": deviation,
                    "tolerance": f"{check['cl_tolerance_percent']:g}%",
                    "passed": bool(abs(deviation) <= check["cl_tolerance_percent"]),
                }
            )
        study["passed"] = all(c["passed"] for c in checks if c["alpha_deg"] == alpha)
        studies.append(study)
    passed = all(c["passed"] for c in checks)

    on_tmr_grids: list[Json] = []
    for study in studies:
        tmr = assess(HERE / "tmr" / folder(study["alpha_deg"]))
        tmr["alpha_deg"] = study["alpha_deg"]
        tmr["lift_factor"] = study["lift_factor"]["value"]
        on_tmr_grids.append(tmr)

    result: Json = {
        "passed": passed,
        "checks": checks,
        "studies": studies,
        "on_tmr_grids": on_tmr_grids,
        "tmr_codes_10deg": tmr_codes(),
        "tmr_validation_case": {f"{a:g}": row for a, row in validation_case().items()},
    }
    return result, markdown(result)


def _fmt(value: float | None, digits: int = 6) -> str:
    return "none" if value is None else f"{value:.{digits}g}"


def _order(value: float | None) -> str:
    return "none" if value is None else f"{value:.2f}"


def _reference(value: float) -> str:
    """A reference value to the five figures ``tolerances.toml`` gives it."""
    return f"{value:#.5g}" if value else "0"


def _percent(part: float | None, whole: float) -> str:
    return "none" if part is None else f"{100.0 * part / abs(whole):#.2g}%"


def _grid_study(qoi: Json) -> str:
    return qoi["verdict"].split("_")[0] + (
        ", clean pass" if qoi["clean_pass"] else ", not a clean pass"
    )


def markdown(result: Json) -> str:
    studies = {s["alpha_deg"]: s for s in result["studies"]}
    lines = [
        "# NACA 0012 against NASA TMR: result",
        "",
        "Written by `check.py` from the grid studies beside it, `compressibility.json`,",
        "`tolerances.toml` and TMR's files under `reference/`. Lift is compared after the Mach",
        "0.15 factor k; drag is compared as computed. U_num is foam-verify's uncertainty of the",
        "fine-grid value.",
        "",
        "## The check",
        "",
        "| Angle | Quantity | Coarse | Medium | Fine | U_num | Order | Extrapolated | Grid study "
        "| Compared | TMR | Difference | Tolerance | Result |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for check in result["checks"]:
        study = studies[check["alpha_deg"]]
        name = check["quantity"]
        if "deviation_absolute" in check:
            cells = ["", "", f"{check['compared']:.1e}", "", "", "", "fine-grid value"]
            compared = f"{check['compared']:.1e}"
            difference = f"{check['deviation_absolute']:+.1e}"
        else:
            qoi = study["qoi"][name]
            v = qoi["values"]
            cells = [
                _fmt(v["coarse"]),
                _fmt(v["medium"]),
                _fmt(v["fine"]),
                _percent(qoi["u_num"], v["fine"]),
                _order(qoi["observed_order"]),
                _fmt(qoi["phi_ext"]),
                _grid_study(qoi),
            ]
            compared = _fmt(check["compared"])
            if "lift_factor" in check:
                compared += f" (k = {check['lift_factor']:.5f})"
            difference = f"{check['deviation_percent']:+.2f}%"
        lines.append(
            f"| {check['alpha_deg']:g} deg | {name} | "
            + " | ".join(cells)
            + f" | {compared} | {_reference(check['reference'])} | {difference} | "
            + f"{check['tolerance']} | {'pass' if check['passed'] else 'FAIL'} |"
        )
    lines += [
        "",
        f"**Overall: {'pass' if result['passed'] else 'FAIL'}.**",
        "",
        "Lift factors:",
        "",
    ]
    for check in result["checks"]:
        if "lift_factor" in check:
            source = studies[check["alpha_deg"]]["lift_factor"]["source"]
            lines.append(
                f"- {check['alpha_deg']:g} deg: k = {check['lift_factor']:.5f} ({source}); "
                f"without it lift is {check['uncorrected_deviation_percent']:+.2f}% from TMR."
            )

    lines += [
        "",
        "Drag is not corrected in the check. For information, the same comparison after the",
        "drag ratio of the two solvers on the medium grid:",
        "",
    ]
    for check in result["checks"]:
        if "drag_ratio" in check:
            lines.append(
                f"- {check['alpha_deg']:g} deg: rhoSimpleFoam drag is {check['drag_ratio']:.5f} "
                f"times simpleFoam's (pressure drag {check['pressure_drag_ratio']:.4f}, viscous "
                f"drag {check['viscous_drag_ratio']:.4f}); with it drag is "
                f"{check['deviation_with_drag_ratio_percent']:+.2f}% from TMR."
            )

    lines += [
        "",
        "## Pitching moment and the parts of drag (no tolerance)",
        "",
        "The parts of drag are written once, at the last iteration, so they have the grid",
        "arithmetic only: no iterative check and no verdict.",
        "",
        "| Angle | Quantity | Coarse | Medium | Fine | U_num | Order | Extrapolated | Grid study |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for alpha, study in studies.items():
        last = {name: level["last"] for name, level in study["levels"].items()}
        cm = study["qoi"].get("Cm")
        if cm is not None:
            v = cm["values"]
            lines.append(
                f"| {alpha:g} deg | Cm | {_fmt(v['coarse'])} | {_fmt(v['medium'])} | "
                f"{_fmt(v['fine'])} | {_percent(cm['u_num'], v['fine'])} | "
                f"{_order(cm['observed_order'])} | {_fmt(cm['phi_ext'])} | {_grid_study(cm)} |"
            )
        for key, label in (("Cd_pressure", "pressure drag"), ("Cd_viscous", "viscous drag")):
            part = study["drag_parts"][key]
            values = [last[name][key] for name in ("coarse", "medium", "fine")]
            if part["phi_ext"] is None:
                # Differences between the levels at the size of the iteration's noise.
                spread = 100.0 * (max(values) - min(values)) / abs(values[-1])
                trend = ["", "", f"the levels agree within {spread:.2g}%"]
            else:
                trend = [_order(part["observed_order"]), _fmt(part["phi_ext"]), "monotonic"]
            lines.append(
                f"| {alpha:g} deg | {label} | "
                + " | ".join(f"{value:.6f}" for value in values)
                + " | | "
                + " | ".join(trend)
                + " |"
            )
    codes = result["tmr_codes_10deg"]
    finest = "; ".join(
        f"{code} Cm {rows['finest']['CMy']:.5f}, pressure drag {rows['finest']['CDp']:.6f}, "
        f"viscous drag {rows['finest']['CDv']:.6f}"
        for code, rows in codes.items()
    )
    lines += ["", f"TMR at 10 deg on its finest family II grid (7169 x 2049): {finest}."]

    ten = next(s for s in result["on_tmr_grids"] if s["alpha_deg"] == 10.0)
    k = ten["lift_factor"]
    lines += [
        "",
        "## The same set-up on TMR's own grids (no tolerance, no uncertainty)",
        "",
        "At 10 deg, against TMR's three codes on the same grids (family II, no point vortex):",
        "",
        "| Grid | Iterations | Cl | k Cl | CFL3D | FUN3D | TAU | Cd | CFL3D | FUN3D | TAU |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, level in reversed(ten["levels"].items()):
        cl, cd = level["last"]["Cl"], level["last"]["Cd"]
        lines.append(
            f"| {name} | {level['iterations']} | {cl:.5f} | {k * cl:.5f} | "
            + " | ".join(f"{codes[code][name]['CL']:.5f}" for code in codes)
            + f" | {cd:.6f} | "
            + " | ".join(f"{codes[code][name]['CD']:.6f}" for code in codes)
            + " |"
        )
    lines += [
        "",
        "At 0 and 15 deg, against CFL3D on the 897 x 257 grid (TMR's validation case; its lifting",
        "results include the point vortex):",
        "",
        "| Angle | Grid | Iterations | Cl | k Cl | CFL3D | Cd | CFL3D |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for study in result["on_tmr_grids"]:
        alpha = study["alpha_deg"]
        if alpha == 10.0:
            continue
        level = study["levels"]["897x257"]
        reference = result["tmr_validation_case"][f"{alpha:g}"]
        cl, cd = level["last"]["Cl"], level["last"]["Cd"]
        lift = (
            [f"{cl:.1e}", "", f"{reference['cl']:.1e}"]
            if alpha == 0.0
            else [f"{cl:.5f}", f"{study['lift_factor'] * cl:.5f}", f"{reference['cl']:.5f}"]
        )
        lines.append(
            f"| {alpha:g} deg | 897x257 | {level['iterations']} | "
            + " | ".join(lift)
            + f" | {cd:.6f} | {reference['cd']:.6f} |"
        )

    lines += [
        "",
        "## How far the runs had settled",
        "",
        "The change of each coefficient over the last third of a run's iterations, as a fraction",
        "of the uncertainty of the grid study it belongs to (this project's grids), or of the",
        "difference between the two finest grids (TMR's grids, which have no usable uncertainty).",
        "foam-verify's own iterative check looks at the last tenth of each history.",
        "",
        "| Grids | Angle | Quantity | Coarsest | Middle | Finest | Scale |",
        "|---|---|---|---|---|---|---|",
    ]
    for label, group in (("this project", result["studies"]), ("TMR", result["on_tmr_grids"])):
        for study in group:
            for name, qoi in study["qoi"].items():
                if name == "Cm":
                    continue
                values = list(qoi["values"].values())  # finest first
                if label == "TMR":
                    scale, what = abs(values[0] - values[1]), "finest minus middle"
                else:
                    scale, what = qoi["u_num"], "U_num"
                if not scale:
                    continue
                cells = [
                    f"{level['tail_change'][name] / scale:+.3f}"
                    for level in reversed(study["levels"].values())
                ]
                lines.append(
                    f"| {label} | {study['alpha_deg']:g} deg | {name} | "
                    + " | ".join(cells)
                    + f" | {what} = {scale:.2e} |"
                )
    for study in result["studies"]:
        first = study["first_stop"]
        if first is None:
            continue
        stops = ", ".join(f"{n} {i}" for n, i in reversed(first["iterations"].items()))
        ends = ", ".join(f"{n} {v['iterations']}" for n, v in reversed(study["levels"].items()))
        lines += [
            "",
            f"The {study['alpha_deg']:g} deg runs were continued from their first stop "
            f"({stops} iterations) to {ends}. Stopped there, the grid study would have given:",
            "",
        ]
        for name, qoi in first["qoi"].items():
            now = study["qoi"][name]
            if name == "Cm" or qoi["u_num"] is None or now["u_num"] is None:
                continue
            lines.append(
                f"- {name}: fine {_fmt(qoi['values']['fine'], 7)}, U_num "
                f"{_percent(qoi['u_num'], qoi['values']['fine'])}, order "
                f"{_order(qoi['observed_order'])}, extrapolated {_fmt(qoi['phi_ext'], 7)}; "
                f"continued: fine {_fmt(now['values']['fine'], 7)}, U_num "
                f"{_percent(now['u_num'], now['values']['fine'])}, order "
                f"{_order(now['observed_order'])}, extrapolated {_fmt(now['phi_ext'], 7)}."
            )
    return "\n".join(lines) + "\n"


def readme_block(text: str) -> str:
    """``check.md`` as a block of the README: without its title, headings one level down."""
    body = text.split("\n", 2)[2]
    return "\n".join("#" + line if line.startswith("## ") else line for line in body.split("\n"))


def with_block(readme: str, block: str) -> str:
    """The README with the text between its two markers replaced by ``block``."""
    if readme.count(BEGIN) != 1 or readme.count(END) != 1:
        raise ValueError("README.md needs each of the two check.md markers once")
    head, rest = readme.split(BEGIN)
    return f"{head}{BEGIN}\n\n{block}\n{END}{rest.split(END)[1]}"


def main() -> int:
    result, text = evaluate()
    (HERE / "check.json").write_text(json.dumps(result, indent=2) + "\n")
    (HERE / "check.md").write_text(text)
    readme = HERE / "README.md"
    readme.write_text(with_block(readme.read_text(), readme_block(text)))
    print(text)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
