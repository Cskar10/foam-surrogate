"""Set the NACA 0012 grid studies against NASA TMR, under the tolerances committed beforehand.

    uv run python studies/naca0012/check.py

Reads ``tolerances.toml`` and the three grid studies beside this file (``alpha00``, ``alpha10``,
``alpha15``), assesses each with foam-verify, and writes ``check.json`` and ``check.md``. Exits 1
if any tolerance is missed.
"""

from __future__ import annotations

import json
import math
import sys
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
from foam_verify.study import assess_study, load_study
from numpy.typing import NDArray

HERE = Path(__file__).resolve().parent
#: TMR's grid-converged pressure and viscous drag at 10 degrees (no point vortex, family II).
TMR_CDP, TMR_CDV = 0.006067, 0.0062056

Json = dict[str, Any]
#: Angle, quantity, its grid study (none for lift at zero angle), compared value, reference,
#: deviation, tolerance, passed.
Row = tuple[float, str, Json | None, float, float, str, str, bool]


def last_row(path: Path) -> NDArray[np.float64]:
    return np.loadtxt(path, comments="#", ndmin=2)[-1]


def compressibility(alpha: float, fallback: float) -> tuple[float, str]:
    """The factor on lift, and where it comes from (see the README's rule)."""
    path = HERE / "compressibility.json"
    if path.is_file():
        for row in json.loads(path.read_text())["angles"]:
            if row["alpha_deg"] == alpha and row["iterative_check_passed"]:
                return row["cl_ratio"], "rhoSimpleFoam at Mach 0.15 over simpleFoam, medium grid"
    return fallback, "Prandtl-Glauert at Mach 0.15"


def assess(alpha: float) -> Json:
    folder = HERE / f"alpha{alpha:02.0f}"
    result = assess_study(load_study(folder))
    out: Json = {
        "alpha_deg": alpha,
        "cells": {level.name: level.cells for level in result.levels},
        "consistent_settings": None
        if result.consistency is None
        else result.consistency.clean_pass,
        "qoi": {},
    }
    for qoi in result.qois:
        gci = qoi.gci
        rich = gci.richardson
        phi_ext = rich.phi_ext if rich is not None and gci.richardson_used else None
        iterative = [
            {
                "verdict": str(it.verdict),
                "u_it": it.uncertainty,
                "relative_range": it.relative_range,
            }
            for it in qoi.iterative
        ]
        out["qoi"][qoi.name] = {
            "values": dict(zip((lv.name for lv in result.levels), qoi.values, strict=True)),
            "verdict": str(gci.verdict),
            "clean_pass": gci.clean_pass,
            "observed_order": None if rich is None else rich.p,
            "order_used": gci.order_used,
            "phi_ext": phi_ext,
            "u_num": gci.uncertainty,
            "method": str(gci.method),
            "compared": qoi.values[0] if phi_ext is None else phi_ext,
            "compared_is": "fine" if phi_ext is None else "phi_ext",
            "iterative": iterative,
            "iterative_margin_ok": None
            if qoi.contamination is None
            else qoi.contamination.clean_pass,
            "reasons": list(gci.reasons),
            "warnings": list(gci.warnings),
        }
    fine = folder / "fine" / "postProcessing"
    cd, cl, cm = last_row(next(fine.glob("forceCoeffs/*/coefficient.dat")))[1:4]
    out["fine"] = {"Cd": cd, "Cl": cl, "Cm": cm}
    forces = sorted(fine.glob("forces/*/force.dat"))
    if forces:
        row = last_row(forces[-1])
        a = math.radians(alpha)
        drag = np.array([math.cos(a), math.sin(a)])
        out["fine"]["Cd_pressure"] = float(2.0 * row[4:6] @ drag)
        out["fine"]["Cd_viscous"] = float(2.0 * row[7:9] @ drag)
    return out


def main() -> int:
    tolerances = tomllib.loads((HERE / "tolerances.toml").read_text())
    prandtl_glauert = tolerances["compressibility"]["prandtl_glauert"]
    rows: list[Row] = []
    studies: list[Json] = []
    failed = False
    for check in tolerances["check"]:
        alpha = check["alpha_deg"]
        study = assess(alpha)
        k, k_source = compressibility(alpha, prandtl_glauert)
        study["lift_factor"] = {"value": k, "source": k_source}

        cd = study["qoi"]["Cd"]
        deviation = 100.0 * (cd["compared"] - check["cd_ref"]) / check["cd_ref"]
        ok = abs(deviation) <= check["cd_tolerance_percent"]
        rows.append((alpha, "Cd", cd, cd["compared"], check["cd_ref"], f"{deviation:+.2f}%",
                     f"{check['cd_tolerance_percent']:g}%", ok))  # fmt: skip

        if "cl_tolerance_absolute" in check:
            value = study["fine"]["Cl"]
            ok_cl = abs(value - check["cl_ref"]) <= check["cl_tolerance_absolute"]
            off = f"{value - check['cl_ref']:+.2e}"
            tolerance = f"{check['cl_tolerance_absolute']:g} absolute"
            rows.append((alpha, "Cl", None, value, check["cl_ref"], off, tolerance, ok_cl))
        else:
            cl = study["qoi"]["Cl"]
            corrected = k * cl["compared"]
            deviation = 100.0 * (corrected - check["cl_ref"]) / check["cl_ref"]
            ok_cl = abs(deviation) <= check["cl_tolerance_percent"]
            raw = 100.0 * (cl["compared"] - check["cl_ref"]) / check["cl_ref"]
            study["lift_factor"]["uncorrected_deviation_percent"] = raw
            rows.append((alpha, "Cl", cl, corrected, check["cl_ref"], f"{deviation:+.2f}%",
                         f"{check['cl_tolerance_percent']:g}%", ok_cl))  # fmt: skip
        failed |= not (ok and ok_cl)
        study["passed"] = bool(ok and ok_cl)
        studies.append(study)

    (HERE / "check.json").write_text(
        json.dumps({"passed": not failed, "studies": studies}, indent=2) + "\n"
    )

    lines = [
        "# NACA 0012 against NASA TMR: result",
        "",
        "Written by `check.py` from the three grid studies and `tolerances.toml`. Lift is compared",
        "after the Mach 0.15 factor; drag is compared as computed.",
        "",
        "| Angle | Quantity | Coarse | Medium | Fine | Extrapolated | U_num (95%) | Order | "
        "Grid verdict | Compared | TMR | Deviation | Tolerance | Result |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for alpha, name, qoi, compared, ref, deviation, tolerance, ok in rows:
        if qoi is None:
            cells = ["", "", f"{compared:.2e}", "", "", "", "fine-level value"]
        else:
            v = qoi["values"]
            ext = "none" if qoi["phi_ext"] is None else f"{qoi['phi_ext']:.6g}"
            u = "none" if qoi["u_num"] is None else f"{qoi['u_num']:.2g}"
            p = "" if qoi["observed_order"] is None else f"{qoi['observed_order']:.2f}"
            verdict = qoi["verdict"].replace("_", " ") + (
                "" if qoi["clean_pass"] else " (not a clean pass)"
            )
            cells = [
                f"{v['coarse']:.6g}",
                f"{v['medium']:.6g}",
                f"{v['fine']:.6g}",
                ext,
                u,
                p,
                verdict,
            ]
        lines.append(
            f"| {alpha:g} deg | {name} | "
            + " | ".join(cells)
            + f" | {compared:.6g} | {ref:.6g} | {deviation} | {tolerance} | "
            + ("pass |" if ok else "FAIL |")
        )
    lines += ["", "Lift factors:", ""]
    for study in studies:
        factor = study["lift_factor"]
        if "uncorrected_deviation_percent" in factor:
            lines.append(
                f"- {study['alpha_deg']:g} deg: k = {factor['value']:.5f} ({factor['source']}); "
                f"uncorrected lift is {factor['uncorrected_deviation_percent']:+.2f}% from TMR."
            )
    ten = next(s for s in studies if s["alpha_deg"] == 10.0)["fine"]
    if "Cd_pressure" in ten:
        lines += [
            "",
            f"Fine level at 10 deg: pressure drag {ten['Cd_pressure']:.6f} (TMR {TMR_CDP}), "
            f"viscous drag {ten['Cd_viscous']:.6f} (TMR {TMR_CDV}).",
        ]
    lines += ["", f"**Overall: {'pass' if not failed else 'FAIL'}.**", ""]
    (HERE / "check.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
