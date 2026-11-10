"""The Mach 0.15 factor on lift: rhoSimpleFoam against simpleFoam on the medium grid.

    uv run python studies/naca0012/compressibility.py setup     # after generate.py run
    uv run python studies/naca0012/compressibility.py run
    uv run python studies/naca0012/compressibility.py collect   # the committed subset
    uv run python studies/naca0012/compressibility.py summary   # writes compressibility.json

NASA TMR's reference codes are compressible and run at Mach 0.15; this project's data are
incompressible. ``README.md`` fixes how the difference is handled: at each lifting angle, lift is
multiplied by the ratio of the two solvers' lift on the same (medium) grid before it is compared
with TMR, provided the compressible run passes the iterative check.

The compressible case is air as a perfect gas with constant viscosity at Re = 6 million, started
from the incompressible solution on the same grid, rescaled to dimensional units. ``summary``
reads the committed copies of both runs (``compressible/`` and the medium level of each angle),
so the factor can be recomputed without a solver.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
from foam_verify.iterative import iterative_convergence
from generate import collect_case

from foam_surrogate import case, extract, fields, runner

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
REYNOLDS = 6.0e6
GAS = case.Gas(mach=0.15)
ALPHAS = (10.0, 15.0)
LEVEL = "medium"
ITERATIONS = 6000


def incompressible(alpha: float, root: Path = BUILD) -> Path:
    return root / f"alpha{alpha:02.0f}" / LEVEL


def compressible(alpha: float, root: Path = BUILD) -> Path:
    return root / "compressible" / f"alpha{alpha:02.0f}" / LEVEL


def setup() -> None:
    speed, rho, p_inf = GAS.speed, GAS.density, GAS.pressure
    for alpha in ALPHAS:
        source, target = incompressible(alpha), compressible(alpha)
        if target.exists():
            shutil.rmtree(target)
        (target / "constant").mkdir(parents=True)
        shutil.copytree(source / "constant" / "polyMesh", target / "constant" / "polyMesh")
        shutil.copy2(source / "grid.json", target / "grid.json")
        flow = case.Flow(REYNOLDS, alpha, iterations=ITERATIONS)
        case.write_compressible(target, flow, GAS)
        shutil.copytree(target / "0", target / "0.orig")
        # The incompressible solution in dimensional units: speed U, kinematic pressure rho U^2
        # above the freestream pressure, nuTilda scaled by U (unit chord).
        time = fields.latest_time(source)
        scaled = {
            "U": fields.read_internal(time / "U") * speed,
            "p": p_inf + rho * speed**2 * fields.read_internal(time / "p"),
            "nuTilda": fields.read_internal(time / "nuTilda") * speed,
        }
        for name, values in scaled.items():
            template = (target / "0.orig" / name).read_text()
            (target / "0" / name).write_text(fields.with_internal(template, values))
        print(f"{target.relative_to(HERE)}: Mach {GAS.mach}, U = {speed:.3f} m/s")


def run() -> None:
    jobs = [
        [runner.Job(str(compressible(a).relative_to(BUILD)), solver="rhoSimpleFoam")]
        for a in ALPHAS
    ]
    engine = os.environ.get("ENGINE", "podman")
    for record in runner.run_chains(BUILD, jobs, workers=len(jobs), engine=engine):
        print(f"{record['case']}: {record['iterations']} iterations, {record['solver_seconds']} s")


def collect() -> None:
    for alpha in ALPHAS:
        collect_case(compressible(alpha), compressible(alpha, HERE))
    print(f"collected {len(ALPHAS)} cases into {HERE / 'compressible'}")


def drag_parts(folder: Path, alpha: float, dynamic_pressure: float) -> dict[str, float]:
    """Pressure and viscous drag coefficients from the forces at the last iteration."""
    a = math.radians(alpha)
    drag = np.array([math.cos(a), math.sin(a), 0.0])
    parts = extract.forces(folder)
    return {name: float(parts[name] @ drag) / dynamic_pressure for name in ("pressure", "viscous")}


def summarise() -> dict[str, Any]:
    """The lift and drag ratios at each angle, from the committed histories of both solvers."""
    rows: list[dict[str, Any]] = []
    for alpha in ALPHAS:
        parts_comp = drag_parts(compressible(alpha, HERE), alpha, 0.5 * GAS.density * GAS.speed**2)
        parts_inc = drag_parts(incompressible(alpha, HERE), alpha, 0.5)
        comp = extract.force_coefficients(compressible(alpha, HERE))
        inc = extract.force_coefficients(incompressible(alpha, HERE))
        checks: dict[str, dict[str, Any]] = {}
        for name, column in (("Cl", 2), ("Cd", 1)):
            result = iterative_convergence(comp[:, column].tolist(), comp[:, 0].tolist())
            checks[name] = {
                "verdict": str(result.verdict),
                "clean_pass": result.clean_pass,
                "relative_range": result.relative_range,
                "u_it": result.uncertainty,
            }
        rows.append(
            {
                "alpha_deg": alpha,
                "level": LEVEL,
                "mach": GAS.mach,
                "iterations": int(comp[-1, 0]),
                "cl_compressible": comp[-1, 2],
                "cl_incompressible": inc[-1, 2],
                "cl_ratio": comp[-1, 2] / inc[-1, 2],
                "cd_compressible": comp[-1, 1],
                "cd_incompressible": inc[-1, 1],
                "cd_ratio": comp[-1, 1] / inc[-1, 1],
                "cd_pressure_ratio": parts_comp["pressure"] / parts_inc["pressure"],
                "cd_viscous_ratio": parts_comp["viscous"] / parts_inc["viscous"],
                "cm_compressible": comp[-1, 3],
                "cm_incompressible": inc[-1, 3],
                "iterative": checks,
                "iterative_check_passed": bool(checks["Cl"]["clean_pass"]),
            }
        )
    return {
        "prandtl_glauert": 1.0 / np.sqrt(1.0 - GAS.mach**2),
        "gas": {
            "mach": GAS.mach,
            "temperature_K": GAS.temperature,
            "pressure_Pa": GAS.pressure,
            "speed_m_s": GAS.speed,
            "density_kg_m3": GAS.density,
            "viscosity_Pa_s": GAS.viscosity(REYNOLDS),
        },
        "image": runner.IMAGE,
        "angles": rows,
    }


def summary() -> None:
    out = summarise()
    (HERE / "compressibility.json").write_text(json.dumps(out, indent=2) + "\n")
    for row in out["angles"]:
        print(
            f"{row['alpha_deg']:g} deg: Cl ratio {row['cl_ratio']:.5f}, Cd ratio "
            f"{row['cd_ratio']:.5f}, lift history {row['iterative']['Cl']['verdict']}"
        )


if __name__ == "__main__":
    commands = {"setup": setup, "run": run, "collect": collect, "summary": summary}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        sys.exit(f"usage: python {Path(__file__).name} setup|run|collect|summary")
    commands[sys.argv[1]]()
