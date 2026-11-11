"""Five cases across the design space, on all three levels: what does a case cost?

    uv run python studies/timing/generate.py setup
    uv run python studies/timing/generate.py run       # in the pinned container, five at a time
    uv run python studies/timing/generate.py summary   # writes timings.json beside this file

``setup`` and ``run`` take case names to act on those cases only (``setup 6218-a8-re4``); without
names they act on every case, and ``setup`` deletes the runs already made.

The cases span the planned in-distribution design space (camber 0 to 6%, its position 0.2 to
0.6, thickness 8 to 18%, angle of attack -4 to 10 degrees, Reynolds number 2 to 6 million) at
its corners and middle, the hard corners included: high camber with high angle, thin with high
angle. ``timings.json`` feeds the dataset-size decision in README.md.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np

from foam_surrogate import case, polymesh, runner
from foam_surrogate.cgrid import LEVELS, GridFamily, generate
from foam_surrogate.geometry import Naca4

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
FAMILY = GridFamily()
ITERATIONS = {"coarse": 4000, "medium": 3000, "fine": 3000}

#: name: (maximum camber, its position, thickness, angle of attack in degrees, Reynolds number)
CASES = {
    "t08-am4-re2": (0.00, 0.4, 0.08, -4.0, 2.0e6),
    "2412-a4-re3": (0.02, 0.4, 0.12, 4.0, 3.0e6),
    "4412-a10-re6": (0.04, 0.4, 0.12, 10.0, 6.0e6),
    "6218-a8-re4": (0.06, 0.2, 0.18, 8.0, 4.0e6),
    "6610-a10-re2": (0.06, 0.6, 0.10, 10.0, 2.0e6),
}


def setup(names: list[str]) -> None:
    for name in names:
        m, p, t, alpha, reynolds = CASES[name]
        for level, multiplier in LEVELS.items():
            target = BUILD / name / level
            if target.exists():
                shutil.rmtree(target)
            grid = generate(Naca4(m, p, t), FAMILY, multiplier)
            polymesh.write(polymesh.build(grid), target)
            case.write(target, case.Flow(reynolds, alpha, iterations=ITERATIONS[level]))
        print(f"{name}: written")


def run(names: list[str]) -> None:
    chains: list[list[runner.Job]] = []
    for name in names:
        chain: list[runner.Job] = []
        previous: str | None = None
        for level in LEVELS:
            chain.append(runner.Job(f"{name}/{level}", start_from=previous))
            previous = f"{name}/{level}"
        chains.append(chain)
    engine = os.environ.get("ENGINE", "podman")
    for record in runner.run_chains(BUILD, chains, workers=len(chains), engine=engine):
        print(f"{record['case']}: {record['iterations']} iterations, {record['solver_seconds']} s")


def summary(names: list[str]) -> None:
    if names != list(CASES):
        sys.exit("summary covers every case; give no case names")
    rows: list[dict[str, Any]] = []
    for name, (m, p, t, alpha, reynolds) in CASES.items():
        row: dict[str, Any] = {
            "case": name,
            "m": m,
            "p": p,
            "t": t,
            "alpha_deg": alpha,
            "reynolds": reynolds,
        }
        for level in LEVELS:
            folder = BUILD / name / level
            record = json.loads((folder / "run.json").read_text())
            table = np.loadtxt(next(folder.glob("postProcessing/forceCoeffs/*/coefficient.dat")))
            tail = table[-max(50, len(table) // 10) :]
            row[level] = {
                "cells": json.loads((folder / "grid.json").read_text()),
                "iterations": record["iterations"],
                "solver_seconds": record["solver_seconds"],
                "Cd": table[-1, 1],
                "Cl": table[-1, 2],
                "Cm": table[-1, 3],
                # Relative range of each coefficient over the last tenth of the run.
                "Cd_range": float(np.ptp(tail[:, 1]) / abs(tail[:, 1].mean())),
                "Cl_range": float(np.ptp(tail[:, 2]) / max(abs(tail[:, 2].mean()), 1e-12)),
            }
        row["core_seconds"] = sum(row[level]["solver_seconds"] for level in LEVELS)
        rows.append(row)
    out = {
        "image": runner.IMAGE,
        "cpu": json.loads((BUILD / next(iter(CASES)) / "fine" / "run.json").read_text())["cpu"],
        "iterations": ITERATIONS,
        "cases": rows,
    }
    (HERE / "timings.json").write_text(json.dumps(out, indent=2) + "\n")
    for row in rows:
        fine = row["fine"]
        print(
            f"{row['case']}: {row['core_seconds']:.0f} core-seconds; fine Cl {fine['Cl']:.5f} "
            f"Cd {fine['Cd']:.6f}; last-tenth range Cl {fine['Cl_range']:.1e} "
            f"Cd {fine['Cd_range']:.1e}"
        )


if __name__ == "__main__":
    commands = {"setup": setup, "run": run, "summary": summary}
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        sys.exit(f"usage: python {Path(__file__).name} setup|run|summary [case ...]")
    unknown = [name for name in sys.argv[2:] if name not in CASES]
    if unknown:
        sys.exit(f"unknown cases: {', '.join(unknown)}; known: {', '.join(CASES)}")
    commands[sys.argv[1]](sys.argv[2:] or list(CASES))
