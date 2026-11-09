"""NACA 0012 at Re = 6 million: the three-level mesh family at 0, 10 and 15 degrees.

    uv run python studies/naca0012/generate.py setup     # cases and meshes under build/
    uv run python studies/naca0012/generate.py run       # solves in the pinned container
    uv run python studies/naca0012/generate.py collect   # copies the committed subset here

``run`` needs podman (or docker, with ENGINE=docker) and the image pinned in
``foam_surrogate.runner``. The three angles run side by side, one core each; within an angle the
levels run coarse to fine, each starting from the level before it. On the laptop this study was
committed from, the whole thing takes about half an hour.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

from foam_surrogate import case, polymesh, runner
from foam_surrogate.cgrid import LEVELS, GridFamily, generate
from foam_surrogate.geometry import Naca4

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
AIRFOIL = Naca4.from_designation("0012")
FAMILY = GridFamily()
REYNOLDS = 6.0e6
ALPHAS = (0.0, 10.0, 15.0)
#: SIMPLE iterations per level: the coarse level starts from uniform flow, the others from the
#: level below.
ITERATIONS = {"coarse": 4000, "medium": 3000, "fine": 3000}


def folder(alpha: float) -> str:
    return f"alpha{alpha:02.0f}"


def setup() -> None:
    for alpha in ALPHAS:
        for level, multiplier in LEVELS.items():
            target = BUILD / folder(alpha) / level
            if target.exists():
                shutil.rmtree(target)
            grid = generate(AIRFOIL, FAMILY, multiplier)
            polymesh.write(polymesh.build(grid), target)
            case.write(target, case.Flow(REYNOLDS, alpha, iterations=ITERATIONS[level]))
            print(f"{target.relative_to(HERE)}: {grid.shape[0]} x {grid.shape[1]} cells")


def run() -> None:
    chains = []
    for alpha in ALPHAS:
        chain, previous = [], None
        for level in LEVELS:
            name = f"{folder(alpha)}/{level}"
            chain.append(runner.Job(name, start_from=previous))
            previous = name
        chains.append(chain)
    engine = os.environ.get("ENGINE", "podman")
    for record in runner.run_chains(BUILD, chains, workers=len(chains), engine=engine):
        state = "ok" if record["returncode"] == 0 else f"FAILED ({record['returncode']})"
        print(
            f"{record['case']}: {record['iterations']} iterations, "
            f"{record['solver_seconds']} s, {state}"
        )


def _owner_header(src: Path, dst: Path) -> None:
    """The header of the owner file, which carries the cell count foam-verify reads."""
    with src.open() as f:
        head = []
        for line in f:
            head.append(line)
            if line.startswith("// * *"):
                break
    dst.write_text(
        "".join(head) + "\n// The list is omitted: generate.py setup rebuilds the mesh.\n"
    )


def collect() -> None:
    for alpha in ALPHAS:
        for level in LEVELS:
            src = BUILD / folder(alpha) / level
            dst = HERE / folder(alpha) / level
            if dst.exists():
                shutil.rmtree(dst)
            dst.mkdir(parents=True)
            shutil.copytree(src / "system", dst / "system")
            shutil.copytree(src / "0.orig", dst / "0")
            (dst / "constant" / "polyMesh").mkdir(parents=True)
            for name in ("transportProperties", "turbulenceProperties"):
                shutil.copy2(src / "constant" / name, dst / "constant" / name)
            shutil.copy2(src / "constant/polyMesh/boundary", dst / "constant/polyMesh/boundary")
            _owner_header(src / "constant/polyMesh/owner", dst / "constant/polyMesh/owner")
            shutil.copytree(src / "postProcessing", dst / "postProcessing")
            shutil.copy2(src / "run.json", dst / "run.json")
            for log in sorted(src.glob("log.*")):
                text = log.read_text(errors="replace").splitlines(keepends=True)
                if len(text) > 400:  # keep the header and the end of the long solver log
                    text = text[:80] + ["...\n"] + text[-120:]
                (dst / log.name).write_text("".join(text))
    print(f"collected {len(ALPHAS) * len(LEVELS)} cases into {HERE}")


if __name__ == "__main__":
    commands = {"setup": setup, "run": run, "collect": collect}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        sys.exit(f"usage: python {Path(__file__).name} setup|run|collect")
    commands[sys.argv[1]]()
