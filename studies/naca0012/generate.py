"""NACA 0012 at Re = 6 million and 0, 10 and 15 degrees, on two sets of grids.

    uv run python studies/naca0012/generate.py setup     # cases and meshes under build/
    uv run python studies/naca0012/generate.py run       # solves in the pinned container
    uv run python studies/naca0012/generate.py extend    # runs the cases in CONTINUED on
    uv run python studies/naca0012/generate.py collect   # copies the committed subset here

Add ``tmr`` to run the same set-up on NASA TMR's own family II grids instead of this project's
mesh family (``setup tmr``, ``run tmr``, ``collect tmr``). TMR's grids are not in this
repository: download ``naca0012numerics-grids.zip`` from the TMR NACA 0012 numerics page and
point ``TMR_GRIDS`` at the folder holding ``n0012familyII.{3,4,5}.p2dfmt.gz``.

``run`` needs podman (or docker, with ENGINE=docker) and the image pinned in
``foam_surrogate.runner``. The three angles run side by side, one core each; within an angle the
levels run coarse to fine, each starting from the level before it. ``extend`` restarts the cases
listed in ``CONTINUED`` from their latest time and runs them to a later iteration, side by side.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

from foam_surrogate import case, fields, plot3d, polymesh, runner
from foam_surrogate.cgrid import LEVELS, CGrid, GridFamily, generate
from foam_surrogate.geometry import Naca4

HERE = Path(__file__).resolve().parent
AIRFOIL = Naca4.from_designation("0012")
FAMILY = GridFamily()
REYNOLDS = 6.0e6
ALPHAS = (0.0, 10.0, 15.0)

#: SIMPLE iterations per level, coarsest first. The coarsest level starts from uniform flow,
#: the others from the level below.
OWN_LEVELS = {"coarse": 4000, "medium": 3000, "fine": 3000}
#: TMR family II: level name, grid file number, iterations.
TMR_LEVELS = {"449x129": (5, 4000), "897x257": (4, 3000), "1793x513": (3, 3000)}
#: Cases run on after their first stop, and the iteration each now ends at: (grids, angle) to
#: {level: last iteration}. At zero angle the drag was still creeping at the first stop by an
#: amount that matters against the small difference between the levels (README.md).
CONTINUED: dict[tuple[str, float], dict[str, int]] = {
    ("own", 0.0): {"coarse": 24000, "medium": 18000, "fine": 12000},
}


def folder(alpha: float) -> str:
    return f"alpha{alpha:02.0f}"


def plan(which: str) -> tuple[Path, Path, dict[str, int]]:
    """Build folder, committed folder and the iterations per level, coarsest first."""
    if which == "tmr":
        levels = {name: iterations for name, (_, iterations) in TMR_LEVELS.items()}
        return HERE / "build" / "tmr", HERE / "tmr", levels
    return HERE / "build", HERE, dict(OWN_LEVELS)


def grid(which: str, level: str) -> CGrid:
    if which == "tmr":
        source = Path(os.environ.get("TMR_GRIDS", "."))
        number = TMR_LEVELS[level][0]
        return plot3d.as_cgrid(*plot3d.read_2d(source / f"n0012familyII.{number}.p2dfmt.gz"))
    return generate(AIRFOIL, FAMILY, LEVELS[level])


def setup(which: str) -> None:
    build, _, levels = plan(which)
    for level, iterations in levels.items():
        mesh = polymesh.build(grid(which, level))
        for alpha in ALPHAS:
            target = build / folder(alpha) / level
            if target.exists():
                shutil.rmtree(target)
            polymesh.write(mesh, target)
            case.write(target, case.Flow(REYNOLDS, alpha, iterations=iterations))
            print(f"{target.relative_to(HERE)}: {mesh.shape[0]} x {mesh.shape[1]} cells")


def run(which: str) -> None:
    build, _, levels = plan(which)
    chains: list[list[runner.Job]] = []
    for alpha in ALPHAS:
        chain: list[runner.Job] = []
        previous: str | None = None
        for level in levels:
            name = f"{folder(alpha)}/{level}"
            chain.append(runner.Job(name, start_from=previous))
            previous = name
        chains.append(chain)
    engine = os.environ.get("ENGINE", "podman")
    for record in runner.run_chains(build, chains, workers=len(chains), engine=engine):
        state = "ok" if record["returncode"] == 0 else f"FAILED ({record['returncode']})"
        print(
            f"{record['case']}: {record['iterations']} iterations, "
            f"{record['solver_seconds']} s, {state}"
        )


def extend(which: str) -> None:
    build, _, _ = plan(which)
    jobs: list[list[runner.Job]] = []
    for (grids, alpha), levels in CONTINUED.items():
        if grids != which:
            continue
        for level, last in levels.items():
            name = f"{folder(alpha)}/{level}"
            reached = float(fields.latest_time(build / name).name)
            if reached >= last:
                print(f"{name}: already at iteration {reached:g}")
                continue
            flow = case.Flow(REYNOLDS, alpha, iterations=last)
            (build / name / "system" / "controlDict").write_text(case.control_dict(flow))
            jobs.append([runner.Job(name, resume=True)])
    engine = os.environ.get("ENGINE", "podman")
    for record in runner.run_chains(build, jobs, workers=len(jobs), engine=engine):
        state = "ok" if record["returncode"] == 0 else f"FAILED ({record['returncode']})"
        print(
            f"{record['case']}: now {record['iterations']} iterations, "
            f"{record['solver_seconds']} s, {state}"
        )


def _owner_header(src: Path, dst: Path) -> None:
    """The header of the owner file, which carries the cell count foam-verify reads."""
    with src.open() as f:
        head: list[str] = []
        for line in f:
            head.append(line)
            if line.startswith("// * *"):
                break
    note = "\n// The list is omitted: generate.py setup rebuilds the mesh.\n"
    dst.write_text("".join(head) + note)


def _thin(path: Path, every: int = 10) -> None:
    """Keep the header, every ``every``-th iteration and the last one of a history file."""
    lines = path.read_text().splitlines(keepends=True)
    data = [k for k, line in enumerate(lines) if not line.startswith("#")]
    keep = {k for k in data if int(lines[k].split()[0]) % every == 0} | set(data[-1:])
    path.write_text("".join(line for k, line in enumerate(lines) if k in keep or k not in data))


def collect_case(src: Path, dst: Path) -> None:
    """Copy what is committed of one solved case: its set-up, histories, logs and run record.

    The force coefficients are kept at every iteration. The solver's residuals are kept at
    every tenth iteration, and the long solver logs at their first 80 and last 120 lines.
    """
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    shutil.copytree(src / "system", dst / "system")
    initial = src / "0.orig" if (src / "0.orig").exists() else src / "0"
    shutil.copytree(initial, dst / "0")
    (dst / "constant" / "polyMesh").mkdir(parents=True)
    for name in ("transportProperties", "thermophysicalProperties", "turbulenceProperties"):
        if (src / "constant" / name).exists():
            shutil.copy2(src / "constant" / name, dst / "constant" / name)
    shutil.copy2(src / "constant/polyMesh/boundary", dst / "constant/polyMesh/boundary")
    _owner_header(src / "constant/polyMesh/owner", dst / "constant/polyMesh/owner")
    shutil.copytree(src / "postProcessing", dst / "postProcessing")
    for residuals in dst.glob("postProcessing/residuals/*/solverInfo.dat"):
        _thin(residuals)
    for name in ("run.json", "grid.json"):
        shutil.copy2(src / name, dst / name)
    for log in sorted(src.glob("log.*")):
        text = log.read_text(errors="replace").splitlines(keepends=True)
        if len(text) > 400:  # keep the header and the end of the long solver log
            text = text[:80] + ["...\n"] + text[-120:]
        (dst / log.name).write_text("".join(text))


def collect(which: str) -> None:
    build, committed, levels = plan(which)
    for alpha in ALPHAS:
        for level in levels:
            collect_case(build / folder(alpha) / level, committed / folder(alpha) / level)
    print(f"collected {len(ALPHAS) * len(levels)} cases into {committed}")


if __name__ == "__main__":
    commands = {"setup": setup, "run": run, "extend": extend, "collect": collect}
    args = sys.argv[1:]
    if not 1 <= len(args) <= 2 or args[0] not in commands or args[1:] not in ([], ["tmr"]):
        sys.exit(f"usage: python {Path(__file__).name} setup|run|extend|collect [tmr]")
    commands[args[0]](args[1] if len(args) == 2 else "own")
