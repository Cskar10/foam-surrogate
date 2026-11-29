"""NACA 0012, 2412 and 4412 at Re = 4 million and 0, 4 and 8 degrees, beside NASA's PALMO.

    uv run python studies/palmo/generate.py run       # solves in the pinned container
    uv run python studies/palmo/generate.py collect   # copies the committed subset here

``README.md`` holds the reading rule, committed before the study's runs. ``run`` writes each run
just before it starts, under ``build/``: the nine cases side by side, one core each, and in each
case coarse, medium and fine, each level starting from the one below. Last in its chain, every
case with lift runs its medium grid again with ``rhoSimpleFoam`` at Mach 0.25, PALMO's lowest,
started from the medium level's solved fields: the case's factor that brings this project's
incompressible lift to PALMO's Mach number. The queue goes on where it stopped; the runs in flight
start over. ``run`` refuses to start unless the study's files are committed and no tracked file
differs from that commit (``--iterations``, a smoke run, skips that); ``collect`` copies only runs
set up at the study's caps from one such commit. It needs podman (docker, with ENGINE=docker, is
untried) and the image pinned in ``foam_surrogate.runner``.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

from foam_surrogate import case, fields, polymesh, runner
from foam_surrogate.cgrid import LEVELS, GridFamily, generate
from foam_surrogate.geometry import Naca4

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
BUILD = HERE / "build"
FAMILY = GridFamily()
REYNOLDS = 4.0e6
AIRFOILS = ("0012", "2412", "4412")
ALPHAS = (0, 4, 8)
#: Each case by its folder name, ``<airfoil>-a<alpha>``: its section and angle.
CASES = {f"{airfoil}-a{alpha:02d}": (airfoil, alpha) for airfoil in AIRFOILS for alpha in ALPHAS}
#: The compressible run: a case's medium grid at PALMO's lowest Mach number, in every case but
#: the symmetric section at 0 degrees, which has no lift to correct.
GAS = case.Gas(mach=0.25)
MACH_FOLDER = "mach025"
NO_LIFT = ("0012-a00",)
#: What the study is, by its files: the driver runs only from a commit that holds them all.
REFERENCE = ("PALMO_NACA_4_series_cl.txt", "PALMO_NACA_4_series_cd.txt") + tuple(
    f"NACA_{airfoil}_CFD.txt" for airfoil in AIRFOILS
)
STUDY_FILES = (
    "studies/palmo/README.md",
    "studies/palmo/generate.py",
    "studies/palmo/reference/SOURCES.md",
    *(f"studies/palmo/reference/{name}.gz" for name in REFERENCE),
    "src/foam_surrogate/palmo.py",
    "tests/test_palmo_study.py",
)
#: SIMPLE iterations per run: the dataset's caps for the levels (``studies/dataset``), and the
#: NACA 0012 check's for the compressible run (``studies/naca0012/compressibility.py``).
CAPS = {"coarse": 4000, "medium": 3000, "fine": 3000, MACH_FOLDER: 6000}


def chains() -> list[list[runner.Job]]:
    """One chain per case: coarse, medium and fine, each level starting from the one below; the
    compressible run, in a case with lift, last."""
    out: list[list[runner.Job]] = []
    for name in CASES:
        chain: list[runner.Job] = []
        previous: str | None = None
        for level in LEVELS:
            chain.append(runner.Job(f"{name}/{level}", start_from=previous))
            previous = f"{name}/{level}"
        if name not in NO_LIFT:
            chain.append(runner.Job(f"{name}/{MACH_FOLDER}", solver="rhoSimpleFoam"))
        out.append(chain)
    return out


def inputs(job: runner.Job, caps: Mapping[str, int]) -> dict[str, Any]:
    """What a run is set up with: section, angle, Reynolds number, grid level and cap, and the
    Mach number of the compressible run."""
    name, folder = job.case.split("/")
    airfoil, alpha = CASES[name]
    out: dict[str, Any] = {"airfoil": airfoil, "alpha_deg": float(alpha), "reynolds": REYNOLDS}
    if folder == MACH_FOLDER:
        return out | {"level": "medium", "mach": GAS.mach, "iterations": caps[folder]}
    return out | {"level": folder, "iterations": caps[folder]}


def setup(job: runner.Job, root: Path, caps: Mapping[str, int], version: Mapping[str, Any]) -> None:
    """Write the run of ``job`` under ``root``: its grid, its case files and ``case.json``, its
    inputs with the version of the code that set it up (and, for the compressible run, the
    solution it starts from)."""
    folder = root / job.case
    written = inputs(job, caps)
    flow = case.Flow(REYNOLDS, written["alpha_deg"], iterations=written["iterations"])
    if folder.name == MACH_FOLDER:
        source = folder.parent / written["level"]
        written["start_from"] = str(setup_mach(folder, source, flow).relative_to(root))
    else:
        grid = generate(Naca4.from_designation(written["airfoil"]), FAMILY, LEVELS[folder.name])
        polymesh.write(polymesh.build(grid), folder)
        case.write(folder, flow)
    (folder / "case.json").write_text(json.dumps({**written, **version}, indent=2) + "\n")


def setup_mach(folder: Path, source: Path, flow: case.Flow) -> Path:
    """Write the compressible run into ``folder`` on the grid of the level at ``source``, starting
    from that level's solution in dimensional units: the fields of the last time its record
    names, which must be a solved run's. Returns that time's folder."""
    record = runner.final_record(source)
    if record is None or record["returncode"] != 0 or record.get("last_time") in (None, "0"):
        raise RuntimeError(f"{source}: no solved run to start the compressible run from")
    time = source / str(record["last_time"])
    if not all((time / name).is_file() for name in fields.FIELDS):
        raise RuntimeError(f"{time}: the solved level's fields are missing")
    (folder / "constant").mkdir(parents=True)
    shutil.copytree(source / "constant" / "polyMesh", folder / "constant" / "polyMesh")
    shutil.copy2(source / "grid.json", folder / "grid.json")
    case.write_compressible(folder, flow, GAS)
    shutil.copytree(folder / "0", folder / "0.orig")
    # Speed U, the kinematic pressure as rho U^2 above the freestream's, nuTilda scaled by U
    # (unit chord), as compressibility.py does.
    speed, density = GAS.speed, GAS.density
    scaled = {
        "U": fields.read_internal(time / "U") * speed,
        "p": GAS.pressure + density * speed**2 * fields.read_internal(time / "p"),
        "nuTilda": fields.read_internal(time / "nuTilda") * speed,
    }
    for name, values in scaled.items():
        template = (folder / "0.orig" / name).read_text()
        (folder / "0" / name).write_text(fields.with_internal(template, values))
    return time


def jobs() -> list[runner.Job]:
    return [job for chain in chains() for job in chain]


def stamp(folder: Path) -> dict[str, Any] | None:
    """A run's ``case.json``, or None if it cannot be read."""
    try:
        written: Any = json.loads((folder / "case.json").read_text())
    except (OSError, ValueError):
        return None
    return cast(dict[str, Any], written) if isinstance(written, dict) else None


def agrees(written: Mapping[str, Any] | None, expected: Mapping[str, Any]) -> bool:
    """Whether a run's ``case.json`` holds every one of these inputs."""
    return written is not None and {key: written.get(key) for key in expected} == expected


def mismatched(root: Path, caps: Mapping[str, int], version: Mapping[str, Any]) -> list[str]:
    """The ended runs under ``root`` that this queue may not keep as its own: set up with other
    inputs or caps, from another commit or with modified files, or with no ``case.json`` to show.
    The queue keeps a run that has ended (a run that has not is set up again), so a root holds
    the runs of one set-up and one commit only."""
    tied = {"commit": version["commit"], "modified": version["modified"]}
    return [
        job.case
        for job in jobs()
        if runner.final_record(root / job.case) is not None
        and not agrees(stamp(root / job.case), inputs(job, caps) | tied)
    ]


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()


def changed(repo: Path) -> list[str]:
    """The tracked files that differ from HEAD, in the index or in the working tree."""
    names = git(repo, "diff", "--name-only", "HEAD").splitlines()
    names += git(repo, "diff", "--name-only", "--cached", "HEAD").splitlines()
    return sorted(set(names))


def unrecorded(repo: Path = REPO) -> list[str]:
    """What keeps the study's runs from being tied to a commit that holds it: each of its files
    that HEAD does not hold, and each tracked file that differs from HEAD."""
    held = set(git(repo, "ls-tree", "-r", "--name-only", "HEAD", "--", *STUDY_FILES).splitlines())
    found = [f"{name} is not committed" for name in STUDY_FILES if name not in held]
    return found + [f"{name} differs from the commit" for name in changed(repo)]


def code_version(repo: Path = REPO) -> dict[str, Any]:
    """The commit the queue runs from, and whether tracked files differ from it."""
    return {"commit": git(repo, "rev-parse", "HEAD"), "modified": bool(changed(repo))}


class DriverBusy(RuntimeError):
    """Another driver, or a collection, holds the root."""


@contextmanager
def sole_driver(root: Path) -> Generator[None]:
    """Hold ``root`` for one driver or one collection; a second refuses. The lock goes with the
    process."""
    with (root / ".driver.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise DriverBusy(f"another driver or collection holds {root}") from None
        yield


def run(root: Path, caps: Mapping[str, int], smoke: bool = False) -> None:
    """Run every chain at once. The exit status is 1 if a run ended without a result, so that a
    service shows it; a stop signal ends the queue where it is."""
    problems = [] if smoke else unrecorded()
    if problems:
        sys.exit(
            "not started: the study must run from a commit that holds it: " + "; ".join(problems)
        )
    version, queue, stop = code_version(), chains(), threading.Event()
    try:
        with sole_driver(root):
            found = mismatched(root, caps, version)
            if found:
                sys.exit(
                    f"not started: {root} holds runs set up otherwise or from another commit "
                    f"({', '.join(found[:3])}): give this run a --root of its own"
                )
            logging.info(
                "%d cases, %d at once, in %s, at commit %s%s",
                len(queue),
                len(queue),
                root,
                version["commit"][:7],
                " with modified files" if version["modified"] else "",
            )
            records = runner.run_queue(
                root,
                queue,
                lambda job: setup(job, root, caps, version),
                len(queue),
                os.environ.get("ENGINE", "podman"),
                stop=stop,
            )
    except DriverBusy as error:
        sys.exit(f"not started: {error}")
    solved = sum(record["returncode"] == 0 for record in records)
    total = sum(len(chain) for chain in queue)
    if stop.is_set():
        logging.info("stopped: %d runs solved of %d; the same command goes on", solved, total)
        return
    logging.info("queue ended: %d runs solved of %d", solved, total)
    if solved < total:
        sys.exit(1)


def ended_runs(root: Path) -> tuple[list[tuple[runner.Job, runner.Record]], list[str]]:
    """The runs that have ended for good (solved or failed), and the runs still to come: in each
    chain, a run with no final record waits, and so does the rest of its chain, while the runs
    after one that failed never run."""
    ended: list[tuple[runner.Job, runner.Record]] = []
    waiting: list[str] = []
    for chain in chains():
        for job in chain:
            record = runner.final_record(root / job.case)
            if record is None:
                waiting.append(job.case)
                break
            ended.append((job, record))
            if record["returncode"] != 0:
                break
    return ended, waiting


def collect(root: Path, target: Path = HERE, caps: Mapping[str, int] = CAPS) -> None:
    """Copy what is committed of the runs into ``target`` once every chain has ended: each run
    solved or failed for good, or never run because a run before it in its chain failed. Nothing
    is copied unless every ended run names one commit and was set up at ``caps`` from it with no
    tracked file modified, nor where the root and a case's folder in ``target`` (which putting
    that case's copies in place replaces) overlap. A solved run is copied as
    ``runner.collect`` copies one, a failed one as its record, ``case.json`` and logs. The copies
    are made in a folder of their own first and put in place once all are made."""
    if not root.is_dir():
        sys.exit(f"nothing collected: {root} is not a folder")
    try:
        with sole_driver(root):
            ended, waiting = ended_runs(root)
            if waiting:
                sys.exit(
                    f"nothing collected: {len(waiting)} chains have runs still to come "
                    f"({waiting[0]} first)"
                )
            commits = [(stamp(root / job.case) or {}).get("commit") for job, _ in ended]
            wrong = [
                job.case
                for job, _ in ended
                if not agrees(stamp(root / job.case), inputs(job, caps) | {"modified": False})
            ]
            if wrong or not all(isinstance(c, str) for c in commits) or len(set(commits)) != 1:
                sys.exit(
                    "nothing collected: the runs must be set up at the study's caps from one "
                    f"commit with no file modified ({', '.join(wrong[:3]) or 'not one commit'})"
                )
            runs = root.resolve()
            for name in CASES:
                copies = (target / name).resolve()
                if copies == runs or copies in runs.parents or runs in copies.parents:
                    sys.exit(f"nothing collected: the runs in {runs} and {copies} overlap")
            target.mkdir(parents=True, exist_ok=True)
            staging = Path(tempfile.mkdtemp(prefix=".collect-", dir=target))
            try:
                for job, record in ended:
                    source, copy = root / job.case, staging / job.case
                    if record["returncode"] == 0:
                        runner.collect(source, copy)
                    else:
                        copy.mkdir(parents=True)
                        for path in [source / "run.json", *sorted(source.glob("log.*"))]:
                            shutil.copy2(path, copy / path.name)
                    shutil.copy2(source / "case.json", copy / "case.json")
                for name in CASES:
                    if (target / name).exists():
                        shutil.rmtree(target / name)
                    if (staging / name).exists():
                        (staging / name).rename(target / name)
            finally:
                shutil.rmtree(staging, ignore_errors=True)
    except DriverBusy as error:
        sys.exit(f"nothing collected: {error}")
    failed = sum(record["returncode"] != 0 for _, record in ended)
    print(f"collected {len(ended)} runs ({failed} failed) of {len(jobs())} into {target}")


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog=f"python {Path(__file__).name}")
    commands = parser.add_subparsers(dest="command", required=True)
    queue = commands.add_parser("run", help="run the study, or go on with a stopped run")
    queue.add_argument("--root", type=Path, default=BUILD, help="where the runs are written")
    queue.add_argument("--iterations", type=int, help="one cap for every run (a smoke run)")
    collected = commands.add_parser("collect", help="copy the committed subset of the runs here")
    collected.add_argument("--root", type=Path, default=BUILD, help="where the runs are")
    args = parser.parse_args(argv)
    root: Path = args.root.resolve()
    if args.command == "collect":
        collect(root)
        return
    caps = dict(CAPS)
    if args.iterations is not None:
        caps = {name: int(args.iterations) for name in CAPS}
    root.mkdir(parents=True, exist_ok=True)
    # To the unit's journal, and to a file beside the runs.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(root / "queue.log")],
    )
    try:
        run(root, caps, smoke=args.iterations is not None)
    except Exception:
        logging.exception("the driver failed")
        raise


if __name__ == "__main__":
    main(sys.argv[1:])
