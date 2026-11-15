"""The dataset: 790 cases, each solved on the three levels of the mesh family (README.md).

    uv run --group design python studies/dataset/generate.py design
    uv run python studies/dataset/generate.py run [case ...] [--root DIR] [--workers N]
                                                  [--iterations N]

``design`` writes ``design.csv``, or checks that the one there is the same draw; it never writes
over it. The design table is the dataset's definition: everything downstream reads it, so scipy,
which draws it, is needed for nothing else.

``run`` runs the cases in the run order (``RUN_ORDER``), or only those named, ``--workers`` at a
time (12), in ``--root`` (``build/`` here) with the container engine in ``$ENGINE`` (podman).
Started again, it goes on where it stopped (``runner.run_queue``). ``--iterations`` gives every
level one cap instead of the timing study's, for a smoke run; a root holds levels of one set of
caps only, so a smoke run needs a ``--root`` of its own. Progress goes to stdout and to
``queue.log`` in the root.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, NamedTuple

from foam_surrogate import case, polymesh, runner
from foam_surrogate.cgrid import LEVELS, GridFamily, generate
from foam_surrogate.geometry import Naca4, Naca5, Section

HERE = Path(__file__).resolve().parent
DESIGN = HERE / "design.csv"
BUILD = HERE / "build"
FAMILY = GridFamily()

#: The timing study's caps and runs at once (studies/timing/README.md): every level runs to its
#: cap and is judged afterwards; 12 runs at once finish the most cases an hour.
ITERATIONS = {"coarse": 4000, "medium": 3000, "fine": 3000}
WORKERS = 12

#: The in-distribution design space (the plan's Data generator): maximum camber and its position
#: and thickness in chords, the angle of attack in degrees, the Reynolds number.
SPACE = {
    "m": (0.0, 0.06),
    "p": (0.2, 0.6),
    "t": (0.08, 0.18),
    "alpha_deg": (-4.0, 10.0),
    "reynolds": (2.0e6, 6.0e6),
}


class Draw(NamedTuple):
    """A set of the design: its size, the seed of its scrambled Sobol sequence, the section
    family and the range of each input drawn."""

    size: int
    seed: int
    family: str
    space: dict[str, tuple[float, float]]


#: The sets, each its own draw (the plan's Week 2). Each out-of-distribution set takes one thing
#: out of range and keeps every other input inside it: the thickness, the angle of attack, or
#: the section family (the NACA 230 mean line, fixed by the designation, so no camber inputs).
SETS = {
    "train": Draw(500, 1, "4-digit", SPACE),
    "validation": Draw(50, 2, "4-digit", SPACE),
    "test": Draw(150, 3, "4-digit", SPACE),
    "thick": Draw(30, 4, "4-digit", SPACE | {"t": (0.18, 0.24)}),
    "high-alpha": Draw(30, 5, "4-digit", SPACE | {"alpha_deg": (10.0, 14.0)}),
    "230xx": Draw(30, 6, "230xx", {k: SPACE[k] for k in ("t", "alpha_deg", "reynolds")}),
}

COLUMNS = ("name", "set", "seed", "family", "m", "p", "t", "alpha_deg", "reynolds")

#: The order the sets run in (README.md): the out-of-distribution, test and validation cases
#: before the training cases (decided 13 Nov), the two sets no timing run has tried first, so that
#: trouble with them shows early. The 230xx set, which had no section class when the run started,
#: runs ahead of the training cases. The training cases run last, in sequence order, so that
#: wherever they stop the ones run fill the space.
RUN_ORDER = ("thick", "high-alpha", "test", "validation", "230xx", "train")


class Case(NamedTuple):
    """One case of the design table."""

    name: str
    set: str
    seed: int
    family: str
    m: float | None
    p: float | None
    t: float
    alpha_deg: float
    reynolds: float


def design() -> list[Case]:
    """Draw every set: its own scrambled Sobol sequence, scaled to its inputs, in sequence order."""
    from scipy.stats import qmc

    rows: list[Case] = []
    for name, draw in SETS.items():
        lows, highs = zip(*draw.space.values(), strict=True)
        # The first `size` points of a sequence drawn to the next power of two: the same points
        # as random(size), without scipy's warning that a prefix is not balanced.
        sobol = qmc.Sobol(d=len(draw.space), scramble=True, rng=draw.seed)
        units = sobol.random_base2(math.ceil(math.log2(draw.size)))[: draw.size]
        for k, point in enumerate(qmc.scale(units, lows, highs), start=1):
            values = dict(zip(draw.space, (float(v) for v in point), strict=True))
            rows.append(
                Case(
                    name=f"{name}-{k:03d}",
                    set=name,
                    seed=draw.seed,
                    family=draw.family,
                    m=values.get("m"),
                    p=values.get("p"),
                    t=values["t"],
                    alpha_deg=values["alpha_deg"],
                    reynolds=values["reynolds"],
                )
            )
    return rows


def _cell(value: object) -> str:
    return "" if value is None else repr(value) if isinstance(value, float) else str(value)


def table(rows: list[Case]) -> str:
    """The design as CSV text: floats written exactly (shortest round-trip form)."""
    lines = [",".join(COLUMNS)]
    lines += [",".join(_cell(getattr(row, column)) for column in COLUMNS) for row in rows]
    return "\n".join(lines) + "\n"


def read_design(path: Path = DESIGN) -> list[Case]:
    """The committed design table, in its order."""

    def number(text: str) -> float | None:
        return None if text == "" else float(text)

    rows: list[Case] = []
    with path.open(newline="") as f:
        for raw in csv.DictReader(f):
            rows.append(
                Case(
                    name=raw["name"],
                    set=raw["set"],
                    seed=int(raw["seed"]),
                    family=raw["family"],
                    m=number(raw["m"]),
                    p=number(raw["p"]),
                    t=float(raw["t"]),
                    alpha_deg=float(raw["alpha_deg"]),
                    reynolds=float(raw["reynolds"]),
                )
            )
    return rows


def section(row: Case) -> Section:
    """The section of a case: the 230 series for the 230xx set, else a 4-digit section."""
    if row.family == "230xx":
        return Naca5(row.t)
    if row.m is None or row.p is None:
        raise ValueError(f"{row.name}: a {row.family} section needs its camber and position")
    return Naca4(row.m, row.p, row.t)


def setup(row: Case, level: str, folder: Path, iterations: int, version: dict[str, Any]) -> None:
    """Write one level of a case into ``folder``: its grid, the case files, and ``case.json``,
    the row with the level, its cap and the version of the code that set it up."""
    grid = generate(section(row), FAMILY, LEVELS[level])
    polymesh.write(polymesh.build(grid), folder)
    case.write(folder, case.Flow(row.reynolds, row.alpha_deg, iterations=iterations))
    inputs = {**row._asdict(), "level": level, "iterations": iterations, **version}
    (folder / "case.json").write_text(json.dumps(inputs, indent=2) + "\n")


def run_order(rows: list[Case]) -> list[Case]:
    """The cases that run, set by set in ``RUN_ORDER``, each set in its table order."""
    return [row for name in RUN_ORDER for row in rows if row.set == name]


def chains(rows: list[Case]) -> list[list[runner.Job]]:
    """One chain per case: coarse, medium and fine, each level starting from the one below."""
    out: list[list[runner.Job]] = []
    for row in rows:
        chain: list[runner.Job] = []
        previous: str | None = None
        for level in LEVELS:
            chain.append(runner.Job(f"{row.name}/{level}", start_from=previous))
            previous = f"{row.name}/{level}"
        out.append(chain)
    return out


def mismatched_levels(root: Path, rows: dict[str, Case], iterations: dict[str, int]) -> list[str]:
    """The levels under ``root`` that were set up with other inputs or caps than these.

    The queue keeps a level that has finished, so a root must hold levels of one set-up only. The
    version of the code that set a level up does not count: the queue goes on after a change.
    """
    found: list[str] = []
    for path in sorted(root.glob("*/*/case.json")):
        try:
            written = json.loads(path.read_text())
        except (OSError, ValueError):
            continue  # cut short as it was written: that level never ran, and is set up again
        name, level = path.parent.parent.name, path.parent.name
        row = rows.get(name)
        expected = None if row is None else {**row._asdict(), "level": level}
        if expected is None or level not in iterations:
            found.append(f"{name}/{level}")
            continue
        expected["iterations"] = iterations[level]
        if {key: written.get(key) for key in expected} != expected:
            found.append(f"{name}/{level}")
    return found


def code_version() -> dict[str, Any]:
    """The commit the queue runs from, and whether tracked files differ from it."""
    repo = HERE.parent.parent

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=repo, capture_output=True, text=True, check=True
        ).stdout.strip()

    return {
        "commit": git("rev-parse", "HEAD"),
        "modified": bool(git("status", "--porcelain", "--untracked-files=no")),
    }


def run(names: list[str], root: Path, iterations: dict[str, int], workers: int) -> None:
    """Run the named cases, or every case that runs, in the run order, ``workers`` at once."""
    rows = {row.name: row for row in read_design()}
    order = run_order(list(rows.values()))
    if names:
        unknown = sorted(set(names) - {row.name for row in order})
        if unknown:
            sys.exit(f"not in the run order: {', '.join(unknown)}")
        order = [row for row in order if row.name in names]
    mismatched = mismatched_levels(root, rows, iterations)
    if mismatched:
        logging.error(
            "not started: %s holds %d levels set up with other inputs or caps (%s%s): give this "
            "run a --root of its own",
            root,
            len(mismatched),
            ", ".join(mismatched[:3]),
            ", ..." if len(mismatched) > 3 else "",
        )
        sys.exit(1)
    version = code_version()

    def prepare(job: runner.Job) -> None:
        name, level = job.case.split("/")
        setup(rows[name], level, root / job.case, iterations[level], version)

    engine = os.environ.get("ENGINE", "podman")
    logging.info(
        "%d cases, %d at once, in %s, at commit %s%s",
        len(order),
        workers,
        root,
        version["commit"][:7],
        " with modified files" if version["modified"] else "",
    )
    try:
        records = runner.run_queue(root, chains(order), prepare, workers, engine)
    except RuntimeError as error:  # another queue is running on the root
        logging.error("not started: %s", error)
        sys.exit(1)
    solved = sum(record["returncode"] == 0 for record in records)
    logging.info("queue ended: %d levels solved of %d", solved, len(order) * len(LEVELS))


def write_design(path: Path = DESIGN) -> None:
    """Write the design table, or check the one there: a table is never drawn over, because
    the test set is fixed from the commit that holds it."""
    text = table(design())
    if not path.exists():
        path.write_text(text)
        print(f"wrote {path}")
    elif path.read_text() == text:
        print(f"{path}: the same draw")
    else:
        raise ValueError(f"{path} differs from this draw; the committed table stays")


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog=f"python {Path(__file__).name}")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("design", help="write design.csv, or check that it is this draw")
    queue = commands.add_parser("run", help="run the cases in the run order (all, or those named)")
    queue.add_argument("names", nargs="*", help="case names, e.g. test-001")
    queue.add_argument("--root", type=Path, default=BUILD, help="where the cases are written")
    queue.add_argument("--iterations", type=int, help="one cap for every level (a smoke run)")
    queue.add_argument("--workers", type=int, default=WORKERS, help="runs at once")
    args = parser.parse_args(argv)
    if args.command == "design":
        write_design()
    else:
        caps = dict(ITERATIONS)
        if args.iterations is not None:
            caps = {level: int(args.iterations) for level in LEVELS}
        root: Path = args.root.resolve()
        root.mkdir(parents=True, exist_ok=True)
        # To the unit's journal, and to a file beside the cases: this laptop's journal is kept
        # in memory only, so it neither survives a reboot nor holds days of messages.
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(message)s",
            handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(root / "queue.log")],
        )
        try:
            run(args.names, root, caps, args.workers)
        except Exception:
            logging.exception("the driver failed")
            raise


if __name__ == "__main__":
    main(sys.argv[1:])
