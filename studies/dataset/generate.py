"""The dataset: 790 cases, each solved on the three levels of the mesh family (README.md).

    uv run --group design python studies/dataset/generate.py design
    uv run python studies/dataset/generate.py run [case ...] [--root DIR] [--workers N]
                                                  [--iterations N] [--run-on LEVELS]
    uv run python studies/dataset/generate.py manifest [--root DIR]

``design`` writes ``design.csv``, or checks that the one there is the same draw; it never writes
over it. The design table is the dataset's definition: everything downstream reads it, so scipy,
which draws it, is needed for nothing else.

``run`` runs the cases in the run order (``RUN_ORDER``), or only those named, ``--workers`` at a
time (12), in ``--root`` (``build/`` here) with the container engine in ``$ENGINE`` (podman).
Started again, it goes on where it stopped (``runner.run_queue``). ``--iterations`` gives every
level one cap instead of the timing study's, for a smoke run; a root holds levels of one set of
caps only, so a smoke run needs a ``--root`` of its own. Progress goes to stdout and to
``queue.log`` in the root.

Once every case's chain has ended, ``run`` applies the stop rule (``foam_surrogate.assess``)
to the solved cases: it assesses each at its caps, runs on to twice their caps the check cases'
levels and the missed levels of ``--run-on`` (coarse and medium by default), each in a copy
beside the level, and assesses again at the levels of record, writing ``manifest.csv`` and
``summary.json`` in the root. ``manifest`` does the last step alone and writes the two files
here, where they are committed.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import threading
from collections import Counter
from collections.abc import Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple

from foam_surrogate import assess, case, extract, polymesh, runner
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
#: The stop rule (``foam_surrogate.assess``, README.md): a level that misses it runs on, once,
#: to this many times its cap, in a copy beside it (``<case>/runon/<level>``), so the level at
#: its cap stays as it was.
RUN_ON_FACTOR = 2
RUN_ON_FOLDER = "runon"
#: The levels whose misses run on unless ``--run-on`` says otherwise: the fine misses wait for
#: what the stop-rule check shows (decided 27 Nov, README.md).
RUN_ON_LEVELS = ("coarse", "medium")
#: The stop-rule check: this many cases nearest zero lift, where the NACA 0012's drag crept, run
#: on every level, whatever the rule found.
CHECK_COUNT = 10
#: foam-verify's description of a case's grid study: at the levels of record (each level's
#: run-on copy once it ran on, else the level), and at the caps (the levels themselves).
STUDY, AT_CAPS = "study.toml", "study-caps.toml"

Json = dict[str, Any]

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


class Driver(NamedTuple):
    """What the queues of one run share: where the cases are, their rows by name, each level's
    cap, the code version the levels are stamped with, the runs at once, the container engine
    and the stop signal."""

    root: Path
    rows: Mapping[str, Case]
    caps: Mapping[str, int]
    version: dict[str, Any]
    workers: int
    engine: str
    stop: threading.Event


class DriverBusy(RuntimeError):
    """Another driver holds the root."""


@contextmanager
def sole_driver(root: Path) -> Generator[None]:
    """Hold ``root`` for one driver, through its solves, assessments and run-ons: a second one
    refuses before it touches anything. The lock goes with the process."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".driver.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise DriverBusy(f"another driver is running on {root}") from None
        yield


def run(
    names: list[str], root: Path, iterations: dict[str, int], workers: int, run_on: Sequence[str]
) -> None:
    """Run the named cases, or every case that runs, in the run order, ``workers`` at once; then
    apply the stop rule (``apply_stop_rule``), running on the missed levels of ``run_on``. A stop
    signal ends the run where it is: nothing after it starts."""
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
    driver = Driver(
        root,
        rows,
        iterations,
        code_version(),
        workers,
        os.environ.get("ENGINE", "podman"),
        threading.Event(),
    )

    def prepare(job: runner.Job) -> None:
        name, level = job.case.split("/")
        setup(rows[name], level, root / job.case, iterations[level], driver.version)

    try:
        with sole_driver(root):
            logging.info(
                "%d cases, %d at once, in %s, at commit %s%s",
                len(order),
                workers,
                root,
                driver.version["commit"][:7],
                " with modified files" if driver.version["modified"] else "",
            )
            records = runner.run_queue(
                root, chains(order), prepare, workers, driver.engine, stop=driver.stop
            )
            count = sum(record["returncode"] == 0 for record in records)
            logging.info("queue ended: %d levels solved of %d", count, len(order) * len(LEVELS))
            if not driver.stop.is_set():
                apply_stop_rule(driver, order, run_on)
    except DriverBusy as error:
        logging.error("not started: %s", error)
        sys.exit(1)


def tally(verdicts: Iterable[str]) -> dict[str, int]:
    """How many times each verdict comes, by verdict."""
    return dict(sorted(Counter(verdicts).items()))


def check_cases(lift: Mapping[str, float], n: int = CHECK_COUNT) -> list[str]:
    """The ``n`` cases nearest zero lift, nearest first, from each case's lift on the fine
    level at its cap; ties go by name."""
    return sorted(lift, key=lambda name: (abs(lift[name]), name))[:n]


def fine_lift(root: Path, name: str) -> float:
    """A case's lift on the fine level at its cap: the last of its history."""
    history = extract.force_coefficients(root / name / "fine")
    return float(history[-1, assess.QUANTITIES["Cl"][0]])


def check_set(root: Path) -> list[str]:
    """The stop-rule check cases: of every solved case under ``root``, those nearest zero lift.
    The run-ons and the manifest both take them from here, so the two always agree."""
    names = [row.name for row in read_design() if solved(root, row.name)]
    return check_cases({name: fine_lift(root, name) for name in names})


def run_on_plan(
    order: Sequence[Case],
    missed: Mapping[str, Sequence[str]],
    check: Sequence[str],
    levels: Sequence[str],
) -> list[str]:
    """The levels to run on, as ``<case>/<level>``, in the order they run.

    The check cases' three levels come first, nearest zero lift first. Then the missed levels of
    ``levels``, one level at a time from the coarse (the cheapest) and in the run order within
    a level, so a run stopped part-way has the cheapest run-ons done.
    """
    plan = [f"{name}/{level}" for name in check for level in LEVELS]
    planned = set(plan)
    for level in LEVELS:
        if level not in levels:
            continue
        for row in order:
            entry = f"{row.name}/{level}"
            if level in missed.get(row.name, ()) and entry not in planned:
                plan.append(entry)
                planned.add(entry)
    return plan


def setup_run_on(row: Case, level: str, root: Path, cap: int, version: dict[str, Any]) -> None:
    """Copy a solved level to its run-on folder, to run on from its last iteration to
    ``RUN_ON_FACTOR`` times its cap. The copy's ``case.json`` keeps the level's own and adds the
    run-on's."""
    level_folder = root / row.name / level
    copy = root / row.name / RUN_ON_FOLDER / level
    shutil.copytree(level_folder, copy)
    flow = case.Flow(row.reynolds, row.alpha_deg, iterations=RUN_ON_FACTOR * cap)
    (copy / "system" / "controlDict").write_text(case.control_dict(flow))
    inputs = json.loads((level_folder / "case.json").read_text())
    inputs["run_on"] = {"iterations": RUN_ON_FACTOR * cap, **version}
    (copy / "case.json").write_text(json.dumps(inputs, indent=2) + "\n")


def run_on_record(copy: Path) -> runner.Record | None:
    """The record of a run-on that ended with a result (solved, or failed for good), else None.
    Until it ends, a copy holds the level's own record, copied with it, which has no segments."""
    record = runner.final_record(copy)
    return record if record is not None and "segments" in record else None


def level_paths(folder: Path) -> dict[str, str]:
    """Each level of a case at its folder of record, relative to the case: its run-on copy once
    that ran on to the end, else the level at its cap."""
    paths: dict[str, str] = {}
    for level in LEVELS:
        record = run_on_record(folder / RUN_ON_FOLDER / level)
        solved_on = record is not None and record["returncode"] == 0
        paths[level] = f"{RUN_ON_FOLDER}/{level}" if solved_on else level
    return paths


def failed_run_ons(folder: Path) -> list[str]:
    """The levels of a case whose run-on ended without a solution; they stay at their caps."""
    records = {level: run_on_record(folder / RUN_ON_FOLDER / level) for level in LEVELS}
    return [level for level, record in records.items() if record and record["returncode"] != 0]


def run_levels_on(driver: Driver, plan: Sequence[str]) -> list[runner.Record]:
    """Run the planned levels on (``run_on_plan``) as one queue.

    A copy holding no ended run-on (set up but never solved, or stopped part-way) is deleted
    first, so the queue sets it up again; one that ended is kept. The caller holds the root
    (``sole_driver``).
    """
    entries = [entry.split("/") for entry in plan]
    for name, level in entries:
        copy = driver.root / name / RUN_ON_FOLDER / level
        if copy.exists() and run_on_record(copy) is None:
            shutil.rmtree(copy)

    def prepare(job: runner.Job) -> None:
        name, _, level = job.case.split("/")
        setup_run_on(driver.rows[name], level, driver.root, driver.caps[level], driver.version)

    chains = [
        [runner.Job(f"{name}/{RUN_ON_FOLDER}/{level}", resume=True)] for name, level in entries
    ]
    return runner.run_queue(
        driver.root, chains, prepare, driver.workers, driver.engine, stop=driver.stop
    )


def solved(root: Path, name: str) -> bool:
    """Whether each of a case's three levels was solved at its cap."""
    records = [runner.final_record(root / name / level) for level in LEVELS]
    return all(record is not None and record["returncode"] == 0 for record in records)


def unended(root: Path, order: Sequence[Case]) -> list[str]:
    """The cases of ``order`` whose chain has not ended: a level has no result yet (never run, or
    stopped part-way) and no level before it failed for good."""
    out: list[str] = []
    for row in order:
        for level in LEVELS:
            record = runner.final_record(root / row.name / level)
            if record is None:
                out.append(row.name)
                break
            if record["returncode"] != 0:
                break  # the chain ended at this level's failure
    return out


def assess_case(root: Path, name: str, paths: Mapping[str, str], study: str = STUDY) -> Json:
    """foam-verify's grid study of a case and the stop rule, with its levels at ``paths``."""
    (root / name / study).write_text(assess.study_toml(f"dataset-{name}", paths=paths))
    return assess.assess(root / name / study)


def manifest_row(
    row: Case,
    assessment: Json,
    paths: Mapping[str, str],
    records: Mapping[str, Json],
    inputs: Mapping[str, Json],
    check: bool,
    failed: Sequence[str] = (),
) -> dict[str, Any]:
    """One case's row of the manifest: its inputs, which levels ran on (and whose run-on failed),
    each level's iterations and solver seconds, each quantity's values, grid study and verdicts,
    the rule's numbers, and where it ran. ``records`` and ``inputs`` are each level's
    ``run.json`` and ``case.json`` at its folder of record."""
    out: dict[str, Any] = {**row._asdict()}
    out["check"] = check
    out["ran_on"] = " ".join(level for level in LEVELS if paths[level] != level)
    out["run_on_failed"] = " ".join(failed)
    for level in LEVELS:
        out[f"{level}_iterations"] = assessment["levels"][level]["iterations"]
        out[f"{level}_solver_seconds"] = assessment["levels"][level]["solver_seconds"]
    for quantity, qoi in assessment["qoi"].items():
        for level in LEVELS:
            out[f"{quantity}_{level}"] = qoi["values"][level]
        out[f"{quantity}_phi_ext"] = qoi["phi_ext"]
        out[f"{quantity}_u_num"] = qoi["u_num"]
        out[f"{quantity}_observed_order"] = qoi["observed_order"]
        out[f"{quantity}_verdict"] = qoi["verdict"]
        out[f"{quantity}_rule"] = qoi["rule"]
    for quantity in assess.JUDGED:
        for level in LEVELS:
            ratios = assessment["qoi"][quantity]["levels"][level]
            out[f"{quantity}_{level}_u_it_ratio"] = ratios["u_it_ratio"]
            out[f"{quantity}_{level}_tail_ratio"] = ratios["tail_ratio"]
    out["flagged"] = any(assessment["qoi"][q]["rule"] != "pass" for q in assess.JUDGED)
    out["core_seconds"] = sum(assessment["levels"][level]["solver_seconds"] for level in LEVELS)
    commits = {inputs[level]["commit"] for level in LEVELS}
    commits |= {inputs[level]["run_on"]["commit"] for level in LEVELS if "run_on" in inputs[level]}
    out["commit"] = " ".join(sorted(commits))
    out["modified"] = any(
        inputs[level]["modified"] or inputs[level].get("run_on", {}).get("modified", False)
        for level in LEVELS
    )
    out["cpu"] = " | ".join(sorted({records[level]["cpu"] for level in LEVELS}))
    out["image"] = " ".join(sorted({records[level]["image"] for level in LEVELS}))
    return out


def summary(rows: Sequence[Mapping[str, Any]]) -> Json:
    """The counts of the manifest: the rule's verdicts on each judged quantity, the flagged cases
    in all and by set, the levels run on and those whose run-on failed, and the check cases."""
    sets: dict[str, dict[str, int]] = {}
    for row in rows:
        counts = sets.setdefault(row["set"], {"cases": 0, "flagged": 0})
        counts["cases"] += 1
        counts["flagged"] += int(row["flagged"])

    def levels(column: str) -> dict[str, int]:
        return {level: sum(level in row[column].split() for row in rows) for level in LEVELS}

    return {
        "cases": len(rows),
        "flagged": sum(int(row["flagged"]) for row in rows),
        "rule": {q: tally(row[f"{q}_rule"] for row in rows) for q in assess.JUDGED},
        "sets": dict(sorted(sets.items())),
        "ran_on": levels("ran_on"),
        "run_on_failed": levels("run_on_failed"),
        "check": [row["name"] for row in rows if row["check"]],
    }


def write_manifest(root: Path, target: Path) -> Json:
    """Assess every solved case at its levels of record and write ``manifest.csv`` (in the design
    table's order) and ``summary.json`` into ``target``; return the summary. A root with no
    solved case is refused before anything is written."""
    rows = [row for row in read_design() if solved(root, row.name)]
    if not rows:
        raise ValueError(f"no solved case in {root}: nothing written")
    check = set(check_set(root))
    out: list[dict[str, Any]] = []
    for row in rows:
        folder = root / row.name
        paths = level_paths(folder)
        records = {
            level: json.loads((folder / p / "run.json").read_text()) for level, p in paths.items()
        }
        inputs = {
            level: json.loads((folder / p / "case.json").read_text()) for level, p in paths.items()
        }
        assessment = assess_case(root, row.name, paths)
        failed = failed_run_ons(folder)
        out.append(manifest_row(row, assessment, paths, records, inputs, row.name in check, failed))
    with (target / "manifest.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)
    counts = summary(out)
    (target / "summary.json").write_text(json.dumps(counts, indent=2) + "\n")
    return counts


def apply_stop_rule(driver: Driver, order: Sequence[Case], levels: Sequence[str]) -> None:
    """The stop rule on the solved cases of ``order``, once every case's chain has ended: assess
    each at its caps, run the check cases and the missed levels of ``levels`` on, then assess
    again at the levels of record and write the manifest beside the cases."""
    root = driver.root
    waiting = unended(root, order)
    if waiting:
        logging.warning(
            "the stop rule waits: %d cases have a level with no result yet (%s%s)",
            len(waiting),
            ", ".join(waiting[:3]),
            ", ..." if len(waiting) > 3 else "",
        )
        return
    done = [row for row in order if solved(root, row.name)]
    if len(done) < len(order):
        logging.warning("%d cases failed for good and are not assessed", len(order) - len(done))
    if not done:
        return
    at_caps = {row.name: assess_case(root, row.name, {}, AT_CAPS) for row in done}
    missed = {name: assess.missed_levels(found) for name, found in at_caps.items()}
    check = [name for name in check_set(root) if name in at_caps]
    plan = run_on_plan(done, missed, check, levels)
    logging.info(
        "stop rule at the caps, %d cases: %s; missed levels %s; %d levels to run on to %d times "
        "their caps: the %d check cases' and the missed %s levels",
        len(done),
        {q: tally(found["qoi"][q]["rule"] for found in at_caps.values()) for q in assess.JUDGED},
        {level: sum(level in m for m in missed.values()) for level in LEVELS},
        len(plan),
        RUN_ON_FACTOR,
        len(check),
        "/".join(levels) or "no",
    )
    records = run_levels_on(driver, plan)
    ran_on = sum(record["returncode"] == 0 and "segments" in record for record in records)
    logging.info("run-ons ended: %d levels run on of %d", ran_on, len(plan))
    if driver.stop.is_set():
        return
    counts = write_manifest(root, root)
    logging.info(
        "stop rule at the levels of record, %d cases: %s; %d flagged; manifest.csv in %s",
        counts["cases"],
        counts["rule"],
        counts["flagged"],
        root,
    )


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
    queue.add_argument(
        "--run-on",
        default=",".join(RUN_ON_LEVELS),
        help="the levels whose misses run on, comma-separated (default: coarse,medium, decided "
        "27 Nov; the check cases run on every level)",
    )
    manifest = commands.add_parser(
        "manifest", help="assess the solved cases; write manifest.csv and summary.json here"
    )
    manifest.add_argument("--root", type=Path, default=BUILD, help="where the cases are")
    args = parser.parse_args(argv)
    if args.command == "design":
        write_design()
    elif args.command == "manifest":
        try:
            counts = write_manifest(args.root.resolve(), HERE)
        except ValueError as error:
            sys.exit(str(error))
        print(json.dumps({key: counts[key] for key in ("cases", "flagged", "rule")}))
    else:
        run_on = tuple(level for level in args.run_on.split(",") if level)
        if not set(run_on) <= set(LEVELS):
            parser.error(f"--run-on takes levels of {', '.join(LEVELS)}, not {args.run_on}")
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
            run(args.names, root, caps, args.workers, run_on)
        except Exception:
            logging.exception("the driver failed")
            raise


if __name__ == "__main__":
    main(sys.argv[1:])
