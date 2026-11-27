"""The dataset: 790 cases, each solved on the three levels of the mesh family (README.md).

    uv run --group design python studies/dataset/generate.py design
    uv run python studies/dataset/generate.py run [case ...] [--root DIR] [--workers N]
                                                  [--iterations N] [--run-on LEVELS]
    uv run python studies/dataset/generate.py manifest [--root DIR]
    uv run python studies/dataset/generate.py summary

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
beside the level. A level that passed at its cap can miss once another level of its case has run
on and moved U_num: further passes run on, one level of a case a pass, the coarsest level of
``--run-on`` that misses at the levels of record and has not run on, until none is left; a pass
starts only once every run-on before it has ended for good. Then it writes ``manifest.csv`` and
``summary.json``, at the levels of record, in the root.

``manifest`` assesses a root holding every designed case (``build/``), at the caps and at the
levels of record, and writes here, where they are committed: the two manifests
(``manifest-caps.csv``, ``manifest.csv``), their counts (``summary-caps.json``,
``summary.json``) and the counts' text (``summary.md``, and the same between the README's
markers). ``summary`` writes the text again from the committed manifests alone.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import importlib.metadata
import io
import itertools
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import threading
from collections import Counter
from collections.abc import Collection, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple

import foam_verify

from foam_surrogate import assess, case, extract, polymesh, runner
from foam_surrogate.cgrid import LEVELS, GridFamily, generate
from foam_surrogate.geometry import Naca4, Naca5, Section
from foam_surrogate.readme import readme_block, with_block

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
    signal ends the run where it is: nothing after it starts. The exit status is 1 if the stop rule
    waits on a level or a run-on that ended without a result, so that a service shows it."""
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
            finished = driver.stop.is_set() or apply_stop_rule(driver, order, run_on)
    except DriverBusy as error:
        logging.error("not started: %s", error)
        sys.exit(1)
    if not (finished or driver.stop.is_set()):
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


def further_run_ons(
    order: Sequence[Case], rows: Sequence[Mapping[str, Any]], levels: Sequence[str]
) -> list[str]:
    """The levels to run on in a further pass, as ``<case>/<level>``, in the order they run: of
    each case (its manifest row at the levels of record), the coarsest level of ``levels`` that
    misses and has not run on, solved or failed (``left_on``).

    A level that passed at its cap can miss once another level of its case has run on and moved
    U_num. Taking one level of a case a pass, and assessing the case again before the next,
    makes the run-ons the same whether or not a run is stopped part-way; a level runs on once,
    so the passes end.
    """
    left: dict[str, list[str]] = {}
    for row in rows:
        level = next((lv for lv in LEVELS if lv in levels and left_on(row, lv)), None)
        if level is not None:
            left[row["name"]] = [level]
    return run_on_plan(order, left, [], levels)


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


def run_on_ended(root: Path, entry: str) -> bool:
    """Whether the run-on ``<case>/<level>`` ended for good, solved or failed."""
    name, level = entry.split("/")
    return run_on_record(root / name / RUN_ON_FOLDER / level) is not None


def waits(root: Path, entries: Sequence[str]) -> bool:
    """Whether a run-on of ``entries`` ended without a result (killed, an engine error), logging
    those: then the stop rule waits, and the next start runs them again before it plans anything
    after them."""
    left = [entry for entry in entries if not run_on_ended(root, entry)]
    if left:
        logging.warning(
            "the stop rule waits: %d run-ons ended without a result (%s%s); see queue.log in %s "
            "for the cause, then start again",
            len(left),
            ", ".join(left[:3]),
            ", ..." if len(left) > 3 else "",
            root,
        )
    return bool(left)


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
    out["missed"] = " ".join(assess.missed_levels(assessment))
    out["flag_reason"] = assess.flag_reason(assessment)
    # math.fsum, not sum: Python 3.12's sum() compensates float rounding and 3.11's does not
    out["core_seconds"] = math.fsum(assessment["levels"][lv]["solver_seconds"] for lv in LEVELS)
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


def left_on(row: Mapping[str, Any], level: str) -> bool:
    """Whether ``level`` misses in ``row`` with its run-on still to come: it has not run on, nor
    failed to (a level runs on once)."""
    done = f"{row['ran_on']} {row['run_on_failed']}".split()
    return level in row["missed"].split() and level not in done


def summary(rows: Sequence[Mapping[str, Any]]) -> Json:
    """The counts of the manifest: the rule's verdicts on each judged quantity, the levels that
    miss, those left to run on and the hours that would take (a run-on costs a level's solver
    seconds again, 12 at once), the flagged cases in all and by set, the levels run on and those
    whose run-on failed, and the check cases."""
    sets: dict[str, dict[str, int]] = {}
    for row in rows:
        counts = sets.setdefault(row["set"], {"cases": 0, "flagged": 0})
        counts["cases"] += 1
        counts["flagged"] += int(row["flagged"])

    def levels(column: str) -> dict[str, int]:
        return {level: sum(level in row[column].split() for row in rows) for level in LEVELS}

    def hours(level: str) -> float:
        left = [row[f"{level}_solver_seconds"] for row in rows if left_on(row, level)]
        return math.fsum(left) / WORKERS / 3600  # the same on every Python, as core_seconds

    return {
        "cases": len(rows),
        "flagged": sum(int(row["flagged"]) for row in rows),
        "rule": {q: tally(row[f"{q}_rule"] for row in rows) for q in assess.JUDGED},
        "missed": levels("missed"),
        "left": {level: sum(left_on(row, level) for row in rows) for level in LEVELS},
        "run_on_hours": {level: hours(level) for level in LEVELS},
        "sets": dict(sorted(sets.items())),
        "ran_on": levels("ran_on"),
        "run_on_failed": levels("run_on_failed"),
        "check": [row["name"] for row in rows if row["check"]],
    }


def assessed_with() -> Json:
    """What the verdicts are worked out with: foam-verify's version and the commit it is installed
    from, and the stop rule's parameters."""
    origin = importlib.metadata.distribution("foam-verify").read_text("direct_url.json")
    vcs = json.loads(origin or "{}").get("vcs_info", {})
    return {
        "foam_verify": foam_verify.__version__,
        "foam_verify_commit": vcs.get("commit_id"),
        "judged": list(assess.JUDGED),
        "tail": assess.TAIL,
        "u_it_limit": assess.U_IT_LIMIT,
        "tail_limit": assess.TAIL_LIMIT,
        "run_on_factor": RUN_ON_FACTOR,
        "check_cases": CHECK_COUNT,
    }


#: The manifest's columns that hold text and those that hold a yes or no; the others hold numbers,
#: blank where there is none.
TEXT = (
    *("name", "set", "family", "ran_on", "run_on_failed", "missed", "flag_reason"),
    *("commit", "cpu", "image"),
)
FLAGS = ("check", "flagged", "modified")


def cell(column: str, text: str) -> Any:
    """A manifest cell as the value ``manifest_row`` gave it."""
    if column in FLAGS:
        return text == "True"
    if column in TEXT or column.endswith(("_verdict", "_rule")):
        return text
    if text == "":
        return None
    return int(text) if column == "seed" or column.endswith("_iterations") else float(text)


def read_manifest(text: str) -> list[Json]:
    """The rows of a manifest's CSV text, each cell as the value ``manifest_row`` gave it."""
    rows = csv.DictReader(io.StringIO(text))
    return [{column: cell(column, value) for column, value in row.items()} for row in rows]


def manifest_csv(rows: Sequence[Mapping[str, Any]]) -> str:
    """The CSV text of a manifest, a row a case in the order given."""
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def manifest_rows(
    root: Path, at_caps: bool = False, names: Collection[str] | None = None
) -> list[Json]:
    """Every solved case of ``root``, or those of ``names``, assessed at its levels of record, in
    the design table's order; with ``at_caps``, each level at its cap instead, the state the run-ons
    started from. A root with no solved case is refused."""
    rows = [
        row
        for row in read_design()
        if (names is None or row.name in names) and solved(root, row.name)
    ]
    if not rows:
        raise ValueError(f"no solved case in {root}: nothing written")
    check = set(check_set(root))
    plain = {level: level for level in LEVELS}
    out: list[Json] = []
    for row in rows:
        folder = root / row.name
        paths = plain if at_caps else level_paths(folder)
        records = {
            level: json.loads((folder / p / "run.json").read_text()) for level, p in paths.items()
        }
        inputs = {
            level: json.loads((folder / p / "case.json").read_text()) for level, p in paths.items()
        }
        assessment = assess_case(root, row.name, paths, AT_CAPS if at_caps else STUDY)
        failed = [] if at_caps else failed_run_ons(folder)
        out.append(manifest_row(row, assessment, paths, records, inputs, row.name in check, failed))
    return out


def write_table(target: Path, rows: Sequence[Mapping[str, Any]], suffix: str = "") -> Json:
    """Write the manifest of ``rows`` into ``target`` as ``manifest{suffix}.csv``, and its counts
    (worked out from the CSV as written) with what they were worked out with as
    ``summary{suffix}.json``; return the counts."""
    text = manifest_csv(rows)
    counts = {**summary(read_manifest(text)), "assessed_with": assessed_with()}
    (target / f"manifest{suffix}.csv").write_text(text)
    (target / f"summary{suffix}.json").write_text(json.dumps(counts, indent=2) + "\n")
    return counts


def write_manifest(root: Path, target: Path, at_caps: bool = False) -> Json:
    """Assess every solved case at its levels of record and write ``manifest.csv`` (in the design
    table's order) and ``summary.json`` into ``target``; return the summary. With ``at_caps``,
    assess each level at its cap instead, into ``manifest-caps.csv`` and ``summary-caps.json``. A
    root with no solved case is refused before anything is written."""
    return write_table(target, manifest_rows(root, at_caps), "-caps" if at_caps else "")


#: The judged quantities by name, for the text.
NAMES = {"Cd": "drag", "Cl": "lift"}


def summary_text(
    caps_rows: Sequence[Mapping[str, Any]],
    rows: Sequence[Mapping[str, Any]],
    sized: Mapping[str, Any],
) -> str:
    """The dataset's counts in Markdown, the README's numbers: from the manifest at the caps and
    the one at the levels of record (as ``read_manifest`` gives them) and the size the timing
    study set (its ``timings.json``)."""
    caps, final = summary(caps_rows), summary(rows)
    at_caps = {row["name"]: row for row in caps_rows}

    def verdicts(counts: Json) -> list[str]:
        lines = ["| Quantity | pass | miss | no U_num |", "|---|---|---|---|"]
        for q in assess.JUDGED:
            n = counts["rule"][q]
            lines.append(
                f"| {q} | {n.get('pass', 0)} | {n.get('miss', 0)} | {n.get('no U_num', 0)} |"
            )
        return lines

    def hours(seconds: float) -> float:
        """Solver seconds as hours at ``WORKERS`` at once, rounded to two decimals: a total is
        written as the sum of its rounded parts, so that it adds up as written."""
        return round(seconds / WORKERS / 3600, 2)

    def no_u_num(row: Mapping[str, Any]) -> bool:
        return any(row[f"{q}_rule"] == "no U_num" for q in assess.JUDGED)

    def split(found: Sequence[Mapping[str, Any]]) -> tuple[int, int]:
        """Of the flagged cases of ``found``, those with no U_num on lift or drag, and how many
        of those also miss on a level."""
        none = [row for row in found if row["flagged"] and no_u_num(row)]
        return len(none), sum(bool(row["missed"]) for row in none)

    # at the caps
    none_caps, also_caps = split(caps_rows)
    run_on = caps["run_on_hours"]
    # the run-ons: each level that ran on, forecast at its solver seconds at the cap
    ran = [(row, level) for row in rows for level in row["ran_on"].split()]

    def cap_seconds(row: Mapping[str, Any], level: str) -> float:
        return at_caps[row["name"]][f"{level}_solver_seconds"]

    def first_pass(row: Mapping[str, Any], level: str) -> bool:
        """Whether a level of a case other than the check cases ran on in the first pass: whether
        it missed at its cap; the others ran on in a further pass."""
        return not row["check"] and level in at_caps[row["name"]]["missed"].split()

    forecast_check = math.fsum(cap_seconds(r, lv) for r, lv in ran if r["check"])
    forecast_rest = math.fsum(cap_seconds(r, lv) for r, lv in ran if first_pass(r, lv))
    further = [(r, lv) for r, lv in ran if not r["check"] and not first_pass(r, lv)]
    forecast_more = math.fsum(cap_seconds(r, lv) for r, lv in further)
    took = math.fsum(r[f"{lv}_solver_seconds"] - cap_seconds(r, lv) for r, lv in ran)
    failed = sum(final["run_on_failed"].values())
    # at the levels of record: what became of each flagged case's missed levels
    flagged_caps = {row["name"] for row in caps_rows if row["flagged"]}
    flagged = {row["name"] for row in rows if row["flagged"]}
    none, also = split(rows)
    kinds = {
        "untouched": "miss on a coarse or medium level that did not run on",
        "after": "still miss on a level that ran on",
        "failed": "miss on a level whose run-on failed",
        "fine": "miss on the fine level alone, which did not run on",
    }

    def kind(row: Mapping[str, Any]) -> str:
        """The first of ``kinds`` that a flagged case with a U_num on lift and drag falls in."""
        missed = row["missed"].split()
        if any(left_on(row, level) for level in ("coarse", "medium")):
            return "untouched"
        if any(level in row["ran_on"].split() for level in missed):
            return "after"
        if any(level in row["run_on_failed"].split() for level in missed):
            return "failed"
        return "fine"  # what is left: the fine level, which did not run on

    judged = [row for row in rows if row["flagged"] and not no_u_num(row)]
    found = Counter(kind(row) for row in judged)
    both = sum(
        kind(row) == "untouched"
        and any(level in row["ran_on"].split() for level in row["missed"].split())
        for row in judged
    )
    first = (
        [f"{found['untouched']} {kinds['untouched']} ({both} of them also {kinds['after']})"]
        if found["untouched"]
        else []
    )
    rest = [f"{found[key]} {kinds[key]}" for key in ("after", "failed", "fine") if found[key]]
    rest_told = " and ".join([", ".join(rest[:-1]), rest[-1]] if len(rest) > 1 else rest)
    told = "; of the rest, ".join([*first, rest_told] if rest else first)
    left = final["left"]
    untouched = [(r, lv) for r in rows for lv in ("coarse", "medium") if left_on(r, lv)]
    # passed at its cap: judged there (lift and drag had a U_num) and not missed
    passed = sum(
        lv not in at_caps[r["name"]]["missed"].split() and not no_u_num(at_caps[r["name"]])
        for r, lv in untouched
    )
    # the levels whose misses ran on, beside the check cases': --run-on's
    others = [lv for lv in LEVELS if any(level == lv and first_pass(r, level) for r, level in ran)]
    lines = [
        "# The dataset's counts",
        "",
        "Written by `generate.py summary` (which `generate.py manifest` runs too) from "
        "`manifest-caps.csv` and `manifest.csv`, with the size from the timing study's "
        "`timings.json`.",
        "",
        "## At the caps",
        "",
        "Every level at its cap, before any run-on:",
        "",
        *verdicts(caps),
        "",
        f"{caps['flagged']} of the {caps['cases']} cases are flagged: {none_caps} have no U_num "
        f"on lift or drag ({also_caps} of them also miss on a level), and "
        f"{caps['flagged'] - none_caps} more miss on a level. The levels that miss: "
        + ", ".join(f"{level} {caps['missed'][level]}" for level in LEVELS)
        + ". Running each on to twice its cap costs about its solver seconds again: "
        f"{math.fsum(run_on.values()):.1f} hours at {WORKERS} at once ("
        + ", ".join(f"{level} {run_on[level]:.1f}" for level in LEVELS)
        + ").",
        "",
        "## The run-ons",
        "",
        f"{len(ran)} levels ran on ("
        + ", ".join(f"{level} {final['ran_on'][level]}" for level in LEVELS)
        + f"): every level of the {len(final['check'])} check cases, forecast at "
        f"{hours(forecast_check):.2f} hours, and the {' and '.join(others) or 'no'} levels of "
        f"the others that missed at the caps, {hours(forecast_rest):.2f} hours"
        + (
            f", and {len(further)} more that missed only once another level of "
            f"{'its' if len(further) == 1 else 'their'} case had run on, "
            f"{hours(forecast_more):.2f} hours"
            if further
            else ""
        )
        + f"; {hours(forecast_check) + hours(forecast_rest) + hours(forecast_more):.2f} hours in "
        f"all. They took {hours(took):.2f} hours (their own solver seconds at {WORKERS} at once), "
        f"and {failed or 'none'} failed.",
        "",
        "## At the levels of record",
        "",
        "Each level at its run-on copy once that ran on, else at its cap:",
        "",
        *verdicts(final),
        "",
        f"{final['flagged']} of the {final['cases']} cases are flagged ({caps['flagged']} at the "
        f"caps): {len(flagged_caps - flagged)} cleared and {len(flagged - flagged_caps) or 'none'} "
        f"newly flagged. Of the {final['flagged']}, {none} have no U_num on lift or drag ({also} "
        f"of them also miss on a level). Of the other {final['flagged'] - none}, {told}.",
        "",
        "The levels that miss and have not run on: "
        + ", ".join(
            f"{level} {left[level]} ({final['run_on_hours'][level]:.1f} hours)" for level in LEVELS
        )
        + "."
        + (
            " With the default `--run-on`, the coarse and medium ones are left for the next "
            f"`generate.py run`; {passed} of the {len(untouched)} passed at the caps and missed "
            "once another level of their case had run on and moved U_num."
            if untouched
            else ""
        ),
        "",
        "| Set | Cases | Flagged at the caps | Flagged |",
        "|---|---|---|---|",
        *(
            f"| {name} | {final['sets'][name]['cases']} | {caps['sets'][name]['flagged']} | "
            f"{final['sets'][name]['flagged']} |"
            for name in SETS
            if name in final["sets"]
        ),
        "",
    ]
    lines += check_text(caps_rows, rows)
    case_seconds = math.fsum(row["core_seconds"] for row in caps_rows) / len(caps_rows)
    caps_hours = math.fsum(row["core_seconds"] for row in caps_rows) / 3600
    lines += [
        "## Cost",
        "",
        f"A case cost {case_seconds:,.0f} core-seconds at its caps (the solver seconds of its "
        f"three levels, the mean of the {len(caps_rows)}), against the "
        f"{sized['case_seconds']:,.0f} the dataset was sized on at {sized['concurrency']} at once "
        f"(`timings.json`): {case_seconds / sized['case_seconds'] - 1:.0%} more. In all, "
        f"{caps_hours:,.0f} core-hours at the caps and {took / 3600:,.0f} more for the run-ons.",
        "",
    ]
    return "\n".join(lines)


def check_text(
    caps_rows: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]]
) -> list[str]:
    """The stop-rule check in Markdown: for each check case, lift's and drag's verdicts, how far
    φ_ext moved against U_num at the caps and of record, how U_num changed, and the observed
    orders, at the caps and at the levels of record."""
    at_caps = {row["name"]: row for row in caps_rows}
    check = [row for row in rows if row["check"]]
    complete = [row for row in check if set(row["ran_on"].split()) == set(LEVELS)]

    def change(row: Mapping[str, Any], q: str) -> float | None:
        before, after = at_caps[row["name"]][f"{q}_phi_ext"], row[f"{q}_phi_ext"]
        return None if before is None or after is None else abs(after - before)

    def ratio(top: float | None, bottom: float | None) -> str:
        return "none" if top is None or not bottom else f"{top / bottom:.2f}"

    def rule(row: Mapping[str, Any], q: str) -> str:
        """The rule's verdict, with the grid study's where there is no φ_ext to say why."""
        if row[f"{q}_phi_ext"] is None:
            return f"{row[f'{q}_rule']} ({row[f'{q}_verdict'].replace('_', ' ')})"
        return row[f"{q}_rule"]

    def order(row: Mapping[str, Any], q: str) -> str:
        p = row[f"{q}_observed_order"]
        return "none" if p is None else f"{p:.1f}"

    def most(q: str, of_record: bool) -> tuple[float, str] | None:
        found: list[tuple[float, str]] = []
        for row in complete:
            moved = change(row, q)
            u = (row if of_record else at_caps[row["name"]])[f"{q}_u_num"]
            if moved is not None and u:
                found.append((moved / u, row["name"]))
        return max(found) if found else None

    lines = [
        "## The stop-rule check",
        "",
        f"The {len(check)} cases nearest zero lift, every level run on to twice its cap whatever "
        f"the rule found: {sum(at_caps[row['name']]['flagged'] for row in check)} of them flagged "
        f"at the caps and {sum(row['flagged'] for row in check)} at the levels of record. For "
        "each, the rule's verdict at the caps and at the levels of record, the change in φ_ext "
        "over the U_num at the caps and over the U_num of record, the U_num of record over the one "
        "at the caps, and the observed order at the caps and of record:",
        "",
    ]
    for q in assess.JUDGED:
        lines += [
            f"**{NAMES[q].capitalize()} ({q})**",
            "",
            "| Case | Rule | φ_ext change / U_num at the caps | φ_ext change / U_num of record "
            "| U_num of record / at the caps | Observed order |",
            "|---|---|---|---|---|---|",
        ]
        for row in check:
            before = at_caps[row["name"]]
            if row not in complete:
                failed = [lv for lv in LEVELS if lv in row["run_on_failed"].split()]
                done = f"{row['ran_on']} {row['run_on_failed']}".split()
                waiting = [lv for lv in LEVELS if lv not in done]
                said = [f"run-on failed: {', '.join(failed)}"] if failed else []
                said += [f"not run on: {', '.join(waiting)}"] if waiting else []
                lines.append(f"| {row['name']} | {'; '.join(said)} | | | | |")
                continue
            moved, u_caps, u = change(row, q), before[f"{q}_u_num"], row[f"{q}_u_num"]
            cells = [
                f"{rule(before, q)} → {rule(row, q)}",
                ratio(moved, u_caps),
                ratio(moved, u),
                ratio(u, u_caps),
                f"{order(before, q)} → {order(row, q)}",
            ]
            lines.append(f"| {row['name']} | " + " | ".join(cells) + " |")
        lines.append("")
    largest = {
        (q, of_record): most(q, of_record) for q in assess.JUDGED for of_record in (False, True)
    }
    if all(largest.values()):

        def told(q: str, of_record: bool, what: str = "") -> str:
            value, name = largest[q, of_record] or (0.0, "")
            return f"{value:.2f} of {NAMES[q]}'s{what} ({name})"

        lines += [
            f"Across them, φ_ext moved by at most {told('Cd', False, ' U_num at the caps')} and "
            f"{told('Cl', False)}; against the U_num of record, by at most {told('Cd', True)} and "
            f"{told('Cl', True)}.",
            "",
        ]
    for q in assess.JUDGED:
        without = [row["name"] for row in complete if change(row, q) is None]
        if without:
            lines += [
                f"{NAMES[q].capitalize()} has a φ_ext at the caps and of record on "
                f"{len(complete) - len(without)} of the {len(complete)} "
                f"(not {', '.join(without)}).",
                "",
            ]
    return lines


#: The size the dataset was planned on: the timing study's record of it.
TIMINGS = HERE.parent / "timing" / "timings.json"


def committed_text(folder: Path) -> str:
    """``summary_text`` of the manifests in ``folder``."""
    caps, final = (read_manifest((folder / f"manifest{s}.csv").read_text()) for s in ("-caps", ""))
    return summary_text(caps, final, json.loads(TIMINGS.read_text())["dataset"])


def write_text(folder: Path, text: str, readme: str) -> None:
    """Write the counts' text as ``summary.md`` in ``folder``, and ``readme``, the README with the
    text between its markers."""
    (folder / "summary.md").write_text(text)
    (folder / "README.md").write_text(readme)


def with_text(folder: Path, text: str) -> str:
    """The README in ``folder`` with the counts' text between its markers."""
    return with_block((folder / "README.md").read_text(), "summary.md", readme_block(text))


def write_summary(folder: Path) -> None:
    """Write ``summary.md`` and the README's counts from the manifests committed in ``folder``."""
    text = committed_text(folder)
    write_text(folder, text, with_text(folder, text))


def publish(
    folder: Path, caps: Sequence[Mapping[str, Any]], final: Sequence[Mapping[str, Any]]
) -> Json:
    """Write the two manifests, their counts and the counts' text into ``folder``, the text worked
    out from the manifests as they are written, before anything is; return the counts at the
    levels of record."""
    typed = [read_manifest(manifest_csv(rows)) for rows in (caps, final)]
    text = summary_text(typed[0], typed[1], json.loads(TIMINGS.read_text())["dataset"])
    readme = with_text(folder, text)
    write_table(folder, caps, "-caps")
    counts = write_table(folder, final)
    write_text(folder, text, readme)
    return counts


def apply_stop_rule(driver: Driver, order: Sequence[Case], levels: Sequence[str]) -> bool:
    """The stop rule on the solved cases of ``order``, once every case's chain has ended: assess
    each at its caps, run the check cases and the missed levels of ``levels`` on, then, in further
    passes, the levels of ``levels`` that miss at the levels of record and have not run on; then
    write the manifest beside the cases. False if it waits: after a stop, or while a level or a
    run-on has no result.

    A further pass runs on one level of each case it takes (``further_run_ons``) and starts only
    once every run-on before it has ended for good, solved or failed, so the run-ons are the same
    wherever a run was stopped or a run-on ended without a result. A level runs on once, so the
    passes end.
    """
    root = driver.root
    waiting = unended(root, order)
    if waiting:
        logging.warning(
            "the stop rule waits: %d cases have a level with no result yet (%s%s)",
            len(waiting),
            ", ".join(waiting[:3]),
            ", ..." if len(waiting) > 3 else "",
        )
        return False
    done = [row for row in order if solved(root, row.name)]
    if len(done) < len(order):
        logging.warning("%d cases failed for good and are not assessed", len(order) - len(done))
    if not done:
        return True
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
    if driver.stop.is_set() or waits(root, plan):
        return False
    rows = manifest_rows(root)
    for pass_number in itertools.count(2):
        more = further_run_ons(done, rows, levels)
        if not more:
            break
        logging.info(
            "further run-ons, pass %d: %d levels of %s that miss at the levels of record and have "
            "not run on",
            pass_number,
            len(more),
            "/".join(levels),
        )
        records = run_levels_on(driver, more)
        ran_on = sum(record["returncode"] == 0 and "segments" in record for record in records)
        logging.info("run-ons ended: %d levels run on of %d", ran_on, len(more))
        if driver.stop.is_set() or waits(root, more):
            return False
        ran = {entry.split("/")[0] for entry in more}
        again = {row["name"]: row for row in manifest_rows(root, names=ran)}
        rows = [again.get(row["name"], row) for row in rows]
    counts = write_table(root, rows)
    logging.info(
        "stop rule at the levels of record, %d cases: %s; %d flagged; levels left to run on %s; "
        "manifest.csv in %s",
        counts["cases"],
        counts["rule"],
        counts["flagged"],
        counts["left"],
        root,
    )
    return True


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
        "manifest",
        help="assess every designed case of the root at its caps and at its levels of record; "
        "write the two manifests, their summaries, summary.md and the README's counts here",
    )
    manifest.add_argument("--root", type=Path, default=BUILD, help="where the cases are")
    commands.add_parser(
        "summary",
        help="write summary.md and the README's counts again from the committed manifests",
    )
    args = parser.parse_args(argv)
    if args.command == "design":
        write_design()
    elif args.command == "summary":
        write_summary(HERE)
    elif args.command == "manifest":
        root = args.root.resolve()
        try:
            if not root.is_dir():
                raise ValueError(f"{root} is not a folder: nothing written")
            with sole_driver(root):  # never while a driver runs on: it would mix the levels
                unsolved = [row.name for row in read_design() if not solved(root, row.name)]
                if unsolved:
                    raise ValueError(
                        f"{len(unsolved)} designed cases are not solved in {root} ({unsolved[0]} "
                        "first): the manifests here hold the whole design; nothing written"
                    )
                caps, final = manifest_rows(root, at_caps=True), manifest_rows(root)
        except (DriverBusy, ValueError) as error:
            sys.exit(str(error))
        counts = publish(HERE, caps, final)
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
