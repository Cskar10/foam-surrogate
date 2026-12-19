"""The camber study's run (README.md, "The work, in order", item 3): the 32 cases of the design,
solved as the dataset's cases are.

Each case of ``design.csv`` is solved, in the design's order, at its angle of attack and Reynolds
number, on the dataset's three grids at the dataset's caps, by the dataset's own case files, runner,
stop rule and manifest code (``studies/dataset/generate.py``, read unchanged, as question 4's
re-run reads it). Its grids are the dataset's grid family around the case's own section, its
line's mean line at its thickness, as ``thin_airfoil.section_of`` gives both models theirs
(``setup``: the dataset's ``section`` gives the 230 line alone). Then the dataset's stop rule as the
re-run applies it (``studies/surrogates/rerun.py``), without check cases: a coarse or medium level
that misses it runs on once, to twice its cap, in a copy beside the level, with further passes as in
the dataset; fine levels do not run on. A case whose grid the dataset's generator refuses on any
level is a failed solve and is not queued (the runner records no result for a level whose set-up
raises, so the stop rule would wait on it for ever); so is one whose level fails for good.

It writes, beside this file, ``manifest.csv``: a row for every case, in the design's order and the
columns of the dataset's manifest, a solved one's assessed at its levels of record as the dataset's
manifest has it, a failed one's its inputs alone; and ``summary.json``: the design's cases, why each
failed solve failed, the dataset's counts of the solved ones, what the verdicts are worked out with
(no check cases), and what the run started from (``started_from``, as ``held.json`` below has it),
which ``answer.py`` checks. The manifest is written last: once it is there, the design is solved.

It starts only from a commit that is pushed, with nothing of the code modified, that holds the rule
(the README's text above its "Files" heading, by its SHA-256, ``design.RULE``), the design (the draw
from its seed) and both models' predictions with their record (``predictions.csv``,
``predictions.json``); the record must name this rule, this design and its cases in order, and the
predictions by their SHA-256, and the file must hold both models' predictions of each case, in the
design's order. The solver (``SOLVER``: ``src/``, the dataset's ``generate.py`` and manifest, the
locked dependencies) must be unchanged since the commit the predictions were made from. So every
prediction predates every solve, and the cases are solved by the code the rule was written beside.
Each file is read once, and checked and used as read.

Its cases go under ``build/`` beside this file, outside git, ``--workers`` at once (12); progress
goes to stdout and to ``queue.log`` there. Before its first level is set up, it records there the
commit it starts from and the SHA-256 of each file it starts from, the README's of its rule
(``held.json``), and it refuses a start from another commit or other files, or on levels with no
such record: every case is solved from one commit. With the root held, it reads the version of the
code its levels are stamped with, and refuses one that is not that commit or has a tracked file
modified, and a root whose levels were set up with other inputs or caps. Started again, it goes on
where it stopped (``runner.run_queue``), and the stop rule waits, with the exit status 1, until
every chain and run-on has ended. A stop signal ends it where it is, cleanly: with the exit status 0
as the dataset's driver does, or, between two queues, where no handler is installed, by the signal
itself, which systemd counts as clean. ``--iterations`` gives every level one cap instead of the
dataset's, for a smoke run, which needs a ``--root`` of its own, apart from this folder and
``build/``, and writes its manifest and summary there. Once a manifest is there, a start refuses,
checked again with the root held.

Usage: uv run python studies/camber/run.py [--workers N] [--root DIR --iterations N]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import itertools
import json
import logging
import os
import sys
import threading
from collections.abc import Mapping, Sequence
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any

from foam_surrogate import assess, case, guard, polymesh, runner, thin_airfoil
from foam_surrogate.cgrid import LEVELS, generate
from foam_surrogate.geometry import Section

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
#: Where the manifest and the summary go, and where the run's cases go.
OUT = HERE
BUILD = HERE / "build"
#: What the run starts from besides the code, which HEAD must hold: the rule (the README's text
#: above "Files"), the design, and both models' predictions of it with their record.
README = "studies/camber/README.md"
DESIGN = "studies/camber/design.csv"
PREDICTIONS = "studies/camber/predictions.csv"
RECORD = "studies/camber/predictions.json"
HELD = (README, DESIGN, PREDICTIONS, RECORD)
#: The code and what the run starts from, as git pathspecs: a file of them that git neither
#: tracks nor ignores keeps the run from starting.
SOURCES = ("src", "studies/*.py", *HELD, "pyproject.toml", "uv.lock")
#: The solver, as git pathspecs: the code and data that set a case up and run it, unchanged since
#: the commit the predictions were made from.
SOLVER = (
    "src",
    "studies/dataset/generate.py",
    "studies/dataset/manifest.csv",
    "pyproject.toml",
    "uv.lock",
)
#: The levels whose misses run on, as in the dataset; fine levels do not.
RUN_ON = ("coarse", "medium")
#: In a root, the SHA-256 of each file of ``HELD`` its levels were set up from.
HELD_RECORD = "held.json"
#: The models, and the columns of their predictions, as ``predict_design.py`` writes them.
MODELS = ("S0", "S0-thin")
PREDICTED = (
    "name",
    *(
        column
        for model in MODELS
        for column in (
            *(f"{model}_{q}{part}" for q in ("Cl", "Cd", "Cm") for part in ("", "_sigma")),
            f"{model}_d",
        )
    ),
)

Json = dict[str, Any]


def load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


#: The dataset's own script, unchanged: its case files, runner, stop rule and manifest.
DATASET: Any = load("dataset_generate", REPO / "studies" / "dataset" / "generate.py")


@cache
def design() -> ModuleType:
    """This study's ``design.py``: its design and its rule."""
    return load("camber_design", HERE / "design.py")


class Mismatched(ValueError):
    """A start refused with the root held: its code is not at the commit it started from, or has
    a tracked file modified, or the root holds levels set up with other inputs or caps, or from
    another commit or other files, which the queue would keep."""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def case_of(given: Mapping[str, str]) -> Any:
    """A row of the design as a case of the dataset's design: no m or p, its family its line."""

    def number(text: str) -> float | None:
        return None if text == "" else float(text)

    return DATASET.Case(
        name=given["name"],
        set=given["set"],
        seed=int(given["seed"]),
        family=given["family"],
        m=number(given["m"]),
        p=number(given["p"]),
        t=float(given["t"]),
        alpha_deg=float(given["alpha_deg"]),
        reynolds=float(given["reynolds"]),
    )


def section(row: Any) -> Section:
    """A case's section: its family's mean line at its thickness, as ``thin_airfoil.section_of``
    gives both models theirs."""

    def text(value: float | None) -> str:
        return "" if value is None else repr(value)

    given = {"family": row.family, "m": text(row.m), "p": text(row.p), "t": text(row.t)}
    return thin_airfoil.section_of(given)


def setup(row: Any, level: str, folder: Path, iterations: int, version: dict[str, Any]) -> None:
    """Write one level of a case into ``folder`` as the dataset's ``setup`` writes one: its grid,
    the case files, and ``case.json``, the case with the level, its cap and the version of the code
    that set it up; the grid the dataset's family around the case's own section (``section``)."""
    grid = generate(section(row), DATASET.FAMILY, LEVELS[level])
    polymesh.write(polymesh.build(grid), folder)
    case.write(folder, case.Flow(row.reynolds, row.alpha_deg, iterations=iterations))
    inputs = {**row._asdict(), "level": level, "iterations": iterations, **version}
    (folder / "case.json").write_text(json.dumps(inputs, indent=2) + "\n")


def refused(row: Any) -> str | None:
    """Why the dataset's generator refuses one of a case's grids (``cgrid.generate``, then
    ``polymesh.build``, as ``setup`` builds them), the coarsest first; None if none."""
    for level, multiplier in LEVELS.items():
        try:
            polymesh.build(generate(section(row), DATASET.FAMILY, multiplier))
        except ValueError as error:
            return f"its {level} grid: {error}"
    return None


def failure(root: Path, name: str) -> str:
    """Why a case's chain ended without a solution: its level that failed for good."""
    for level in LEVELS:
        record = runner.final_record(root / name / level)
        if record is not None and record["returncode"] != 0:
            return f"its {level} level: return code {record['returncode']}"
    raise ValueError(f"{name}: no level of it failed for good")


def manifest_rows(root: Path, cases: Sequence[Any]) -> dict[str, Json]:
    """Each case of ``cases``, all solved, assessed at its levels of record (a level's run-on copy
    once that ran on to the end, else the level at its cap) and given its row as the dataset's
    ``manifest_rows`` gives a case its row; none is a check case. By name."""
    out: dict[str, Json] = {}
    for row in cases:
        folder = root / row.name
        paths = DATASET.level_paths(folder)
        records = {lv: json.loads((folder / p / "run.json").read_text()) for lv, p in paths.items()}
        inputs = {lv: json.loads((folder / p / "case.json").read_text()) for lv, p in paths.items()}
        assessment = DATASET.assess_case(root, row.name, paths, DATASET.STUDY)
        failed = DATASET.failed_run_ons(folder)
        out[row.name] = DATASET.manifest_row(row, assessment, paths, records, inputs, False, failed)
    return out


def stop_rule(driver: Any, order: Sequence[Any]) -> dict[str, Json] | None:
    """The dataset's stop rule (``generate.apply_stop_rule``) on the solved cases of ``order``,
    once every chain has ended, without its check cases: assess each at its caps and run its
    missed levels of ``RUN_ON`` on, then, in further passes, the levels of ``RUN_ON`` that miss at
    the levels of record and have not run on. The solved cases' manifest rows at their levels of
    record, by name; None if it waits (after a stop, or while a level or a run-on has no
    result)."""
    root = driver.root
    waiting = DATASET.unended(root, order)
    if waiting:
        logging.warning(
            "the stop rule waits: %d cases have a level with no result yet (%s)",
            len(waiting),
            ", ".join(waiting),
        )
        return None
    done = [row for row in order if DATASET.solved(root, row.name)]
    if not done:
        return {}
    at_caps = {row.name: DATASET.assess_case(root, row.name, {}, DATASET.AT_CAPS) for row in done}
    missed = {name: assess.missed_levels(found) for name, found in at_caps.items()}
    plan = DATASET.run_on_plan(done, missed, [], RUN_ON)
    logging.info(
        "stop rule at the caps, %d cases: missed levels %s; %d levels to run on to %d times their"
        " caps: the missed %s levels, and no check cases",
        len(done),
        {level: sum(level in found for found in missed.values()) for level in LEVELS},
        len(plan),
        DATASET.RUN_ON_FACTOR,
        "/".join(RUN_ON),
    )
    DATASET.run_levels_on(driver, plan)
    if driver.stop.is_set() or DATASET.waits(root, plan):
        return None
    rows = manifest_rows(root, done)
    for pass_number in itertools.count(2):
        more = DATASET.further_run_ons(done, list(rows.values()), RUN_ON)
        if not more:
            break
        logging.info(
            "further run-ons, pass %d: %d levels of %s that miss at the levels of record and have"
            " not run on",
            pass_number,
            len(more),
            "/".join(RUN_ON),
        )
        DATASET.run_levels_on(driver, more)
        if driver.stop.is_set() or DATASET.waits(root, more):
            return None
        ran = {entry.split("/")[0] for entry in more}
        rows |= manifest_rows(root, [row for row in done if row.name in ran])
    return rows


def columns() -> list[str]:
    """The columns of the dataset's manifest, as its committed file has them."""
    with (DATASET.HERE / "manifest.csv").open() as f:
        return next(csv.reader(f))


def table(cases: Sequence[Any], solved: Mapping[str, Json]) -> list[Json]:
    """A row for every case, in the design's order and the dataset's manifest's columns: a solved
    one's as the dataset's manifest has it, a failed one's its inputs alone."""
    names = columns()
    out: list[Json] = []
    for row in cases:
        found = solved.get(row.name, dict.fromkeys(names) | row._asdict())
        if list(found) != names:
            raise ValueError(f"{row.name}: its row is not in the columns of the dataset's manifest")
        out.append(found)
    return out


def summary(
    cases: Sequence[Any],
    solved: Mapping[str, Json],
    failed: Mapping[str, str],
    held: Mapping[str, str],
) -> Json:
    """The design's cases in order, why each failed solve failed, the dataset's counts of the
    solved ones (``generate.summary``), what the verdicts are worked out with, and what the run
    started from (``held``: its commit and each file's SHA-256, the README's of its rule)."""
    rows = [solved[row.name] for row in cases if row.name in solved]
    counts: Json = (
        DATASET.summary(DATASET.read_manifest(DATASET.manifest_csv(rows))) if rows else {}
    )
    return {
        "design": [row.name for row in cases],
        "failed": {row.name: failed[row.name] for row in cases if row.name in failed},
        **counts,
        "assessed_with": DATASET.assessed_with()
        | {"check_cases": 0, "run_on_levels": list(RUN_ON)},
        "started_from": dict(held),
    }


def put(path: Path, text: str) -> None:
    """``text`` written to ``path`` whole or not at all, through a temporary name."""
    part = path.with_name(f"{path.name}.part")
    part.write_text(text)
    os.replace(part, path)


def recorded(root: Path, held: Mapping[str, str]) -> None:
    """Record ``held``, the commit and the SHA-256 of each file of ``HELD`` a run starts from, in
    ``root``; or refuse a root whose levels were set up from another commit or other files, or
    that holds levels with no such record: the queue keeps a level that has finished, and every
    solve must be of this design, after these predictions, from one commit."""
    path = root / HELD_RECORD
    if path.exists():
        if json.loads(path.read_text()) != dict(held):
            raise Mismatched(
                f"{root} holds levels set up from another commit or other files than these (its"
                f" {HELD_RECORD}): they are not this run's"
            )
        return
    if any(root.glob("*/*/case.json")):
        raise Mismatched(
            f"{root} holds levels with no record of the files they were set up from (no"
            f" {HELD_RECORD}): they are not this run's"
        )
    put(path, json.dumps(dict(held), indent=2) + "\n")


def already(out: Path) -> str:
    """Why a start refuses where ``out`` holds a manifest."""
    return f"{out / 'manifest.csv'} is already there: the design is solved once"


def run(
    root: Path,
    out: Path,
    rows: Sequence[Mapping[str, str]],
    caps: Mapping[str, int],
    workers: int,
    held: Mapping[str, str],
    stop: threading.Event | None = None,
) -> bool:
    """Solve the design's cases, ``rows``, in ``root``, ``workers`` at once, with each level's cap
    in ``caps``; then apply the stop rule (``stop_rule``) and write the summary and the manifest
    into ``out``. False if it waits, or once ``stop`` is set (by a stop signal): the run ends
    where it is, and nothing after it starts. With the root held, before anything runs, it
    refuses an ``out`` that holds a manifest, code that is not at the commit ``held`` names or
    has a tracked file modified, a root holding levels set up with other inputs or caps, and one
    whose levels were set up from files other than ``held`` (``recorded``)."""
    cases = [case_of(given) for given in rows]
    by_name = {row.name: row for row in cases}
    failed = {row.name: why for row in cases if (why := refused(row)) is not None}
    order = [row for row in cases if row.name not in failed]
    for name, why in failed.items():
        logging.warning("%s: its grid is refused (%s): a failed solve, not run", name, why)
    engine = os.environ.get("ENGINE", "podman")
    stop = threading.Event() if stop is None else stop

    with DATASET.sole_driver(root):
        if (out / "manifest.csv").exists():  # again, now that no other driver can write it
            raise SystemExit(already(out))
        # The version every level of this start is stamped with: the commit it was checked at.
        version = DATASET.code_version()
        if version["commit"] != held["commit"] or version["modified"]:
            modified = " with tracked files modified" if version["modified"] else ""
            raise Mismatched(
                f"the code is at {version['commit'][:7]}{modified}, not at"
                f" {held['commit'][:7]} as this start checked it: start again"
            )
        mismatched = DATASET.mismatched_levels(root, by_name, caps)
        if mismatched:
            raise Mismatched(
                f"{root} holds {len(mismatched)} levels set up with other inputs or caps"
                f" ({', '.join(mismatched[:3])}): remove them, or give a smoke run a --root of"
                " its own"
            )
        recorded(root, held)
        driver = DATASET.Driver(root, by_name, caps, version, workers, engine, stop)

        def prepare(job: runner.Job) -> None:
            name, level = job.case.split("/")
            setup(by_name[name], level, root / job.case, caps[level], version)

        logging.info(
            "%d cases of the design, %d at once, in %s, at commit %s",
            len(cases),
            workers,
            root,
            version["commit"][:7],
        )
        chains = DATASET.chains(order)
        records = runner.run_queue(root, chains, prepare, workers, engine, stop=driver.stop)
        count = sum(record["returncode"] == 0 for record in records)
        logging.info("queue ended: %d levels solved of %d", count, len(order) * len(LEVELS))
        if driver.stop.is_set():
            return False
        solved = stop_rule(driver, order)
        if solved is None:
            return False
        for row in order:
            if row.name not in solved:
                failed[row.name] = failure(root, row.name)
        out.mkdir(parents=True, exist_ok=True)
        found = summary(cases, solved, failed, held)
        put(out / "summary.json", json.dumps(found, indent=2) + "\n")
        put(out / "manifest.csv", DATASET.manifest_csv(table(cases, solved)))
    logging.info(
        "the run ended: %d cases, %d solved, %d failed; manifest.csv in %s",
        len(cases),
        len(solved),
        len(cases) - len(solved),
        out,
    )
    return True


def unready(repo: Path) -> list[str]:
    """What keeps the run from starting: a file of ``HELD`` that HEAD does not hold, and what keeps
    any run from starting (``guard.unready``: a tracked file that differs from HEAD, a file of the
    code that is not committed, a HEAD that is not pushed)."""
    held = set(guard.git(repo, "ls-tree", "-r", "--name-only", "HEAD", "--", *HELD).splitlines())
    found = [f"{name} is not committed" for name in HELD if name not in held]
    return found + guard.unready(repo, SOURCES)


def unpredicted(record: Mapping[str, Any], data: Mapping[str, bytes]) -> list[str]:
    """What keeps the committed predictions, given with the rule and the design as read (``data``,
    by their names in ``HELD``), from being their record's of this rule and this design: a record
    that names another rule, another design or other cases, or another file of predictions (its
    SHA-256), and a file that is not both models' predictions of each case, in the design's
    order."""
    names = [row["name"] for row in csv.DictReader(io.StringIO(data[DESIGN].decode()))]
    found: list[str] = []
    if record.get("rule", {}).get("sha256") != design().rule(data[README]):
        found.append("predictions.json names another rule than the README's")
    named = record.get("design", {})
    if named.get("sha256") != sha256(data[DESIGN]) or named.get("names") != names:
        found.append("predictions.json names another design than design.csv, or other cases")
    if record.get("files", {}).get("predictions.csv") != sha256(data[PREDICTIONS]):
        found.append("predictions.csv is not the file predictions.json names (its SHA-256)")
    reader = csv.DictReader(io.StringIO(data[PREDICTIONS].decode()))
    rows = list(reader)
    if tuple(reader.fieldnames or ()) != PREDICTED or [r["name"] for r in rows] != names:
        found.append("predictions.csv: not both models' predictions of each case, in its order")
    return found


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--workers", type=int, default=DATASET.WORKERS, help="runs at once")
    parser.add_argument(
        "--iterations",
        type=int,
        help="one cap for every level: a smoke run, which writes its manifest into its root",
    )
    parser.add_argument("--root", type=Path, help="a smoke run's own folder for its cases")
    args = parser.parse_args(argv)
    iterations: int | None = args.iterations
    smoke = iterations is not None
    if args.root is not None and not smoke:
        raise SystemExit(
            "--root is for a smoke run (--iterations): the run's cases go under build/"
        )
    root: Path = BUILD if args.root is None else args.root.resolve()
    for there in (OUT.resolve(), BUILD.resolve()) if smoke else ():
        if root.is_relative_to(there) or there.is_relative_to(root):
            raise SystemExit(f"{root}: a smoke run's root is its own, apart from {there}")
    # The commit this start is checked at, read once before its checks: the code must still be
    # there, unmodified, when the root is held (``run``), or nothing runs.
    commit = guard.git(REPO, "rev-parse", "HEAD")
    problems = unready(REPO)
    if problems:
        raise SystemExit(
            "The design is solved only from a pushed commit that holds the rule, the design and the"
            " predictions, with nothing of the code modified: " + "; ".join(problems)
        )
    data = {name: (REPO / name).read_bytes() for name in HELD}
    record = json.loads(data[RECORD])
    problems = design().unchanged(data[DESIGN], data[README]) + unpredicted(record, data)
    if problems:
        raise SystemExit(
            "The design is solved only after both models' predictions of it, under its rule: "
            + "; ".join(problems)
        )
    problems = guard.since(REPO, record["code"], SOLVER)
    if problems:
        raise SystemExit(
            "The design is solved only by the solver the predictions were made beside: "
            + "; ".join(problems)
        )
    caps: dict[str, int] = dict(DATASET.ITERATIONS)
    if iterations is not None:
        caps = dict.fromkeys(LEVELS, iterations)
    out = root if smoke else OUT
    if (out / "manifest.csv").exists():
        raise SystemExit(already(out))
    held = {name: sha256(data[name]) for name in HELD} | {README: design().rule(data[README])}
    held["commit"] = commit
    rows = list(csv.DictReader(io.StringIO(data[DESIGN].decode())))
    root.mkdir(parents=True, exist_ok=True)
    # To the unit's journal, and to a file beside the cases, as the dataset's driver logs.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(root / "queue.log")],
    )
    stop = threading.Event()
    try:
        finished = run(root, out, rows, caps, args.workers, held, stop)
    except (DATASET.DriverBusy, Mismatched) as error:
        logging.error("not started: %s", error)
        sys.exit(1)
    except Exception:
        logging.exception("the run failed")
        raise
    if not (finished or stop.is_set()):  # it waits on a level or a run-on with no result
        sys.exit(1)


if __name__ == "__main__":
    main()
