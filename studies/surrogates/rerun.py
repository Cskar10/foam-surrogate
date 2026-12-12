"""The re-run of question 4's candidates (prereg.md, "Question 4": "The re-run").

Each candidate whose solve is its own (in ``search/candidates.csv``, its ``solve`` is its name)
is solved, in the candidates' order, at its design and the search's Reynolds number (3 million),
on the dataset's three grids at the dataset's caps, by the dataset's own case writer, runner and
manifest code (``studies/dataset/generate.py``, which the freeze holds, read unchanged as
``search.py`` reads it). Then the dataset's stop rule, without its check cases: a coarse or
medium level that misses it runs on once, to twice its cap, in a copy beside the level, with
further passes as in the dataset; fine levels do not run on. A candidate that takes an earlier
one's solve is not solved again. A candidate whose grid the dataset's generator refuses on any
level is a failed solve and is not queued (the runner records no result for a level whose set-up
raises, so the stop rule would wait on it for ever); so is one whose level fails for good.

It writes ``rerun/manifest.csv``: a row for every solve, in the candidates' order and the
columns of the dataset's manifest, named by its candidate: a solved one's assessed at its levels
of record as the dataset's manifest has it, a failed one's its inputs alone. Beside it,
``rerun/summary.json``: the solves, why each failed solve failed, the dataset's counts of the
solved ones, and what the verdicts are worked out with (no check cases). The manifest is written
last: once it is there, the candidates are solved.

It starts only from a commit that is pushed, with nothing of the code modified, that holds the
candidates and every fine-trained surrogate's predictions of them (``candidates.py``), each of
those files the one their record, ``candidates.json``, names by its SHA-256, so that every
prediction predates every solve and is of these candidates: the record names these candidates
and the three surrogates' files, each file each candidate's Cl and Cd in their order, as
``judge.py`` reads it; and the solver (``SOLVER``: ``src/``, the dataset's ``generate.py`` and
manifest, the locked dependencies) unchanged since the commit the predictions were made from.
Each candidate is refused unless it is a run of the searches, named once, whose solve is its own
or an earlier one's, before any name becomes a path. Its cases go under ``build/rerun/`` beside
this file, outside git, ``--workers`` at once (12); progress goes to stdout and to ``queue.log``
there. Before its first level is set up, it records there the SHA-256 of each file it starts
from (``held.json``), and it refuses a start from other files, or on levels with no such record,
so that every solve it keeps is of these candidates, after these predictions. Started again, it
goes on where it stopped (``runner.run_queue``), and the stop rule waits, with the exit status 1,
until every chain and run-on has ended. ``--iterations`` gives every level one cap instead of the
dataset's, for a smoke run, which needs a ``--root`` of its own, apart from ``build/rerun/`` and
``rerun/``, and writes its manifest and summary there. Once a manifest is there, a start refuses,
checked again with the root held.

Usage: uv run python studies/surrogates/rerun.py [--workers N] [--root DIR --iterations N]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import logging
import os
import sys
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import fields  # S2's data script, beside this file, for the dataset's own script

from foam_surrogate import assess, guard, polymesh, runner
from foam_surrogate.cgrid import LEVELS, generate
from foam_surrogate.search import CANDIDATES as CANDIDATE_COLUMNS
from foam_surrogate.search import SEARCHES, SEEDS

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
#: The dataset's own script, unchanged: its cases, case writer, runner, stop rule and manifest.
DATASET: Any = fields.dataset()
CANDIDATES = HERE / "search" / "candidates.csv"
OUT = HERE / "rerun"
BUILD = HERE / "build" / "rerun"
#: What the re-run starts from besides the code, which HEAD must hold: the candidates, and each
#: fine-trained surrogate's predictions of them with their record.
HELD = (
    "studies/surrogates/search/candidates.csv",
    *(f"studies/surrogates/predictions/{s}-fine-500-candidates.csv" for s in ("S0", "S1", "S2")),
    "studies/surrogates/predictions/candidates.json",
)
#: The code, as git pathspecs (as the searches take it): a file of it that git neither tracks nor
#: ignores keeps the re-run from starting.
SOURCES = ("src", "studies/*.py", "pyproject.toml", "uv.lock")
#: The levels whose misses run on, as in the dataset; fine levels do not.
RUN_ON = ("coarse", "medium")
#: The names of the searches' runs: a candidate is named after its run.
RUNS = tuple(f"{surrogate}-{kind}-{seed}" for surrogate, kind in SEARCHES for seed in SEEDS)
#: In a root, the SHA-256 of each file of ``HELD`` its levels were set up from.
HELD_RECORD = "held.json"
#: The columns of a surrogate's predictions of the candidates, as ``judge.py`` reads them.
PREDICTED = ("name", "Cl", "Cd")
#: The solver, as git pathspecs: the code and data that set a case up and run it, unchanged since
#: the commit the predictions were made from (the freeze's, which ``candidates.py`` checks).
SOLVER = (
    "src",
    "studies/dataset/generate.py",
    "studies/dataset/manifest.csv",
    "pyproject.toml",
    "uv.lock",
)

Json = dict[str, Any]


class Mismatched(ValueError):
    """A root that holds levels set up with other inputs or caps: the queue would keep them."""


def solves(candidates: Sequence[Mapping[str, str]]) -> list[Any]:
    """The candidates whose solve is their own, in their order, each as a case of the dataset's
    design: a 4-digit section at the candidate's design and Reynolds number, under its name, with
    its run's seed."""
    return [
        DATASET.Case(
            name=row["name"],
            set="candidate",
            seed=int(row["seed"]),
            family="4-digit",
            m=float(row["m"]),
            p=float(row["p"]),
            t=float(row["t"]),
            alpha_deg=float(row["alpha_deg"]),
            reynolds=float(row["reynolds"]),
        )
        for row in candidates
        if row["solve"] == row["name"]
    ]


def refused(case: Any) -> str | None:
    """Why the dataset's generator refuses one of a case's grids (``cgrid.generate``, then
    ``polymesh.build``, as ``generate.setup`` builds them), the coarsest first; None if none."""
    for level, multiplier in LEVELS.items():
        try:
            polymesh.build(generate(DATASET.section(case), DATASET.FAMILY, multiplier))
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
    for case in cases:
        folder = root / case.name
        paths = DATASET.level_paths(folder)
        records = {lv: json.loads((folder / p / "run.json").read_text()) for lv, p in paths.items()}
        inputs = {lv: json.loads((folder / p / "case.json").read_text()) for lv, p in paths.items()}
        assessment = DATASET.assess_case(root, case.name, paths, DATASET.STUDY)
        failed = DATASET.failed_run_ons(folder)
        row = DATASET.manifest_row(case, assessment, paths, records, inputs, False, failed)
        out[case.name] = row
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
            "the stop rule waits: %d solves have a level with no result yet (%s)",
            len(waiting),
            ", ".join(waiting),
        )
        return None
    done = [case for case in order if DATASET.solved(root, case.name)]
    if not done:
        return {}
    at_caps = {
        case.name: DATASET.assess_case(root, case.name, {}, DATASET.AT_CAPS) for case in done
    }
    missed = {name: assess.missed_levels(found) for name, found in at_caps.items()}
    plan = DATASET.run_on_plan(done, missed, [], RUN_ON)
    logging.info(
        "stop rule at the caps, %d solves: missed levels %s; %d levels to run on to %d times their"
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
        rows |= manifest_rows(root, [case for case in done if case.name in ran])
    return rows


def columns() -> list[str]:
    """The columns of the dataset's manifest, as its committed file has them."""
    with (DATASET.HERE / "manifest.csv").open() as f:
        return next(csv.reader(f))


def table(cases: Sequence[Any], solved: Mapping[str, Json]) -> list[Json]:
    """A row for every solve, in the candidates' order and the dataset's manifest's columns: a
    solved one's as the dataset's manifest has it, a failed one's its inputs alone."""
    names = columns()
    out: list[Json] = []
    for case in cases:
        row = solved.get(case.name, dict.fromkeys(names) | case._asdict())
        if list(row) != names:
            raise ValueError(
                f"{case.name}: its row is not in the columns of the dataset's manifest"
            )
        out.append(row)
    return out


def summary(cases: Sequence[Any], solved: Mapping[str, Json], failed: Mapping[str, str]) -> Json:
    """The solves in order, why each failed solve failed, the dataset's counts of the solved ones
    (``generate.summary``) and what the verdicts are worked out with."""
    rows = [solved[case.name] for case in cases if case.name in solved]
    counts: Json = (
        DATASET.summary(DATASET.read_manifest(DATASET.manifest_csv(rows))) if rows else {}
    )
    return {
        "solves": [case.name for case in cases],
        "failed": {case.name: failed[case.name] for case in cases if case.name in failed},
        **counts,
        "assessed_with": DATASET.assessed_with()
        | {"check_cases": 0, "run_on_levels": list(RUN_ON)},
    }


def put(path: Path, text: str) -> None:
    """``text`` written to ``path`` whole or not at all, through a temporary name."""
    part = path.with_name(f"{path.name}.part")
    part.write_text(text)
    os.replace(part, path)


def recorded(root: Path, held: Mapping[str, str]) -> None:
    """Record ``held``, the SHA-256 of each file of ``HELD``, in ``root``; or refuse a root whose
    levels were set up from other files, or that holds levels with no such record: the queue
    keeps a level that has finished, and every solve must be of these candidates, after these
    predictions."""
    path = root / HELD_RECORD
    if path.exists():
        if json.loads(path.read_text()) != dict(held):
            raise Mismatched(
                f"{root} holds levels set up from other candidates or predictions than these"
                f" (its {HELD_RECORD}): they are not this re-run's"
            )
        return
    if any(root.glob("*/*/case.json")):
        raise Mismatched(
            f"{root} holds levels with no record of the files they were set up from (no"
            f" {HELD_RECORD}): they are not this re-run's"
        )
    put(path, json.dumps(dict(held), indent=2) + "\n")


def run(
    root: Path,
    out: Path,
    candidates: Sequence[Mapping[str, str]],
    caps: Mapping[str, int],
    workers: int,
    held: Mapping[str, str],
) -> bool:
    """Solve the candidates' own solves in ``root``, ``workers`` at once, with each level's cap
    in ``caps``; then apply the stop rule (``stop_rule``) and write the summary and the manifest
    into ``out``. False if it waits; a stop signal ends the run where it is, and nothing after it
    starts. A root holding levels set up with other inputs or caps, or from files other than
    ``held`` (``recorded``), is refused before anything runs, as is an ``out`` that holds a
    manifest."""
    cases = solves(candidates)
    by_name = {case.name: case for case in cases}
    failed = {case.name: why for case in cases if (why := refused(case)) is not None}
    order = [case for case in cases if case.name not in failed]
    mismatched = DATASET.mismatched_levels(root, by_name, caps)
    if mismatched:
        raise Mismatched(
            f"{root} holds {len(mismatched)} levels set up with other inputs or caps"
            f" ({', '.join(mismatched[:3])}): remove them, or give a smoke run a --root of"
            " its own"
        )
    for name, why in failed.items():
        logging.warning("%s: its grid is refused (%s): a failed solve, not run", name, why)
    version = DATASET.code_version()
    engine = os.environ.get("ENGINE", "podman")
    driver = DATASET.Driver(root, by_name, caps, version, workers, engine, threading.Event())

    def prepare(job: runner.Job) -> None:
        name, level = job.case.split("/")
        DATASET.setup(by_name[name], level, root / job.case, caps[level], version)

    with DATASET.sole_driver(root):
        if (out / "manifest.csv").exists():  # again, now that no other driver can write it
            raise SystemExit(already(out))
        recorded(root, held)
        logging.info(
            "%d solves of %d candidates, %d at once, in %s, at commit %s%s",
            len(cases),
            len(candidates),
            workers,
            root,
            version["commit"][:7],
            " with modified files" if version["modified"] else "",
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
        for case in order:
            if case.name not in solved:
                failed[case.name] = failure(root, case.name)
        out.mkdir(parents=True, exist_ok=True)
        put(out / "summary.json", json.dumps(summary(cases, solved, failed), indent=2) + "\n")
        put(out / "manifest.csv", DATASET.manifest_csv(table(cases, solved)))
    logging.info(
        "re-run ended: %d solves, %d solved, %d failed; manifest.csv in %s",
        len(cases),
        len(solved),
        len(cases) - len(solved),
        out,
    )
    return True


def unready(repo: Path) -> list[str]:
    """What keeps the re-run from starting: a file of ``HELD`` that HEAD does not hold, and what
    keeps any run from starting (``guard.unready``: a tracked file that differs from HEAD, a file
    of the code that is not committed, a HEAD that is not pushed)."""
    held = set(guard.git(repo, "ls-tree", "-r", "--name-only", "HEAD", "--", *HELD).splitlines())
    found = [f"{name} is not committed" for name in HELD if name not in held]
    return found + guard.unready(repo, SOURCES)


def unpredicted(repo: Path, record: Mapping[str, Any], names: Sequence[str]) -> list[str]:
    """What keeps the committed predictions from being their record's (``candidates.json``) of
    the candidates ``names``: a record that names other candidates or other files than the three
    surrogates', a file of ``HELD`` that is not the one it names by its SHA-256, or a surrogate's
    file that is not each candidate's Cl and Cd in their order, as ``judge.py`` reads it."""
    files = [Path(name).name for name in HELD[1:-1]]
    found: list[str] = []
    if record["candidates"].get("names") != list(names):
        found.append("candidates.json names other candidates than search/candidates.csv")
    if sorted(record["files"]) != sorted(files):
        found.append("candidates.json names other files than the three surrogates' predictions")
    named = {HELD[0]: record["candidates"]["sha256"]}
    named |= {name: record["files"].get(Path(name).name) for name in HELD[1:-1]}
    found += [
        f"{name} is not the file candidates.json names (its SHA-256)"
        for name, digest in named.items()
        if hashlib.sha256((repo / name).read_bytes()).hexdigest() != digest
    ]
    for name in HELD[1:-1]:
        with (repo / name).open() as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        if tuple(reader.fieldnames or ()) != PREDICTED or [r["name"] for r in rows] != list(names):
            found.append(f"{name}: not each candidate's Cl and Cd, in their order")
    return found


def read_candidates(path: Path) -> list[dict[str, str]]:
    """The candidates as ``search.py`` writes them: refused in other columns, or unless each is a
    run of the searches, named once, whose solve is its own or an earlier candidate's; before any
    name becomes a path."""
    with path.open() as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        if tuple(reader.fieldnames or ()) != CANDIDATE_COLUMNS:
            raise SystemExit(f"{path.name}: not the columns search.py writes")
    seen: list[str] = []
    for row in rows:
        name = row["name"]
        if name not in RUNS:
            raise SystemExit(f"{path.name}: {name!r} is not a run of the searches")
        if name in seen:
            raise SystemExit(f"{path.name}: {name} named twice")
        seen.append(name)
        if row["solve"] not in seen:
            raise SystemExit(
                f"{path.name}: {name}'s solve is neither its own nor an earlier candidate's"
            )
    return rows


def already(out: Path) -> str:
    """Why a start refuses where ``out`` holds a manifest."""
    return f"{out / 'manifest.csv'} is already there: the candidates are solved once"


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
            "--root is for a smoke run (--iterations): the re-run's cases go under build/rerun/"
        )
    root: Path = BUILD if args.root is None else args.root.resolve()
    if smoke and any(
        root.is_relative_to(p.resolve()) or p.resolve().is_relative_to(root) for p in (BUILD, OUT)
    ):
        raise SystemExit(f"{root}: a smoke run's root is its own, apart from {BUILD} and {OUT}")
    problems = unready(REPO)
    if problems:
        raise SystemExit(
            "The candidates are solved only from a pushed commit that holds them and their"
            " predictions, with nothing of the code modified: " + "; ".join(problems)
        )
    record = json.loads((REPO / HELD[-1]).read_text())
    candidates = read_candidates(CANDIDATES)
    problems = unpredicted(REPO, record, [row["name"] for row in candidates])
    if problems:
        raise SystemExit(
            "The committed predictions are not the predictions their record has of"
            " search/candidates.csv: " + "; ".join(problems)
        )
    problems = guard.since(REPO, record["code"], SOLVER)
    if problems:
        raise SystemExit(
            "The candidates are solved only by the solver the predictions were made beside: "
            + "; ".join(problems)
        )
    caps: dict[str, int] = dict(DATASET.ITERATIONS)
    if iterations is not None:
        caps = dict.fromkeys(LEVELS, iterations)
    out = root if smoke else OUT
    if (out / "manifest.csv").exists():
        raise SystemExit(already(out))
    held = {name: hashlib.sha256((REPO / name).read_bytes()).hexdigest() for name in HELD}
    root.mkdir(parents=True, exist_ok=True)
    # To the unit's journal, and to a file beside the cases, as the dataset's driver logs.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(root / "queue.log")],
    )
    try:
        finished = run(root, out, candidates, caps, args.workers, held)
    except (DATASET.DriverBusy, Mismatched) as error:
        logging.error("not started: %s", error)
        sys.exit(1)
    except Exception:
        logging.exception("the re-run failed")
        raise
    if not finished:
        sys.exit(1)


if __name__ == "__main__":
    main()
