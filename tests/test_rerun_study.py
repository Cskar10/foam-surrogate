"""``studies/surrogates/rerun.py``, question 4's re-run, on the runner's stand-in for podman
(``fake_engine.py``), with made-up assessments in place of foam-verify's (the stand-in writes no
force history): which candidates are solved, the stop rule's run-ons without check cases, a
failed solve's row, a start that goes on where the last one stopped, and the manifest read back
by the frozen ``judge.py``. The candidates are made up as ``test_judge_study`` makes them, with
one more at a design whose grid the dataset's generator refuses."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from foam_surrogate import runner, scalar, search
from foam_surrogate.cgrid import LEVELS
from test_dataset_study import Engine, an_assessment
from test_dataset_study import engine as engine  # the runner's stand-in, a fixture
from test_judge_study import build, record
from test_judge_study import script as judge_script

STUDY = Path(__file__).resolve().parent.parent / "studies" / "surrogates"
DATASET = STUDY.parent / "dataset"

#: A design whose grid the dataset's generator refuses (it folds, at every level): S2 cannot
#: predict it, and its solve cannot run.
REFUSED = {"m": 0.15, "p": 0.05, "t": 0.12, "alpha_deg": 5.0}
#: The made-up candidates in the order they are solved: ``test_judge_study``'s, and S0's third
#: plain run's at ``REFUSED``.
ORDER = ["S0-plain-0", "S0-plain-1", "S0-plain-2", "S0-gated-0", "S0-gated-1", "S2-plain-0"]
#: The solves: S0-plain-1 and S0-gated-1 take S0-plain-0's.
SOLVES = ["S0-plain-0", "S0-plain-2", "S0-gated-0", "S2-plain-0"]
#: The caps of a smoke run, on every level.
CAP = 20
#: More passes of run-ons than any run here needs: a run that takes more never ends.
PASSES = 10


def made_up_search(repo: Path) -> None:
    """``test_judge_study``'s made-up repository under ``repo``, its S0's third plain run given a
    candidate at ``REFUSED``, and ``candidates.csv`` written again from the runs' records; no
    re-run yet."""
    build(repo)
    here = repo / "studies" / "surrogates"
    found = record("S0-plain-2", ["with a result"], 1.3, "a")
    found["candidate"]["design"] = dict(REFUSED)
    (here / "search" / "S0-plain-2.json").write_text(json.dumps(found))
    records = {p.stem: json.loads(p.read_text()) for p in (here / "search").glob("S*.json")}
    with (repo / "studies" / "dataset" / "manifest.csv").open() as f:
        train = [row for row in csv.DictReader(f) if row["set"] == "train"]
    search.write_candidates(here / "search", records, scalar.Scaling.of(scalar.inputs(train)))
    # No predictions of the candidates (made up for the five before) and no re-run yet.
    for surrogate in ("S0", "S1"):
        (here / "predictions" / f"{surrogate}-fine-500-candidates.csv").unlink()
    (here / "rerun" / "manifest.csv").unlink()


def script() -> ModuleType:
    if str(STUDY) not in sys.path:
        sys.path.insert(0, str(STUDY))  # the script imports fields.py, beside it
    spec = importlib.util.spec_from_file_location("surrogates_rerun", STUDY / "rerun.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open() as f:
        return list(csv.DictReader(f))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unsettled_fine() -> dict[str, Any]:
    """A made-up assessment whose lift misses on the fine level alone."""
    found = an_assessment()
    found["qoi"]["Cl"]["levels"]["coarse"]["tail_ratio"] = 0.05
    found["qoi"]["Cl"]["levels"]["fine"]["tail_ratio"] = 0.4
    return found


def unsettled_medium() -> dict[str, Any]:
    """A made-up assessment whose lift misses on the medium level alone: its coarse level's run-on
    moved U_num."""
    found = an_assessment()
    found["qoi"]["Cl"]["levels"]["coarse"]["tail_ratio"] = 0.05
    found["qoi"]["Cl"]["levels"]["medium"]["tail_ratio"] = 0.4
    return found


class Rerun:
    """The re-run's script on made-up candidates, its levels run by the stand-in for podman.
    S0-plain-0's lift misses on its coarse level at the caps and passes once that has run on.
    S2-plain-0's misses on its coarse level at the caps, then, that run on, on its medium level (a
    further pass), then, that run on too, on its fine level alone, which does not run on.
    S0-gated-0's medium level fails."""

    def __init__(self, tmp_path: Path, engine: Engine, monkeypatch: pytest.MonkeyPatch):
        self.engine = engine
        self.numbers = tmp_path / "numbers"
        made_up_search(self.numbers)
        self.candidates = read_csv(
            self.numbers / "studies" / "surrogates" / "search" / "candidates.csv"
        )
        self.root = tmp_path / "build"
        self.out = tmp_path / "rerun"
        self.module = module = script()
        monkeypatch.setenv("ENGINE", engine.command)
        self.assessed: list[tuple[str, str, dict[str, str]]] = []
        #: Levels and run-ons whose set-up raises, once each (an engine that went away, say): they
        #: end with no result.
        self.broken: set[tuple[str, str]] = set()
        #: Run-ons the stand-in fails for good, as a diverged solver.
        self.failed_on: set[tuple[str, str]] = set()
        #: The passes of run-ons in a run (``run_levels_on``'s calls), held to ``PASSES``, and
        #: each pass's levels.
        self.passes = 0
        self.plans: list[list[str]] = []
        #: Solves whose medium level, not their coarse, misses at the caps.
        self.medium_at_caps: set[str] = set()
        #: The files the re-run starts from, by their SHA-256, as its root records them.
        self.held = {name: "0" * 64 for name in module.HELD}
        dataset = module.DATASET
        setup: Callable[..., None] = dataset.setup
        setup_run_on: Callable[..., None] = dataset.setup_run_on
        run_levels_on: Callable[..., Any] = dataset.run_levels_on

        def assess_case(root: Path, name: str, paths: dict[str, str], study: str) -> Any:
            self.assessed.append((name, study, dict(paths)))
            if study == dataset.AT_CAPS and name in self.medium_at_caps:
                return unsettled_medium()
            if name == "S0-plain-0":
                return an_assessment() if study == dataset.AT_CAPS else an_assessment("pass")
            if paths.get("medium") == "runon/medium":
                return unsettled_fine()
            if paths.get("coarse") == "runon/coarse":
                return unsettled_medium()
            return an_assessment()

        def breaks(name: str, level: str) -> None:
            if (name, level) in self.broken:
                self.broken.discard((name, level))
                raise RuntimeError("the engine went away")

        def failing(row: Any, level: str, folder: Path, *rest: Any) -> None:
            breaks(row.name, level)
            setup(row, level, folder, *rest)
            if (row.name, level) == ("S0-gated-0", "medium"):
                (folder / "FAIL").touch()  # the stand-in fails it as a diverged solver

        def running_on(row: Any, level: str, root: Path, *rest: Any) -> None:
            breaks(row.name, f"runon/{level}")
            setup_run_on(row, level, root, *rest)
            if (row.name, level) in self.failed_on:
                (root / row.name / dataset.RUN_ON_FOLDER / level / "FAIL").touch()

        def counted(driver: Any, plan: Any) -> Any:
            self.passes += 1
            self.plans.append(list(plan))
            if self.passes > PASSES:
                raise AssertionError(f"more than {PASSES} run-on passes: the passes do not end")
            return run_levels_on(driver, plan)

        monkeypatch.setattr(dataset, "assess_case", assess_case)
        monkeypatch.setattr(dataset, "setup", failing)
        monkeypatch.setattr(dataset, "setup_run_on", running_on)
        monkeypatch.setattr(dataset, "run_levels_on", counted)

    def run(self, caps: int = CAP, held: dict[str, str] | None = None) -> bool:
        self.passes = 0
        self.plans = []
        given = self.held if held is None else held
        caps_of = dict.fromkeys(LEVELS, caps)
        return self.module.run(self.root, self.out, self.candidates, caps_of, 2, given)


@pytest.fixture
def rerun(tmp_path: Path, engine: Engine, monkeypatch: pytest.MonkeyPatch) -> Rerun:
    return Rerun(tmp_path, engine, monkeypatch)


def test_each_candidate_whose_solve_is_its_own_is_solved_and_read_back_by_the_numbers(
    rerun: Rerun,
):
    assert [row["name"] for row in rerun.candidates] == ORDER
    assert [row["solve"] for row in rerun.candidates] == [
        "S0-plain-0",
        "S0-plain-0",
        "S0-plain-2",
        "S0-gated-0",
        "S0-plain-0",
        "S2-plain-0",
    ]
    assert rerun.run() is True
    runs = rerun.engine.runs()
    # Each solve's chain, coarse to fine; S0-gated-0's ends at its failed medium level, and
    # S0-plain-2's grid is refused, so it never runs. Then only the levels that missed run on:
    # S0-plain-0's and S2-plain-0's coarse levels, which missed at their caps, then in a further
    # pass S2-plain-0's medium level, which missed once its coarse level had run on. Its fine
    # miss does not run on, and no level that passed runs on (the dataset's check cases would
    # have run every level of all three).
    expected = [
        *(f"S0-plain-0/{level}" for level in LEVELS),
        "S0-gated-0/coarse",
        "S0-gated-0/medium",
        *(f"S2-plain-0/{level}" for level in LEVELS),
        "S0-plain-0/runon/coarse",
        "S2-plain-0/runon/coarse",
        "S2-plain-0/runon/medium",
    ]
    assert sorted(runs) == sorted(expected)
    for name in ("S0-plain-0", "S0-gated-0", "S2-plain-0"):  # each chain in its order
        mine = [entry for entry in runs if entry.startswith(f"{name}/") and "runon" not in entry]
        assert mine == [
            entry for entry in expected if entry.startswith(f"{name}/") and "runon" not in entry
        ]
    # The run-ons once every chain has ended, the further pass once the first has ended.
    assert sorted(runs[-3:-1]) == ["S0-plain-0/runon/coarse", "S2-plain-0/runon/coarse"]
    assert runs[-1] == "S2-plain-0/runon/medium"
    record = json.loads((rerun.root / "S0-plain-0" / "runon" / "coarse" / "run.json").read_text())
    assert record["iterations"] == 2 * CAP

    # The manifest: a row for every solve in the candidates' order, in the dataset's manifest's
    # columns; a failed solve's holds its inputs alone.
    rows = read_csv(rerun.out / "manifest.csv")
    with (DATASET / "manifest.csv").open() as f:
        assert list(rows[0]) == next(csv.reader(f))
    assert [row["name"] for row in rows] == SOLVES
    by_name = {row["name"]: row for row in rows}
    candidates = {row["name"]: row for row in rerun.candidates}
    for name, row in by_name.items():
        given = candidates[name]
        assert (row["set"], row["seed"], row["family"]) == ("candidate", given["seed"], "4-digit")
        for key in ("m", "p", "t", "alpha_deg", "reynolds"):
            assert float(row[key]) == float(given[key])
    inputs = {"name", "set", "seed", "family", "m", "p", "t", "alpha_deg", "reynolds"}
    for name in ("S0-plain-2", "S0-gated-0"):
        assert {key for key, value in by_name[name].items() if value != ""} == inputs
    first = by_name["S0-plain-0"]
    assert (first["ran_on"], first["missed"], first["flagged"]) == ("coarse", "", "False")
    assert (first["Cl_fine"], first["Cd_fine"], first["check"]) == ("0.52", "0.0101", "False")
    last = by_name["S2-plain-0"]
    assert (last["ran_on"], last["missed"], last["flagged"]) == ("coarse medium", "fine", "True")
    assert last["flag_reason"] == "Cl unsettled on fine"
    # Assessed at the caps first, then at the levels of record: each level that ran on at its
    # run-on copy.
    at_record = {name: paths for name, study, paths in rerun.assessed if study == "study.toml"}
    assert at_record["S0-plain-0"]["coarse"] == "runon/coarse"
    assert at_record["S2-plain-0"] == {
        "coarse": "runon/coarse",
        "medium": "runon/medium",
        "fine": "fine",
    }
    assert {name for name, _, _ in rerun.assessed} == {"S0-plain-0", "S2-plain-0"}

    # The counts, and why each failed solve failed.
    summary = json.loads((rerun.out / "summary.json").read_text())
    assert summary["solves"] == SOLVES
    assert list(summary["failed"]) == ["S0-plain-2", "S0-gated-0"]
    assert summary["failed"]["S0-plain-2"].startswith("its coarse grid: the grid folds")
    assert (
        summary["failed"]["S0-gated-0"] == f"its medium level: return code {runner.SOLVER_FAILED}"
    )
    assert (summary["cases"], summary["flagged"]) == (2, 1)
    assert summary["ran_on"] == {"coarse": 2, "medium": 1, "fine": 0}
    assert summary["check"] == []
    assert summary["assessed_with"]["check_cases"] == 0
    assert summary["assessed_with"]["run_on_levels"] == ["coarse", "medium"]

    # Read back by the frozen judge.py: each candidate judged against its solve's verified values;
    # the two failed solves' candidates not verified.
    target = rerun.numbers / "studies" / "surrogates" / "rerun" / "manifest.csv"
    target.write_bytes((rerun.out / "manifest.csv").read_bytes())
    numbers = judge_script().numbers(rerun.numbers)
    judged = {c["name"]: c for c in numbers["question4"]["candidates"]}
    for name in ("S0-plain-0", "S0-plain-1", "S0-gated-1"):
        verified = judged[name]["verified"]
        assert (verified["Cl"], verified["Cd"], verified["flagged"]) == (0.52, 0.0101, False)
    assert judged["S2-plain-0"]["verified"]["flagged"] is True
    assert judged["S0-plain-2"]["verified"] is None and judged["S0-gated-0"]["verified"] is None
    plain = numbers["question4"]["searches"]["S0"]["plain"]["all"]
    assert (plain["candidates"], plain["solves"], plain["not_verified"]) == (3, 2, 1)


def test_a_start_goes_on_where_the_last_one_stopped(rerun: Rerun):
    # A level with no result (its set-up raised): the stop rule waits, and nothing is written.
    rerun.broken.add(("S2-plain-0", "fine"))
    assert rerun.run() is False
    assert not (rerun.out / "manifest.csv").exists()
    first = rerun.engine.runs()
    assert "S2-plain-0/fine" not in first and not any("runon" in entry for entry in first)
    # Started again, only that level runs; then a run-on with no result, so it waits again.
    rerun.broken.add(("S0-plain-0", "runon/coarse"))
    assert rerun.run() is False
    assert not (rerun.out / "manifest.csv").exists()
    second = rerun.engine.runs()
    assert second[len(first) :] == ["S2-plain-0/fine", "S2-plain-0/runon/coarse"]
    # Started again, only that run-on runs again; then the further pass's run-on has no result.
    rerun.broken.add(("S2-plain-0", "runon/medium"))
    assert rerun.run() is False
    assert not (rerun.out / "manifest.csv").exists()
    third = rerun.engine.runs()
    assert third[len(second) :] == ["S0-plain-0/runon/coarse"]
    # Started once more, only the further pass's run-on runs; no level or run-on that ended,
    # solved or failed, runs again.
    assert rerun.run() is True
    assert rerun.engine.runs()[len(third) :] == ["S2-plain-0/runon/medium"]
    rows = read_csv(rerun.out / "manifest.csv")
    assert [row["name"] for row in rows] == SOLVES
    assert [row["ran_on"] for row in rows] == ["coarse", "", "", "coarse medium"]


def test_a_run_on_that_fails_for_good_leaves_its_level_at_its_cap_and_the_passes_end(
    rerun: Rerun,
):
    # S2-plain-0's coarse level misses at its cap and its run-on fails: the level stays at its
    # cap, where it still misses, and does not run on again (a level runs on once); its medium
    # level passes there, so no further pass is planned. Its solve is not a failed one.
    rerun.failed_on.add(("S2-plain-0", "coarse"))
    assert rerun.run() is True
    runs = rerun.engine.runs()
    assert runs.count("S2-plain-0/runon/coarse") == 1
    assert "S2-plain-0/runon/medium" not in runs
    record = json.loads((rerun.root / "S2-plain-0" / "runon" / "coarse" / "run.json").read_text())
    assert record["returncode"] == runner.SOLVER_FAILED
    row = {row["name"]: row for row in read_csv(rerun.out / "manifest.csv")}["S2-plain-0"]
    assert (row["ran_on"], row["run_on_failed"], row["missed"]) == ("", "coarse", "coarse")
    assert row["flagged"] == "True"
    summary = json.loads((rerun.out / "summary.json").read_text())
    assert list(summary["failed"]) == ["S0-plain-2", "S0-gated-0"]
    assert summary["ran_on"] == {"coarse": 1, "medium": 0, "fine": 0}
    assert summary["run_on_failed"] == {"coarse": 1, "medium": 0, "fine": 0}


def test_a_root_holding_levels_of_other_caps_is_refused_before_anything_runs(rerun: Rerun):
    assert rerun.run() is True
    runs = rerun.engine.runs()
    shown = "levels set up with other inputs or caps .*: remove them, or give a smoke run a --root"
    with pytest.raises(rerun.module.Mismatched, match=shown):
        rerun.run(caps=CAP + 1)
    assert rerun.engine.runs() == runs


def test_a_root_holds_the_levels_of_one_set_of_candidates_and_predictions(rerun: Rerun):
    # The files the re-run starts from are recorded in its root, by their SHA-256, before its
    # first level is set up; a start from other files, or on levels with no such record, is
    # refused: every solve it keeps is of these candidates, after these predictions.
    assert rerun.run() is True
    assert json.loads((rerun.root / "held.json").read_text()) == rerun.held
    runs = rerun.engine.runs()
    with pytest.raises(SystemExit, match="manifest.csv is already there: the candidates are"):
        rerun.run()
    for path in rerun.out.iterdir():
        path.unlink()
    other = rerun.held | {rerun.module.HELD[-1]: "1" * 64}
    shown = "levels set up from other candidates or predictions"
    with pytest.raises(rerun.module.Mismatched, match=shown):
        rerun.run(held=other)
    (rerun.root / "held.json").unlink()
    with pytest.raises(rerun.module.Mismatched, match="levels with no record of the files"):
        rerun.run()
    assert rerun.engine.runs() == runs
    assert not any(rerun.out.iterdir())


def test_a_medium_level_that_misses_at_its_cap_runs_on_in_the_first_pass(rerun: Rerun):
    rerun.medium_at_caps.add("S2-plain-0")
    assert rerun.run() is True
    assert rerun.plans[0] == ["S0-plain-0/coarse", "S2-plain-0/medium"]


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def test_candidates_are_refused_before_a_name_becomes_a_path_unless_they_are_the_runs(
    rerun: Rerun, tmp_path: Path
):
    read = rerun.module.read_candidates
    source = rerun.numbers / "studies" / "surrogates" / "search" / "candidates.csv"
    assert [row["name"] for row in read(source)] == ORDER
    path = tmp_path / "candidates.csv"
    for k, column, value, shown in [
        (0, "name", "../S0-plain-0", "'../S0-plain-0' is not a run of the searches"),
        (1, "name", "S0-plain-0", "S0-plain-0 named twice"),
        (1, "solve", "S0-plain-2", "S0-plain-1's solve is neither its own nor an earlier"),
        (2, "solve", "S1-plain-0", "S0-plain-2's solve is neither its own nor an earlier"),
    ]:
        rows = read_csv(source)
        rows[k][column] = value
        write_csv(path, rows)
        with pytest.raises(SystemExit, match=f"candidates.csv: {shown}"):
            read(path)


IDENTITY = ("-c", "user.name=test", "-c", "user.email=test@example.com")


def git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True)
    return done.stdout.strip()


class Committed:
    """A repository that holds the made-up candidates, committed and pushed, with the re-run's
    script pointed at it."""

    def __init__(self, rerun: Rerun, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        self.module = module = rerun.module
        self.repo = repo = tmp_path / "repo"
        self.here = here = repo / "studies" / "surrogates"
        (here / "search").mkdir(parents=True)
        source = rerun.numbers / "studies" / "surrogates" / "search" / "candidates.csv"
        (here / "search" / "candidates.csv").write_bytes(source.read_bytes())
        git(repo, "init", "-q")
        git(repo, "add", ".")
        git(repo, *IDENTITY, "commit", "-q", "-m", "the candidates")
        git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
        #: The commit the predictions are made from, as ``candidates.py`` records it.
        self.code = {"commit": git(repo, "rev-parse", "HEAD"), "modified": False}
        self.names = [row["name"] for row in rerun.candidates]
        monkeypatch.setattr(module, "REPO", repo)
        monkeypatch.setattr(module, "CANDIDATES", here / "search" / "candidates.csv")
        monkeypatch.setattr(module, "OUT", here / "rerun")
        monkeypatch.setattr(module, "BUILD", here / "build" / "rerun")
        self.smoke = ["--root", str(tmp_path / "smoke"), "--iterations", str(CAP), "--workers", "2"]

    def write_predictions(self) -> None:
        """Each surrogate's predictions of the candidates as ``candidates.py`` writes them: S2's
        none for the candidate whose grid is refused."""
        (self.here / "predictions").mkdir(exist_ok=True)
        for name in self.module.HELD[1:-1]:
            lines = ["name,Cl,Cd"]
            for k, candidate in enumerate(self.names):
                none = Path(name).name.startswith("S2") and candidate == "S0-plain-2"
                lines.append(f"{candidate},," if none else f"{candidate},{0.5 + k / 100},0.01")
            (self.repo / name).write_text("\n".join(lines) + "\n")

    def record(self) -> dict[str, Any]:
        """The predictions' record as ``candidates.py`` writes it, of the files there now: the
        parts the re-run reads."""
        held = self.module.HELD
        return {
            "code": dict(self.code),
            "candidates": {"sha256": digest(self.repo / held[0]), "names": list(self.names)},
            "files": {Path(name).name: digest(self.repo / name) for name in held[1:-1]},
        }

    def commit(self, record: dict[str, Any], message: str = "their record", push: bool = True):
        (self.repo / self.module.HELD[-1]).write_text(json.dumps(record) + "\n")
        git(self.repo, "add", ".")
        git(self.repo, *IDENTITY, "commit", "-q", "-m", message)
        if push:
            git(self.repo, "update-ref", "refs/remotes/origin/main", "HEAD")


def test_the_candidates_are_solved_once_from_a_pushed_commit_with_their_predictions(
    rerun: Rerun, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    committed = Committed(rerun, tmp_path, monkeypatch)
    module, here, repo, smoke = committed.module, committed.here, committed.repo, committed.smoke
    started = "The candidates are solved only from a pushed commit that holds them and their"

    # A smoke run's root is its own: neither where the re-run's cases go nor where its manifest
    # goes, nor one that holds either; and the re-run's cases go in one place.
    for root in (here / "rerun", here / "rerun" / "a", here / "build" / "rerun", here, None):
        given = [] if root is None else ["--root", str(root)]
        with pytest.raises(SystemExit, match="a smoke run's root is its own, apart from"):
            module.main([*given, "--iterations", str(CAP)])
    with pytest.raises(SystemExit, match="--root is for a smoke run"):
        module.main(["--root", str(tmp_path / "smoke")])
    assert not (here / "rerun").exists() and not (here / "build").exists()

    # Their predictions not committed: every prediction must predate every solve.
    with pytest.raises(SystemExit, match=started) as refused:
        module.main(smoke)
    for name in ("S0", "S1", "S2"):
        assert f"predictions/{name}-fine-500-candidates.csv is not committed" in str(refused.value)
    assert "predictions/candidates.json is not committed" in str(refused.value)
    committed.write_predictions()
    # Their record names other files: they are not the predictions it records of these candidates.
    other = committed.record()
    other["candidates"]["sha256"] = "0" * 64
    committed.commit(other, "their predictions", push=False)
    with pytest.raises(SystemExit, match="HEAD is not pushed"):
        module.main(smoke)
    git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    shown = "not the predictions their record has of search/candidates.csv"
    with pytest.raises(SystemExit, match=f"{shown}: .*search/candidates.csv is not the file"):
        module.main(smoke)
    for name in module.HELD[1:-1]:
        record = committed.record()
        record["files"][Path(name).name] = "0" * 64
        committed.commit(record)
        with pytest.raises(SystemExit, match=f"{shown}: {name} is not the file"):
            module.main(smoke)
    committed.commit(committed.record())
    (here / "search" / "candidates.csv").write_text("changed\n")
    with pytest.raises(SystemExit, match="candidates.csv differs from the commit"):
        module.main(smoke)
    git(repo, "checkout", "-q", "--", ".")
    assert rerun.engine.runs() == []

    # A smoke run writes its manifest and summary into its own root, not where the re-run's go;
    # once there, a second start refuses.
    module.main(smoke)
    assert (tmp_path / "smoke" / "manifest.csv").exists()
    assert (tmp_path / "smoke" / "summary.json").exists()
    assert not (here / "rerun").exists()
    with pytest.raises(
        SystemExit, match="manifest.csv is already there: the candidates are solved"
    ):
        module.main(smoke)

    # The re-run: its cases under build/rerun/ at the dataset's caps, the files it starts from
    # recorded there, and its manifest and summary in rerun/.
    module.main(["--workers", "2"])
    build = here / "build" / "rerun"
    levels = sorted(build.glob("*/*/case.json"))
    assert len(levels) == 8  # 3 queued solves; S0-gated-0's chain ends at its failed medium
    for path in levels:
        caps = module.DATASET.ITERATIONS[path.parent.name]
        assert json.loads(path.read_text())["iterations"] == caps
    held = {name: digest(repo / name) for name in module.HELD}
    assert json.loads((build / "held.json").read_text()) == held
    assert (here / "rerun" / "manifest.csv").exists()
    assert (here / "rerun" / "summary.json").exists()


def test_a_record_of_other_candidates_or_files_or_beside_another_solver_is_refused(
    rerun: Rerun, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    committed = Committed(rerun, tmp_path, monkeypatch)
    module, repo, names = committed.module, committed.repo, committed.names
    committed.write_predictions()
    good = committed.record()
    shown = "not the predictions their record has of search/candidates.csv"
    for given, problem in [
        (
            good | {"candidates": good["candidates"] | {"names": names[::-1]}},
            "names other candidates",
        ),
        (good | {"files": dict(list(good["files"].items())[:2])}, "names other files"),
    ]:
        committed.commit(given)
        with pytest.raises(SystemExit, match=f"{shown}: candidates.json {problem}"):
            module.main(committed.smoke)

    # A surrogate's file that its record names, but not each candidate's Cl and Cd in their order:
    # judge.py would refuse it, after the solves.
    path = repo / module.HELD[1]
    header, *rows = path.read_text().splitlines(keepends=True)
    path.write_text(header + "".join(reversed(rows)))
    committed.commit(committed.record())
    wrong = f"{module.HELD[1]}: not each candidate's Cl and Cd, in their order"
    with pytest.raises(SystemExit, match=f"{shown}: {wrong}"):
        module.main(committed.smoke)
    committed.write_predictions()

    # Predictions made with code that differs from their commit, or a solver changed since: the
    # candidates are solved by the code the predictions were made beside, the freeze's.
    solver = "The candidates are solved only by the solver the predictions were made beside"
    committed.commit(good | {"code": committed.code | {"modified": True}})
    with pytest.raises(SystemExit, match=f"{solver}: it was made with code that differs"):
        module.main(committed.smoke)
    dataset = repo / "studies" / "dataset"
    dataset.mkdir(parents=True)
    (dataset / "generate.py").write_text("# the dataset's set-up, changed after the predictions\n")
    committed.commit(good, "the solver changed")
    with pytest.raises(
        SystemExit, match="studies/dataset/generate.py has changed since its commit"
    ):
        module.main(committed.smoke)
    assert rerun.engine.runs() == []
    assert not (tmp_path / "smoke").exists()


def test_a_smoke_root_given_through_a_link_is_refused_as_the_folder_it_is(
    rerun: Rerun, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    module = rerun.module
    here = tmp_path / "repo" / "studies" / "surrogates"
    here.mkdir(parents=True)
    elsewhere = tmp_path / "elsewhere"
    (elsewhere / "rerun").mkdir(parents=True)
    (here / "build").symlink_to(elsewhere)  # build/rerun/ is elsewhere/rerun/
    monkeypatch.setattr(module, "REPO", tmp_path / "repo")
    monkeypatch.setattr(module, "OUT", here / "rerun")
    monkeypatch.setattr(module, "BUILD", here / "build" / "rerun")
    with pytest.raises(SystemExit, match="a smoke run's root is its own, apart from"):
        module.main(["--root", str(elsewhere / "rerun"), "--iterations", str(CAP)])
