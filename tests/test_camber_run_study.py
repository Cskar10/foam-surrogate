"""``studies/camber/run.py``, the camber study's run, end to end on the runner's stand-in for
podman (``fake_engine.py``), with made-up assessments in place of foam-verify's (the stand-in writes
no force history), as ``test_rerun_study`` runs question 4's re-run: which cases are solved and in
what order, the stop rule's run-ons without check cases, a failed solve's row, a start that goes on
where the last one stopped, the files a root's levels were set up from, and the manifest read back
by the study's numbers (``answer.py``). The design is made up: two cases on the 210 line and two on
the 250, one more on the 210 too thick for its grid (the generator refuses it at every level), and
one on the 220 whose medium level fails."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from foam_surrogate import runner
from foam_surrogate.cgrid import LEVELS
from test_dataset_study import Engine, an_assessment
from test_dataset_study import engine as engine  # the runner's stand-in, a fixture

STUDY = Path(__file__).resolve().parent.parent / "studies" / "camber"
DATASET = STUDY.parent / "dataset"
#: The caps of a smoke run, on every level.
CAP = 20
#: More passes of run-ons than any run here needs: a run that takes more never ends.
PASSES = 10
#: The made-up design, in its order: each case's name, t, angle of attack and Reynolds number.
CASES = (
    ("210xx-001", "0.12", "2.0", "3000000.0"),
    ("210xx-002", "0.15", "6.0", "4000000.0"),
    ("210xx-003", "0.35", "4.0", "3000000.0"),
    ("220xx-001", "0.1", "1.0", "2500000.0"),
    ("250xx-001", "0.1", "0.0", "2500000.0"),
    ("250xx-002", "0.16", "8.0", "5000000.0"),
)
NAMES = [name for name, *_ in CASES]
#: The solved cases' fine-grid lift and drag, as the made-up assessments give them.
FINE = {
    "210xx-001": (0.3, 0.009),
    "210xx-002": (0.75, 0.011),
    "250xx-001": (0.2, 0.0085),
    "250xx-002": (1.1, 0.014),
}
#: The levels each solve runs, in its chain's order: 210xx-003's grid is refused, so it never
#: runs, and 220xx-001's chain ends at its failed medium level.
CHAINS = {
    "210xx-001": [f"210xx-001/{level}" for level in LEVELS],
    "210xx-002": [f"210xx-002/{level}" for level in LEVELS],
    "220xx-001": ["220xx-001/coarse", "220xx-001/medium"],
    "250xx-001": [f"250xx-001/{level}" for level in LEVELS],
    "250xx-002": [f"250xx-002/{level}" for level in LEVELS],
}


def load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open() as f:
        return list(csv.DictReader(f))


def design() -> list[dict[str, str]]:
    """The made-up design's rows, as ``design.csv`` holds a case: no m or p, its family its line."""
    rows: list[dict[str, str]] = []
    for name, t, alpha, reynolds in CASES:
        kind = name.split("-")[0]
        rows.append(
            {"name": name, "set": kind, "seed": "7", "family": kind, "m": "", "p": ""}
            | {"t": t, "alpha_deg": alpha, "reynolds": reynolds}
        )
    return rows


def settled(name: str) -> dict[str, Any]:
    """A made-up assessment of a case whose every level settles, at its values in ``FINE``."""
    found = an_assessment("pass")
    found["qoi"]["Cl"]["levels"]["coarse"]["tail_ratio"] = 0.05
    for quantity, value in zip(("Cl", "Cd"), FINE[name], strict=True):
        found["qoi"][quantity]["values"]["fine"] = value
        found["qoi"][quantity]["phi_ext"] = value - 1e-4
    return found


def missed_on(name: str, level: str) -> dict[str, Any]:
    """A made-up assessment of a case whose lift misses on ``level`` alone."""
    found = settled(name)
    found["qoi"]["Cl"]["rule"] = "miss"
    found["qoi"]["Cl"]["levels"][level]["tail_ratio"] = 0.4
    return found


class Run:
    """The run's script on the made-up design, its levels run by the stand-in for podman.
    210xx-001's lift misses on its coarse level at the caps and passes once that has run on.
    250xx-002's misses on its coarse level at the caps, then, that run on, on its medium level (a
    further pass), then, that run on too, on its fine level alone, which does not run on.
    220xx-001's medium level fails, and 210xx-003's grid is refused."""

    def __init__(self, tmp_path: Path, engine: Engine, monkeypatch: pytest.MonkeyPatch):
        self.engine = engine
        self.rows = design()
        self.root = tmp_path / "build"
        self.out = tmp_path / "out"
        self.module = module = load("camber_run", STUDY / "run.py")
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
        #: Cases whose medium level, not their coarse, misses at the caps.
        self.medium_at_caps: set[str] = set()
        #: Each queue handed to the runner, as its chains' levels: the solves', then each pass's
        #: run-ons.
        self.queues: list[list[list[str]]] = []
        #: How many times the last start read the version of the code. A start reads it once;
        #: any later read gives another commit, so a level stamped from one is seen.
        self.reads = 0
        #: The version the made-up run is stamped with, whatever state this tree is in: the real
        #: run starts only from a pushed commit with no tracked file modified.
        self.version: dict[str, Any] = {"commit": "c" * 40, "modified": False}
        #: The files the run starts from, by their SHA-256, and its commit, as its root records
        #: them.
        self.held = {name: "0" * 64 for name in module.HELD} | {"commit": self.version["commit"]}
        dataset = module.DATASET
        setup: Callable[..., None] = module.setup
        setup_run_on: Callable[..., None] = dataset.setup_run_on
        run_levels_on: Callable[..., Any] = dataset.run_levels_on
        run_queue: Callable[..., Any] = runner.run_queue

        def assess_case(root: Path, name: str, paths: dict[str, str], study: str) -> Any:
            self.assessed.append((name, study, dict(paths)))
            if study == dataset.AT_CAPS:
                if name in self.medium_at_caps:
                    return missed_on(name, "medium")
                if name in ("210xx-001", "250xx-002"):
                    return missed_on(name, "coarse")
                return settled(name)
            if name != "250xx-002":
                return settled(name)
            if paths.get("medium") == "runon/medium":
                return missed_on(name, "fine")
            if paths.get("coarse") == "runon/coarse":
                return missed_on(name, "medium")
            return missed_on(name, "coarse")  # its coarse level at its cap: its run-on failed

        def breaks(name: str, level: str) -> None:
            if (name, level) in self.broken:
                self.broken.discard((name, level))
                raise RuntimeError("the engine went away")

        def failing(row: Any, level: str, folder: Path, *rest: Any) -> None:
            breaks(row.name, level)
            setup(row, level, folder, *rest)
            if (row.name, level) == ("220xx-001", "medium"):
                (folder / "FAIL").touch()  # the stand-in fails it as a diverged solver

        def running_on(row: Any, level: str, root: Path, *rest: Any) -> None:
            breaks(row.name, f"runon/{level}")
            setup_run_on(row, level, root, *rest)
            if (row.name, level) in self.failed_on:
                (root / row.name / dataset.RUN_ON_FOLDER / level / "FAIL").touch()

        def code_version() -> dict[str, Any]:
            self.reads += 1
            return (
                dict(self.version) if self.reads == 1 else {"commit": "f" * 40, "modified": False}
            )

        def queued(root: Path, chains: Any, *rest: Any, **given: Any) -> Any:
            self.queues.append([[job.case for job in chain] for chain in chains])
            return run_queue(root, chains, *rest, **given)

        def counted(driver: Any, plan: Any) -> Any:
            self.passes += 1
            self.plans.append(list(plan))
            if self.passes > PASSES:
                raise AssertionError(f"more than {PASSES} run-on passes: the passes do not end")
            return run_levels_on(driver, plan)

        monkeypatch.setattr(dataset, "code_version", code_version)
        monkeypatch.setattr(dataset, "assess_case", assess_case)
        monkeypatch.setattr(module, "setup", failing)
        monkeypatch.setattr(dataset, "setup_run_on", running_on)
        monkeypatch.setattr(dataset, "run_levels_on", counted)
        monkeypatch.setattr(runner, "run_queue", queued)

    def run(self, caps: int = CAP, held: dict[str, str] | None = None) -> bool:
        self.passes = 0
        self.plans = []
        self.reads = 0
        given = self.held if held is None else held
        caps_of = dict.fromkeys(LEVELS, caps)
        return self.module.run(self.root, self.out, self.rows, caps_of, 2, given)


@pytest.fixture
def run(tmp_path: Path, engine: Engine, monkeypatch: pytest.MonkeyPatch) -> Run:
    return Run(tmp_path, engine, monkeypatch)


def test_each_case_is_solved_in_the_design_s_order_as_the_dataset_s_cases_are(run: Run):
    assert run.run() is True
    runs = run.engine.runs()
    # Each solve's chain, coarse to fine. Then only the levels that missed run on: 210xx-001's
    # and 250xx-002's coarse levels, which missed at their caps, then in a further pass
    # 250xx-002's medium level, which missed once its coarse level had run on. Its fine miss does
    # not run on, and no level that passed runs on (no check cases).
    on = ["210xx-001/runon/coarse", "250xx-002/runon/coarse", "250xx-002/runon/medium"]
    assert sorted(runs) == sorted([*(e for chain in CHAINS.values() for e in chain), *on])
    for name, chain in CHAINS.items():
        assert [e for e in runs if e.startswith(f"{name}/") and "runon" not in e] == chain
    # The solves are queued in the design's order, each case's levels coarse to fine, the
    # refused case left out (the runner starts them in that order, some at once).
    assert run.queues[0] == [[f"{name}/{level}" for level in LEVELS] for name in CHAINS]
    # The run-ons once every chain has ended, the further pass once the first has ended.
    assert sorted(runs[-3:-1]) == on[:2] and runs[-1] == on[2]
    assert run.plans == [["210xx-001/coarse", "250xx-002/coarse"], ["250xx-002/medium"]]
    record = json.loads((run.root / "210xx-001" / "runon" / "coarse" / "run.json").read_text())
    assert record["iterations"] == 2 * CAP

    # Each level set up from its case's row of the design, at its cap.
    rows = {row["name"]: row for row in run.rows}
    levels = sorted(run.root.glob("*/*/case.json"))
    assert len(levels) == sum(len(chain) for chain in CHAINS.values())
    for path in levels:
        written = json.loads(path.read_text())
        row = rows[path.parent.parent.name]
        assert (written["level"], written["iterations"]) == (path.parent.name, CAP)
        for key in ("name", "set", "family"):
            assert written[key] == row[key]
        assert (written["seed"], written["m"], written["p"]) == (7, None, None)
        for key in ("t", "alpha_deg", "reynolds"):
            assert written[key] == float(row[key])
        assert (written["commit"], written["modified"]) == (run.version["commit"], False)
    # Every level and run-on is stamped with the one version the start read, under its lock.
    runons = sorted(run.root.glob("*/runon/*/case.json"))
    assert len(runons) == len(on)
    for path in runons:
        stamp = json.loads(path.read_text())["run_on"]
        assert (stamp["commit"], stamp["modified"]) == (run.version["commit"], False)
    assert run.reads == 1

    # The manifest: a row for every case of the design in its order, in the dataset's manifest's
    # columns; a failed solve's holds its inputs alone.
    found = read_csv(run.out / "manifest.csv")
    with (DATASET / "manifest.csv").open() as f:
        assert list(found[0]) == next(csv.reader(f))
    assert [row["name"] for row in found] == NAMES
    for row in found:
        given = rows[row["name"]]
        assert {key: row[key] for key in given} == given
    by_name = {row["name"]: row for row in found}
    inputs = {"name", "set", "seed", "family", "t", "alpha_deg", "reynolds"}
    for name in ("210xx-003", "220xx-001"):
        assert {key for key, value in by_name[name].items() if value != ""} == inputs
    first = by_name["210xx-001"]
    assert (first["ran_on"], first["missed"], first["flagged"]) == ("coarse", "", "False")
    assert (first["Cl_fine"], first["Cd_fine"], first["check"]) == ("0.3", "0.009", "False")
    last = by_name["250xx-002"]
    assert (last["ran_on"], last["missed"], last["flagged"]) == ("coarse medium", "fine", "True")
    assert last["flag_reason"] == "Cl unsettled on fine"
    # Assessed at the caps first, then at the levels of record: each level that ran on at its
    # run-on copy.
    at_record = {name: paths for name, study, paths in run.assessed if study == "study.toml"}
    assert at_record["210xx-001"]["coarse"] == "runon/coarse"
    assert at_record["250xx-002"] == {
        "coarse": "runon/coarse",
        "medium": "runon/medium",
        "fine": "fine",
    }
    assert {name for name, _, _ in run.assessed} == set(FINE)

    # The counts, and why each failed solve failed.
    summary = json.loads((run.out / "summary.json").read_text())
    assert summary["design"] == NAMES
    assert list(summary["failed"]) == ["210xx-003", "220xx-001"]
    assert summary["failed"]["210xx-003"].startswith("its coarse grid: the grid folds")
    assert summary["failed"]["220xx-001"] == f"its medium level: return code {runner.SOLVER_FAILED}"
    assert (summary["cases"], summary["flagged"]) == (4, 1)
    assert summary["ran_on"] == {"coarse": 2, "medium": 1, "fine": 0}
    assert summary["check"] == []
    assert summary["assessed_with"]["check_cases"] == 0
    assert summary["assessed_with"]["run_on_levels"] == ["coarse", "medium"]
    assert summary["started_from"] == run.held


def test_a_start_goes_on_where_the_last_one_stopped(run: Run):
    # A level with no result (its set-up raised): the stop rule waits, and nothing is written.
    run.broken.add(("250xx-002", "fine"))
    assert run.run() is False
    assert not (run.out / "manifest.csv").exists()
    first = run.engine.runs()
    assert "250xx-002/fine" not in first and not any("runon" in entry for entry in first)
    # Started again, only that level runs; then a run-on with no result, so it waits again.
    run.broken.add(("210xx-001", "runon/coarse"))
    assert run.run() is False
    assert not (run.out / "manifest.csv").exists()
    second = run.engine.runs()
    assert second[len(first) :] == ["250xx-002/fine", "250xx-002/runon/coarse"]
    # Started again, only that run-on runs again; then the further pass's run-on has no result.
    run.broken.add(("250xx-002", "runon/medium"))
    assert run.run() is False
    assert not (run.out / "manifest.csv").exists()
    third = run.engine.runs()
    assert third[len(second) :] == ["210xx-001/runon/coarse"]
    # Started once more, only the further pass's run-on runs; no level or run-on that ended,
    # solved or failed, runs again.
    assert run.run() is True
    assert run.engine.runs()[len(third) :] == ["250xx-002/runon/medium"]
    rows = read_csv(run.out / "manifest.csv")
    assert [row["name"] for row in rows] == NAMES
    assert [row["ran_on"] for row in rows] == ["coarse", "", "", "", "", "coarse medium"]


def test_a_run_on_that_fails_for_good_leaves_its_level_at_its_cap_and_the_passes_end(run: Run):
    # 250xx-002's coarse level misses at its cap and its run-on fails: the level stays at its
    # cap, where it still misses, and does not run on again (a level runs on once); its medium
    # level passes there, so no further pass is planned. Its solve is not a failed one.
    run.failed_on.add(("250xx-002", "coarse"))
    assert run.run() is True
    runs = run.engine.runs()
    assert runs.count("250xx-002/runon/coarse") == 1
    assert "250xx-002/runon/medium" not in runs
    record = json.loads((run.root / "250xx-002" / "runon" / "coarse" / "run.json").read_text())
    assert record["returncode"] == runner.SOLVER_FAILED
    row = {row["name"]: row for row in read_csv(run.out / "manifest.csv")}["250xx-002"]
    assert (row["ran_on"], row["run_on_failed"], row["missed"]) == ("", "coarse", "coarse")
    assert row["flagged"] == "True"
    summary = json.loads((run.out / "summary.json").read_text())
    assert list(summary["failed"]) == ["210xx-003", "220xx-001"]
    assert summary["ran_on"] == {"coarse": 1, "medium": 0, "fine": 0}
    assert summary["run_on_failed"] == {"coarse": 1, "medium": 0, "fine": 0}


def test_a_medium_level_that_misses_at_its_cap_runs_on_in_the_first_pass(run: Run):
    run.medium_at_caps.add("250xx-001")
    assert run.run() is True
    assert run.plans[0] == ["210xx-001/coarse", "250xx-002/coarse", "250xx-001/medium"]


def test_a_root_holds_the_levels_of_one_set_of_caps_and_of_the_files_it_started_from(run: Run):
    # The files the run starts from are recorded in its root, by their SHA-256, before its first
    # level is set up; a start from other files, on levels with no such record, or with other
    # caps, is refused before anything runs; and once the manifest is there, a start refuses.
    assert run.run() is True
    assert json.loads((run.root / "held.json").read_text()) == run.held
    runs = run.engine.runs()
    with pytest.raises(SystemExit, match="manifest.csv is already there: the design is solved"):
        run.run()
    for path in run.out.iterdir():
        path.unlink()
    shown = "levels set up with other inputs or caps .*: remove them, or give a smoke run a --root"
    with pytest.raises(run.module.Mismatched, match=shown):
        run.run(caps=CAP + 1)
    other = run.held | {run.module.HELD[-1]: "1" * 64}
    with pytest.raises(run.module.Mismatched, match="from another commit or other files than"):
        run.run(held=other)
    (run.root / "held.json").unlink()
    with pytest.raises(run.module.Mismatched, match="levels with no record of the files"):
        run.run()
    assert run.engine.runs() == runs
    assert not any(run.out.iterdir())


def test_a_start_s_levels_are_stamped_with_the_commit_it_started_from(run: Run):
    # The version a start stamps its levels with is read under the lock, after the files it
    # started from were checked: code that has moved off that commit, or has a tracked file
    # modified, is refused before anything runs or is recorded.
    run.version = {"commit": "d" * 40, "modified": False}
    with pytest.raises(run.module.Mismatched, match="the code is at d{7}, not at c{7}"):
        run.run()
    run.version = {"commit": "c" * 40, "modified": True}
    with pytest.raises(run.module.Mismatched, match="at c{7} with tracked files modified"):
        run.run()
    assert run.engine.runs() == [] and not (run.root / "held.json").exists()
    run.version = {"commit": "c" * 40, "modified": False}
    assert run.run() is True


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


#: The made-up error bar of a solved case's lift and drag: the made-up assessments' U_num, 2e-4,
#: with their iterative ratio of 0.05, or 0.4 on 250xx-002's fine lift, which misses.
U = 2e-4 * math.sqrt(1.0 + 0.05**2)
U_FLAGGED = 2e-4 * math.sqrt(1.0 + 0.4**2)


def predictions() -> list[dict[str, str]]:
    """Both models' made-up predictions of the made-up design. S0-thin's lift is off by half a U
    on every case but 250xx-002, where it is off by three of its U, and its drag by half a U. The
    committed S0's lift is off by 0.05 more than S0-thin's on every case, above and below the CFD
    by turns, so that each case's two errors differ in size by 0.05 exactly when they are taken
    case by case; its drag is off by a tenth of a U. Every spread and d is the same, and finite."""
    rows: list[dict[str, str]] = []
    for index, name in enumerate(NAMES):
        cl, cd = FINE.get(name, (0.5, 0.01))
        thin = 3.0 * U_FLAGGED if name == "250xx-002" else 0.5 * U
        side = 1.0 if index % 2 == 0 else -1.0
        values = {
            "S0": (cl + side * (thin + 0.05), cd + 0.1 * U),
            "S0-thin": (cl + thin, cd + 0.5 * U),
        }
        row = {"name": name}
        for model, (lift, drag) in values.items():
            row |= {
                f"{model}_Cl": repr(lift),
                f"{model}_Cl_sigma": "0.0005",
                f"{model}_Cd": repr(drag),
                f"{model}_Cd_sigma": "1e-05",
                f"{model}_Cm": "-0.05",
                f"{model}_Cm_sigma": "0.0005",
                f"{model}_d": "0.2",
            }
        rows.append(row)
    return rows


def gate(model: str) -> dict[str, Any]:
    thresholds = {"sigma_95": 0.001, "d_95": 0.3}
    return {model: {quantity: {"gate": thresholds} for quantity in ("Cl", "Cd")}}


def files(root: Path, module: ModuleType, rows: list[dict[str, str]]) -> dict[str, str]:
    """Write under ``root`` the made-up files the numbers are worked out from: the design, both
    models' predictions, the gates, their record naming each gate by its SHA-256, and a README
    with a rule. Return what a run that starts from them records of them (``held``)."""
    here = root / "studies" / "camber"
    here.mkdir(parents=True)
    (root / "studies" / "surrogates").mkdir()
    write_csv(here / "design.csv", rows)
    write_csv(here / "predictions.csv", predictions())
    gates = {"S0": root / "studies" / "surrogates" / "gate.json", "S0-thin": here / "gate.json"}
    record: dict[str, Any] = {"models": {}}
    for model, path in gates.items():
        path.write_text(json.dumps(gate(model)))
        named = {
            "file": path.relative_to(root).as_posix(),
            "sha256": module.sha256(path.read_bytes()),
        }
        record["models"][model] = {"gate": named}
    (here / "predictions.json").write_text(json.dumps(record))
    (here / "README.md").write_text("# A made-up study\n\nIts rule.\n\n## Files\n\nIts files.\n")
    held = {name: module.sha256((root / name).read_bytes()) for name in module.HELD}
    return held | {module.README: module.design().rule((root / module.README).read_bytes())}


def test_the_manifest_is_read_back_by_the_numbers(run: Run, tmp_path: Path):
    # The run starts from the made-up files the numbers are worked out from.
    root = tmp_path / "numbers"
    here = root / "studies" / "camber"
    run.held = files(root, run.module, run.rows) | {"commit": run.version["commit"]}
    assert run.run() is True
    for name in ("manifest.csv", "summary.json"):
        (here / name).write_bytes((run.out / name).read_bytes())
    answer = load("camber_answer", STUDY / "answer.py")
    results, text = answer.evaluate(root)
    assert results is not None and text.startswith("# ")
    assert results["run"]["commit"] == run.version["commit"]

    # The failed solves are left out of every number and counted beside it; the flagged case
    # (250xx-002) is left out of the unflagged ones.
    populations = results["populations"]
    assert {key: value["cases"] for key, value in populations.items()} == {
        "all": 4,
        "210": 2,
        "220": 0,
        "240": 0,
        "250": 2,
        "unflagged": 3,
    }
    assert populations["all"]["failed"] == ["210xx-003", "220xx-001"]
    assert populations["220"]["failed"] == ["220xx-001"]

    # Lift: S0-thin's |E|/U is a half on three cases and three on the fourth, so its median over
    # all four is a half, over the 250's two is 1.75; the committed S0's is 0.05 / U more than a
    # half on three cases and 0.05 / U_FLAGGED more than three on the fourth; and S0-thin's |E|
    # is below S0's on every case. Yes over all the cases, the 210's and the unflagged ones; no
    # over the 250's; no answer where no case was solved.
    lift = results["question1"]["S0-thin"]["Cl"]
    assert lift["all"]["ratio_median"]["value"] == pytest.approx(0.5)
    assert lift["250"]["ratio_median"]["value"] == pytest.approx(1.75)
    assert lift["220"]["ratio_median"]["value"] is None
    committed = results["question1"]["S0"]["Cl"]["all"]["ratio_median"]["value"]
    assert committed == pytest.approx(0.5 + 0.05 / U, rel=1e-6)
    answers = {key: found["answer"] for key, found in results["answer"]["Cl"].items()}
    assert answers == {
        "all": "yes",
        "210": "yes",
        "220": None,
        "240": None,
        "250": "no",
        "unflagged": "yes",
    }
    readings = results["answer"]["Cl"]["250"]["readings"]
    assert readings == {"S0": "bigger", "S0-thin": "bigger", "comparison": "better"}
    # The comparison's E is each model's prediction less the fine-grid value. Case by case, the
    # committed S0's |E| is S0-thin's and 0.05, so every resample's difference is -0.05: the
    # interval is a point only where each case's two errors are taken together. S0's errors
    # change sign, so a mean of E rather than of |E| would differ as well.
    thin = (3 * 0.5 * U + 3.0 * U_FLAGGED) / 4
    lift_compared = results["comparison"]["Cl"]["all"]
    means = {model: found["value"] for model, found in lift_compared["mean_abs"].items()}
    assert means == pytest.approx({"S0": thin + 0.05, "S0-thin": thin})
    difference = lift_compared["difference"]
    assert [difference[key] for key in ("value", "low", "high")] == pytest.approx([-0.05] * 3)
    # Drag: S0-thin's |E| is five times the committed S0's on every case, so S0-thin is worse,
    # though its error is not bigger than the CFD's. Each mean is the same on every resample.
    for model, value in (("S0", 0.1 * U), ("S0-thin", 0.5 * U)):
        found = results["comparison"]["Cd"]["all"]["mean_abs"][model]
        assert [found[key] for key in ("value", "low", "high")] == pytest.approx([value] * 3)
    drag = results["answer"]["Cd"]
    assert drag["all"]["readings"] == {
        "S0": "not bigger",
        "S0-thin": "not bigger",
        "comparison": "worse",
    }
    assert {key: found["answer"] for key, found in drag.items()} == {
        "all": "no",
        "210": "no",
        "220": None,
        "240": None,
        "250": "no",
        "unflagged": "no",
    }
    # The text counts each population's cases with its failed ones beside them; the sentence
    # that gives lift's answer names the cases whose readings would make another answer, or
    # none, and why none.
    for cases in ("| 210 (2; 1 failed) |", "| 220 (0; 1 failed) |", "| 250 (2) |"):
        assert cases in text
    # The comparison's table gives the committed S0's mean |E| first, then S0-thin's.
    compared = results["comparison"]["Cd"]["all"]
    cells = [answer.interval(compared["mean_abs"][model]) for model in ("S0", "S0-thin")]
    difference_cell = answer.interval(compared["difference"], 0.0)
    assert (
        f"| all (4; 2 failed) | drag | {cells[0]} | {cells[1]} | {difference_cell} | worse |"
        in text
    )
    paragraphs = [part.replace("\n", " ") for part in text.split("\n\n")]
    sentence = next(part for part in paragraphs if part.startswith("**Lift: yes.**"))
    assert "Over the 250's cases the readings would make no." in sentence
    none = "Over the 220's and the 240's cases the readings make no answer: no case of them was"
    assert none + " solved." in sentence
    assert "the 210's" not in sentence and "unflagged" not in sentence

    # Each file the numbers read is the one the run started from (the README's rule, the text
    # above its "Files"), each gate the one the predictions' record names, and the solves the
    # commit's: a file changed after the run, or a manifest of another commit, is refused.
    surrogates = root / "studies" / "surrogates"
    changes = (
        (here / "design.csv", "studies/camber/design.csv: not the file the run started from"),
        (here / "predictions.csv", "predictions.csv: not the file the run started from"),
        (here / "predictions.json", "predictions.json: not the file the run started from"),
        (here / "README.md", "README.md: its rule is not the one the run started from"),
        (here / "gate.json", "studies/camber/gate.json: not the gate predictions.json names"),
        (surrogates / "gate.json", "surrogates/gate.json: not the gate predictions.json names"),
        (here / "manifest.csv", "manifest.csv: solved from another commit than the run started"),
    )
    for path, refusal in changes:
        given = path.read_bytes()
        if path.name == "README.md":
            changed = given.replace(b"Its rule.", b"Its rules.")
        elif path.name == "manifest.csv":
            changed = given.replace(b"c" * 40, b"e" * 40)
        else:
            changed = given + b"\n"
        assert changed != given
        path.write_bytes(changed)
        with pytest.raises(ValueError, match=refusal):
            answer.evaluate(root)
        path.write_bytes(given)
    # Below its rule, the README is not held.
    (here / "README.md").write_bytes((here / "README.md").read_bytes() + b"More files.\n")
    assert answer.evaluate(root)[1] == text
