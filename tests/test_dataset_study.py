"""The dataset study: its committed design table, the order it runs in and the set-up of a case."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import re
import shutil
import sys
import threading
from pathlib import Path
from types import ModuleType
from typing import Any, NamedTuple

import pytest

from foam_surrogate import runner
from foam_surrogate.cgrid import LEVELS, GridFamily, generate
from foam_surrogate.geometry import Naca4, Naca5

STUDY = Path(__file__).resolve().parent.parent / "studies" / "dataset"
TIMING = STUDY.parent / "timing"
#: The plan's sets and sizes (Week 2, decided 13 Nov): 500 + 50 + 150 + 3 x 30 = 790.
SIZES = {"train": 500, "validation": 50, "test": 150, "thick": 30, "high-alpha": 30, "230xx": 30}


def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("dataset_generate", STUDY / "generate.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


#: The in-distribution design space (the plan's Data generator).
SPACE = {
    "m": (0.0, 0.06),
    "p": (0.2, 0.6),
    "t": (0.08, 0.18),
    "alpha_deg": (-4.0, 10.0),
    "reynolds": (2.0e6, 6.0e6),
}


def inside(row: object, name: str, bounds: tuple[float, float]) -> bool:
    value = getattr(row, name)
    return value is not None and bounds[0] <= value <= bounds[1]


def test_the_design_holds_the_planned_sets_in_sequence_order():
    rows = script().read_design()
    assert len(rows) == 790
    for name, size in SIZES.items():
        members = [row.name for row in rows if row.set == name]
        assert members == [f"{name}-{k:03d}" for k in range(1, size + 1)]


def stratified(rows: list[object], n: int) -> bool:
    """Whether the first ``n`` rows put one value of each input into each of ``n`` equal bins."""
    for name, (low, high) in SPACE.items():
        bins = sorted(int(n * (getattr(row, name) - low) / (high - low)) for row in rows[:n])
        if bins != list(range(n)):
            return False
    return True


def test_any_power_of_two_prefix_of_the_training_set_fills_the_space():
    # A Sobol sequence in its own order: its first 2^k points put one value of each input into
    # each of 2^k equal bins. The run order relies on it, so that wherever the training cases
    # stop, those already run cover the space.
    train = [row for row in script().read_design() if row.set == "train"]
    assert all(stratified(train, 2**k) for k in range(1, 9))


def test_the_sets_are_separate_draws_with_no_case_in_common():
    rows = script().read_design()
    seeds = {row.set: row.seed for row in rows}
    assert len(set(seeds.values())) == len(SIZES)
    assert all(row.seed == seeds[row.set] for row in rows)
    inputs = [(row.family, row.m, row.p, row.t, row.alpha_deg, row.reynolds) for row in rows]
    assert len(set(inputs)) == len(rows)


def test_each_row_s_section_is_of_its_family():
    module = script()
    rows = {row.name: row for row in module.read_design()}
    thick = rows["thick-001"]
    assert thick.m is not None and thick.p is not None
    assert module.section(thick) == Naca4(thick.m, thick.p, thick.t)
    assert module.section(rows["230xx-001"]) == Naca5(rows["230xx-001"].t)


def test_every_section_meshes_on_every_level_without_a_fold():
    # generate() refuses a grid with an inverted or non-convex cell; check every section the
    # dataset runs before any of it runs (about half a minute).
    module = script()
    for row in module.read_design():
        for multiplier in LEVELS.values():
            generate(module.section(row), GridFamily(), multiplier)


def test_the_run_order_puts_the_untimed_sets_first_and_training_last_in_sequence_order():
    module = script()
    rows = module.read_design()
    order = [row.name for row in module.run_order(rows)]
    # The 230xx set, which had no section class when the run started, runs ahead of the
    # training cases, which take any cut.
    expected = [
        f"{name}-{k:03d}"
        for name in ("thick", "high-alpha", "test", "validation", "230xx", "train")
        for k in range(1, SIZES[name] + 1)
    ]
    assert order == expected and len(order) == 790


def test_the_committed_table_is_the_draw_and_is_never_redrawn_over(tmp_path: Path):
    pytest.importorskip("scipy")  # the design group; CI installs only the dev group
    module = script()
    assert (STUDY / "design.csv").read_text() == module.table(module.design())
    fresh = tmp_path / "design.csv"
    module.write_design(fresh)
    assert fresh.read_text() == (STUDY / "design.csv").read_text()
    # The test set is fixed by the committed table: a draw that differs (another seed, another
    # scipy) must not replace it.
    fresh.write_text("name\nsomething else\n")
    with pytest.raises(ValueError, match="differs"):
        module.write_design(fresh)
    assert fresh.read_text() == "name\nsomething else\n"


def test_the_caps_and_the_runs_at_once_are_the_timing_study_s():
    # The decision committed in studies/timing (timings.json, which `make timing` writes).
    decided = json.loads((STUDY.parent / "timing" / "timings.json").read_text())
    module = script()
    assert decided["iterations"] == module.ITERATIONS
    assert decided["dataset"]["concurrency"] == module.WORKERS


def test_a_root_holding_levels_set_up_otherwise_is_found_before_the_queue_starts(tmp_path: Path):
    # A queue skips a level that has finished, so a smoke run's levels at a few dozen iterations
    # would pass for the dataset's own if the dataset ran in the same folder.
    module = script()
    rows = {row.name: row for row in module.read_design()}
    root = tmp_path / "build"
    version = {"commit": "abc1234", "modified": False}
    module.setup(rows["test-001"], "coarse", root / "test-001" / "coarse", 60, version)
    module.setup(rows["test-002"], "fine", root / "test-002" / "fine", 3000, version)
    assert module.mismatched_levels(root, rows, module.ITERATIONS) == ["test-001/coarse"]
    smoke = dict.fromkeys(module.ITERATIONS, 60)
    assert module.mismatched_levels(root, rows, smoke) == ["test-002/fine"]
    # Another commit is no mismatch: the queue goes on after a change to the code.
    assert module.mismatched_levels(root, rows, module.ITERATIONS | {"coarse": 60}) == []
    # Inputs that differ from the design are.
    moved = rows | {"test-002": rows["test-002"]._replace(alpha_deg=1.0)}
    assert module.mismatched_levels(root, moved, module.ITERATIONS | {"coarse": 60}) == [
        "test-002/fine"
    ]
    assert module.mismatched_levels(tmp_path / "nothing yet", rows, module.ITERATIONS) == []
    # A record cut short (its writer stopped as it wrote) is of a level that never ran: it is
    # set up again either way.
    (root / "test-001" / "coarse" / "case.json").write_text('{"name": "test-0')
    assert module.mismatched_levels(root, rows, module.ITERATIONS) == []


def test_a_level_is_set_up_from_its_row_with_the_inputs_and_the_code_beside_it(tmp_path: Path):
    module = script()
    row = next(row for row in module.read_design() if row.name == "test-001")
    folder = tmp_path / "test-001" / "coarse"
    module.setup(row, "coarse", folder, 4000, {"commit": "abc1234", "modified": False})
    assert json.loads((folder / "grid.json").read_text())["ni"] == 480  # the coarse level
    control = (folder / "system" / "controlDict").read_text()
    assert re.search(r"^endTime\s+4000;", control, re.M)
    transport = (folder / "constant" / "transportProperties").read_text()
    assert f"{1.0 / row.reynolds:.16g}" in transport
    written = json.loads((folder / "case.json").read_text())
    assert written == {
        **row._asdict(),
        "level": "coarse",
        "iterations": 4000,
        "commit": "abc1234",
        "modified": False,
    }


def test_a_230xx_level_is_set_up_without_camber_inputs(tmp_path: Path):
    module = script()
    row = next(row for row in module.read_design() if row.name == "230xx-001")
    folder = tmp_path / "230xx-001" / "fine"
    module.setup(row, "fine", folder, 3000, {"commit": "abc1234", "modified": False})
    assert json.loads((folder / "grid.json").read_text())["ni"] == 960  # the fine level
    written = json.loads((folder / "case.json").read_text())
    assert written["family"] == "230xx" and written["m"] is None and written["p"] is None


def test_a_case_runs_as_one_chain_each_level_starting_from_the_one_below():
    module = script()
    rows = [row for row in module.read_design() if row.name in ("thick-001", "test-002")]
    assert module.chains(rows) == [
        [
            runner.Job(f"{name}/coarse"),
            runner.Job(f"{name}/medium", start_from=f"{name}/coarse"),
            runner.Job(f"{name}/fine", start_from=f"{name}/medium"),
        ]
        for name in ("test-002", "thick-001")  # the table's order
    ]


def test_each_out_of_distribution_set_takes_one_input_out_of_range():
    rows = script().read_design()
    for row in rows:
        if row.set in ("train", "validation", "test"):
            assert row.family == "4-digit", row
            assert all(inside(row, name, bounds) for name, bounds in SPACE.items()), row
        elif row.set == "thick":
            assert row.family == "4-digit" and 0.18 < row.t <= 0.24, row
            assert all(inside(row, n, b) for n, b in SPACE.items() if n != "t"), row
        elif row.set == "high-alpha":
            assert row.family == "4-digit" and 10.0 < row.alpha_deg <= 14.0, row
            assert all(inside(row, n, b) for n, b in SPACE.items() if n != "alpha_deg"), row
        else:
            # The NACA 230 mean line is fixed by the designation: no camber inputs.
            assert row.set == "230xx" and row.family == "230xx", row
            assert row.m is None and row.p is None, row
            assert all(inside(row, n, SPACE[n]) for n in ("t", "alpha_deg", "reynolds")), row


class Engine(NamedTuple):
    """The runner's stand-in for podman (``fake_engine.py``): its command and its state folder."""

    command: str
    state: Path

    def runs(self) -> list[str]:
        log = self.state / "calls.log"
        lines = log.read_text().splitlines() if log.exists() else []
        return [line.split()[1] for line in lines if line.startswith("run ")]


@pytest.fixture
def engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Engine:
    state = tmp_path / "state"
    state.mkdir()
    monkeypatch.setenv("FAKE_ENGINE_STATE", str(state))
    command = tmp_path / "fake-podman"
    fake = Path(__file__).resolve().parent / "fake_engine.py"
    command.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{fake}" "$@"\n')
    command.chmod(0o755)
    return Engine(str(command), state)


def test_the_check_cases_are_those_nearest_zero_lift_ties_by_name():
    lift = {"a": 0.3, "b": -0.01, "c": 0.01, "d": 0.002, "e": -0.5}
    assert script().check_cases(lift, 3) == ["d", "b", "c"]


def test_the_run_ons_take_the_check_cases_first_then_each_missed_level_from_the_coarse():
    module = script()
    names = ("thick-001", "test-002", "train-001")
    order = [row for row in module.run_order(module.read_design()) if row.name in names]
    missed = {"thick-001": ["coarse", "fine"], "test-002": ["medium"], "train-001": list(LEVELS)}
    assert module.run_on_plan(order, missed, ["train-001"], ("coarse", "medium")) == [
        "train-001/coarse",  # the check case: every level, whatever it missed
        "train-001/medium",
        "train-001/fine",
        "thick-001/coarse",  # then the chosen levels, the cheapest first, in the run order
        "test-002/medium",
    ]
    every = module.run_on_plan(order, missed, [], tuple(LEVELS))
    assert every[-2:] == ["thick-001/fine", "train-001/fine"]
    assert len(every) == len(set(every)) == 6


def test_a_further_pass_runs_on_the_coarsest_level_of_a_case_that_misses_and_never_ran_on():
    # A level that passed at its cap can miss once another level of its case has run on and moved
    # U_num. One level of a case a pass, its coarsest, so a stop part-way changes nothing that
    # follows; a level runs on once, solved or failed, so the passes end.
    module = script()
    names = ("thick-001", "test-002", "train-001")
    order = [row for row in module.run_order(module.read_design()) if row.name in names]
    chosen = ("coarse", "medium")
    rows = [
        a_row("thick-001", missed="coarse medium fine", ran_on="medium"),  # fine is not chosen
        a_row("test-002", missed="coarse medium"),  # medium waits for its coarse level's run-on
        a_row("train-001", missed="coarse", run_on_failed="coarse"),
    ]
    assert module.further_run_ons(order, rows, chosen) == ["thick-001/coarse", "test-002/coarse"]
    rows[0]["ran_on"], rows[1]["ran_on"] = "medium coarse", "coarse"
    assert module.further_run_ons(order, rows, chosen) == ["test-002/medium"]
    rows[1]["ran_on"] = "coarse medium"
    assert module.further_run_ons(order, rows, chosen) == []


def test_the_stop_rule_waits_on_a_run_on_that_ended_without_a_result(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    # A run-on has ended for good once its copy holds its own final record: solved, or failed for
    # good. Until then (killed, an engine error, or only the level's own record, copied with it)
    # nothing is planned after it, and the next start runs it again first.
    module = script()

    def copy(entry: str, record: dict[str, Any] | None) -> str:
        name, level = entry.split("/")
        folder = tmp_path / name / module.RUN_ON_FOLDER / level
        folder.mkdir(parents=True)
        if record is not None:
            (folder / "run.json").write_text(json.dumps(record))
        return entry

    segments = [{"iterations": 4000}]
    solved = copy("a/coarse", {"returncode": 0, "segments": segments})
    failed = copy("a/medium", {"returncode": runner.SOLVER_FAILED, "segments": segments})
    killed = copy("b/coarse", {"returncode": runner.KILLED, "segments": segments})
    own = copy("b/medium", {"returncode": 0})
    empty = copy("c/coarse", None)
    assert not module.waits(tmp_path, [solved, failed])
    assert caplog.text == ""
    assert module.waits(tmp_path, [solved, killed, own, empty, failed])
    assert (
        "the stop rule waits: 3 run-ons ended without a result (b/coarse, b/medium, c/coarse); "
        f"see queue.log in {tmp_path}" in caplog.text
    )


def test_a_run_on_is_set_up_as_a_copy_of_the_level_ending_at_twice_its_cap(tmp_path: Path):
    module = script()
    row = next(row for row in module.read_design() if row.name == "test-001")
    level = tmp_path / "test-001" / "medium"
    module.setup(row, "medium", level, 3000, {"commit": "abc1234", "modified": False})
    module.setup_run_on(row, "medium", tmp_path, 3000, {"commit": "def5678", "modified": True})
    copy = tmp_path / "test-001" / "runon" / "medium"
    assert re.search(r"^endTime\s+6000;", (copy / "system" / "controlDict").read_text(), re.M)
    assert re.search(r"^endTime\s+3000;", (level / "system" / "controlDict").read_text(), re.M)
    assert (copy / "constant" / "polyMesh" / "points").read_bytes() == (
        level / "constant" / "polyMesh" / "points"
    ).read_bytes()
    written = json.loads((copy / "case.json").read_text())
    assert written["iterations"] == 3000 and written["commit"] == "abc1234"  # the level's own
    assert written["run_on"] == {"iterations": 6000, "commit": "def5678", "modified": True}


def test_a_run_on_redoes_a_copy_that_never_ended_and_keeps_one_that_did(
    tmp_path: Path, engine: Engine
):
    module = script()
    row = next(row for row in module.read_design() if row.name == "test-001")
    root, version = tmp_path / "build", {"commit": "abc1234", "modified": False}

    def prepare(job: runner.Job) -> None:
        module.setup(row, "coarse", root / job.case, 20, version)

    runner.run_queue(root, [[runner.Job("test-001/coarse")]], prepare, 1, engine.command)
    # A copy set up but never solved (its driver killed outright) holds the level's own record,
    # which ended: it must not pass for a run-on that ended.
    module.setup_run_on(row, "coarse", root, 20, version)
    copy = root / "test-001" / "runon" / "coarse"
    assert module.run_on_record(copy) is None

    caps = {level: 20 for level in LEVELS}
    driver = module.Driver(
        root, {"test-001": row}, caps, version, 1, engine.command, threading.Event()
    )
    module.run_levels_on(driver, ["test-001/coarse"])
    record = module.run_on_record(copy)
    assert record is not None and record["returncode"] == 0 and record["iterations"] == 40
    assert [segment["from_time"] for segment in record["segments"]] == ["0", "20"]
    assert json.loads((root / "test-001" / "coarse" / "run.json").read_text())["iterations"] == 20
    assert module.level_paths(root / "test-001") == {
        "coarse": "runon/coarse",
        "medium": "medium",
        "fine": "fine",
    }
    assert module.failed_run_ons(root / "test-001") == []
    before = engine.runs()
    module.run_levels_on(driver, ["test-001/coarse"])
    assert engine.runs() == before == ["test-001/coarse", "test-001/runon/coarse"]


def test_a_run_on_that_failed_is_kept_as_failed_and_the_level_stays_at_its_cap(tmp_path: Path):
    folder = tmp_path / "test-001"
    records: list[tuple[str, dict[str, Any]]] = [
        ("coarse", {"returncode": 0}),
        ("runon/coarse", {"returncode": 13, "segments": [{}, {}]}),  # diverged while running on
        ("runon/medium", {"returncode": 0, "segments": [{}, {}]}),
        ("runon/fine", {"returncode": 0}),  # copied, never run on
    ]
    for path, record in records:
        (folder / path).mkdir(parents=True, exist_ok=True)
        (folder / path / "run.json").write_text(json.dumps(record))
    module = script()
    assert module.level_paths(folder) == {
        "coarse": "coarse",
        "medium": "runon/medium",
        "fine": "fine",
    }
    assert module.failed_run_ons(folder) == ["coarse"]


def test_the_stop_rule_waits_for_every_chain_to_end(tmp_path: Path):
    module = script()
    rows = [row for row in module.read_design() if row.name in ("test-001", "test-002", "test-003")]
    records = {
        "test-001": (0, 0, 0),  # solved
        "test-002": (0, 13),  # failed for good at medium: its fine level never runs
        "test-003": (0, 137),  # stopped at medium: no result yet
    }
    for name, codes in records.items():
        for level, code in zip(LEVELS, codes, strict=False):
            (tmp_path / name / level).mkdir(parents=True)
            (tmp_path / name / level / "run.json").write_text(json.dumps({"returncode": code}))
    assert module.unended(tmp_path, rows) == ["test-003"]
    assert [row.name for row in rows if module.solved(tmp_path, row.name)] == ["test-001"]


def test_a_second_driver_on_the_same_root_refuses_to_start(tmp_path: Path):
    module = script()
    busy = pytest.raises(module.DriverBusy, match="another driver")
    with module.sole_driver(tmp_path), busy, module.sole_driver(tmp_path):
        pass
    with module.sole_driver(tmp_path):  # free again once the first let go
        pass


def test_the_manifest_refuses_a_root_with_no_solved_case(tmp_path: Path):
    target = tmp_path / "here"
    target.mkdir()
    (target / "summary.json").write_text("committed")
    with pytest.raises(ValueError, match="no solved case"):
        script().write_manifest(tmp_path / "empty", target)
    assert (target / "summary.json").read_text() == "committed"


def published(folder: Path) -> Path:
    """A copy of the committed manifests, their summaries, ``summary.md`` and the README."""
    folder.mkdir()
    for name in ("manifest-caps.csv", "manifest.csv", "summary-caps.json", "summary.json"):
        shutil.copy(STUDY / name, folder / name)
    for name in ("summary.md", "README.md"):
        shutil.copy(STUDY / name, folder / name)
    return folder


def test_the_summary_command_writes_the_readme_s_counts_from_the_committed_manifests_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # The README's numbers come from the committed manifests, never by hand, and anyone can
    # write them again without the solver output in build/.
    module = script()
    here = published(tmp_path / "here")
    monkeypatch.setattr(module, "HERE", here)
    module.main(["summary"])
    for name in ("summary.md", "README.md"):
        assert (here / name).read_text() == (STUDY / name).read_text()


def test_each_committed_summary_counts_its_committed_manifest_of_the_whole_design():
    module = script()
    designed = [row.name for row in module.read_design()]
    for suffix in ("-caps", ""):
        rows = module.read_manifest((STUDY / f"manifest{suffix}.csv").read_text())
        assert [row["name"] for row in rows] == designed
        counts = json.loads((STUDY / f"summary{suffix}.json").read_text())
        assert counts.pop("assessed_with") == json.loads(json.dumps(module.assessed_with()))
        assert counts == json.loads(json.dumps(module.summary(rows)))


def test_the_manifest_command_writes_nothing_from_a_root_without_the_whole_design(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # The committed manifests describe all 790 cases: a smoke run's root, or a mistyped one,
    # must leave them, and the README's counts, as they are.
    module = script()
    here = published(tmp_path / "here")
    before = {path.name: path.read_bytes() for path in here.iterdir()}
    monkeypatch.setattr(module, "HERE", here)
    root, _, _ = timed_root(tmp_path)  # three of the designed cases, solved
    with pytest.raises(SystemExit, match="787 designed cases"):
        module.main(["manifest", "--root", str(root)])
    missing = tmp_path / "no-such-root"
    with pytest.raises(SystemExit, match="not a folder"):
        module.main(["manifest", "--root", str(missing)])
    assert not missing.exists()
    assert {path.name: path.read_bytes() for path in here.iterdir()} == before


def test_the_manifest_command_refuses_a_root_a_driver_holds(tmp_path: Path):
    # Run while the driver ran on, it would write a mix of capped and run-on levels.
    module = script()
    root = tmp_path / "build"
    with module.sole_driver(root), pytest.raises(SystemExit, match="another driver"):
        module.main(["manifest", "--root", str(root)])


#: What the verdicts are worked out with: foam-verify's version and the commit it is installed
#: from (uv.lock), and the stop rule as the timing study fixed it (u_it at most U_num/100, the last
#: third's change at most U_num/10, on lift and drag), with a missed level run on once to twice its
#: cap and the ten check cases run on whatever the rule found.
ASSESSED_WITH = {
    "foam_verify": "0.1.0",
    "foam_verify_commit": "d9c875d9daf682ce95c46506a11c507294b88de7",
    "judged": ["Cd", "Cl"],
    "tail": 1 / 3,
    "u_it_limit": 0.01,
    "tail_limit": 0.1,
    "run_on_factor": 2,
    "check_cases": 10,
}

#: Committed timed cases that stand in for designed ones: their levels are real, solved runs.
TIMED = ("2412-a4-re3", "6218-a8-re4", "t08-am4-re2")


def timed_root(tmp_path: Path) -> tuple[Path, list[Any], dict[str, Any]]:
    """A root holding the first three designed cases with the timing study's committed runs as
    their levels, the first case's fine level run on in its copy (two segments, its own commit).
    Returns the root, the rows and, by case, the timing study's committed assessment of the runs:
    a record the dataset's assessment did not write."""
    module = script()
    rows = module.read_design()[:3]
    timings = json.loads((TIMING / "timings.json").read_text())["cases"]
    committed = {timed["case"]: timed for timed in timings}
    root = tmp_path / "build"
    for row, name in zip(rows, TIMED, strict=True):
        for level in LEVELS:
            folder = root / row.name / level
            shutil.copytree(TIMING / name / level, folder)
            inputs = {**row._asdict(), "level": level, "commit": "abc1234", "modified": False}
            (folder / "case.json").write_text(json.dumps(inputs))
    first = rows[0].name
    copy = root / first / "runon" / "fine"
    shutil.copytree(root / first / "fine", copy)
    record = json.loads((copy / "run.json").read_text())
    segments = [{"from_time": "0"}, {"from_time": "3000"}]
    (copy / "run.json").write_text(json.dumps({**record, "segments": segments}))
    inputs = json.loads((copy / "case.json").read_text())
    inputs["run_on"] = {"iterations": 6000, "commit": "def5678", "modified": False}
    (copy / "case.json").write_text(json.dumps(inputs))
    expected = {row.name: committed[name] for row, name in zip(rows, TIMED, strict=True)}
    return root, rows, expected


def number(text: str) -> float | None:
    """A manifest cell as a number, None when blank."""
    return None if text == "" else float(text)


def test_the_manifest_is_each_solved_case_assessed_at_its_levels_of_record(tmp_path: Path):
    root, rows, expected = timed_root(tmp_path)
    target = tmp_path / "here"
    target.mkdir()
    counts = script().write_manifest(root, target)
    with (target / "manifest.csv").open() as f:
        written = list(csv.DictReader(f))
    assert [found["name"] for found in written] == [row.name for row in rows]
    for found in written:
        timed = expected[found["name"]]
        for level in LEVELS:
            assert int(found[f"{level}_iterations"]) == timed["levels"][level]["iterations"]
            seconds = timed["levels"][level]["solver_seconds"]
            assert float(found[f"{level}_solver_seconds"]) == pytest.approx(seconds)
        for quantity, qoi in timed["qoi"].items():
            assert found[f"{quantity}_verdict"] == qoi["verdict"]
            assert found[f"{quantity}_rule"] == qoi["rule"]
            for key in ("phi_ext", "u_num", "observed_order"):
                value = number(found[f"{quantity}_{key}"])
                assert value == (None if qoi[key] is None else pytest.approx(qoi[key], rel=1e-9))
    # The first case's fine level is at its run-on copy, which adds its commit.
    assert [(f["ran_on"], f["commit"], f["run_on_failed"]) for f in written] == [
        ("fine", "abc1234 def5678", ""),
        ("", "abc1234", ""),
        ("", "abc1234", ""),
    ]
    assert [f["check"] for f in written] == ["True"] * 3  # three cases, all among the ten
    assert counts["cases"] == 3 and counts["check"] == [row.name for row in rows]
    assert counts["ran_on"] == {"coarse": 0, "medium": 0, "fine": 1}
    assert [f["missed"] for f in written] == ["", "", ""]  # the timed cases pass on every level
    assert [(f["flagged"], f["flag_reason"]) for f in written] == [("False", "")] * 3
    assert counts["missed"] == {"coarse": 0, "medium": 0, "fine": 0}
    assert counts["left"] == {"coarse": 0, "medium": 0, "fine": 0}
    assert counts["run_on_hours"] == {"coarse": 0.0, "medium": 0.0, "fine": 0.0}
    assert counts["assessed_with"] == ASSESSED_WITH
    assert json.loads((target / "summary.json").read_text()) == json.loads(json.dumps(counts))


def test_the_rows_of_some_cases_are_their_rows_in_the_whole_manifest(tmp_path: Path):
    # After a further pass the driver assesses again only the cases that ran.
    module = script()
    root, rows, _ = timed_root(tmp_path)
    whole = module.manifest_rows(root)
    some = module.manifest_rows(root, names={rows[2].name, rows[0].name})
    assert module.manifest_csv(some) == module.manifest_csv([whole[0], whole[2]])


def an_assessment(cl_rule: str = "miss") -> dict[str, Any]:
    """What ``assess.assess`` gives for a case: lift misses on the coarse level (a creep)."""

    def qoi(fine: float, medium: float, coarse: float, rule: str) -> dict[str, Any]:
        ratios = {"u_it": 1e-7, "tail_change": 1e-6, "u_it_ratio": 0.005, "tail_ratio": 0.05}
        return {
            "values": {"fine": fine, "medium": medium, "coarse": coarse},
            "verdict": "divergence" if rule == "no U_num" else "monotonic_convergence",
            "observed_order": 2.1,
            "phi_ext": fine - 1e-4,
            "u_num": None if rule == "no U_num" else 2e-4,
            "u_num_relative": None,
            "levels": {level: dict(ratios) for level in LEVELS},
            "rule": rule,
        }

    found: dict[str, Any] = {
        "levels": {
            level: {"cells": 1, "iterations": it, "solver_seconds": s, "seconds_per_iteration": 0}
            for level, it, s in (
                ("coarse", 8000, 1100.0),
                ("medium", 3000, 1150.0),
                ("fine", 3000, 2800.0),
            )
        },
        "qoi": {
            "Cd": qoi(0.0101, 0.0103, 0.0108, "pass"),
            "Cl": qoi(0.52, 0.521, 0.525, cl_rule),
            "Cm": qoi(-0.1, -0.1, -0.1, "not judged"),
        },
    }
    found["qoi"]["Cl"]["levels"]["coarse"]["tail_ratio"] = 0.4
    return found


def files(commits: dict[str, str]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Each level's run record and set-up record, with the commit each level was set up at."""
    image = "docker.io/opencfd/openfoam-default@sha256:33fb"
    records = {
        level: {"cpu": "Intel(R) Core(TM) Ultra 9 290HX Plus", "image": image} for level in LEVELS
    }
    inputs = {level: {"commit": commit, "modified": False} for level, commit in commits.items()}
    return records, inputs


def test_a_manifest_row_holds_the_inputs_the_values_the_grid_study_and_the_rule():
    module = script()
    row = next(row for row in module.read_design() if row.name == "test-001")
    paths = {"coarse": "runon/coarse", "medium": "medium", "fine": "fine"}
    records, inputs = files({"coarse": "bbb", "medium": "aaa", "fine": "aaa"})
    inputs["coarse"]["run_on"] = {"iterations": 8000, "commit": "ccc", "modified": False}
    found = module.manifest_row(row, an_assessment(), paths, records, inputs, True, ["fine"])
    assert {key: found[key] for key in ("name", "set", "m", "alpha_deg", "reynolds")} == {
        "name": "test-001",
        "set": "test",
        "m": row.m,
        "alpha_deg": row.alpha_deg,
        "reynolds": row.reynolds,
    }
    assert found["check"] is True and found["ran_on"] == "coarse"
    assert found["run_on_failed"] == "fine"
    assert found["coarse_iterations"] == 8000 and found["fine_solver_seconds"] == 2800.0
    assert (found["Cl_coarse"], found["Cl_medium"], found["Cl_fine"]) == (0.525, 0.521, 0.52)
    assert found["Cl_phi_ext"] == pytest.approx(0.5199) and found["Cl_u_num"] == 2e-4
    assert found["Cl_observed_order"] == 2.1 and found["Cl_verdict"] == "monotonic_convergence"
    assert (found["Cd_rule"], found["Cl_rule"], found["Cm_rule"]) == ("pass", "miss", "not judged")
    assert found["Cl_coarse_tail_ratio"] == 0.4 and found["Cd_fine_u_it_ratio"] == 0.005
    assert "Cm_coarse_tail_ratio" not in found  # not judged, so not part of the rule's numbers
    assert found["flagged"] is True and found["missed"] == "coarse"
    assert found["flag_reason"] == "Cl unsettled on coarse"
    assert found["core_seconds"] == 1100.0 + 1150.0 + 2800.0
    assert found["commit"] == "aaa bbb ccc" and found["modified"] is False
    assert found["image"].endswith("sha256:33fb") and found["cpu"].startswith("Intel")


def test_the_manifest_at_the_caps_is_kept_beside_the_final_one(tmp_path: Path):
    # The run-ons start from the levels at their caps: that state is read against the final one.
    root, rows, _ = timed_root(tmp_path)
    target = tmp_path / "here"
    target.mkdir()
    module = script()
    final = module.write_manifest(root, target)
    caps = module.write_manifest(root, target, at_caps=True)
    with (target / "manifest-caps.csv").open() as f:
        written = list(csv.DictReader(f))
    # At the caps the first case's fine level is the level itself, without its run-on's commit.
    assert [(f["name"], f["ran_on"], f["commit"]) for f in written] == [
        (row.name, "", "abc1234") for row in rows
    ]
    assert caps["ran_on"] == {"coarse": 0, "medium": 0, "fine": 0}
    assert final["ran_on"] == {"coarse": 0, "medium": 0, "fine": 1}
    assert json.loads((target / "summary-caps.json").read_text()) == json.loads(json.dumps(caps))
    assert json.loads((target / "summary.json").read_text()) == json.loads(json.dumps(final))


def test_a_flagged_case_says_why_in_one_line():
    module = script()
    row = next(row for row in module.read_design() if row.name == "test-001")
    plain = {level: level for level in LEVELS}
    records, inputs = files({level: "aaa" for level in LEVELS})
    found = {
        rule: module.manifest_row(row, an_assessment(rule), plain, records, inputs, False)
        for rule in ("pass", "miss", "no U_num")
    }
    assert {rule: (f["flagged"], f["flag_reason"]) for rule, f in found.items()} == {
        "pass": (False, ""),
        "miss": (True, "Cl unsettled on coarse"),
        "no U_num": (True, "Cl no U_num (divergence)"),
    }


def test_a_level_that_ran_on_or_failed_to_is_not_counted_again_in_the_run_on_hours():
    # A level runs on once: one that still misses at its run-on copy, or whose run-on failed,
    # has no run-on left.
    module = script()
    row = next(row for row in module.read_design() if row.name == "test-001")
    records, inputs = files({level: "aaa" for level in LEVELS})
    plain = {level: level for level in LEVELS}
    paths = plain | {"coarse": "runon/coarse"}
    ran = module.manifest_row(row, an_assessment("miss"), paths, records, inputs, False)
    failed = module.manifest_row(
        row, an_assessment("miss"), plain, records, inputs, False, ["coarse"]
    )
    counts = module.summary([ran, failed])
    assert counts["missed"] == {"coarse": 2, "medium": 0, "fine": 0}
    assert counts["left"] == {"coarse": 0, "medium": 0, "fine": 0}
    assert counts["run_on_hours"] == {"coarse": 0.0, "medium": 0.0, "fine": 0.0}


def test_the_summary_counts_the_rule_s_verdicts_the_flags_and_the_run_ons():
    module = script()
    design = {row.name: row for row in module.read_design()}
    plain = {level: level for level in LEVELS}
    records, inputs = files({level: "aaa" for level in LEVELS})
    rows = [
        module.manifest_row(
            design["test-001"], an_assessment("pass"), plain, records, inputs, False
        ),
        module.manifest_row(
            design["test-002"],
            an_assessment("miss"),
            plain | {"fine": "runon/fine"},
            records,
            inputs,
            True,
        ),
        module.manifest_row(
            design["train-001"], an_assessment("no U_num"), plain, records, inputs, False
        ),
    ]
    assert module.summary(rows) == {
        "cases": 3,
        "flagged": 2,
        "rule": {"Cd": {"pass": 3}, "Cl": {"miss": 1, "no U_num": 1, "pass": 1}},
        "sets": {"test": {"cases": 2, "flagged": 1}, "train": {"cases": 1, "flagged": 1}},
        "ran_on": {"coarse": 0, "medium": 0, "fine": 1},
        "run_on_failed": {"coarse": 0, "medium": 0, "fine": 0},
        "check": ["test-002"],
        # test-002's lift misses on its coarse level; running it on costs its 1,100 s again
        "missed": {"coarse": 1, "medium": 0, "fine": 0},
        "left": {"coarse": 1, "medium": 0, "fine": 0},
        "run_on_hours": {"coarse": pytest.approx(1100.0 / (12 * 3600)), "medium": 0.0, "fine": 0.0},
    }


def a_row(name: str, check: bool = False, **cells: Any) -> dict[str, Any]:
    """A manifest row as ``read_manifest`` gives it: a case that passes the rule on every level at
    its cap, each level 1,200 solver seconds, with ``cells`` over it."""
    row: dict[str, Any] = {"name": name, "set": name.rsplit("-", 1)[0], "check": check}
    row |= {"flagged": False, "missed": "", "ran_on": "", "run_on_failed": "", "flag_reason": ""}
    row |= {f"{level}_solver_seconds": 1200.0 for level in LEVELS} | {"core_seconds": 3600.0}
    for q in ("Cd", "Cl"):
        row |= {f"{q}_rule": "pass", f"{q}_verdict": "monotonic_convergence"}
        row |= {f"{q}_phi_ext": 0.5, f"{q}_u_num": 1e-3, f"{q}_observed_order": 2.0}
    return row | cells


def lift_misses(levels: str) -> dict[str, Any]:
    return {"flagged": True, "missed": levels, "Cl_rule": "miss"}


def ran_on(levels: str) -> dict[str, Any]:
    """The levels run on, each costing its 1,200 solver seconds again."""
    return {"ran_on": levels} | {f"{level}_solver_seconds": 2400.0 for level in levels.split()}


#: Drag misses on the fine level; lift's grid study diverges, so it has no U_num.
NO_U_NUM: dict[str, Any] = {
    **{"flagged": True, "missed": "fine", "Cd_rule": "miss", "Cl_rule": "no U_num"},
    **{"Cl_verdict": "divergence", "Cl_phi_ext": None, "Cl_u_num": None, "Cl_observed_order": None},
}

#: Each case at its caps and at its levels of record.
CASES: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {
    "train-001": ({}, {}),
    "train-002": (lift_misses("coarse"), ran_on("coarse")),  # cleared by its run-on
    "train-003": (lift_misses("medium"), lift_misses("medium") | ran_on("medium")),
    # its medium level's run-on moves U_num, and the coarse level, untouched, now misses
    "train-004": (lift_misses("medium"), lift_misses("coarse") | ran_on("medium")),
    # as train-004, and the medium level still misses after its run-on: counted as untouched
    "train-005": (lift_misses("medium"), lift_misses("coarse medium") | ran_on("medium")),
    # as train-004, its coarse level run on in a further pass: cleared
    "train-006": (lift_misses("medium"), ran_on("coarse medium")),
    "test-001": (lift_misses("fine"), lift_misses("fine")),  # fine levels do not run on
    "test-002": (lift_misses("coarse"), lift_misses("coarse") | {"run_on_failed": "coarse"}),
    "test-003": (NO_U_NUM, NO_U_NUM),
}
#: A check case: every level runs on; lift's φ_ext moves by 0.4 of its U_num at the caps, and its
#: U_num shrinks to a fifth, so the move is twice the U_num of record.
CHECK: tuple[dict[str, Any], dict[str, Any]] = (
    lift_misses("fine"),
    lift_misses("fine") | ran_on("coarse medium fine") | {"Cl_phi_ext": 0.5004, "Cl_u_num": 2e-4},
)


def test_the_counts_text_tells_what_ran_on_from_what_did_not():
    module = script()
    caps = [a_row(name, **before) for name, (before, _) in CASES.items()]
    final = [a_row(name, **after) for name, (_, after) in CASES.items()]
    caps.append(a_row("thick-001", True, **CHECK[0]))
    final.append(a_row("thick-001", True, **CHECK[1], Cl_observed_order=6.0))
    text = module.summary_text(caps, final, {"case_seconds": 3000.0, "concurrency": 12})
    for sentence in (
        # one split at the caps and at the levels of record: no U_num first
        "9 of the 10 cases are flagged: 1 have no U_num on lift or drag (1 of them also miss on a "
        "level), and 8 more miss on a level.",
        # train-006's coarse level ran on in a further pass, each level forecast at 1,200 s
        "9 levels ran on (coarse 3, medium 5, fine 1): every level of the 1 check cases, forecast "
        "at 0.08 hours, and the coarse and medium levels of the others that missed at the caps, "
        "0.14 hours, and 1 more that missed only once another level of its case had run on, 0.03 "
        "hours; 0.25 hours in all.",
        "and 1 failed.",
        "7 of the 10 cases are flagged (9 at the caps): 2 cleared and none newly flagged. Of the "
        "7, 1 have no U_num on lift or drag (1 of them also miss on a level). Of the other 6, 2 "
        "miss on a coarse or medium level that did not run on (1 of them also still miss on a "
        "level that ran on); of the rest, 2 still miss on a level that ran on, 1 miss on a level "
        "whose run-on failed and 1 miss on the fine level alone, which did not run on.",
        # a failed run-on is not left to run; train-004's and train-005's coarse levels passed
        "The levels that miss and have not run on: coarse 2 (0.1 hours), medium 0 (0.0 hours), "
        "fine 2 (0.1 hours). With the default `--run-on`, the coarse and medium ones are left for "
        "the next `generate.py run`; 2 of the 2 passed at the caps and missed once another level "
        "of their case had run on and moved U_num.",
        "| train | 6 | 5 | 3 |",
        "every level run on to twice its cap whatever the rule found: 1 of them flagged at the "
        "caps and 1 at the levels of record.",
        "| thick-001 | pass → pass | 0.00 | 0.00 | 1.00 | 2.0 → 2.0 |",
        "| thick-001 | miss → miss | 0.40 | 2.00 | 0.20 | 2.0 → 6.0 |",
        "φ_ext moved by at most 0.00 of drag's U_num at the caps (thick-001) and 0.40 of lift's "
        "(thick-001); against the U_num of record, by at most 0.00 of drag's (thick-001) and 2.00 "
        "of lift's (thick-001).",
        "A case cost 3,600 core-seconds at its caps",
        "(`timings.json`): 20% more. In all, 10 core-hours at the caps and 3 more for the run-ons.",
    ):
        assert sentence in text


def test_a_level_not_judged_at_its_cap_is_not_said_to_have_passed_there():
    # Lift had no U_num at the caps, so no level was judged on it: when lift misses on the coarse
    # level after the medium level's run-on, that level did not pass at its cap.
    module = script()
    before: dict[str, Any] = NO_U_NUM | {"missed": "medium", "Cd_rule": "miss"}
    after = lift_misses("coarse") | ran_on("medium")
    text = module.summary_text(
        [a_row("train-001", **before)],
        [a_row("train-001", **after)],
        {"case_seconds": 3000.0, "concurrency": 12},
    )
    assert "left for the next `generate.py run`; 0 of the 1 passed at the caps" in text


def test_a_check_case_whose_run_on_failed_says_so_in_its_row():
    module = script()
    caps = [a_row("thick-001", True, **lift_misses("fine"))]
    after = lift_misses("fine") | ran_on("medium fine") | {"run_on_failed": "coarse"}
    lines = module.check_text(caps, [a_row("thick-001", True, **after)])
    assert "| thick-001 | run-on failed: coarse | | | | |" in lines


def test_a_check_case_without_phi_ext_says_why_and_is_left_out_of_the_largest_moves():
    # Lift's grid study oscillates at the levels of record: a U_num, but no φ_ext or order.
    module = script()
    caps = [a_row("thick-001", True, **lift_misses("fine"))]
    oscillating = {"Cl_verdict": "oscillatory_convergence", "Cl_phi_ext": None}
    after = lift_misses("fine") | ran_on("coarse medium fine") | oscillating
    lines = module.check_text(caps, [a_row("thick-001", True, **after, Cl_observed_order=None)])
    assert (
        "| thick-001 | miss → miss (oscillatory convergence) | none | none | 1.00 | 2.0 → none |"
        in (lines)
    )
    assert "Lift has a φ_ext at the caps and of record on 0 of the 1 (not thick-001)." in lines


def test_the_run_on_hours_add_up_the_same_on_every_python():
    # Python 3.12's sum() compensates float rounding and 3.11's does not (CI runs both): the
    # committed counts must not depend on which one wrote them.
    module = script()
    rows = [
        a_row(f"train-{i:03d}", **lift_misses("coarse"), coarse_solver_seconds=0.1)
        for i in range(1, 11)
    ]
    assert module.summary(rows)["run_on_hours"]["coarse"] == math.fsum([0.1] * 10) / 12 / 3600
