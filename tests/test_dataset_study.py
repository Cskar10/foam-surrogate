"""The dataset study: its committed design table, the order it runs in and the set-up of a case."""

from __future__ import annotations

import importlib.util
import json
import re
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


def an_assessment(cl_rule: str = "miss") -> dict[str, Any]:
    """What ``assess.assess`` gives for a case: lift misses on the coarse level (a creep)."""

    def qoi(fine: float, medium: float, coarse: float, rule: str) -> dict[str, Any]:
        ratios = {"u_it": 1e-7, "tail_change": 1e-6, "u_it_ratio": 0.005, "tail_ratio": 0.05}
        return {
            "values": {"fine": fine, "medium": medium, "coarse": coarse},
            "verdict": "monotonic",
            "observed_order": 2.1,
            "phi_ext": fine - 1e-4,
            "u_num": None if rule == "no U_num" else 2e-4,
            "u_num_relative": None,
            "clean_pass": True,
            "blocking": [],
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
    assert found["Cl_observed_order"] == 2.1 and found["Cl_verdict"] == "monotonic"
    assert (found["Cd_rule"], found["Cl_rule"], found["Cm_rule"]) == ("pass", "miss", "not judged")
    assert found["Cl_coarse_tail_ratio"] == 0.4 and found["Cd_fine_u_it_ratio"] == 0.005
    assert "Cm_coarse_tail_ratio" not in found  # not judged, so not part of the rule's numbers
    assert found["flagged"] is True
    assert found["core_seconds"] == 1100.0 + 1150.0 + 2800.0
    assert found["commit"] == "aaa bbb ccc" and found["modified"] is False
    assert found["image"].endswith("sha256:33fb") and found["cpu"].startswith("Intel")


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
    }
