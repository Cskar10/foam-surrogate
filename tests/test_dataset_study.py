"""The dataset study: its committed design table, the order it runs in and the set-up of a case."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from types import ModuleType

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
