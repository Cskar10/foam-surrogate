"""The camber study's design (``studies/camber/design.py`` and its ``design.csv``): 32 cases, 8 on
each of the NACA 5-digit series' four other simple mean lines, drawn once from a seed as the
dataset's 230xx set was drawn (``studies/camber/README.md``, "The cases")."""

from __future__ import annotations

import csv
import importlib.util
import math
from pathlib import Path
from types import ModuleType

import pytest

from foam_surrogate import thin_airfoil
from foam_surrogate.cgrid import LEVELS, GridFamily, generate
from foam_surrogate.geometry import Naca5

STUDY = Path(__file__).resolve().parent.parent / "studies" / "camber"
DATASET = STUDY.parent / "dataset"
#: The lines, in the order their blocks of the sequence are taken, and each one's count.
LINES = ("210", "220", "240", "250")
PER_LINE = 8
#: The dataset's in-distribution ranges of the inputs the design draws (its README; the plan's
#: Data generator): thickness, angle of attack in degrees, Reynolds number.
RANGES = {"t": (0.08, 0.18), "alpha_deg": (-4.0, 10.0), "reynolds": (2.0e6, 6.0e6)}
#: The dataset's design columns.
COLUMNS = ["name", "set", "seed", "family", "m", "p", "t", "alpha_deg", "reynolds"]


def load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def script() -> ModuleType:
    return load("camber_design", STUDY / "design.py")


def committed() -> list[dict[str, str]]:
    with (STUDY / "design.csv").open() as f:
        return list(csv.DictReader(f))


def test_the_committed_design_is_the_draw_from_its_seed():
    pytest.importorskip("scipy")
    module = script()
    assert (STUDY / "design.csv").read_text() == module.table(module.draw())
    assert module.SEED == 7


def test_the_design_is_8_cases_a_line_in_the_lines_order_each_named_for_its_line():
    rows = committed()
    assert list(rows[0]) == COLUMNS
    expected = [(f"{line}xx-{k:03d}", f"{line}xx") for line in LINES for k in range(1, 9)]
    assert [(row["name"], row["set"]) for row in rows] == expected
    assert all(row["family"] == row["set"] and row["seed"] == "7" for row in rows)
    assert all(row["m"] == row["p"] == "" for row in rows)
    sections = [thin_airfoil.section_of(row) for row in rows]
    lines = [section.line for section in sections if isinstance(section, Naca5)]
    assert lines == [line for line in LINES for _ in range(PER_LINE)]


def test_each_line_s_8_cases_fall_one_in_each_eighth_of_each_input_s_range():
    rows = committed()
    for k, line in enumerate(LINES):
        block = rows[PER_LINE * k : PER_LINE * (k + 1)]
        for column, (low, high) in RANGES.items():
            eighths = sorted(math.floor(8 * (float(r[column]) - low) / (high - low)) for r in block)
            assert eighths == list(range(8)), (line, column)


def test_every_case_lies_inside_the_training_cases_range_of_each_input():
    with (DATASET / "design.csv").open() as f:  # the design holds no label
        train = [row for row in csv.DictReader(f) if row["set"] == "train"]
    assert len(train) == 500
    for column in RANGES:
        values = [float(row[column]) for row in train]
        assert all(min(values) < float(row[column]) < max(values) for row in committed())


def test_the_ranges_are_the_dataset_s_in_distribution_ranges():
    dataset = load("dataset_generate", DATASET / "generate.py")
    assert {k: dataset.SPACE[k] for k in RANGES} == RANGES == script().SPACE


def test_every_case_s_three_grids_build_without_a_fold():
    family = GridFamily()
    for row in committed():
        for multiplier in LEVELS.values():
            generate(thin_airfoil.section_of(row), family, multiplier)  # refuses a fold
