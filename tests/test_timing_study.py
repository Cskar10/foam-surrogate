"""The timing study: its summary, stop-rule figures and dataset size come from its runs."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import numpy as np
import pytest
from foam_verify.study import load_study

from foam_surrogate import extract
from foam_surrogate.readme import markers, readme_block, with_block

STUDY = Path(__file__).resolve().parent.parent / "studies" / "timing"
CASES = ("t08-am4-re2", "2412-a4-re3", "4412-a10-re6", "6218-a8-re4", "6610-a10-re2")
CAPS = {"fine": 3000, "medium": 3000, "coarse": 4000}


def same(a: Any, b: Any) -> bool:
    """Equal JSON values, with floats compared to nine digits (libm differs between platforms)."""
    if isinstance(a, dict) and isinstance(b, dict):
        da, db = cast(dict[str, Any], a), cast(dict[str, Any], b)
        return da.keys() == db.keys() and all(same(da[k], db[k]) for k in da)
    if isinstance(a, list) and isinstance(b, list):
        la, lb = cast(list[Any], a), cast(list[Any], b)
        return len(la) == len(lb) and all(same(x, y) for x, y in zip(la, lb, strict=True))
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-15)
    return a == b


def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("timing_generate", STUDY / "generate.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name", CASES)
def test_every_run_finished_at_its_cap_with_a_complete_history(name: str) -> None:
    levels = load_study(STUDY / name).levels
    assert [level.name for level in levels] == ["fine", "medium", "coarse"]
    for level in levels:
        record = json.loads((level.path / "run.json").read_text())
        cap = CAPS[level.name]
        assert record["returncode"] == 0 and record["converged"] is False
        assert record["iterations"] == cap and record["last_time"] == str(cap)
        assert "segments" not in record
        history = extract.force_coefficients(level.path)
        assert np.array_equal(history[:, 0], np.arange(1, cap + 1))


@pytest.mark.parametrize("name", CASES)
def test_committed_study_definition_is_the_script_s(name: str) -> None:
    assert (STUDY / name / "study.toml").read_text() == script().study_toml(name)


def test_committed_summary_is_the_summary_of_the_committed_runs() -> None:
    result, text = script().evaluate()
    committed = json.loads((STUDY / "timings.json").read_text())
    assert same(json.loads(json.dumps(result)), committed)
    assert text == (STUDY / "timings.md").read_text()
    # The result the README states: lift and drag meet the stop rule on every case at the caps.
    assert committed["rule"]["verdicts"] == {"pass": 2 * len(CASES)}


def test_the_budget_covers_the_planned_dataset() -> None:
    # The size the README states: the plan's 790 cases in full, the training set not cut.
    dataset = json.loads((STUDY / "timings.json").read_text())["dataset"]
    assert dataset["splits"] == {"train": 500, "validation": 50, "test": 150, "ood": 90}
    assert dataset["cases"] == 790


def test_readme_carries_the_text_of_the_summary() -> None:
    readme = (STUDY / "README.md").read_text()
    block = readme_block((STUDY / "timings.md").read_text())
    begin, end = markers("timings.md")
    assert f"{begin}\n\n{block}\n{end}" in readme
    assert len([line for line in block.splitlines() if line.startswith("|")]) > 30
    assert with_block(readme, "timings.md", block) == readme
    with pytest.raises(ValueError, match="markers"):
        with_block("no markers here", "timings.md", block)


def test_the_costed_cases_ran_with_as_many_at_once_as_stated() -> None:
    generate = script()
    summary = json.loads((STUDY / "timings.json").read_text())
    for row in summary["cases"]:
        once = [level["runs_at_once"] for level in row["levels"].values()]
        if row["case"] in generate.COSTED:
            assert all(abs(n - generate.COSTED_AT) <= 1.0 for n in once)
        else:
            assert all(n == pytest.approx(1.0) for n in once)  # 6218-a8-re4, rerun alone


def test_the_chosen_number_of_runs_at_once_is_within_5_percent_of_the_best_tested() -> None:
    generate = script()
    summary = json.loads((STUDY / "timings.json").read_text())
    per_hour: dict[int, list[float]] = {}
    for row in summary["throughput"]:
        per_hour.setdefault(row["copies"], []).append(row["cases_per_hour"])
    mean = {copies: float(np.mean(rates)) for copies, rates in per_hour.items()}
    assert max(mean.values()) <= 1.05 * mean[generate.CONCURRENCY]


def test_rate_starts_at_the_first_iteration_after_start_up() -> None:
    # From iteration 30: (6.0 - 3.5) / 20 = 0.125. From 20 it would be 0.133, from 40 0.2.
    clock = [[10, 1.0], [20, 2.0], [30, 3.5], [40, 4.0], [50, 6.0]]
    assert script().rate(clock) == pytest.approx(0.125)


@pytest.mark.parametrize(
    ("case_seconds", "concurrency", "splits", "reynolds_fixed"),
    [
        # 15 cases an hour: 60 h x 15 / 1.1 = 818, the target fits.
        (2400.0, 10, {"train": 500, "validation": 50, "test": 150, "ood": 90}, False),
        # 10 an hour: 545, rounded down to 540; the training set takes the cut.
        (3600.0, 10, {"train": 250, "validation": 50, "test": 150, "ood": 90}, False),
        # 7.4 an hour: 403.6, rounded down to 400, the floor itself: Re still varies.
        (3600.0 / 7.4, 1, {"train": 110, "validation": 50, "test": 150, "ood": 90}, False),
        # 7 an hour: 382, rounded down to 380, under the floor: Re fixed, OOD sets of 20.
        (3600.0, 7, {"train": 120, "validation": 50, "test": 150, "ood": 60}, True),
    ],
)
def test_dataset_size_follows_the_budget_rule(
    case_seconds: float, concurrency: int, splits: dict[str, int], reynolds_fixed: bool
) -> None:
    size = script().dataset_size(case_seconds, concurrency, hours=60.0)
    assert size["splits"] == splits
    assert size["cases"] == sum(splits.values())
    assert size["reynolds_fixed"] is reynolds_fixed


def test_dataset_size_refuses_a_budget_with_no_room_for_training() -> None:
    # 4 cases an hour: 218, rounded down to 210, less than the 260 of the other sets.
    with pytest.raises(ValueError, match="no training set"):
        script().dataset_size(3600.0, 4, hours=60.0)
