"""``studies/surrogates/table.py``: the top README's first table, question 1 on the test set, from
made-up results laid out as ``judge.py`` writes them."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

STUDY = Path(__file__).resolve().parent.parent / "studies" / "surrogates"


def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("surrogates_table", STUDY / "table.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def share(count: int, cases: int) -> dict[str, Any]:
    return {"count": count, "cases": cases, "left_out": 0, "value": count / cases}


def estimate(value: float | None, low: float | None, high: float | None) -> dict[str, Any]:
    return {"value": value, "low": low, "high": high, "cases": 150, "left_out": 0}


def numbers(tolerance: int, within_u: int, median: tuple[Any, Any, Any], answer: str | None):
    return {
        "cases": 150,
        "within_tolerance": share(tolerance, 150),
        "within_error_bar": share(within_u, 147),
        "ratio_median": estimate(*median),
        "answer": answer,
    }


def results(surrogates: tuple[str, ...] = ("S0", "S1", "S2")) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, surrogate in enumerate(surrogates):
        out[surrogate] = {
            "Cl": {
                "test": {
                    "all": numbers(148 - k, 120 - k, (0.4213 + k, 0.35, 0.512), "not bigger"),
                    "unflagged": numbers(99, 80, (0.39, 0.3, 0.5), "not bigger"),
                }
            },
            "Cd": {
                "test": {
                    "all": numbers(60 + k, 30, (2.345, 1.99, 2.71), "bigger"),
                    "unflagged": numbers(40, 20, (None, None, None), None),
                }
            },
        }
    return {"question1": out}


def test_the_table_gives_each_surrogate_s_lift_and_drag_on_the_test_set_with_its_answer():
    module = script()
    found = module.table(results()).split("\n")
    assert found[:2] == list(module.HEADER)
    assert found[2:] == [
        "| S0 (Gaussian process) | lift | 148 of 150 | 120 of 147 | 0.421 (0.35 to 0.512)"
        " | not bigger | 0.39 (0.3 to 0.5), not bigger |",
        "| S0 (Gaussian process) | drag | 60 of 150 | 30 of 147 | 2.35 (1.99 to 2.71) | bigger"
        " | no value, no answer |",
        "| S1 (MLP ensemble) | lift | 147 of 150 | 119 of 147 | 1.42 (0.35 to 0.512)"
        " | not bigger | 0.39 (0.3 to 0.5), not bigger |",
        "| S1 (MLP ensemble) | drag | 61 of 150 | 30 of 147 | 2.35 (1.99 to 2.71) | bigger"
        " | no value, no answer |",
        "| S2 (Transolver ensemble) | lift | 146 of 150 | 118 of 147 | 2.42 (0.35 to 0.512)"
        " | not bigger | 0.39 (0.3 to 0.5), not bigger |",
        "| S2 (Transolver ensemble) | drag | 62 of 150 | 30 of 147 | 2.35 (1.99 to 2.71) | bigger"
        " | no value, no answer |",
    ]


def test_a_surrogate_with_no_predictions_is_said_to_have_none():
    module = script()
    rows = module.rows(results(("S0", "S1")))
    assert rows[4:] == [
        "| S2 (Transolver ensemble) | lift | " + " | ".join(["not predicted"] * 5) + " |",
        "| S2 (Transolver ensemble) | drag | " + " | ".join(["not predicted"] * 5) + " |",
    ]


def test_a_median_without_an_interval_is_written_alone():
    module = script()
    assert module.estimate(estimate(0.5, None, None)) == "0.5"
    assert module.estimate(estimate(12.34, 10.0, 15.0)) == "12.3 (10 to 15)"


def test_the_table_is_written_between_its_markers_and_nothing_else_changes():
    module = script()
    readme = "\n".join(["# x", "", "before", module.START, "old", "rows", module.END, "after", ""])
    found = module.written(readme, results())
    assert found == "\n".join(
        ["# x", "", "before", module.START, module.table(results()), module.END, "after", ""]
    )
    assert module.written(found, results()) == found  # written again, the same
    for wrong in (
        readme.replace(module.START, ""),
        readme.replace(module.END, ""),
        readme + module.START + "\n",
        "\n".join([module.END, "x", module.START]),
    ):
        with pytest.raises(ValueError, match="README.md"):
            module.written(wrong, results())


def test_a_median_near_1_shows_which_side_of_1_it_lies_on_and_an_empty_share_no_value():
    table = script()
    assert [table.ratio(x) for x in (0.4213, 1.0, 1.0004, 0.99996)] == [
        "0.421",
        "1",
        "1.0004",
        "0.99996",
    ]
    assert table.estimate(estimate(1.0004, 1.0001, 1.00049)) == "1.0004 (1.0001 to 1.0005)"
    assert table.share({"count": 0, "cases": 0, "left_out": 0, "value": None}) == "no value"
