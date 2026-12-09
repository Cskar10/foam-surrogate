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
    assert table.estimate(estimate(1.0004, 1.0001, 1.00049)) == "1.0004 (1.0001 to 1.0005)"
    assert table.estimate(estimate(0.99996, 0.4213, 1.0)) == "0.99996 (0.421 to 1)"
    assert table.share({"count": 0, "cases": 0, "left_out": 0, "value": None}) == "no value"


def boot(value: float | None, low: float | None, high: float | None) -> dict[str, Any]:
    return {"value": value, "low": low, "high": high, "cases": 30, "left_out": 0}


def wilson(count: int, cases: int, low: float | None, high: float | None) -> dict[str, Any]:
    value = count / cases if cases else None
    return {"count": count, "cases": cases, "left_out": 0, "value": value, "low": low, "high": high}


def test_a_number_has_three_figures_and_more_only_to_show_its_side_of_1_or_0_5():
    table = script()
    plain = (0.4213, 2.3456, 0.000123456, 1.05e-05, -1.0e-12, 863.64, 999.7, 1082.13, 12345.6)
    assert [table.number(x) for x in plain] == [
        "0.421",
        "2.35",
        "0.000123",
        "1.05e-05",
        "-1e-12",
        "864",
        "1,000",
        "1,082",
        "12,346",
    ]
    assert [table.number(x, about=1.0) for x in (0.99996, 1.0004, 1.0, 0.9999964)] == [
        "0.99996",
        "1.0004",
        "1",
        "0.999996",
    ]
    assert [table.number(x, about=0.5) for x in (0.50004, 0.49996, 0.5, 0.7589)] == [
        "0.50004",
        "0.49996",
        "0.5",
        "0.759",
    ]
    # Three significant figures never hide which side of 0 a number lies on.
    assert [table.number(x) for x in (-1.06e-05, 3.29e-05, 0.0, -0.0)] == [
        "-1.06e-05",
        "3.29e-05",
        "0",
        "0",
    ]
    assert table.number(None) == "no value"


def test_a_break_even_shows_which_side_of_its_nearest_whole_number_it_lies_on():
    table = script()
    found = (863.6413094968791, 864.1594647595158, 897.8060435433547, 864.0, 999.6, 1234.6, 1e5)
    assert [table.break_even(x) for x in found] == [
        "863.6",
        "864.2",
        "897.8",
        "864",
        "999.6",
        "1,234.6",
        "100,000",
    ]
    assert table.break_even(None) == "no value"


def test_a_share_is_its_count_with_its_wilson_interval_in_per_cent():
    table = script()
    assert table.counted(wilson(29, 30, 0.8332960900859084, 0.9940914096183876)) == (
        "29 of 30 (83.3% to 99.4%)"
    )
    assert table.counted(wilson(150, 150, 0.9750297556319235, 1.0)) == "150 of 150 (97.5% to 100%)"
    assert table.counted(wilson(0, 16, 0.0, 0.19360768053443644)) == "0 of 16 (0% to 19.4%)"
    assert table.counted(wilson(0, 0, None, None)) == "no value"


def test_an_estimate_has_its_interval_each_end_to_the_figures_that_show_its_side():
    table = script()
    assert table.interval(boot(1.0004, 0.9551510037072984, 4.457358288048298), 1.0) == (
        "1.0004 (0.955 to 4.46)"
    )
    assert table.interval(boot(0.7589, 0.50004, 0.9196428571428571), 0.5) == (
        "0.759 (0.50004 to 0.92)"
    )
    assert table.interval(boot(1.0996581153885954, 0.85548943, 1.53095473), unit="%") == (
        "1.1% (0.855% to 1.53%)"
    )
    assert table.interval(boot(0.5, None, None)) == "0.5"
    assert table.interval(boot(None, None, None)) == "no value"
    assert table.interval(None) == "no value"
