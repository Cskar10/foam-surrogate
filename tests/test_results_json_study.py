"""``results.json`` worked out again: the frozen numbers script (``studies/surrogates/judge.py``)
gives the committed file from the committed predictions, gates, fits and manifest."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest

STUDY = Path(__file__).resolve().parent.parent / "studies" / "surrogates"


def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("surrogates_judge", STUDY / "judge.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


#: How far a float of the numbers may lie from the committed one, as a share of it. On the machine
#: that made results.json the frozen script gives it exactly, on Python 3.11 (numpy 2.4.6) as on
#: 3.12 and 3.13 (numpy 2.5.4); another CPU may take other SIMD paths through a sum, which can move
#: its last bits.
REL = 1e-12


def differences(found: Any, committed: Any, at: str = "") -> list[str]:
    """Where a JSON tree differs from the committed one: in its keys or their order, a list's
    length, a value's type, a count, an answer or any other text, or a float by more than ``REL``
    of the committed value."""
    if isinstance(committed, dict):
        expected = cast("dict[str, Any]", committed)
        if not isinstance(found, dict) or list(cast("dict[str, Any]", found)) != list(expected):
            return [f"{at}: other keys"]
        given = cast("dict[str, Any]", found)
        return [
            d for key in expected for d in differences(given[key], expected[key], f"{at}/{key}")
        ]
    if isinstance(committed, list):
        expected_list = cast("list[Any]", committed)
        if not isinstance(found, list) or len(cast("list[Any]", found)) != len(expected_list):
            return [f"{at}: another length"]
        pairs = zip(cast("list[Any]", found), expected_list, strict=True)
        return [d for k, (a, b) in enumerate(pairs) for d in differences(a, b, f"{at}[{k}]")]
    if type(found) is not type(committed):
        return [f"{at}: {found!r} for {committed!r}"]
    if isinstance(committed, float):
        close = math.isclose(cast(float, found), committed, rel_tol=REL, abs_tol=0.0)
        return [] if close else [f"{at}: {found!r} for {committed!r}"]
    return [] if found == committed else [f"{at}: {found!r} for {committed!r}"]


@pytest.mark.parametrize(
    ("changed", "caught"),
    [
        ({"count": 13}, True),
        ({"count": 12.0}, True),  # a count become a float
        ({"answer": "bigger"}, True),
        ({"low": 0.25 * (1.0 + 1e-11)}, True),
        ({"low": 0.25 * (1.0 + 1e-13)}, False),
        ({"high": None}, True),
        ({"flag": 1}, True),  # True become a number
        ({"ends": [0.1]}, True),
        ({"ends": [0.2, 0.1]}, True),
    ],
)
def test_the_comparison_with_the_committed_results_misses_only_a_float_s_last_bits(
    changed: dict[str, Any], caught: bool
):
    committed = {"count": 12, "answer": "not bigger", "low": 0.25, "high": 0.5, "flag": True,
                 "ends": [0.1, 0.2]}  # fmt: skip
    assert differences(committed, committed) == []
    assert bool(differences(committed | changed, committed)) is caught
    reordered = dict(reversed(committed.items()))
    assert differences(reordered, committed) != []  # results.json keeps its keys' order
    assert differences({k: v for k, v in committed.items() if k != "flag"}, committed) != []


def test_the_frozen_numbers_script_gives_the_committed_results_json():
    # Every number of results.json worked out again from the committed files, through the JSON
    # that judge.py's main() writes: every count, answer and text exactly, each float to within
    # 1e-12 of itself (session 1's review, Fable's warning 3).
    committed = json.loads((STUDY / "results.json").read_text())
    found = json.loads(json.dumps(script().numbers(), allow_nan=False))
    assert differences(found, committed) == []
