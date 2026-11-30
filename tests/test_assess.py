"""The stop rule and a case's grid study (``foam_surrogate.assess``)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, cast

import pytest

from foam_surrogate import assess

TIMING = Path(__file__).resolve().parent.parent / "studies" / "timing"
TIMED = ("t08-am4-re2", "2412-a4-re3", "4412-a10-re6", "6218-a8-re4", "6610-a10-re2")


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


@pytest.mark.parametrize("name", TIMED)
def test_a_timed_case_is_assessed_as_the_timing_study_committed_it(name: str) -> None:
    rows = json.loads((TIMING / "timings.json").read_text())["cases"]
    committed = next(row for row in rows if row["case"] == name)
    levels = {
        level: {key: value for key, value in record.items() if key != "runs_at_once"}
        for level, record in committed["levels"].items()
    }
    found = json.loads(json.dumps(assess.assess(TIMING / name)))
    assert same(found, {"levels": levels, "qoi": committed["qoi"]})


def test_the_assessment_carries_no_settings_verdict() -> None:
    # A dataset case's finer levels start from the coarser one's solution in their 0/, which
    # foam-verify's settings check counts as a difference between the levels, so its clean-pass
    # verdict would fail every case for that alone: the assessment leaves it out (dataset README).
    for qoi in assess.assess(TIMING / "2412-a4-re3")["qoi"].values():
        assert not {"clean_pass", "blocking"} & set(qoi)


def test_an_oscillatory_grid_study_has_no_observed_order() -> None:
    # foam-verify works Richardson's numbers out for an oscillatory triplet for reference only
    # (it does not use them); published beside the verdict, the order reads as one of accuracy.
    cm = assess.assess(TIMING / "t08-am4-re2")["qoi"]["Cm"]
    assert cm["verdict"] == "oscillatory_convergence"
    assert cm["observed_order"] is None and cm["phi_ext"] is None


def levels(**ratios: tuple[float | None, float]) -> dict[str, dict[str, float | None]]:
    """Each level's stop-rule ratios, (u_it / U_num, |last-third change| / U_num)."""
    return {
        level: {"u_it_ratio": u_it, "tail_ratio": tail} for level, (u_it, tail) in ratios.items()
    }


AT_THE_LIMITS = levels(coarse=(0.01, 0.1), medium=(0.004, 0.02), fine=(0.0, 0.0))


def test_the_rule_passes_a_judged_quantity_whose_every_level_is_within_both_limits() -> None:
    assert assess.rule("Cl", 2.0e-3, AT_THE_LIMITS) == "pass"
    assert assess.rule("Cd", 1.0e-5, AT_THE_LIMITS) == "pass"


@pytest.mark.parametrize(
    "ratios",
    [
        levels(coarse=(0.0101, 0.0), medium=(0.0, 0.0), fine=(0.0, 0.0)),  # u_it over 1/100
        levels(coarse=(0.0, 0.0), medium=(0.0, 0.101), fine=(0.0, 0.0)),  # a creep over 1/10
        levels(coarse=(0.0, 0.0), medium=(0.0, 0.0), fine=(None, 0.0)),  # no u_it to judge
    ],
    ids=["u_it", "last-third change", "no u_it"],
)
def test_the_rule_misses_a_quantity_when_any_level_breaks_a_limit(ratios: Any) -> None:
    assert assess.rule("Cl", 2.0e-3, ratios) == "miss"


def test_a_quantity_without_u_num_is_flagged_and_the_pitching_moment_is_not_judged() -> None:
    far = levels(coarse=(5.0, 5.0), medium=(5.0, 5.0), fine=(5.0, 5.0))
    assert assess.rule("Cd", None, far) == "no U_num"
    assert assess.rule("Cm", 2.0e-3, far) == "not judged"


def test_the_missed_levels_are_those_where_a_judged_quantity_breaks_a_limit() -> None:
    qoi = {
        # Lift misses on the coarse level (a creep) and the fine one (u_it).
        "Cl": {
            "rule": "miss",
            "levels": levels(coarse=(0.0, 0.5), medium=(0.0, 0.0), fine=(0.02, 0.0)),
        },
        # Drag passes; the moment would miss everywhere but is not judged.
        "Cd": {"rule": "pass", "levels": AT_THE_LIMITS},
        "Cm": {
            "rule": "not judged",
            "levels": levels(coarse=(9.0, 9.0), medium=(9.0, 9.0), fine=(9.0, 9.0)),
        },
    }
    assert assess.missed_levels({"qoi": qoi}) == ["coarse", "fine"]
    # Without U_num there is nothing to run a level on against: no level is missed.
    qoi["Cl"] = {
        "rule": "no U_num",
        "levels": levels(coarse=(None, 0.0), medium=(None, 0.0), fine=(None, 0.0)),
    }
    assert assess.missed_levels({"qoi": qoi}) == []


def test_a_study_points_each_level_at_its_folder_finest_first() -> None:
    text = assess.study_toml("dataset-test-001", paths={"coarse": "runon/coarse"})
    assert text.startswith('name = "dataset-test-001"\n')
    blocks = [block.splitlines() for block in text.split("[[levels]]\n")[1:]]
    assert [lines[:2] for lines in blocks] == [
        ['name = "fine"', 'path = "fine"'],
        ['name = "medium"', 'path = "medium"'],
        ['name = "coarse"', 'path = "runon/coarse"'],
    ]
    assert text.count("[[qoi]]") == 3


def test_a_fine_grid_value_of_exactly_zero_gets_no_relative_u_num() -> None:
    assert assess.relative(0.012, 0.0) is None
    assert assess.relative(None, 0.5) is None
    assert assess.relative(0.012, -0.5) == pytest.approx(0.024, rel=1e-12)
