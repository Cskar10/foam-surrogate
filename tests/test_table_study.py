"""``studies/surrogates/table.py``: the top README's tables of questions 1 to 3 (question 4's in
``test_question4_tables_study``) and the markers of all four, from made-up results laid out as
``judge.py`` writes them (``test_results_md_study.made_up``, every number a different one, so that
a number taken from the wrong place shows), and how a number is rounded."""

from __future__ import annotations

import importlib.util
import itertools
import re
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from test_results_md_study import (
    BEATS,
    KNOWS,
    NAMES,
    NONE_SHOWN,
    NOT_SHOWN,
    SETS,
    SIZES,
    WORSE,
    made_up,
    put,
)

STUDY = Path(__file__).resolve().parent.parent / "studies" / "surrogates"


def script() -> ModuleType:
    if str(STUDY) not in sys.path:
        sys.path.insert(0, str(STUDY))  # table.py imports the modules beside it by name
    spec = importlib.util.spec_from_file_location("surrogates_table", STUDY / "table.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def cells(lines: list[str]) -> list[list[str]]:
    """A Markdown table's rows below its header and rule, each cut into its cells."""
    return [[cell.strip() for cell in line.split("|")[1:-1]] for line in lines[2:]]


def labels(surrogates: tuple[str, ...]) -> list[list[str]]:
    """The first cells of a README table's rows: each surrogate's lift, then its drag, over all of
    a set's cases and then, beneath, over its unflagged ones."""
    out: list[list[str]] = []
    for surrogate in surrogates:
        for quantity in ("lift", "drag"):
            out += [[NAMES[surrogate], quantity, "all"], ["", "", "unflagged"]]
    return out


HEADS = (
    "test: 150 cases, 100 unflagged",
    "thick: 30 cases, 11 unflagged",
    "high-alpha: 30 cases, 30 unflagged",
    "230xx: 30 cases, 19 unflagged",
)
EACH = list(itertools.product(("S0", "S1", "S2"), ("Cl", "Cd"), ("all", "unflagged")))
#: Question 2's numbers, each over the cases of its record with a φ_ext.
QUESTION2_NUMBERS = (
    "closer",
    "mean_surrogate",
    "mean_grid",
    "mean_abs_surrogate",
    "mean_abs_grid",
    "mean_abs_difference",
    "sd_difference",
    "mean_difference",
)


def taking_u(found: dict[str, Any], cases: int) -> None:
    """A made-up record of question 1 changed so that ``cases`` of its set's cases have a U."""
    left_out = found["cases"] - cases
    for key in ("within_error_bar", "ratio_median", "ratio_high", "u_median"):
        found[key] |= {"cases": cases, "left_out": left_out}
    found["ratio_high_is"] = "95th percentile" if cases >= 20 else "maximum"


def taking(record: dict[str, Any], cases: int, left_out: int) -> None:
    """A made-up record of question 2 changed to be over ``cases``, ``left_out`` left out."""
    record |= {"cases": cases, "left_out": left_out}
    for key in QUESTION2_NUMBERS:
        record[key] |= {"cases": cases, "left_out": left_out}


def test_question_1_s_table_gives_each_median_and_its_answer_under_its_own_set_and_row():
    module = script()
    results, gates = made_up()
    question1 = results["question1"]
    put(results, ("question1", "S1", "Cd", "thick", "unflagged", "ratio_median", "value"), 1.0004)
    put(results, ("question1", "S1", "Cd", "thick", "unflagged", "answer"), "bigger")
    nothing = {"value": None, "low": None, "high": None}
    put(results, ("question1", "S2", "Cl", "230xx", "all", "ratio_median"), {
        **results["question1"]["S2"]["Cl"]["230xx"]["all"]["ratio_median"], **nothing
    })  # fmt: skip
    put(results, ("question1", "S2", "Cl", "230xx", "all", "answer"), None)
    taking_u(question1["S0"]["Cl"]["test"]["all"], 150)  # every case with a U
    taking_u(question1["S1"]["Cl"]["thick"]["all"], 26)  # 4 without one
    q1 = module.readme_tables(module.checked(results, gates, SIZES))[0]
    assert q1[:2] == [
        "| Surrogate | Quantity | Cases | " + " | ".join(HEADS) + " |",
        "|---|---|---|---|---|---|---|",
    ]
    rows = cells(q1)
    assert [row[:3] for row in rows] == labels(("S0", "S1", "S2"))
    assert rows[7][4] == "1.0004 over 9 (2 without U), bigger"  # S1's drag, thick, unflagged
    assert rows[8][6] == "no value over 28 (2 without U), no answer"  # S2's lift, 230xx, all
    every = question1["S0"]["Cl"]["test"]["all"]  # over the set's cases, as its head says
    assert rows[0][3] == f"{module.number(every['ratio_median']['value'], 1.0)}, {every['answer']}"
    some = question1["S1"]["Cl"]["thick"]["all"]
    median = module.number(some["ratio_median"]["value"], 1.0)
    assert rows[4][4] == f"{median} over 26 (4 without U), {some['answer']}"
    for row, (surrogate, quantity, population) in zip(rows, EACH, strict=True):
        for cell, set_ in zip(row[3:], SETS, strict=True):
            found = question1[surrogate][quantity][set_][population]
            taken = found["ratio_median"]
            over = f" over {taken['cases']} ({taken['left_out']} without U)"
            median = module.number(taken["value"], 1.0)
            said = f"{median}{over if taken['left_out'] else ''}, {found['answer'] or 'no answer'}"
            assert cell == said, (row[:3], set_)


def test_question_2_s_table_gives_the_coarse_trained_fits_on_the_test_set_where_it_is_asked():
    module = script()
    results, gates = made_up()
    taking(results["question2"]["S0"]["Cd"]["coarse"]["test"]["unflagged"], 100, 0)
    q2 = module.readme_tables(module.checked(results, gates, SIZES))[1]
    assert q2[:2] == [
        "| Fit | Quantity | Test cases | Mean \\|e_S\\| − mean \\|e_C\\| | Beats the coarse CFD?"
        " | SD of e_S − SD of e_C | Mean e_S − mean e_C | Less scatter, the same bias? |",
        "|---|---|---|---|---|---|---|---|",
    ]
    rows = cells(q2)
    assert [row[:2] for row in rows] == [label[:2] for label in labels(("S0", "S1"))]
    assert rows[0][2] == "all, 147 (3 without φ_ext)"  # S0's lift
    assert rows[3][2] == "unflagged, 100"  # S0's drag, every case with a φ_ext
    answers = {row[4] for row in rows} | {row[7] for row in rows}
    assert answers == {BEATS, WORSE, NONE_SHOWN, "supported", "not supported"}
    for row, (surrogate, quantity, population) in zip(rows, EACH[:8], strict=True):
        found = results["question2"][surrogate][quantity]["coarse"]["test"][population]
        without = f" ({found['left_out']} without φ_ext)" if found["left_out"] else ""
        assert row[2:] == [
            f"{population}, {found['cases']}{without}",
            module.interval(found["mean_abs_difference"]),
            found["answer"],
            module.interval(found["sd_difference"]),
            module.interval(found["mean_difference"]),
            found["hypothesis"],
        ], row[:3]


def unranked(found: dict[str, Any], failing: int) -> None:
    """A made-up record of question 3 changed to ``failing`` failing predictions, too few failing
    or too few others for an AUROC and so for an answer."""
    others = found["cases"] - failing
    for signal in (found["gate"], found["extra"].get("OODGuard")):
        if signal is not None:
            signal["catch"] = {"count": 1, "cases": failing, "left_out": 0, "value": 1 / failing,
                               "low": 0.1, "high": 0.9}  # fmt: skip
            signal["false_alarm"] = {"count": 1, "cases": others, "left_out": 0,
                                     "value": 1 / others, "low": 0.1, "high": 0.9}  # fmt: skip
            signal["auroc"] = None
    found |= {"failing": failing, "others": others, "sigma": None, "distance": None,
              "answer": None}  # fmt: skip


def test_question_3_s_table_gives_each_auroc_and_its_answer_or_why_there_is_none():
    module = script()
    results, gates = made_up()
    question3 = results["question3"]
    unranked(question3["S0"]["Cl"]["test"]["all"], 3)  # too few failing
    unranked(question3["S2"]["Cd"]["230xx"]["unflagged"], 16)  # too few others
    tied = question3["S2"]["Cl"]["thick"]["all"]
    tied["gate"]["auroc"]["low"] = 0.5  # not above 0.5: not shown
    tied["answer"] = NOT_SHOWN
    near = question3["S1"]["Cd"]["high-alpha"]["all"]
    near["gate"]["auroc"]["low"] = 0.49996  # just below 0.5: to as many figures as show it
    near["answer"] = NOT_SHOWN
    gates["S1"]["Cl"]["gate"] = None  # no gate for S1's lift on any set
    for set_, population in itertools.product(SETS, ("all", "unflagged")):
        question3["S1"]["Cl"][set_][population] |= {"gate": None, "answer": None}
    q3 = module.readme_tables(module.checked(results, gates, SIZES))[2]
    assert q3[:2] == [
        "| Surrogate | Quantity | Cases | " + " | ".join(HEADS) + " |",
        "|---|---|---|---|---|---|---|",
    ]
    rows = cells(q3)
    assert [row[:3] for row in rows] == labels(("S0", "S1", "S2"))
    assert rows[0][3] == "3 of 150 fail, no answer"
    assert rows[11][6] == "16 of 19 fail, no answer"
    assert [row[3:] for row in rows[4:6]] == [["no gate, no answer"] * 4] * 2
    assert (
        f" (0.49996 to {module.number(near['gate']['auroc']['high'], 0.5)}), {NOT_SHOWN}"
        in rows[6][5]
    )
    assert rows[8][4].endswith(
        f" (0.5 to {module.number(tied['gate']['auroc']['high'], 0.5)}), {NOT_SHOWN}"
    )
    said = {cell.rsplit(", ", 1)[-1] for row in rows for cell in row[3:]}
    assert said == {KNOWS, NOT_SHOWN, "no answer"}
    for row, (surrogate, quantity, population) in zip(rows, EACH, strict=True):
        for cell, set_ in zip(row[3:], SETS, strict=True):
            found = question3[surrogate][quantity][set_][population]
            if found["answer"] is not None:
                auroc = module.interval(found["gate"]["auroc"], 0.5)
                assert cell == f"{auroc}, {found['answer']}", (row[:3], set_)


def test_the_tables_are_written_between_their_markers_in_order_and_nothing_else_changes():
    module = script()
    found = module.checked(*made_up(), SIZES)
    (s1, e1), (s2, e2), (s3, e3), (s4, e4) = module.MARKERS
    readme = "\n".join(
        ["# x", "before", s1, "old", e1, "between", s2, e2, s3, "o", "r", e3, s4, e4, "end", ""]
    )
    q1, q2, q3, q4 = module.readme_tables(found)
    expected = ["# x", "before", s1, *q1, e1, "between", s2, *q2, e2, s3, *q3, e3, s4, *q4, e4]
    expected += ["end", ""]
    assert module.written(readme, found) == "\n".join(expected)
    assert module.written("\n".join(expected), found) == "\n".join(expected)  # again, the same
    for wrong in (
        readme.replace(s2, ""),
        readme.replace(e3, ""),
        readme.replace(s4, ""),
        readme + s1 + "\n",
        "\n".join([s1, e1, s3, e3, s2, e2, s4, e4]),  # out of order
        "\n".join([s1, e1, s2, e2, s4, e4, s3, e3]),  # question 4's before question 3's
        "\n".join([e1, "x", s1, s2, e2, s3, e3, s4, e4]),  # an end before its start
        "\n".join([s1, s2, e1, e2, s3, e3, s4, e4]),  # one table inside another
        "\n".join([s1, "old", s2, e1, "between", s2, e2, s3, e3, s4, e4]),  # a second start
        "\n".join([s1, e3, e1, s2, e2, s3, "o", e3, s4, e4]),  # a second end in another table
    ):
        with pytest.raises(ValueError, match="README.md"):
            module.written(wrong, found)


#: Each judged set's cases other than the real ones, all of them and the unflagged ones.
OTHER_SIZES = {
    **SIZES,
    **{("test", "all"): 152, ("test", "unflagged"): 101, ("thick", "all"): 31},
    **{("thick", "unflagged"): 12, ("high-alpha", "all"): 33, ("high-alpha", "unflagged"): 32},
    **{("230xx", "all"): 29, ("230xx", "unflagged"): 18},
}


def test_each_set_heads_its_column_with_its_cases_in_the_manifest():
    module = script()
    q1, _, q3, _ = module.readme_tables(module.checked(*made_up(OTHER_SIZES), OTHER_SIZES))
    heads = (
        "| Surrogate | Quantity | Cases | test: 152 cases, 101 unflagged | thick: 31 cases, 12"
        " unflagged | high-alpha: 33 cases, 32 unflagged | 230xx: 29 cases, 18 unflagged |"
    )
    assert q1[0] == q3[0] == heads


def test_what_is_written_is_what_was_checked_and_only_checked_makes_it():
    module = script()
    results, gates = made_up()
    sizes = dict(SIZES)
    found = module.checked(results, gates, sizes)
    made = (module.document(found), module.readme_tables(found))
    results["question1"]["S0"]["Cl"]["test"]["all"]["answer"] = "bigger"  # after the checks
    results["question3"]["S2"]["Cd"]["test"]["all"]["extra"] = {}
    gates["S0"]["Cl"]["gate"]["sigma_95"] = 0.123456
    sizes[("test", "all")] = 151
    assert (module.document(found), module.readme_tables(found)) == made
    for token in ((), (None,), (object(),)):  # only checked() holds the one it takes
        with pytest.raises(TypeError, match=re.escape("checked()")):
            module.Checked(results, gates, SIZES, *token)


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


def test_a_verified_l_d_and_its_band_show_together_which_side_of_each_end_it_lies_on():
    """Question 4's verified L/D and the ends of its band: all three figures, or all as many more
    as show, as written, which side of each end it lies on, or that it meets it; so two that
    differ are never written the same (96.99 against 97.02, at three figures both 97)."""
    table = script()
    band = (97.02, 103.02)
    assert [table.together(x, band) for x in (97.04, 100.0, 96.99, 97.02, 103.021, 96.9)] == [
        ("97.04", ["97.02", "103"]),
        ("100", ["97", "103"]),
        ("96.99", ["97.02", "103"]),
        ("97", ["97", "103"]),
        ("103.021", ["97.02", "103.02"]),
        ("96.9", ["97", "103"]),
    ]
    assert table.together(1234.56, (1234.5, 1300.0)) == ("1,235", ["1,234", "1,300"])
    assert table.together(-0.0, (-0.0, 1.0)) == ("0", ["0", "1"])  # as number() writes zero
    assert table.together(1234.56, (1234.6, 1300.0)) == ("1,234.56", ["1,234.60", "1,300.00"])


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
