"""``studies/surrogates/table.py``'s ``results.md``: every number of questions 1 to 3 and of what
is reported beside them, from made-up results laid out as ``judge.py``, ``fit.py`` and
``s2gate.py`` write them (``made_up``, which ``test_results_md_refusals_study.py`` also changes to
the results ``table.py`` refuses), each rounded by the rule; and the committed ``results.md``,
written from the committed files."""

from __future__ import annotations

import importlib.util
import itertools
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, cast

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


SETS = ("test", "thick", "high-alpha", "230xx")
POPULATIONS = ("all", "unflagged")
#: Each set's cases, all of them and the unflagged ones, as the dataset's manifest has them.
SIZES = {
    ("train", "all"): 500, ("train", "unflagged"): 336,
    ("validation", "all"): 50, ("validation", "unflagged"): 31,
    ("test", "all"): 150, ("test", "unflagged"): 100,
    ("thick", "all"): 30, ("thick", "unflagged"): 11,
    ("high-alpha", "all"): 30, ("high-alpha", "unflagged"): 30,
    ("230xx", "all"): 30, ("230xx", "unflagged"): 19,
}  # fmt: skip
KNOWS, NOT_SHOWN = "knows when it is wrong", "not shown to rank its failures"
#: Question 2's answers, from the interval of mean |e_S| - mean |e_C|.
BEATS, WORSE, NONE_SHOWN = (
    "beats the coarse CFD",
    "worse than the coarse CFD",
    "no difference shown",
)


def put(tree: Any, keys: tuple[Any, ...], value: Any) -> None:
    node: Any = tree
    for key in keys[:-1]:
        node = node.setdefault(key, {}) if hasattr(node, "setdefault") else node[key]
    node[keys[-1]] = value


def made_up(
    sizes: dict[tuple[str, str], int] = SIZES,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Made-up results and gates laid out as ``judge.py``, ``fit.py`` and ``s2gate.py`` write them,
    over judged sets of the sizes in ``sizes`` (each of 10 cases or more): every number a different
    one, so that a number taken from the wrong place shows, and every answer the one its numbers
    give."""
    counter = itertools.count(1)
    turns = itertools.count()  # question 2's asked rows, each answered in turn

    def x() -> float:
        return round(0.1 + 0.0137 * next(counter), 6)

    def b(cases: int, left_out: int = 0, sign: float = 1.0) -> dict[str, Any]:
        v = sign * x()
        low, high = round(v - 0.01, 6), round(v + 0.01, 6)
        return {"value": v, "low": low, "high": high, "cases": cases, "left_out": left_out}

    def across(cases: int, left_out: int = 0) -> dict[str, Any]:
        """An estimate whose interval holds zero."""
        v = x()
        return {"value": round(v / 100, 8), "low": -v, "high": round(v + 0.005, 6), "cases": cases,
                "left_out": left_out}  # fmt: skip

    def w(count: int, cases: int, left_out: int = 0) -> dict[str, Any]:
        value, low = count / cases, round(x() / 10, 6)
        return {"count": count, "cases": cases, "left_out": left_out, "value": value, "low": low,
                "high": 0.9}  # fmt: skip

    results: dict[str, Any] = {"question4": None, "missing": {"question 4's searches": "search/"}}
    gates: dict[str, Any] = {}
    for s, q, set_, pop in itertools.product(("S0", "S1", "S2"), ("Cl", "Cd"), SETS, POPULATIONS):
        n = sizes[(set_, pop)]
        median = b(n - 2, 2)
        put(results, ("question1", s, q, set_, pop), {
            "cases": n, "within_error_bar": w(n - 10, n - 2, 2), "ratio_median": median,
            "ratio_high": b(n - 2, 2),
            "ratio_high_is": "95th percentile" if n - 2 >= 20 else "maximum",
            "u_median": b(n - 2, 2), "within_tolerance": w(n - 5, n),
            "closer_than_fine": w(n // 3, n - 3, 3),
            "answer": "bigger" if median["value"] > 1.0 else "not bigger",
        })  # fmt: skip
        failing = max(5, n // 3)
        others = n - failing
        gate = {"catch": w(failing - 1, failing), "false_alarm": w(3, others), "auroc": b(n)}
        guard = {"catch": w(2, failing), "false_alarm": w(4, others), "auroc": b(n)}
        put(results, ("question3", s, q, set_, pop), {
            "cases": n, "failing": failing, "others": others, "gate": gate, "sigma": b(n),
            "distance": b(n), "extra": {"OODGuard": guard} if s == "S2" else {},
            "answer": KNOWS if gate["auroc"]["low"] > 0.5 else NOT_SHOWN,
        })  # fmt: skip
        put(results, ("also", "spearman", s, q, set_, pop),
            {"value": x(), "low": None, "high": None, "cases": n, "left_out": 0})  # fmt: skip
        put(results, ("also", "coverage", s, q, set_, pop), w(n - 3, n))
        if s != "S0":
            put(results, ("also", "members", s, q, set_, pop), [b(n - 2, 2) for _ in range(5)])
        if s == "S2":
            continue
        for grid in ("coarse", "medium"):
            asked = grid == "coarse" and set_ == "test"
            k = next(turns) if asked else 0
            difference = (b(n - 3, 3, -1.0), b(n - 3, 3), across(n - 3, 3))[k % 3]
            put(results, ("question2", s, q, grid, set_, pop), {
                "cases": n - 3, "left_out": 3, "closer": w((n - 3) // 2, n - 3, 3),
                "mean_surrogate": b(n - 3, 3), "mean_grid": b(n - 3, 3), "sd_surrogate": x(),
                "sd_grid": x(), "mean_abs_surrogate": b(n - 3, 3), "mean_abs_grid": b(n - 3, 3),
                "mean_abs_difference": difference,
                "sd_difference": b(n - 3, 3, -1.0 if k % 2 == 0 else 1.0),
                "mean_difference": across(n - 3, 3),
                "answer": (BEATS, WORSE, NONE_SHOWN)[k % 3] if asked else None,
                "hypothesis": ("supported", "not supported")[k % 2] if asked else None,
            })  # fmt: skip
        if set_ == "test":
            for prefix in ("64", "128", "256", "500"):
                put(results, ("also", "learning_curve", s, q, prefix, pop), b(n - 2, 2))
        if q == "Cl":
            put(results, ("also", "moment", s, set_, pop), {"error": b(n), "ratio": b(n - 10, 10)})
    for s, q in itertools.product(("S0", "S1", "S2"), ("Cl", "Cd")):
        put(gates, (s, q), {
            "gate": {"sigma_95": x(), "d_95": x()},
            "all": {"cases": 50, "failing": 2, "flagged": 5, "flagged_by_sigma": 3,
                    "flagged_by_d": 4},
            "unflagged": {"cases": 31, "failing": 1, "flagged": 2, "flagged_by_sigma": 1,
                          "flagged_by_d": 1},
        })  # fmt: skip
    put(gates, ("S2", "OODGuard"), {"all": {"cases": 50, "flagged": 1}, "unflagged": {"cases": 31,
        "flagged": 0}})  # fmt: skip
    for field in ("box_u", "box_v", "box_p", "box_nut", "surface_p", "surface_tau_x",
                  "surface_tau_y"):  # fmt: skip
        for pop in POPULATIONS:
            put(results, ("also", "fields", field, pop), b(sizes[("test", pop)]))
    put(results, ("also", "cost"), {
        "dataset_core_hours": 1082.1309555555556, "case_core_hours": 1.2531237693389592,
        "S0": {"training_cpu_hours": 0.11841666666666667, "upfront_core_hours": 1082.2493722222223,
               "prediction_core_hours": 9.366312222221691e-08, "break_even": 863.6413094968791},
        "S1": {"training_cpu_hours": 0.7677777777777778, "upfront_core_hours": 1082.8987333333334,
               "prediction_core_hours": 3.75579388888979e-08, "break_even": 864.1594647595158,
               "prediction_gpu_seconds": 0.0003750645400577923},
        "S2": {"training_cpu_hours": 20.90775, "training_gpu_hours": 20.123265482697217,
               "upfront_core_hours": 1103.0387055555557,
               "prediction_core_hours": 0.02453022902126111, "break_even": 897.8060435433547,
               "prediction_gpu_seconds": 1.0031844452398946},
    })  # fmt: skip
    for q in ("Cl", "Cd", "Cm"):
        put(results, ("also", "length_scales", q), {
            "kernel": f"made-up kernel of {q}", "constant": x(), "length_scales": [x() for _ in
            range(5)], "noise_level": 9.999999999999996e-11,
        })  # fmt: skip
    return results, gates


def report(results: dict[str, Any], gates: dict[str, Any]) -> str:
    """``results.md`` as ``table.py`` writes it from made-up results it has checked."""
    table = script()
    return table.document(table.checked(results, gates, SIZES))


def lines_under(text: str, heading: str) -> list[str]:
    """The lines under a heading, to the next heading of its level or above."""
    lines = text.split("\n")
    start = lines.index(heading)
    level = heading.split(" ")[0]
    out: list[str] = []
    for line in lines[start + 1 :]:
        if line.startswith("#") and len(line.split(" ")[0]) <= len(level):
            break
        out.append(line)
    return out


def rows_under(text: str, heading: str) -> list[str]:
    """The rows under a heading of a table whose first column names the surrogate."""
    return [
        line for line in lines_under(text, heading) if line.startswith(("| S0", "| S1", "| S2"))
    ]


def keys(rows: list[str], n: int) -> list[tuple[str, ...]]:
    return [tuple(cell.strip() for cell in row.split("|")[1 : n + 1]) for row in rows]


Q1 = "## Question 1: is the surrogate's error bigger than the CFD's?"
Q2 = "## Question 2: can it beat the CFD it learned from?"
Q3 = "## Question 3: does it know when it is wrong?"
NAMES = {"S0": "S0 (Gaussian process)", "S1": "S1 (MLP ensemble)", "S2": "S2 (Transolver ensemble)"}


def test_question_1_gives_each_number_with_the_cases_it_takes_and_leaves_out_and_the_answer():
    results, gates = made_up()
    put(results, ("question1", "S1", "Cd", "thick", "unflagged"), {
        "cases": 11,
        "within_error_bar": {"count": 9, "cases": 10, "left_out": 1, "value": 0.9, "low": 0.5958,
                             "high": 0.9821},
        "ratio_median": {"value": 1.0004, "low": 0.95515, "high": 4.4574, "cases": 10,
                         "left_out": 1},
        "ratio_high": {"value": 2.9243, "low": None, "high": None, "cases": 10, "left_out": 1},
        "ratio_high_is": "maximum",
        "u_median": {"value": 1.0997, "low": 0.85549, "high": 1.531, "cases": 10, "left_out": 1},
        "within_tolerance": {"count": 10, "cases": 11, "left_out": 0, "value": 10 / 11,
                             "low": 0.6226, "high": 0.9838},
        "closer_than_fine": {"count": 6, "cases": 9, "left_out": 2, "value": 6 / 9, "low": 0.3542,
                             "high": 0.8794},
        "answer": "bigger",
    })  # fmt: skip
    put(results, ("question1", "S0", "Cl", "test", "all"), {
        "cases": 150,
        "within_error_bar": {"count": 134, "cases": 150, "left_out": 0, "value": 134 / 150,
                             "low": 0.8297, "high": 0.9338},
        "ratio_median": {"value": 0.0701, "low": 0.0458, "high": 0.0955, "cases": 150,
                         "left_out": 0},
        "ratio_high": {"value": 19.4992, "low": 5.6484, "high": 58.9613, "cases": 150,
                       "left_out": 0},
        "ratio_high_is": "95th percentile",
        "u_median": {"value": 0.00112177, "low": 0.00099269, "high": 0.00124971, "cases": 150,
                     "left_out": 0},
        "within_tolerance": {"count": 150, "cases": 150, "left_out": 0, "value": 1.0,
                             "low": 0.97503, "high": 1.0},
        "closer_than_fine": {"count": 46, "cases": 150, "left_out": 0, "value": 46 / 150,
                             "low": 0.2437, "high": 0.3918},
        "answer": "not bigger",
    })  # fmt: skip
    nothing = {"value": None, "low": None, "high": None, "cases": 0, "left_out": 19}
    put(results, ("question1", "S2", "Cl", "230xx", "unflagged"), {
        "cases": 19,
        "within_error_bar": {"count": 0, **nothing},
        "ratio_median": nothing, "ratio_high": nothing, "ratio_high_is": "maximum",
        "u_median": nothing,
        "within_tolerance": {"count": 3, "cases": 19, "left_out": 0, "value": 3 / 19,
                             "low": 0.0552, "high": 0.3958},
        "closer_than_fine": {"count": 0, **nothing},
        "answer": None,
    })  # fmt: skip
    text = report(results, gates)
    rows = rows_under(text, Q1)
    assert (
        "| S1 (MLP ensemble) | drag | thick | unflagged, 11 | 10 of 11 (62.3% to 98.4%)"
        " | 9 of 10 (59.6% to 98.2%) | 1.0004 (0.955 to 4.46) | maximum, 2.92"
        " | 1.1% (0.855% to 1.53%) | 6 of 9 (35.4% to 87.9%) | 1 without U, 2 without φ_ext"
        " | bigger |"
    ) in rows
    assert (
        "| S0 (Gaussian process) | lift | test | all, 150 | 150 of 150 (97.5% to 100%)"
        " | 134 of 150 (83% to 93.4%) | 0.0701 (0.0458 to 0.0955)"
        " | 95th percentile, 19.5 (5.65 to 59) | 0.00112 (0.000993 to 0.00125)"
        " | 46 of 150 (24.4% to 39.2%) | none | not bigger |"
    ) in rows
    assert (
        "| S2 (Transolver ensemble) | lift | 230xx | unflagged, 19 | 3 of 19 (5.52% to 39.6%)"
        " | no value | no value | maximum, no value | no value | no value"
        " | 19 without U, 19 without φ_ext | no answer |"
    ) in rows
    under = " ".join(lines_under(text, Q1))
    assert "the 95th percentile is not the largest |E|/U" in under
    expected = [
        (NAMES[s], name, set_, pop)
        for s in ("S0", "S1", "S2")
        for name in ("lift", "drag")
        for set_ in SETS
        for pop in POPULATIONS
    ]
    assert [(a, b, c, d.split(",")[0]) for a, b, c, d in keys(rows, 4)] == expected


def test_question_2_answers_the_coarse_fits_on_the_test_set_and_asks_nothing_elsewhere():
    results, gates = made_up()
    put(results, ("question2", "S0", "Cl", "coarse", "test", "all"), {
        "cases": 147, "left_out": 3,
        "closer": {"count": 76, "cases": 147, "left_out": 3, "value": 76 / 147, "low": 0.43683,
                   "high": 0.59632},
        "mean_surrogate": {"value": -0.00272253, "low": -0.00311008, "high": -0.00234169,
                           "cases": 147, "left_out": 3},
        "mean_grid": {"value": -0.00271345, "low": -0.00310091, "high": -0.00233602, "cases": 147,
                      "left_out": 3},
        "sd_surrogate": 0.00236684, "sd_grid": 0.0023571,
        "mean_abs_surrogate": {"value": 0.00305922, "low": 0.00275919, "high": 0.00337533,
                               "cases": 147, "left_out": 3},
        "mean_abs_grid": {"value": 0.00304871, "low": 0.00275004, "high": 0.00336476,
                          "cases": 147, "left_out": 3},
        "mean_abs_difference": {"value": 1.0504e-05, "low": -1.061e-05, "high": 3.2926e-05,
                                "cases": 147, "left_out": 3},
        "sd_difference": {"value": 9.7432e-06, "low": -1.6339e-05, "high": 3.8289e-05,
                          "cases": 147, "left_out": 3},
        "mean_difference": {"value": -9.0793e-06, "low": -3.0363e-05, "high": 1.2942e-05,
                            "cases": 147, "left_out": 3},
        "answer": "no difference shown", "hypothesis": "not supported",
    })  # fmt: skip
    # An asked row whose intervals could not be worked out: no answer, and no hypothesis.
    row = ("question2", "S1", "Cd", "coarse", "test", "unflagged")
    for key, end in itertools.product(("mean_abs_difference", "sd_difference"), ("low", "high")):
        put(results, (*row, key, end), None)
    put(results, (*row, "answer"), None)
    put(results, (*row, "hypothesis"), None)
    text = report(results, gates)
    answers = rows_under(text, "### The answer")
    hypotheses = rows_under(text, "### The hypothesis: less scatter, the same bias")
    assert (
        "| S0 (Gaussian process) | lift | coarse grid | test | all, 147 (3 left out)"
        " | 76 of 147 (43.7% to 59.6%) | 0.00306 (0.00276 to 0.00338)"
        " | 0.00305 (0.00275 to 0.00336) | 1.05e-05 (-1.06e-05 to 3.29e-05)"
        " | no difference shown |"
    ) in answers
    assert (
        "| S0 (Gaussian process) | lift | coarse grid | test | all, 147 (3 left out)"
        " | -0.00272 (-0.00311 to -0.00234) | -0.00271 (-0.0031 to -0.00234)"
        " | -9.08e-06 (-3.04e-05 to 1.29e-05) | 0.00237 | 0.00236"
        " | 9.74e-06 (-1.63e-05 to 3.83e-05) | not supported |"
    ) in hypotheses
    expected = [
        (s, q, grid, set_, pop)
        for s in ("S0", "S1")
        for q in ("Cl", "Cd")
        for grid in ("coarse", "medium")
        for set_ in SETS
        for pop in POPULATIONS
    ]
    labels = {"Cl": "lift", "Cd": "drag", "coarse": "coarse grid", "medium": "medium grid"}
    for rows, key in ((answers, "answer"), (hypotheses, "hypothesis")):
        assert [(*k[:4], k[4].split(",")[0]) for k in keys(rows, 5)] == [
            (NAMES[s], labels[q], labels[grid], set_, pop) for s, q, grid, set_, pop in expected
        ]
        last = [row.split("|")[-2].strip() for row in rows]
        for (s, q, grid, set_, pop), found in zip(expected, last, strict=True):
            if (grid, set_) == ("coarse", "test"):
                said = results["question2"][s][q][grid][set_][pop][key]
                assert found == (said or "no answer")
            else:
                assert found == "not asked"
    asked = [row.split("|")[-2].strip() for row in answers if " coarse grid | test " in row]
    assert set(asked) == {BEATS, WORSE, NONE_SHOWN, "no answer"}
    asked = [row.split("|")[-2].strip() for row in hypotheses if " coarse grid | test " in row]
    assert set(asked) == {"supported", "not supported", "no answer"}
    under = " ".join(lines_under(text, Q2))
    assert "chosen with the fine grid's validation values" in under


def test_question_3_gives_the_gates_their_scores_and_why_a_set_has_no_answer():
    results, gates = made_up()

    def wil(count: int, cases: int, low: float, high: float) -> dict[str, Any]:
        return {"count": count, "cases": cases, "left_out": 0, "value": count / cases, "low": low,
                "high": high}  # fmt: skip

    def est(value: float, low: float, high: float, cases: int = 30) -> dict[str, Any]:
        return {"value": value, "low": low, "high": high, "cases": cases, "left_out": 0}

    put(results, ("question3", "S2", "Cl", "thick", "all"), {
        "cases": 30, "failing": 14, "others": 16,
        "gate": {"catch": wil(14, 14, 0.78469, 1.0), "false_alarm": wil(13, 16, 0.56991, 0.93408),
                 "auroc": est(0.75893, 0.50004, 0.91964)},
        "sigma": est(0.50446, 0.49996, 0.71429), "distance": est(0.79018, 0.61607, 0.93304),
        "extra": {"OODGuard": {"catch": wil(2, 14, 0.040094, 0.39941),
                               "false_alarm": wil(0, 16, 0.0, 0.19361),
                               "auroc": est(0.5, 0.49996, 0.71518)}},
        "answer": "knows when it is wrong",
    })  # fmt: skip
    put(results, ("question3", "S0", "Cl", "test", "all"), {
        "cases": 150, "failing": 0, "others": 150,
        "gate": {"catch": None, "false_alarm": wil(13, 150, 0.051347, 0.14263), "auroc": None},
        "sigma": None, "distance": None, "extra": {}, "answer": None,
    })  # fmt: skip
    put(results, ("question3", "S2", "Cd", "thick", "all"), {
        "cases": 30, "failing": 29, "others": 1,
        "gate": {"catch": wil(28, 29, 0.82824, 0.99389), "false_alarm": wil(0, 1, 0.0, 0.79345),
                 "auroc": None},
        "sigma": None, "distance": None,
        "extra": {"OODGuard": {"catch": wil(2, 29, 0.019121, 0.21965),
                               "false_alarm": wil(0, 1, 0.0, 0.79345), "auroc": None}},
        "answer": None,
    })  # fmt: skip
    put(results, ("question3", "S0", "Cl", "230xx", "all"), {
        "cases": 30, "failing": 30, "others": 0,
        "gate": {"catch": wil(25, 30, 0.6528, 0.9274), "false_alarm": None, "auroc": None},
        "sigma": None, "distance": None, "extra": {}, "answer": None,
    })  # fmt: skip
    put(results, ("question3", "S1", "Cl", "high-alpha", "unflagged"), {
        "cases": 30, "failing": 3, "others": 27, "gate": None, "sigma": None, "distance": None,
        "extra": {}, "answer": None,
    })  # fmt: skip
    # S1's lift has no gate: none of its sets is scored on one, and none has an answer.
    for set_, pop in itertools.product(SETS, POPULATIONS):
        put(results, ("question3", "S1", "Cl", set_, pop, "gate"), None)
        put(results, ("question3", "S1", "Cl", set_, pop, "answer"), None)
    put(gates, ("S2", "Cd"), {
        "gate": {"sigma_95": 0.00083397, "d_95": 0.32689},
        "all": {"cases": 50, "failing": 30, "flagged": 8, "flagged_by_sigma": 8, "flagged_by_d": 2},
        "unflagged": {"cases": 31, "failing": 18, "flagged": 5, "flagged_by_sigma": 5,
                      "flagged_by_d": 0},
    })  # fmt: skip
    put(gates, ("S0", "Cd", "gate", "sigma_95"), 0.0)
    put(gates, ("S0", "Cd", "gate", "d_95"), 0.32104)
    put(gates, ("S1", "Cl", "gate"), None)
    put(gates, ("S2", "OODGuard"), {"all": {"cases": 50, "flagged": 0}, "unflagged": {"cases": 31,
        "flagged": 2}})  # fmt: skip
    text = report(results, gates)
    thresholds = rows_under(text, "### The gates, from the validation cases")
    assert thresholds[8:12] == [
        "| S2 (Transolver ensemble) | lift | " + thresholds[8].split(" | ", 2)[2],
        "| S2 (Transolver ensemble) | lift | " + thresholds[9].split(" | ", 2)[2],
        "| S2 (Transolver ensemble) | drag | 0.000834 | 0.327 | all, 50 | 30 | 8 | 8 | 2 |",
        "| S2 (Transolver ensemble) | drag | 0.000834 | 0.327 | unflagged, 31 | 18 | 5 | 5 | 0 |",
    ]
    assert thresholds[2].startswith(
        "| S0 (Gaussian process) | drag | 0, out of g | 0.321 | all, 50"
    )
    assert thresholds[4].startswith("| S1 (MLP ensemble) | lift | no gate | no gate | all, 50 |")
    under = lines_under(text, "### The gates, from the validation cases")
    assert (
        "S2's OODGuard flags 0 of the 50 validation cases, and 2 of the 31 unflagged ones." in under
    )
    scored = rows_under(text, "### Scored on the judged sets")
    # the counts and the numbers to the right, the cases and the answer to the left
    rule = "|---|---|---|---|--:|--:|--:|--:|--:|--:|---|"
    assert rule in lines_under(text, "### Scored on the judged sets")
    assert (
        "| S2 (Transolver ensemble) | lift | thick | all, 30 | 14 | 14 of 14 (78.5% to 100%)"
        " | 13 of 16 (57% to 93.4%) | 0.759 (0.50004 to 0.92) | 0.504 (0.49996 to 0.714)"
        " | 0.79 (0.616 to 0.933) | knows when it is wrong |"
    ) in scored
    assert (
        "| S0 (Gaussian process) | lift | test | all, 150 | 0 | none fail"
        " | 13 of 150 (5.13% to 14.3%) | no value | no value | no value"
        " | no answer: fewer than 5 failing |"
    ) in scored
    assert (
        "| S2 (Transolver ensemble) | drag | thick | all, 30 | 29 | 28 of 29 (82.8% to 99.4%)"
        " | 0 of 1 (0% to 79.3%) | no value | no value | no value"
        " | no answer: fewer than 5 not failing |"
    ) in scored
    assert (
        "| S0 (Gaussian process) | lift | 230xx | all, 30 | 30 | 25 of 30 (65.3% to 92.7%)"
        " | all fail | no value | no value | no value | no answer: fewer than 5 not failing |"
    ) in scored
    assert (
        "| S1 (MLP ensemble) | lift | high-alpha | unflagged, 30 | 3 | no gate | no gate | no gate"
        " | no value | no value | no answer: no gate; fewer than 5 failing |"
    ) in scored
    guard = [
        line
        for line in lines_under(text, "### S2's OODGuard, scored beside the gate")
        if line.startswith("| lift") or line.startswith("| drag")
    ]
    assert (
        "| lift | thick | all, 30 | 14 | 2 of 14 (4.01% to 39.9%) | 0 of 16 (0% to 19.4%)"
        " | 0.5 (0.49996 to 0.715) |"
    ) in guard
    assert (
        "| drag | thick | all, 30 | 29 | 2 of 29 (1.91% to 22%) | 0 of 1 (0% to 79.3%) | no value |"
        in guard
    )
    expected = [
        (NAMES[s], name, set_, pop)
        for s in ("S0", "S1", "S2")
        for name in ("lift", "drag")
        for set_ in SETS
        for pop in POPULATIONS
    ]
    assert [(a, b, c, d.split(",")[0]) for a, b, c, d in keys(scored, 4)] == expected
    assert [(a, b, c.split(",")[0]) for a, b, c in keys(guard, 3)] == [
        (name, set_, pop) for name in ("lift", "drag") for set_ in SETS for pop in POPULATIONS
    ]


def test_a_ratio_of_e_to_u_near_1_shows_which_side_of_1_it_lies_on_wherever_it_is_given():
    results, gates = made_up()
    near = {"value": 0.99996, "low": 0.99991, "high": 1.00004}
    also = results["also"]
    results["question1"]["S1"]["Cl"]["test"]["unflagged"]["ratio_high"].update(near)
    also["members"]["S2"]["Cd"]["thick"]["all"][2].update(near)
    also["learning_curve"]["S0"]["Cd"]["256"]["unflagged"].update(near)
    also["moment"]["S1"]["230xx"]["all"]["ratio"].update(near)
    text = report(results, gates)
    shown = "0.99996 (0.9999 to 1.00004)"
    q1 = [
        row
        for row in rows_under(text, Q1)
        if row.startswith("| S1 (MLP ensemble) | lift | test | unflagged")
    ]
    assert len(q1) == 1 and f"| 95th percentile, {shown} |" in q1[0]
    members = [
        row
        for row in under_also(text, "### Each member's median |E|/U")
        if row.startswith("| S2 (Transolver ensemble) | drag | thick | all")
    ]
    assert len(members) == 1 and row_cells(members[0])[6] == shown
    curve = [
        row
        for row in under_also(text, "### The learning curve")
        if row.startswith("| S0 (Gaussian process) | drag | 256 |")
    ]
    assert len(curve) == 1 and row_cells(curve[0])[4] == f"{shown} over 98 (2 left out)"
    moment = [
        row
        for row in under_also(text, "### Cm")
        if row.startswith("| S1 (MLP ensemble) | 230xx | all")
    ]
    assert len(moment) == 1 and row_cells(moment[0])[4] == f"{shown} over 20 (10 left out)"


def row_cells(row: str) -> list[str]:
    return [cell.strip() for cell in row.split("|")[1:-1]]


ALSO = "## Also reported, without an answer"


def under_also(text: str, heading: str) -> list[str]:
    return lines_under(text, heading) if heading in text.split("\n") else []


def test_what_is_reported_beside_the_answers_is_given_whole_with_its_cases():
    results, gates = made_up()

    def est(value: float, low: float, high: float, cases: int, left_out: int = 0) -> dict[str, Any]:
        return {"value": value, "low": low, "high": high, "cases": cases, "left_out": left_out}

    def wil(count: int, cases: int, low: float, high: float) -> dict[str, Any]:
        return {"count": count, "cases": cases, "left_out": 0, "value": count / cases, "low": low,
                "high": high}  # fmt: skip

    also = ("also",)
    put(results, (*also, "spearman", "S0", "Cl", "test", "all"),
        {"value": 0.9999964442864128, "low": None, "high": None, "cases": 150,
         "left_out": 0})  # fmt: skip
    put(results, (*also, "spearman", "S0", "Cl", "test", "unflagged"),
        {"value": 0.99998799879988, "low": None, "high": None, "cases": 100,
         "left_out": 0})  # fmt: skip
    # constant predictions: no rank correlation, over the cases still
    put(results, (*also, "spearman", "S1", "Cd", "thick", "all"),
        {"value": None, "low": None, "high": None, "cases": 30, "left_out": 0})  # fmt: skip
    put(results, (*also, "coverage", "S2", "Cd", "test", "all"), wil(137, 150, 0.85737, 0.94865))
    put(results, (*also, "coverage", "S2", "Cd", "test", "unflagged"),
        wil(89, 100, 0.81369, 0.93746))  # fmt: skip
    put(results, (*also, "members", "S2", "Cl", "test", "all"), [
        est(3.5553, 2.672, 5.1212, 148, 2), est(2.582, 2.1543, 3.246, 148, 2),
        est(2.682, 2.0797, 3.5493, 148, 2), est(1.5537, 1.3143, 1.9372, 148, 2),
        est(1.7043, 1.3856, 2.1778, 148, 2),
    ])  # fmt: skip
    put(results, (*also, "learning_curve", "S0", "Cl", "64", "all"),
        est(0.75463, 0.55548, 0.96196, 148, 2))  # fmt: skip
    put(results, (*also, "learning_curve", "S0", "Cl", "64", "unflagged"),
        est(0.59043, 0.45897, 0.78999, 100))  # fmt: skip
    put(results, (*also, "moment", "S0", "thick", "all"), {
        "error": est(0.00027292, 8.6114e-05, 0.00049139, 30),
        "ratio": est(2.0544, 0.87606, 8.8955, 20, 10),
    })  # fmt: skip
    put(results, (*also, "fields", "box_p"), {
        "all": est(0.013944, 0.012825, 0.01471, 150), "unflagged": est(0.012736, 0.011713,
        0.013677, 100),
    })  # fmt: skip
    put(results, (*also, "length_scales", "Cl"), {
        "kernel": "6.91**2 * Matern(length_scale=[9.19, 9.74, 16.8, 4.97, 27.6], nu=2.5)"
        " + WhiteKernel(noise_level=1e-10)",
        "constant": 47.730775940743726,
        "length_scales": [9.190310360116408, 9.744953016646162, 16.84978425613843,
                          4.971255942237321, 27.573929911930115],
        "noise_level": 9.999999999999996e-11,
    })  # fmt: skip
    text = report(results, gates)
    assert ALSO in text.split("\n")
    spearman = under_also(
        text, "### Spearman's rank correlation of the prediction and the fine grid's value"
    )
    assert "| S0 (Gaussian process) | lift | test | 0.999996 over 150 | 0.99999 over 100 |" in (
        spearman
    )
    assert any(
        row.startswith("| S1 (MLP ensemble) | drag | thick | no value over 30 | ")
        for row in spearman
    )
    coverage = under_also(text, "### The coverage of S ± 1.96σ")
    assert (
        "| S2 (Transolver ensemble) | drag | test | 137 of 150 (85.7% to 94.9%)"
        " | 89 of 100 (81.4% to 93.7%) |"
    ) in coverage
    members = under_also(text, "### Each member's median |E|/U")
    assert (
        "| S2 (Transolver ensemble) | lift | test | all, 148 (2 left out) | 3.56 (2.67 to 5.12)"
        " | 2.58 (2.15 to 3.25) | 2.68 (2.08 to 3.55) | 1.55 (1.31 to 1.94) | 1.7 (1.39 to 2.18) |"
    ) in members
    curve = under_also(text, "### The learning curve")
    assert (
        "| S0 (Gaussian process) | lift | 64 | 0.755 (0.555 to 0.962) over 148 (2 left out)"
        " | 0.59 (0.459 to 0.79) over 100 |"
    ) in curve
    moment = under_also(text, "### Cm")
    assert (
        "| S0 (Gaussian process) | thick | all, 30 | 0.000273 (8.61e-05 to 0.000491)"
        " | 2.05 (0.876 to 8.9) over 20 (10 left out) |"
    ) in moment
    fields = under_also(text, "### S2's field errors")
    assert (
        "| p in the box | 0.0139 (0.0128 to 0.0147) over 150 | 0.0127 (0.0117 to 0.0137) over 100 |"
        in fields
    )
    # Each field's row holds its own numbers (the made-up numbers all differ).
    table = script()
    for key, label in (
        ("box_u", "u in the box"),
        ("box_v", "v in the box"),
        ("box_p", "p in the box"),
        ("box_nut", "ν_t in the box"),
        ("surface_p", "p on the section"),
        ("surface_tau_x", "the wall shear stress's x on the section"),
        ("surface_tau_y", "the wall shear stress's y on the section"),
    ):
        found = results["also"]["fields"][key]
        cells = [table.counted_over(found[p]) for p in POPULATIONS]
        assert f"| {label} | {cells[0]} | {cells[1]} |" in fields, key
    assert all(len(row.split(" | ")) == 9 for row in members if row.startswith("| S"))
    cost = under_also(text, "### Cost")
    prose = " ".join(line for line in cost if not line.startswith("|"))
    assert "1,082 core-hours" in prose
    assert "its three grids at their caps together, averaged over the 790 cases: 1.25" in prose
    assert "the surrogate costs less from the first whole number of predictions above it" in prose
    assert "its recipe search's and its members' training" in prose
    assert any("| Search and training, GPU hours |" in line for line in cost)
    assert [line for line in cost if line.startswith(("| S0", "| S1", "| S2"))] == [
        "| S0 (Gaussian process) | 0.118 | none | 1,082 | 9.37e-08 | no GPU | 863.6 |",
        "| S1 (MLP ensemble) | 0.768 | none | 1,083 | 3.76e-08 | 0.000375 | 864.2 |",
        "| S2 (Transolver ensemble) | 20.9 | 20.1 | 1,103 | 0.0245 | 1 | 897.8 |",
    ]
    kernels = under_also(text, "### S0's kernels")
    assert (
        "| lift | `6.91**2 * Matern(length_scale=[9.19, 9.74, 16.8, 4.97, 27.6], nu=2.5)"
        " + WhiteKernel(noise_level=1e-10)` | 47.7 | 9.19, 9.74, 16.8, 4.97, 27.6 | 1e-10 |"
    ) in kernels
    assert [line.split(" | ")[0] for line in kernels if line.startswith("| ") and "`" in line] == [
        "| lift",
        "| drag",
        "| moment",
    ]
    lines = text.split("\n")
    assert lines[0] == "# Every number of questions 1 to 3"
    assert "- Not in `results.json` yet: question 4's searches." in lines
    order = [Q1, Q2, Q3, ALSO]
    assert [lines.index(h) for h in order] == sorted(lines.index(h) for h in order)
    assert text.endswith("|\n") and not text.endswith("\n\n")


def forms(table: ModuleType, found: float) -> set[str]:
    """Every way ``table.py`` may write a number."""
    out = {table.number(found, about) for about in (None, 1.0, 0.5)}
    return out | {table.percent(found), table.break_even(found), str(found)}


def leaves(tree: Any, path: tuple[Any, ...] = ()) -> list[tuple[tuple[Any, ...], Any]]:
    """Every number and word in ``tree`` with its path, but a share's value (it is written as
    its count of its cases)."""
    out: list[tuple[tuple[Any, ...], Any]] = []
    if isinstance(tree, dict):
        node = cast(dict[str, Any], tree)
        for key, value in node.items():
            if not (key == "value" and "count" in node):
                out += leaves(value, (*path, key))
        return out
    if isinstance(tree, list):
        for k, item in enumerate(cast(list[Any], tree)):
            out += leaves(item, (*path, k))
        return out
    return [(path, tree)]


def together_forms(table: ModuleType, results: dict[str, Any], path: tuple[Any, ...]) -> set[str]:
    """How question 4's verified L/D, or an end of its band, is written, where ``path`` is one of
    them: together, to the figures that show which side of each end the L/D lies on; each its own
    text alone."""
    if path[:2] != ("question4", "candidates"):
        return set()
    found = results["question4"]["candidates"][path[2]]
    if found["verified"] is None:
        return set()
    ratio, ends = table.together(found["verified"]["L/D"], found["band"])
    if path[3:] == ("verified", "L/D"):
        return {ratio}
    return {ends[path[4]]} if path[3] == "band" else set()


def unwritten(table: ModuleType, results: dict[str, Any], text: str) -> list[tuple[Any, ...]]:
    """The path of every number and word of ``results`` that ``text`` does not hold in a form
    ``table.py`` may write it in (``forms``, and with what it is written together,
    ``together_forms``), but a share's value, a flag, a count of none left out, and what is
    missing."""
    missed: list[tuple[Any, ...]] = []
    for path, found in leaves(results):
        if found is None or path[0] == "missing":
            continue
        if isinstance(found, bool) or path[-1] == "left_out" and found == 0:
            continue
        if isinstance(found, str):
            if found not in text:
                missed.append(path)
        elif not any(
            form in text for form in forms(table, found) | together_forms(table, results, path)
        ):
            missed.append(path)
    return missed


def test_the_committed_results_md_is_the_one_table_py_writes_and_holds_every_number():
    table = script()
    results = json.loads((STUDY / "results.json").read_text())
    text = table.document(table.checked(results, table.gate_files(), table.set_sizes()))
    assert (STUDY / "results.md").read_bytes() == text.encode()
    assert unwritten(table, results, text) == []
