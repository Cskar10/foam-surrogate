"""The top README's results: every number written in digits in its results sections (the result
so far, what it cost and its limits) comes from a committed file; outside the data's sub-section,
the result so far says nothing but sentences the test holds word for word, each number and answer
in them written from the committed files, its answers in their order, but for the camber study's
two sentences, held word for word alone; and the tables there are the ones ``table.py`` writes
from them."""

from __future__ import annotations

import csv
import functools
import importlib.util
import itertools
import json
import math
import re
import statistics
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from statistics import NormalDist
from types import ModuleType
from typing import Any

import pytest

from foam_surrogate.judge import CLASS_CASES, COVERAGE_WIDTH
from foam_surrogate.readme import numbers, unbacked, where
from foam_surrogate.scalar import DRAG_TOLERANCE, LIFT_TOLERANCE

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "studies" / "dataset"
SURROGATES = ROOT / "studies" / "surrogates"
#: Names that carry digits but are not numbers: sections, the surrogates, a set, a report.
NAMES = (
    "NACA 0012",
    "NACA 4-digit",
    "NACA 230",
    "NACA Report 824",
    "S0",
    "S1",
    "S2",
    "230xx",
    "2D",
    "Question 4",
)
OUT_OF_RANGE = ("thick", "high-alpha", "230xx")
#: Question 3's answers (prereg.md, "Question 3"): the interval of g's AUROC above 0.5 or not.
KNOWS, NOT_SHOWN = "knows when it is wrong", "not shown to rank its failures"
#: Each rule the results restate, with the words of the pre-registration's pinned text it restates
#: ("Which cases enter each number" and questions 1 to 3): the README's words stand in one of its
#: claims, and the pre-registration's in its pinned text.
RULES = (
    ("over all of a set's cases (the headline)", "the answer over all the cases is the headline"),
    (
        "bigger than the CFD's where the median of |E|/U over a set's cases with a U exceeds one",
        "of |E|/U exceeds 1, and not bigger otherwise",
    ),
    (
        "S0 and S1 were trained again on the coarse grid's values",
        "S0 and S1 are trained again on the coarse grid's values",
    ),
    (
        "beats the coarse CFD where the interval of mean |e_S| − mean |e_C| lies below zero, and"
        " is worse where it lies above",
        "interval of mean |e_S| − mean |e_C| lies below zero, it is worse if the interval lies"
        " above zero",
    ),
    (
        "averages out part of the coarse grid's case-to-case scatter and keeps its bias",
        "averages out part of the coarse grid's case-to-case scatter and keeps its bias",
    ),
    ("no shift in bias is detected", "no shift in bias detected"),
    (
        "A prediction fails where |E| exceeds the engineering tolerance",
        "A prediction fails if |E| exceeds the engineering tolerance",
    ),
    (
        "knows when it is wrong where the interval of the AUROC of the gate's score lies above 0.5",
        "knows when it is wrong if the 95% interval of the AUROC of g lies above 0.5",
    ),
    ("E is a prediction less the fine grid's value", "E = S − φ1"),
    ("its numerical and iterative uncertainty combined", "U = √(U_num² + U_it²)"),
    (
        "against φ_ext, the value extrapolated from the three grids",
        "measured against φ_ext, the value extrapolated from the three grids",
    ),
    (
        "within 0.01 in lift and 2% of the fine grid's value in drag, the engineering tolerance",
        "the engineering tolerance: 0.01 for lift, 2% of |φ1| for",
    ),
    (
        "A gate flags a prediction from the surrogate's spread and its inputs' distance to the"
        " training cases",
        "g = max(σ/σ_95, d/d_95), and it flags a prediction when g > 1",
    ),
    (
        "with fewer than 5 predictions failing or 5 passing",
        "With fewer than 5 failures or 5 others in the set, or no gate, there is no answer",
    ),
    (
        "fewer than 5 predictions fail or 5 pass",
        "With fewer than 5 failures or 5 others in the set, or no gate, there is no answer",
    ),
    (
        "S ± 1.96σ, holds the fine grid's value",
        "The empirical coverage of S ± 1.96σ, the share of cases with |E| ≤ 1.96σ",
    ),
    (
        "has cost less than the CFD only after",
        "the number of predictions at which the surrogate has cost less than the CFD",
    ),
    ("worked out the same way from its CPU time alone", "worked out from its CPU time alone"),
    ("The surrogates' intervals are nominal", "These intervals are nominal and descriptive"),
)
#: Each figure of the results, its alt text and its path, under the heading of what it shows.
FIGURES = {
    "### Is the surrogate's error bigger than the CFD's?": [
        ("The median of |E|/U of each surrogate on each set", "studies/surrogates/question1.png")
    ],
    "### Can it beat the CFD it learned from?": [
        (
            "The coarse-trained fits' errors against the coarse grid's",
            "studies/surrogates/question2.png",
        )
    ],
    "### Does it know when it is wrong?": [
        (
            "Each gate's score against the error over the tolerance",
            "studies/surrogates/question3.png",
        )
    ],
    "### Does its optimum survive a re-run in CFD?": [
        (
            "Each candidate's Cp from the re-run in CFD and from S2",
            "studies/surrogates/question4.png",
        )
    ],
    "### A reading beside the answers": [],
    "### S2's fields": [
        (
            "The Transolver against the CFD on its median test case",
            "studies/surrogates/s2-fields.png",
        )
    ],
    "### Camber lines it was not trained on": [
        ("Both models' errors, case by case, on each set and line", "studies/camber/families.png")
    ],
    "### The data and its error bar": [
        (
            "The numerical uncertainty of drag and lift across the design space",
            "studies/dataset/uncertainty.png",
        )
    ],
}


def script(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def table_script() -> ModuleType:
    """``studies/surrogates/table.py``, which writes the README's tables from ``results.json``."""
    if str(SURROGATES) not in sys.path:
        sys.path.insert(0, str(SURROGATES))  # table.py imports the modules beside it by name
    return script(SURROGATES / "table.py", "surrogates_table")


def results() -> dict[str, Any]:
    return json.loads((SURROGATES / "results.json").read_text())


@functools.cache
def tables() -> list[list[str]]:
    """The README's tables, each with its marker lines, as ``table.py`` writes them from the
    committed results, the gates' files and the dataset's manifest."""
    table = table_script()
    found = table.checked(results(), table.gate_files(), table.set_sizes())
    return [
        [start, *lines, end]
        for (start, end), lines in zip(table.MARKERS, table.readme_tables(found), strict=True)
    ]


def rows(name: str) -> list[dict[str, str]]:
    with (DATASET / name).open() as f:
        return list(csv.DictReader(f))


def way(deviation: float) -> str:
    """A deviation in percent as the README words it: ``0.20% below``."""
    return f"{abs(deviation):.2f}% {'below' if deviation < 0 else 'above'}"


def one(found: set[Any]) -> Any:
    """The one value every cell shares, refused where they differ."""
    assert len(found) == 1, found
    return next(iter(found))


@functools.cache
def answers() -> dict[str, list[str]]:
    """What each part of the results held to its claims says (``held``), by its heading and in
    the order it says it: the sentences that say how questions 1 to 4 were answered, that state
    the answers and the reading beside them and that show S2's fields, with each question's table
    and its marker lines where it stands, each held word for word, each number and answer in it
    written from the committed results and checked against them; then the camber study's two
    sentences, the one that points to it and its figure's caption, held word for word alone (its
    answer is that study's, by its own rule, in ``studies/camber/results.md``)."""
    found = results()
    table = table_script()
    number, names = table.number, dict(table.SURROGATES)
    q1, q2, q3 = found["question1"], found["question2"], found["question3"]
    cover = found["also"]["coverage"]

    def said(s: str, q: str, set_: str, population: str = "all") -> Any:
        return q1[s][q][set_][population]["answer"]

    def median(s: str, q: str, set_: str) -> dict[str, Any]:
        return q1[s][q][set_]["all"]["ratio_median"]

    # Question 1.
    test01 = one({said(s, q, "test") for s in ("S0", "S1") for q in ("Cl", "Cd")})
    test2 = one({said("S2", q, "test") for q in ("Cl", "Cd")})
    tolerance = [
        q1[s][q]["test"]["all"]["within_tolerance"]
        for s in ("S0", "S1", "S2")
        for q in ("Cl", "Cd")
    ]
    assert all(t["count"] == t["cases"] for t in tolerance[:5])  # all but S2's drag
    s2_drag = tolerance[5]
    assert one({said(s, "Cd", set_) for s in ("S0", "S1") for set_ in OUT_OF_RANGE}) == "not bigger"
    assert said("S0", "Cl", "230xx") == said("S1", "Cl", "230xx") == "bigger"
    assert said("S1", "Cl", "thick") == said("S1", "Cl", "high-alpha") == "bigger"
    assert said("S0", "Cl", "thick") == "bigger" and said("S0", "Cl", "high-alpha") == "not bigger"
    differ = [
        (s, q, set_)
        for s, q, set_ in itertools.product(("S0", "S1", "S2"), ("Cl", "Cd"), q1["S0"]["Cl"])
        if said(s, q, set_) != said(s, q, set_, "unflagged")
    ]
    assert differ == [("S0", "Cl", "thick")]
    assert said("S0", "Cl", "thick", "unflagged") == "not bigger"
    assert {said("S2", q, set_, p) for q in ("Cl", "Cd") for set_ in q1["S2"]["Cl"]
            for p in ("all", "unflagged")} == {"bigger"}  # fmt: skip
    # Question 2, asked of the coarse-trained fits on the test set.
    assert list(q2) == ["S0", "S1"]
    asked = [q2[s][q]["coarse"]["test"][p] for s in ("S0", "S1") for q in ("Cl", "Cd")
             for p in ("all", "unflagged")]  # fmt: skip
    assert one({record["answer"] for record in asked}) == "no difference shown"
    assert one({record["hypothesis"] for record in asked}) == "not supported"
    # Question 3, over all of a set's cases, and over the unflagged ones where it differs.
    cells = list(itertools.product(("S0", "S1", "S2"), ("Cl", "Cd"), q3["S0"]["Cl"]))
    answer = {cell: q3[cell[0]][cell[1]][cell[2]]["all"]["answer"] for cell in cells}
    knows = [cell for cell in cells if answer[cell] == KNOWS]
    assert knows == [
        ("S0", "Cd", "high-alpha"),
        ("S1", "Cl", "thick"),
        ("S1", "Cd", "high-alpha"),
        ("S2", "Cl", "thick"),
        ("S2", "Cl", "high-alpha"),
        ("S2", "Cd", "test"),
    ]
    assert [cell for cell in cells if answer[cell] == NOT_SHOWN] == [("S2", "Cl", "230xx")]
    unanswered = [cell for cell in cells if answer[cell] is None]
    for s, q, set_ in unanswered:  # each for too few failing or passing, none for want of a gate
        record = q3[s][q][set_]["all"]
        assert record["gate"] is not None, (s, q, set_)
        assert min(record["failing"], record["others"]) < CLASS_CASES, (s, q, set_)
    assert {q3[s][q]["test"]["all"]["failing"] for s in ("S0", "S1") for q in ("Cl", "Cd")} == {0}
    failing = [q3["S2"]["Cd"][set_]["all"]["failing"] for set_ in OUT_OF_RANGE]
    size = one({q3["S2"]["Cd"][set_]["all"]["cases"] for set_ in OUT_OF_RANGE})
    other = {
        cell: q3[cell[0]][cell[1]][cell[2]]["unflagged"]["answer"]
        for cell in cells
        if q3[cell[0]][cell[1]][cell[2]]["unflagged"]["answer"] != answer[cell]
    }
    assert other == {("S1", "Cl", "thick"): None, ("S2", "Cl", "thick"): NOT_SHOWN,
                     ("S2", "Cd", "test"): NOT_SHOWN}  # fmt: skip
    # The reading: S0's medians the smallest on the test set, apart from S1's; S2's lift on 230xx.
    lift, drag = ([median(s, q, "test") for s in ("S0", "S1", "S2")] for q in ("Cl", "Cd"))
    for medians in (lift, drag):
        assert medians[0]["value"] < min(m["value"] for m in medians[1:])
        assert medians[0]["high"] < medians[1]["low"]
    far = [median(s, "Cl", "230xx")["value"] for s in ("S0", "S1", "S2")]
    assert far[2] < min(far[:2])
    held = [cover[s][q]["test"]["all"] for s in ("S0", "S1", "S2") for q in ("Cl", "Cd")]
    test_cases = one({h["cases"] for h in held})
    far_held = [cover[s]["Cl"]["230xx"]["all"] for s in ("S0", "S1", "S2")]
    assert {h["count"] for h in far_held[:2]} == {0}
    level = 2.0 * NormalDist().cdf(COVERAGE_WIDTH) - 1.0
    m = [[number(x["value"], 1.0) for x in medians] for medians in (lift, drag)]
    # How the answers were reached: the judged sets are the test set and three out of range, and
    # the tables and results.md are table.py's (each checked against its source elsewhere here
    # and in test_results_md_study).
    assert list(q1["S0"]["Cl"]) == ["test", *OUT_OF_RANGE] and len(OUT_OF_RANGE) == 3
    assert (SURROGATES / "table.py").is_file() and (SURROGATES / "results.md").is_file()
    fields = found["also"]["fields"]["box_p"]["all"]["cases"]
    assert fields % 2 == 0  # its median the lower of the two middle cases
    q1_table, q2_table, q3_table, q4_table = tables()
    opening = [
        f"The {names['S0']} (S0), the {names['S1']} (S1) and the Transolver's five members (S2)"
        " were fitted and frozen ([studies/surrogates](studies/surrogates/README.md)), and then"
        " each predicted the cases it is judged on, once, as [the pre-registration](prereg.md)"
        " sets out: the test set, inside the ranges the cases were drawn from, and three sets"
        " that each take one input out of range",
        "Each answer below is read by the rule the pre-registration fixed before training, over"
        " all of a set's cases (the headline) and over its unflagged ones, whose lift and drag"
        " settled on every grid and have a U_num",
        "`studies/surrogates/table.py` writes the tables from the committed results, and every"
        " number behind them is in [studies/surrogates/results.md](studies/surrogates/results.md)",
    ]
    bigger = [
        "E is a prediction less the fine grid's value, and U the CFD's own error bar on the case,"
        " its numerical and iterative uncertainty combined",
        "The surrogate's error is bigger than the CFD's where the median of |E|/U over a set's"
        " cases with a U exceeds one",
        f"On the test set the errors of S0 and S1 are {test01}, in lift or in drag, and those of S2"
        f" are {test2} in both",
        f"Every test prediction of S0 and S1 is within {LIFT_TOLERANCE:g} in lift and"
        f" {DRAG_TOLERANCE:.0%} of the fine grid's value in drag, the engineering tolerance, as is"
        f" S2's lift, and S2's drag is within it on {s2_drag['count']} of the {s2_drag['cases']}",
        "Out of range, the drag errors of S0 and S1 are not bigger on any set",
        "Their lift errors are bigger on the 230xx set, a camber line no surrogate was trained on,"
        f" where the median of |E|/U is {number(far[0], 1.0)} for S0 and {number(far[1], 1.0)}"
        " for S1",
        "S1's are bigger on the thick and high-alpha sets as well",
        "S0's are bigger on the thick set over all its cases but not over its unflagged ones, and"
        " not bigger on the high-alpha set",
        "The errors of S2 are bigger on every set, in lift and in drag",
        *q1_table,
        "Each cell gives the median of |E|/U and the answer read from it, over the set's cases, or"
        " over those with a U where some have none",
    ]
    beats = [
        "S0 and S1 were trained again on the coarse grid's values, and their errors measured, as"
        " the coarse grid's own are, against φ_ext, the value extrapolated from the three grids",
        "A fit beats the coarse CFD where the interval of mean |e_S| − mean |e_C| lies below zero,"
        " and is worse where it lies above",
        "On the test set, where the pre-registration asks it, neither is shown to beat the coarse"
        " CFD or to be worse, in lift or in drag, over all the cases and over the unflagged ones",
        "The hypothesis that the coarse-trained surrogate averages out part of the coarse grid's"
        " case-to-case scatter and keeps its bias, supported where its scatter is shown smaller"
        " and no shift in bias is detected, is supported for neither",
        *q2_table,
        "Each row is over the test cases with a φ_ext, as its third cell says; the answer is read"
        " from the interval of mean |e_S| − mean |e_C|, and the hypothesis from the two intervals"
        " beside it",
    ]
    wrong = [
        "A prediction fails where |E| exceeds the engineering tolerance",
        # judge.question3's rule: the interval of g's AUROC above 0.5.
        "A gate flags a prediction from the surrogate's spread and its inputs' distance to the"
        " training cases, and the surrogate knows when it is wrong where the interval of the AUROC"
        " of the gate's score lies above 0.5",
        f"Over all of a set's cases, {len(cells) - len(unanswered)} of the {len(cells)}"
        " combinations of surrogate, quantity and set have an answer",
        f"The surrogate knows when it is wrong on {len(knows)}: S0's drag on the high-alpha set,"
        " S1's lift on the thick set and its drag on the high-alpha set, and S2's lift on the thick"
        " and high-alpha sets and its drag on the test set",
        "S2 is not shown to rank its failures in lift on the 230xx set",
        f"The other {len(unanswered)} have no answer, with fewer than {CLASS_CASES} predictions"
        f" failing or {CLASS_CASES} passing: S0 and S1 fail on none of the test cases, and S2's"
        f" drag fails on {min(failing)} to {max(failing)} of each out-of-range set's {size}",
        f"Over the unflagged cases {len(other)} answers differ: S1's lift on the thick set has"
        " none, and S2's lift on the thick set and its drag on the test set are not shown",
        *q3_table,
        "Each cell gives the interval of the AUROC of the gate's score and the answer read from"
        " it, or the failing predictions where there is none",
    ]
    # Question 4, by the band about each candidate's own prediction (judge.question4): every
    # candidate verified, S0's all surviving and S2's none, over the unflagged ones too.
    q4 = found["question4"]["candidates"]
    s0, s2 = ([c for c in q4 if c["surrogate"] == s] for s in ("S0", "S2"))
    gated, plain = ([c for c in s2 if c["search"] == k] for k in ("gated", "plain"))
    assert len(s0) + len(s2) == len(q4) and all(c["verified"] is not None for c in q4)
    assert all(c["survives"] for c in s0) and not any(c["survives"] for c in s2)
    (flagged,) = [c["name"] for c in q4 if c["verified"]["flagged"]]
    # Why it is flagged, from the committed re-run's manifest, as results.json carries the flag
    # alone: the one row it flags, and each of its reasons the fine grid's ("did not settle").
    with (SURROGATES / "rerun" / "manifest.csv").open(newline="") as f:
        rerun = {row["name"]: row for row in csv.DictReader(f)}
    assert [name for name, row in rerun.items() if row["flagged"] == "True"] == [flagged]
    reasons = rerun[flagged]["flag_reason"].split("; ")
    assert all(reason.endswith(" unsettled on fine") for reason in reasons)
    unflagged = [c for c in q4 if not c["verified"]["flagged"]]
    assert {c["surrogate"] for c in unflagged} == {"S0", "S2"}  # each answer over some

    def span(values: list[float]) -> str:
        return f"{number(min(values))} to {number(max(values))}"

    def ratios(candidates: list[dict[str, Any]], key: str) -> list[float]:
        return [c[key]["L/D"] for c in candidates]

    survives = [
        "For each surrogate and search: its candidates, their solves, how many survive the re-run"
        " in CFD and how many are not verified, and how many of the unflagged ones survive",
        *q4_table,
        f"S0's {len(s0)} candidates all survive, plain and gated: each one's verified L/D,"
        f" {span(ratios(s0, 'verified'))}, lies within its band about S0's prediction",
        f"S2's {len(s2)} do not: its gated candidates verify at {span(ratios(gated, 'verified'))}"
        f" against a predicted {span(ratios(gated, 'predicted'))}, and its plain ones at"
        f" {span(ratios(plain, 'verified'))} against a predicted"
        f" {span(ratios(plain, 'predicted'))}, at designs where S2 predicts a drag of"
        f" {number(max(c['predicted']['Cd'] for c in plain))} or less",
        f"None is not verified, and the one flagged candidate, {flagged}, whose fine grid did not"
        " settle, changes neither answer",
        "Each candidate's Cp around its section, from the re-run in CFD and from S2",
    ]
    reading = [
        "The pre-registration ranks no surrogate against another, so what follows is a reading of"
        " the numbers above, not one of its answers",
        f"On the test set S0 has the smallest errors: its median |E|/U is {m[0][0]} in lift and"
        f" {m[1][0]} in drag, against {m[0][1]} and {m[1][1]} for S1 and {m[0][2]} and {m[1][2]}"
        " for S2, and the intervals of S0's medians lie below S1's",
        f"Its nominal {level:.0%} band, S ± {COVERAGE_WIDTH:g}σ, holds the fine grid's value on"
        f" {held[0]['count']} and {held[1]['count']} of the {test_cases} test cases in lift and"
        f" drag; S1's holds it on {held[2]['count']} and {held[3]['count']}, and S2's on"
        f" {held[4]['count']} and {held[5]['count']}",
        "Out of range no surrogate is ahead everywhere: on the 230xx set S2's lift error is the"
        f" smallest, a median |E|/U of {number(far[2], 1.0)} against {number(far[0], 1.0)} for S0"
        f" and {number(far[1], 1.0)} for S1, and S2's band holds the fine grid's lift on"
        f" {far_held[2]['count']} of the {far_held[2]['cases']} cases there, those of S0 and S1 on"
        " none",
    ]
    flow = [
        "S2 predicts the flow around the section as well. Its fields beside the CFD's, on the"
        " test case whose error in the pressure in the box around the section is the median of"
        f" the {fields}, the lower of the two middle ones",
    ]
    camber = [
        "A later study ([studies/camber](studies/camber/README.md)), by a rule pushed before its"
        " runs, fitted S0's recipe again with the camber line given in thin-airfoil terms and set"
        " it beside the committed S0 on four camber lines that no case had used: its answer is no"
        " in lift and in drag, for the new model's lift error, though within the engineering"
        " tolerance on every case where the committed S0's is on none, is still bigger than the"
        " CFD's, and its drag error is not shown to be smaller than the committed S0's",
        "Both models' errors, case by case, on the dataset's four judged sets and the study's four"
        " lines; the new model's predictions of the judged sets were made after the study's answer"
        " and are judged by no rule, as the probe that chose its inputs had seen those sets before"
        " the rule",
    ]
    return {
        "## The result so far": opening,
        "### Is the surrogate's error bigger than the CFD's?": bigger,
        "### Can it beat the CFD it learned from?": beats,
        "### Does it know when it is wrong?": wrong,
        "### Does its optimum survive a re-run in CFD?": survives,
        "### A reading beside the answers": reading,
        "### S2's fields": flow,
        "### Camber lines it was not trained on": camber,
    }


@functools.cache
def claims() -> dict[str, list[str]]:
    """The sentences of each results section that carry a number or state an answer, written
    from the committed files: the surrogates' results, tolerances, timings and cost, the gates'
    files, the manifests and their summary, the NACA 0012 check, the timing study's size, the
    dataset's design and the PALMO comparison's sections."""
    counts = json.loads((DATASET / "summary.json").read_text())
    sets = counts["sets"]
    final, caps = rows("manifest.csv"), rows("manifest-caps.csv")
    families = Counter(r["family"] for r in final)
    drag = [100 * float(r["Cd_u_num"]) / abs(float(r["Cd_fine"])) for r in final if r["Cd_u_num"]]
    lift = [float(r["Cl_u_num"]) for r in final if r["Cl_u_num"]]
    check = json.loads((ROOT / "studies" / "naca0012" / "check.json").read_text())
    at_10 = {c["quantity"]: c for c in check["checks"] if c["alpha_deg"] == 10.0}
    cl, cd = at_10["Cl"], at_10["Cd"]
    assert cl["passed"] and cd["passed"]
    assert cl["compared_is"] == cd["compared_is"] == "phi_ext"  # the extrapolated values
    sized = json.loads((ROOT / "studies" / "timing" / "timings.json").read_text())["dataset"]
    seconds = [float(r["core_seconds"]) for r in caps]
    case = math.fsum(seconds) / len(seconds)
    by_name = {r["name"]: r for r in caps}

    def took(row: dict[str, str], level: str) -> float:
        """A run-on's own solver seconds: its level's of record less those at the cap."""
        cap = by_name[row["name"]][f"{level}_solver_seconds"]
        return float(row[f"{level}_solver_seconds"]) - float(cap)

    ran_on = math.fsum(took(r, level) for r in final for level in r["ran_on"].split())
    (cpu,) = {r["cpu"] for r in [*caps, *final]}
    (out,) = {sets[name]["cases"] for name in OUT_OF_RANGE}
    table = table_script()
    number, break_even = table.number, table.break_even
    found = results()
    cost = found["also"]["cost"]
    timing = json.loads((SURROGATES / "timing.json").read_text())
    q3 = found["question3"]
    cells = [
        q3[s][q][set_][population]
        for population in ("all", "unflagged")
        for s in ("S0", "S1", "S2")
        for q in ("Cl", "Cd")
        for set_ in q3["S0"]["Cl"]
    ]
    unanswered = [cell for cell in cells[: len(cells) // 2] if cell["answer"] is None]
    unflagged = [cell for cell in cells[len(cells) // 2 :] if cell["answer"] is None]
    for cell in [*unanswered, *unflagged]:  # each for too few failing or passing, not for want
        assert cell["gate"] is not None  # of a gate
        assert min(cell["failing"], cell["others"]) < CLASS_CASES
    generate = script(DATASET / "generate.py", "dataset_generate")
    low, high = generate.SETS["high-alpha"].space["alpha_deg"]
    palmo = sorted({p.name.split("-")[0] for p in (ROOT / "studies" / "palmo").glob("*-a*")})
    cambered = [name for name in palmo if name[0] != "0"]
    (at,) = {10 * int(name[1]) for name in cambered}  # a 4-digit section's camber position
    said = {
        "The result so far": [
            *(claim for part in answers().values() for claim in part),
            f"The dataset holds {counts['cases']} cases: {families['4-digit']} NACA 4-digit "
            f"sections and {families['230xx']} of the NACA 230 series",
            f"{sets['train']['cases']} are for training, {sets['validation']['cases']} for "
            f"validation and {sets['test']['cases']} for testing, and three sets of {out} each",
            f"drag on {len(drag)} of the {counts['cases']} cases and lift on {len(lift)}",
            f"a median {statistics.median(drag):.2f}% of drag and at most {max(drag):.2f}%",
            f"a median {statistics.median(lift):.2g} in Cl and at most {max(lift):.2g}",
            f"{counts['flagged']} of the {counts['cases']} cases are still flagged",
            f"At {cl['alpha_deg']:g} degrees the extrapolated lift is "
            f"{way(cl['deviation_percent'])} TMR's",
            "after that correction, measured with a compressible solver "
            f"({way(cl['uncorrected_deviation_percent'])} without it)",
            f"extrapolated drag {way(cd['deviation_percent'])} "
            f"({way(cd['deviation_with_drag_ratio_percent'])} with drag's own measured ratio "
            "applied)",
            f"inside tolerances of {cl['tolerance']} and {cd['tolerance']}",
        ],
        "What it cost": [
            f"the dataset ran {sized['concurrency']} single-core OpenFOAM runs at once (the timing "
            f"study's choice) on an {cpu}",
            f"A case cost a mean {case:,.0f} core-seconds at its caps, "
            f"{case / sized['case_seconds'] - 1:.0%} more than the {sized['case_seconds']:,.0f} "
            "it was sized on",
            f"{math.fsum(seconds) / 3600:,.0f} core-hours at the caps and {ran_on / 3600:,.0f} "
            "more for the run-ons",
            f"Tuning and training took S0 {number(cost['S0']['training_cpu_hours'])} CPU hours and"
            f" S1 {number(cost['S1']['training_cpu_hours'])}, and S2's recipe search and its"
            f" members' training took {number(cost['S2']['training_gpu_hours'])} GPU hours with"
            f" {number(cost['S2']['training_cpu_hours'])} CPU hours beside them",
            f"A prediction takes S0 {number(timing['S0']['cpu_seconds_per_prediction'])} s and S1"
            f" {number(timing['S1']['cpu_seconds_per_prediction'])} s of one CPU core, and S2"
            f" {number(timing['S2']['cpu_seconds_per_prediction'])} s; on the laptop's GPU it"
            f" takes S1 {number(timing['S1']['gpu_seconds_per_prediction'])} s and S2"
            f" {number(timing['S2']['gpu_seconds_per_prediction'])} s",
            f"The CFD took {number(cost['case_core_hours'])} core-hours a case on its three grids",
            f"Counted with the {number(cost['dataset_core_hours'])} core-hours of the data, S0 has"
            f" cost less than the CFD only after {break_even(cost['S0']['break_even'])}"
            f" predictions and S1 only after {break_even(cost['S1']['break_even'])}",
            # prereg.md, "Also reported": S2's N from its CPU time alone, its GPU hours beside it.
            "S2's break-even, worked out the same way from its CPU time alone, is"
            f" {break_even(cost['S2']['break_even'])} predictions, and its"
            f" {number(cost['S2']['training_gpu_hours'])} GPU hours are not in it",
        ],
        "Limits": [
            f"the high-alpha set ({low:g}-{high:g} degrees)",
            f"the 4-digit one on the NACA {cambered[0]} and {cambered[1]}, both with the camber at"
            f" {at}% of the chord",
            "The surrogates' intervals are nominal: the fitted models are held fixed, and the"
            f" design's cases are not independent draws. Each out-of-range set has {out} cases,"
            f" and question 3 has no answer on {len(unanswered)} of its {len(cells) // 2}"
            " combinations of surrogate, quantity and set over all of a set's cases"
            f" ({len(unflagged)} over the unflagged ones), where fewer than {CLASS_CASES}"
            f" predictions fail or {CLASS_CASES} pass",
            "The surrogates are judged against the CFD, not against experiment: against the fine"
            " grid and its error bar, and in question 2 against the value extrapolated from the"
            " three grids; and only on the sections and in the regime above",
        ],
    }
    # As the section is read: on one line, as a claim may wrap, a table's empty cells included.
    return {title: [" ".join(claim.split()) for claim in found_] for title, found_ in said.items()}


def problems(readme: str) -> list[tuple[str, str]]:
    """What the results sections say that no committed file backs: each claim not found whole,
    and each number left over once every claim is taken out of its section."""
    return unbacked(readme, claims(), NAMES)


def test_every_number_in_the_readme_s_results_comes_from_a_committed_file():
    assert problems((ROOT / "README.md").read_text()) == []


@pytest.mark.parametrize(
    ("text", "claim", "at"),
    [
        ("lift on 761.", "lift on 761", 0),
        ("lift on 761, and", "lift on 761", 0),
        ("(lift on 761)", "lift on 761", 1),
        ("lift on 761", "lift on 761", 0),
        ("the (263 of the 790", "263 of the 790", 5),
        ("they were.\n263 of the 790", "263 of the 790", 11),
        ("lift on 761,000.", "lift on 761", -1),
        ("lift on 7610.", "lift on 761", -1),
        ("lift on 761k.", "lift on 761", -1),
        ("lift on 761 thousand.", "lift on 761", -1),
        ("lift on 761 %.", "lift on 761", -1),
        ("lift on 761.5.", "lift on 761", -1),
        ("at most 0.053%.", "at most 0.053", -1),
        ("at most 0.053 per cent.", "at most 0.053", -1),
        ("they were. -263 of the 790", "263 of the 790", -1),
        ("they were. ~263 of the 790", "263 of the 790", -1),
        ("they were. \u00b1263 of the 790", "263 of the 790", -1),
        ("they were.263 of the 790", "263 of the 790", -1),
    ],
)
def test_a_claim_stands_whole_only_where_nothing_carries_its_number_on(
    text: str, claim: str, at: int
):
    assert where(text, claim) == at


def test_a_number_after_a_comma_or_inside_a_name_is_seen():
    assert numbers("iterations,3000, its cap") == ["3000"]
    assert numbers("the NACA 230,000 camber line", NAMES) == ["000"]
    assert numbers("4,511 and 52,480, 3 and 1.5") == ["4,511", "52,480", "3", "1.5"]


def test_a_link_s_text_is_left_out_only_where_it_is_the_path_it_links_to():
    assert numbers("[studies/naca0012](studies/naca0012/README.md) and [999](999)") == ["999"]


def readme_with(edit: Callable[[str], str], claim: str) -> str:
    """The README without bold, with ``claim`` (wherever its lines wrap) replaced by
    ``edit(claim)``."""
    readme = (ROOT / "README.md").read_text().replace("**", "")
    pattern = r"\s+".join(map(re.escape, claim.split()))
    edited, count = re.subn(pattern, lambda found: edit(found.group(0)), readme, count=1)
    assert count == 1, claim
    return edited


def number_claims(at_end: bool) -> list[str]:
    """The README's claims that end (or start) in a number."""
    said = [claim for claims_of in claims().values() for claim in claims_of]
    return [claim for claim in said if (claim[-1] if at_end else claim[0]).isdigit()]


@pytest.mark.parametrize("unit", ["0", ",000", ".5", "k", "%", " thousand", " %", " per cent"])
def test_a_digit_or_unit_after_any_claim_s_number_is_caught(unit: str):
    for claim in number_claims(at_end=True):
        assert problems(readme_with(lambda text: text + unit, claim)) != [], claim


@pytest.mark.parametrize("sign", ["1", "-", "\u2212", "~", "<", "\u00b1", "\u2013"])
def test_a_digit_or_sign_before_any_claim_s_number_is_caught(sign: str):
    for claim in number_claims(at_end=False):
        assert problems(readme_with(lambda text: sign + text, claim)) != [], claim


def test_emphasis_does_not_change_a_claim():
    # **761** says 761.
    for claim in number_claims(at_end=True):
        edited = readme_with(lambda text: re.sub(r"(\S+)$", r"**\1**", text), claim)
        assert problems(edited) == [], claim


def test_the_readme_holds_the_tables_as_table_py_writes_them_from_the_committed_results():
    table = table_script()
    readme = (ROOT / "README.md").read_text()
    found = table.checked(results(), table.gate_files(), table.set_sizes())
    assert table.written(readme, found) == readme
    lines = readme.split("\n")
    at = [lines.index(marker) for pair in table.MARKERS for marker in pair]
    assert at == sorted(at) and all(
        lines.count(marker) == 1 for pair in table.MARKERS for marker in pair
    )


def test_a_digit_changed_anywhere_in_the_tables_is_caught():
    readme = (ROOT / "README.md").read_text()
    for lines in tables():
        block = "\n".join(lines)
        assert readme.count(block) == 1, lines[0]
        for k, row in enumerate(lines):
            for at, character in enumerate(row):
                if character.isdigit():
                    changed = row[:at] + str((int(character) + 1) % 10) + row[at + 1 :]
                    edited = "\n".join([*lines[:k], changed, *lines[k + 1 :]])
                    assert problems(readme.replace(block, edited)) != [], changed


@pytest.mark.parametrize(
    ("said", "instead"),
    [
        (
            "S0 and S1 are not bigger, in lift or in drag",
            "S0 and S1 are bigger, in lift or in drag",
        ),
        ("those of S2 are bigger in both", "those of S2 are not bigger in both"),
        ("the drag errors of S0 and S1 are not bigger", "the drag errors of S0 and S1 are bigger"),
        ("neither is shown to beat", "S0 is shown to beat"),
        ("is supported for neither", "is supported for S0"),
        ("S2 is not shown to rank", "S2 knows when it is wrong"),
        ("S0's are bigger on the thick set", "S0's are bigger on the high-alpha set"),
        ("but not over its unflagged ones", "and over its unflagged ones"),
        ("and not bigger on the high-alpha set", "and bigger on the high-alpha set"),
        ("S1's lift on the thick set has none", "S1's lift on the thick set is not shown"),
        ("S2's lift error is the smallest", "S0's lift error is the smallest"),
        # a rule turned round, or said of another surrogate (session 3's review, GPT's finding 5)
        ("with a U exceeds one", "with a U falls below one"),
        ("|E| exceeds the engineering tolerance", "|E| falls below the engineering tolerance"),
        ("S0 and S1 were trained again", "S0 and S2 were trained again"),
        ("lies below zero, and is worse", "lies above zero, and is worse"),
        (
            "The Gaussian process (S0), the MLP ensemble (S1)",
            "The Gaussian process (S1), the MLP ensemble (S0)",
        ),
        ("S2's band holds the fine grid's lift", "S1's band holds the fine grid's lift"),
        ("holds the fine grid's value on", "holds the errors on"),
        ("S2's break-even, worked out the same way from its CPU time alone", "S2's break-even"),
        # a definition or a reading's standing said otherwise (session 3's delta, Fable's finding 2)
        ("not one of its answers", "one of its answers"),
        ("its numerical and iterative uncertainty combined", "its numerical uncertainty alone"),
        (
            "E is a prediction less the fine grid's value",
            "E is a prediction less the extrapolated value",
        ),
        ("intervals are nominal", "intervals are exact"),
        (
            "whose lift and drag settled on every grid and have a U_num",
            "whose lift settled on the fine grid",
        ),
    ],
)
def test_an_answer_stated_otherwise_is_caught(said: str, instead: str):
    readme = (ROOT / "README.md").read_text().replace("**", "")
    joined = re.sub(r"[ \n]+", " ", readme)
    assert joined.count(said) == 1, said
    pattern = r"\s+".join(map(re.escape, said.split()))
    edited, count = re.subn(pattern, instead, readme, count=1)
    assert count == 1
    assert problems(edited) != [], instead


def test_each_rule_the_results_restate_is_the_pre_registration_s_pinned_rule():
    pinned = (ROOT / "prereg.md").read_text().split("\n## Changes after training\n")[0]
    pinned = " ".join(pinned.replace("**", "").split())
    said = [claim for claims_of in claims().values() for claim in claims_of]
    for words, rule in RULES:
        assert sum(words in claim for claim in said) == 1, words
        assert rule in pinned, rule


def under(text: str, heading: str) -> str:
    """The text under a heading, to the next heading of its level or above."""
    level = heading.split(" ")[0]
    out: list[str] = []
    for line in text.split("\n")[text.split("\n").index(heading) + 1 :]:
        if line.startswith("#") and len(line.split(" ")[0]) <= len(level):
            break
        out.append(line)
    return "\n".join(out)


def figures(text: str) -> list[tuple[str, str]]:
    """The images a Markdown text shows, in its order: each one's alt text and path."""
    return re.findall(r"!\[([^\]]*)\]\(([^)\s]+)\)", text)


def test_each_figure_of_the_results_is_under_the_heading_of_what_it_shows():
    readme = (ROOT / "README.md").read_text()
    for heading, shown in FIGURES.items():
        assert figures(under(readme, heading)) == shown, heading
        assert all((ROOT / path).is_file() for _, path in shown), heading
    every = [figure for shown in FIGURES.values() for figure in shown]
    assert figures(under(readme, "## The result so far")) == every


def test_each_figure_stands_after_the_words_of_its_part():
    """A figure follows the words that say what it shows: in each part of the results held to its
    claims, every claim stands before the part's first figure."""
    readme = (ROOT / "README.md").read_text()
    said = answers()
    parts = [(heading, text) for heading, text in held(readme) if figures(text)]
    shown = [heading for heading, listed in FIGURES.items() if listed and heading not in EXEMPT]
    assert [heading for heading, _ in parts] == shown
    for heading, text in parts:
        before = " ".join(text[: text.index("![")].replace("**", "").split())
        _, missed = walk(before, said[heading])
        assert missed == [], heading


#: The results' sub-sections that state more than their claims: the data's, whose numbers are its
#: claims and whose other sentences say how the data was made. The results' first paragraph and
#: every other sub-section, one added later included, state nothing but their claims beside their
#: figures, so that a sentence added to one is seen, whether or not it carries a number.
EXEMPT = ("### The data and its error bar",)


def held(readme: str) -> list[tuple[str, str]]:
    """The parts of the results section held to their claims, each with its heading: the first
    paragraph (under the section's own) and each sub-section but those ``EXEMPT``."""
    first, *rest = re.split(r"^(?=### )", under(readme, "## The result so far"), flags=re.M)
    parts = [("## The result so far", first)]
    for part in rest:
        heading, _, text = part.partition("\n")
        parts += [] if heading in EXEMPT else [(heading, text)]
    return parts


def walk(text: str, said: list[str]) -> tuple[str, list[str]]:
    """``text`` with each of ``said`` taken out once, in their order, each where it stands whole
    (``where``) after the one before it; and those not found so."""
    rest, start = text, 0
    missed: list[str] = []
    for claim in said:
        claim = " ".join(claim.split())
        # From the space left where the claim before stood: what stood before this one is seen.
        at = where(rest[start:], claim)
        if at < 0:
            missed.append(claim)
            continue
        start += at
        rest = rest[:start] + " " + rest[start + len(claim) :]
    return rest, missed


def unclaimed(readme: str) -> list[tuple[str, str]]:
    """What a part of the results section ``held`` to its claims says besides them: each claim of
    its own (``answers``) not found after the one before it, and each word left once they are
    taken out, each once, and its figures with them; an HTML comment that is not one of the
    tables' marker lines (a claim) counts as a word, as do a strike-through's ``~~`` and a line
    that shows code (a fence after up to three spaces, or an indent of four, a tab counted to its
    stop). Each part is read as ``unbacked`` reads a section: on one line and without bold."""
    said = answers()
    found: list[tuple[str, str]] = []
    for heading, text in held(readme):
        rest = " ".join(text.replace("**", "").split())
        rest = re.sub(r"!\[[^\]]*\]\([^)\s]+\)", " ", rest)
        rest, missed = walk(rest, said.get(heading, []))
        found += [(heading, claim) for claim in missed]
        found += [(heading, word) for word in re.findall(r"<!--|~~|[^\W_]+", rest)]
        # Shown as code, a claim is its source: a fence (after up to three spaces), or a line
        # indented as code.
        for line in text.split("\n"):
            indented = line.expandtabs(4)
            fence = indented.lstrip(" ").startswith(("```", "~~~"))
            if fence or indented.startswith("    "):
                found.append((heading, "code"))
    return found


def test_the_results_state_nothing_but_their_claims_outside_the_data_s_sub_section():
    """What the results section says in its first paragraph and in every sub-section but the
    data's is each a claim the test holds word for word, each number and answer in it written
    from the committed files but the camber study's two sentences, held word for word alone (its
    answer is that study's, by its own rule, in ``studies/camber/results.md``); and its
    sub-sections stand in their order, the data's last."""
    readme = (ROOT / "README.md").read_text()
    assert [heading for heading, _ in held(readme)] == [
        "## The result so far",
        "### Is the surrogate's error bigger than the CFD's?",
        "### Can it beat the CFD it learned from?",
        "### Does it know when it is wrong?",
        "### Does its optimum survive a re-run in CFD?",
        "### A reading beside the answers",
        "### S2's fields",
        "### Camber lines it was not trained on",
    ]
    assert list(answers()) == [heading for heading, _ in held(readme)]
    section = under(readme, "## The result so far")
    assert re.findall(r"^### .*", section, flags=re.M) == [*list(answers())[1:], *EXEMPT]
    assert unclaimed(readme) == []


def test_a_sub_section_added_to_the_results_is_held_to_its_claims():
    readme = (ROOT / "README.md").read_text()
    (data,) = EXEMPT
    assert readme.count(data) == 1
    heading = "### Which surrogate is the best?"
    added = "S0 is the best of the three, in lift and in drag, on every set."
    edited = readme.replace(data, f"{heading}\n\n{added}\n\n{data}")
    assert unclaimed(edited) == [(heading, word) for word in re.findall(r"[^\W_]+", added)]


def test_the_answers_stand_in_the_order_they_are_written():
    """Each claim ``answers()`` writes stands in the results after the one before it, part after
    part, so that one that leans on the sentence before it ("Their lift errors...", "S1's are
    bigger...") is read where it is true."""
    readme = (ROOT / "README.md").read_text()
    text = " ".join(under(readme, "## The result so far").replace("**", "").split())
    _, missed = walk(text, [claim for part in answers().values() for claim in part])
    assert missed == []


@pytest.mark.parametrize(
    "edit",
    [
        "a fence about question 4's table",
        "a fence about a sentence",
        "question 1's table indented",
        "a sentence indented",
        "a fence indented three spaces about question 4's table",
        "a sentence indented two spaces and a tab",
        "a claim struck through",
    ],
)
def test_a_claim_or_table_shown_as_code_is_seen(edit: str):
    """A held part's claims fenced or indented as code are read as before, but a reader sees
    their source: each such line counts as a word."""
    readme = (ROOT / "README.md").read_text()
    markers = table_script().MARKERS
    start, end = markers[3]
    first = readme.split(markers[0][0] + "\n")[1].split("\n")[2]  # its first row
    said = "A prediction fails where |E| exceeds the engineering tolerance."
    for found in (start, end, first, said):
        assert readme.count(found) == 1, found
    edited = {
        "a fence about question 4's table": readme.replace(start, f"```\n{start}").replace(
            end, f"{end}\n```"
        ),
        "a fence about a sentence": readme.replace(said, f"\n~~~\n{said}\n~~~\n"),
        "question 1's table indented": readme.replace(first, f"    {first}"),
        "a sentence indented": readme.replace(said, f"\n    {said}\n"),
        "a fence indented three spaces about question 4's table": readme.replace(
            start, f"   ```\n{start}"
        ).replace(end, f"{end}\n   ```"),
        "a sentence indented two spaces and a tab": readme.replace(said, f"\n  \t{said}\n"),
        "a claim struck through": readme.replace(said, f"~~{said[:-1]}~~."),
    }[edit]
    assert unclaimed(edited) != []


@pytest.mark.parametrize(
    ("after", "added"),
    [
        (
            "and have a U_num.",
            "S1 beats the coarse CFD in drag, and S2 knows when it is wrong on every set.",
        ),
        (
            "are bigger on every set, in lift and in drag.",
            "S1 has the smallest errors on every set.",
        ),
        ("S2 are bigger in both.", "That does not hold over the unflagged cases."),
        ("supported for neither.", "So S1 beats the coarse CFD in drag."),
        (
            "|E| exceeds the engineering tolerance.",
            "A gate that flags every prediction knows when it is wrong.",
        ),
        (
            "not one of its answers.",
            "The pre-registration's answer is that S0 is the best surrogate.",
        ),
        ("the two middle ones:", "Its fields match the CFD's everywhere."),
    ],
)
def test_a_sentence_without_a_number_added_beside_the_claims_is_seen(after: str, added: str):
    readme = (ROOT / "README.md").read_text()
    assert readme.count(after) == 1, after
    seen = unclaimed(readme.replace(after, f"{after} {added}"))
    assert [word for _, word in seen] == re.findall(r"[^\W_]+", added)
