"""The top README's tables of questions 1 to 3 (prereg.md), and ``results.md``, every number of
questions 1 to 3 and of what is reported beside them, from ``results.json`` as ``judge.py`` writes
it.

``checked()`` reads the results first, with the gates' files (``gate.json`` and ``gate-S2.json``)
and each set's cases in the dataset's manifest, and refuses results whose numbers are over other
cases than their set's or their row's, a count outside the cases it counts, an interval without
its value, an answer that does not follow from the number or the interval it is read from (or one
where the prereg asks for none), a gate the gates' files do not hold, an AUROC where too few
predictions fail or pass (or none where enough do), and an ensemble without its five members or S2
without its OODGuard. Everything is written from the copies it checked and returns, and nothing is
written if it refuses.

In ``README.md`` at the repository's root it rewrites three tables, each between its two marker
lines, and nothing else; it refuses a README without each of the six markers once, in order, all
of them looked at before any table is made. ``readme_tables.py`` makes the tables and puts them
between their markers, ``checks.py`` holds the checks ``checked()`` makes, and ``layout.py`` holds
how both documents' tables are laid out: the surrogates, quantities, judged sets and populations
their rows are given for, and how a number is written. This script imports the three, and is the
one command that writes.

It writes ``results.md`` beside this file whole: questions 1, 2 and 3 on every judged set, the
gates' thresholds and what they flag on the validation cases, and the numbers reported without an
answer, each over all of a set's cases and over its unflagged ones, with the cases it takes and
those it leaves out.

Usage: python studies/surrogates/table.py
"""

from __future__ import annotations

import copy
import csv
import json
from dataclasses import InitVar, dataclass
from itertools import product
from pathlib import Path
from typing import Any

from checks import (
    CHECKED,
    check_also,
    check_counts,
    check_gates,
    check_question1,
    check_question2,
    check_question3,
    gate_file,
    none_because,
)
from layout import (
    ASKED,
    ENSEMBLES,
    FIELDS,
    GRIDS,
    KERNELS,
    POPULATIONS,
    QUANTITIES,
    SCALAR,
    SETS,
    SURROGATES,
    TRAINED_AGAIN,
    Json,
    Sizes,
    answer,
    interval,
    markdown,
    named,
    number,
)

# MARKERS and readme_tables are not used here: the tests reach them through this script.
from readme_tables import MARKERS as MARKERS
from readme_tables import readme_tables as readme_tables
from readme_tables import written

from foam_surrogate.judge import CLASS_CASES, COVERAGE_WIDTH, PERCENTILE_CASES
from foam_surrogate.scalar import DRAG_TOLERANCE, LIFT_TOLERANCE, NEAREST

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
MANIFEST = ROOT / "studies" / "dataset" / "manifest.csv"
RESULTS_MD = HERE / "results.md"


def break_even(found: float | None) -> str:
    """A break-even to as many figures as show which side of its nearest whole number it lies on:
    the surrogate costs less than the CFD from the first whole number of predictions above it."""
    return number(found, None if found is None else float(round(found)))


def percent(found: float | None) -> str:
    return "no value" if found is None else f"{number(100.0 * found)}%"


def counted(found: Json) -> str:
    """A share as its count of the cases it counts, with its Wilson 95% interval in per cent."""
    if found["value"] is None:
        return "no value"
    ends = f"{percent(found['low'])} to {percent(found['high'])}"
    return f"{found['count']} of {found['cases']} ({ends})"


def set_sizes(manifest: Path | None = None) -> dict[tuple[str, str], int]:
    """Each set's cases in the dataset's manifest (``MANIFEST`` if none is given), all of them and
    the unflagged ones: the sizes every number is checked against, apart from ``results.json``."""
    with (manifest or MANIFEST).open() as f:
        rows = list(csv.DictReader(f))
    out: dict[tuple[str, str], int] = {}
    for row in rows:
        if row["flagged"] not in ("True", "False"):
            raise ValueError(f"manifest.csv: {row['name']}'s flagged is {row['flagged']!r}")
        for population in POPULATIONS if row["flagged"] == "False" else POPULATIONS[:1]:
            out[(row["set"], population)] = out.get((row["set"], population), 0) + 1
    return out


def taken(cases: int, left_out: int) -> str:
    return f"{cases}" if not left_out else f"{cases} ({left_out} left out)"


def question1_rows(results: Json) -> list[list[str]]:
    """Question 1 on every judged set: a row for each surrogate, quantity, set and population."""
    out: list[list[str]] = []
    for (surrogate, what), (quantity, name), set_, population in product(
        SURROGATES, QUANTITIES, SETS, POPULATIONS
    ):
        found = results["question1"][surrogate][quantity][set_][population]
        size = found["cases"]
        within, closer = found["within_error_bar"], found["closer_than_fine"]
        left = [f"{within['left_out']} without U"] if within["left_out"] else []
        left += [f"{closer['left_out']} without φ_ext"] if closer["left_out"] else []
        out.append(
            [
                named(surrogate, what),
                name,
                set_,
                f"{population}, {size}",
                counted(found["within_tolerance"]),
                counted(within),
                interval(found["ratio_median"], 1.0),
                f"{found['ratio_high_is']}, {interval(found['ratio_high'], 1.0)}",
                interval(found["u_median"], unit="%" if quantity == "Cd" else ""),
                counted(closer),
                ", ".join(left) or "none",
                answer(found),
            ]
        )
    return out


def question2_rows(results: Json) -> tuple[list[list[str]], list[list[str]]]:
    """Question 2: the rows of its answer and of its hypothesis, for each fit trained again,
    quantity, grid, set and population; the prereg asks for both on the coarse grid's test set
    only."""
    answers: list[list[str]] = []
    hypotheses: list[list[str]] = []
    for (surrogate, what), (quantity, name), (grid, trained), set_, population in product(
        TRAINED_AGAIN, QUANTITIES, GRIDS, SETS, POPULATIONS
    ):
        found = results["question2"][surrogate][quantity][grid][set_][population]
        size, left_out = found["cases"], found["left_out"]
        asked = (grid, set_) == ASKED

        def said(text: str | None, asked: bool = asked) -> str:
            return text if text is not None else "no answer" if asked else "not asked"

        head = [
            named(surrogate, what),
            name,
            trained,
            set_,
            f"{population}, {taken(size, left_out)}",
        ]
        answers.append(
            [
                *head,
                counted(found["closer"]),
                interval(found["mean_abs_surrogate"]),
                interval(found["mean_abs_grid"]),
                interval(found["mean_abs_difference"]),
                said(found["answer"]),
            ]
        )
        hypotheses.append(
            [
                *head,
                interval(found["mean_surrogate"]),
                interval(found["mean_grid"]),
                interval(found["mean_difference"]),
                number(found["sd_surrogate"]),
                number(found["sd_grid"]),
                interval(found["sd_difference"]),
                said(found["hypothesis"]),
            ]
        )
    return answers, hypotheses


def threshold(gate: Json | None, key: str) -> str:
    if gate is None:
        return "no gate"
    return "0, out of g" if gate[key] == 0.0 else number(gate[key])


def gate_rows(gates: Json) -> list[list[str]]:
    """Each gate's thresholds, and how many validation predictions fail and how many it and each
    signal alone flag (``gate.json``, ``gate-S2.json``)."""
    out: list[list[str]] = []
    for (surrogate, what), (quantity, name), population in product(
        SURROGATES, QUANTITIES, POPULATIONS
    ):
        found = gates[surrogate][quantity]
        counts = found[population]
        out.append(
            [
                named(surrogate, what),
                name,
                threshold(found["gate"], "sigma_95"),
                threshold(found["gate"], "d_95"),
                f"{population}, {counts['cases']}",
                *(str(counts[key]) for key in ("failing", "flagged", "flagged_by_sigma")),
                str(counts["flagged_by_d"]),
            ]
        )
    return out


def rates(found: Json | None) -> list[str]:
    """A signal's catch and false-alarm rates and its AUROC; ``no gate`` where there is none."""
    if found is None:
        return ["no gate"] * 3
    out = [
        none if found[key] is None else counted(found[key])
        for key, none in (("catch", "none fail"), ("false_alarm", "all fail"))
    ]
    return [*out, interval(found["auroc"], 0.5)]


def question3_rows(results: Json) -> tuple[list[list[str]], list[list[str]]]:
    """Question 3 on every judged set, and S2's OODGuard scored beside it."""
    scored: list[list[str]] = []
    guard: list[list[str]] = []
    for (surrogate, what), (quantity, name), set_, population in product(
        SURROGATES, QUANTITIES, SETS, POPULATIONS
    ):
        found = results["question3"][surrogate][quantity][set_][population]
        size, failing = found["cases"], found["failing"]
        ood = found["extra"].get("OODGuard")
        signals = [interval(found[key], 0.5) for key in ("sigma", "distance")]
        said = found["answer"] or "no answer: " + "; ".join(none_because(found))
        head = [f"{population}, {size}", str(failing)]
        scored.append(
            [named(surrogate, what), name, set_, *head, *rates(found["gate"]), *signals, said]
        )
        if ood is not None:
            guard.append([name, set_, *head, *rates(ood)])
    return scored, guard


def intro(results: Json) -> list[str]:
    lines = [
        "# Every number of questions 1 to 3",
        "",
        "Written by `table.py` from `results.json`, which `judge.py` worked out from the committed",
        "predictions as [prereg.md](../../prereg.md) sets out, and from the gates' files",
        "(`gate.json` and `gate-S2.json`). Nothing here is worked out anew.",
        "",
        "- Each number over cases is given twice: over all of a set's cases, and over its",
        "  unflagged ones, whose lift and drag settled on every grid and have a U_num. Where a",
        "  number decides an answer, the answer over all the cases is the headline. Beside each",
        "  number are the cases it takes, and those left out for want of what it needs (a U, a",
        "  φ_ext).",
        "- A share is its count of the cases it counts, with its Wilson 95% interval in per",
        "  cent. A median, a percentile, a mean, a difference or an AUROC has its bootstrap 95%",
        '  interval in brackets. The intervals are nominal (prereg.md, "How the intervals are',
        '  worked out").',
        "- Each number has three significant figures, or as many more as show which side of 1 a",
        "  ratio of |E| to U or a rank correlation lies on, of 0.5 an AUROC, or of its nearest",
        "  whole number a break-even; from 1,000 up, the whole number, except a break-even.",
        "- Lift is in Cl and drag in Cd, and drag's U in per cent of the fine grid's value.",
        "- The test set lies within the ranges the cases were drawn from, though one of its cases",
        "  (test-049) has a camber just below the training set's least. The thick, high-alpha and",
        "  230xx sets each take one input out of those ranges; the 230xx sections have a camber",
        "  line not trained on, and the scalar surrogates see them out of range in p as well",
        '  (prereg.md, "The data").',
    ]
    missing = list(results.get("missing") or {})
    if missing:
        lines.append(f"- Not in `results.json` yet: {', '.join(missing)}.")
    return lines


def question1_part(results: Json) -> list[str]:
    lift, drag = number(LIFT_TOLERANCE), number(100.0 * DRAG_TOLERANCE)
    header = (
        "Surrogate",
        "Quantity",
        "Set",
        "Cases",
        "Within the tolerance",
        "Within U",
        "Median \\|E\\|/U (95% interval)",
        "95th percentile or maximum of \\|E\\|/U",
        "U's median",
        "Closer to φ_ext than the fine grid",
        "Left out",
        "Error bigger than the CFD's?",
    )
    return [
        "## Question 1: is the surrogate's error bigger than the CFD's?",
        "",
        "E is the prediction less the fine grid's value, and U the case's error bar. The error is",
        "bigger than the CFD's where the median of |E|/U exceeds 1. The tolerance is",
        f"{lift} in lift and {drag}% of the fine grid's value in drag. Closer to φ_ext: the cases",
        "whose prediction is nearer to φ_ext than the fine grid's value is, of those with a φ_ext.",
        "Beside the median is the 95th percentile of |E|/U, or its maximum where fewer than",
        f"{PERCENTILE_CASES} cases have a U: the 95th percentile is not the largest |E|/U.",
        "",
        *markdown(header, "llllrrrrrrll", question1_rows(results)),
    ]


def question2_part(results: Json) -> list[str]:
    answers, hypotheses = question2_rows(results)
    head = ("Fit", "Quantity", "Trained on", "Set", "Cases")
    return [
        "## Question 2: can it beat the CFD it learned from?",
        "",
        "S0 and S1 trained again on the coarse grid's values, and on the medium grid's, each",
        "against that grid's own error, both measured to φ_ext: e_S is the prediction less φ_ext,",
        "and e_C the grid's value less φ_ext. The configuration they reuse (S0's kernel, S1's",
        "point of its grid) was chosen with the fine grid's validation values, not the grid's",
        "own; this is stated, not corrected. The answer is asked of the coarse-trained fits on",
        "the test set: the surrogate beats the coarse CFD if the interval of mean |e_S| − mean",
        "|e_C| lies below zero, is worse if it lies above, and otherwise no difference is shown.",
        'Elsewhere the same numbers are given without an answer ("not asked").',
        "",
        "### The answer",
        "",
        *markdown(
            (
                *head,
                "The surrogate closer",
                "Mean \\|e_S\\|",
                "Mean \\|e_C\\|",
                "Mean \\|e_S\\| − mean \\|e_C\\|",
                "Beats the CFD it learned from?",
            ),
            "lllllrrrrl",
            answers,
        ),
        "",
        "### The hypothesis: less scatter, the same bias",
        "",
        "Supported where the interval of the difference of the standard deviations lies below zero",
        "and that of mean e_S − mean e_C contains zero.",
        "",
        *markdown(
            (
                *head,
                "Mean e_S",
                "Mean e_C",
                "Mean e_S − mean e_C",
                "SD of e_S",
                "SD of e_C",
                "SD of e_S − SD of e_C",
                "Hypothesis",
            ),
            "lllllrrrrrrl",
            hypotheses,
        ),
    ]


def question3_part(results: Json, gates: Json) -> list[str]:
    scored, guard = question3_rows(results)
    ood = gates["S2"]["OODGuard"]
    every, unflagged = ood["all"], ood["unflagged"]
    rates_ = ("Catch rate", "False-alarm rate")
    return [
        "## Question 3: does it know when it is wrong?",
        "",
        "A prediction fails where |E| exceeds the tolerance. The gate flags it where",
        "g = max(σ/σ_95, d/d_95) exceeds 1: σ is the prediction's spread, d the mean distance",
        f"from its scaled inputs to those of its {NEAREST} nearest training cases, and σ_95 and",
        "d_95 the 95th percentiles of each over the validation predictions that do not fail; a",
        "threshold of zero leaves its signal out of g. The surrogate knows when it is wrong where",
        "the interval of the AUROC of g lies above 0.5. There is no answer with fewer than",
        f"{CLASS_CASES} failing predictions or {CLASS_CASES} others, or with no gate.",
        "",
        "### The gates, from the validation cases",
        "",
        *markdown(
            (
                "Surrogate",
                "Quantity",
                "σ_95",
                "d_95",
                "Validation cases",
                "Failing",
                "Flagged by the gate",
                "By σ alone",
                "By d alone",
            ),
            "llrrlrrrr",
            gate_rows(gates),
        ),
        "",
        f"S2's OODGuard flags {every['flagged']} of the {every['cases']} validation cases, and"
        f" {unflagged['flagged']} of the {unflagged['cases']} unflagged ones.",
        "",
        "### Scored on the judged sets",
        "",
        "The catch rate is the share of the failing predictions that the gate flags, and the",
        "false-alarm rate the share of the others.",
        "",
        *markdown(
            (
                "Surrogate",
                "Quantity",
                "Set",
                "Cases",
                "Failing",
                *rates_,
                "AUROC of g",
                "AUROC of σ",
                "AUROC of d",
                "Knows when it is wrong?",
            ),
            "llllrrrrrrl",
            scored,
        ),
        "",
        "### S2's OODGuard, scored beside the gate",
        "",
        "NVIDIA's OODGuard at its own flag, and the AUROC of its score; it enters neither g nor",
        "the answer.",
        "",
        *markdown(
            ("Quantity", "Set", "Cases", "Failing", *rates_, "AUROC of its score"),
            "lllrrrr",
            guard,
        ),
    ]


def counted_over(found: Json, about: float | None = None) -> str:
    """An estimate with its interval and the cases it is over, and any left out; with no value,
    the cases still."""
    return f"{interval(found, about)} over {taken(found['cases'], found['left_out'])}"


def share_over(found: Json) -> str:
    left = f", {found['left_out']} left out" if found["left_out"] else ""
    return counted(found) + left


def also_rows(results: Json) -> dict[str, list[list[str]]]:
    """The rows of each table of what is reported beside the answers."""
    also = results["also"]
    out: dict[str, list[list[str]]] = {key: [] for key in ("spearman", "coverage", "members")}
    for (surrogate, what), (quantity, name), set_ in product(SURROGATES, QUANTITIES, SETS):
        head = [named(surrogate, what), name, set_]
        found = also["spearman"][surrogate][quantity][set_]
        out["spearman"].append([*head, *(counted_over(found[p], 1.0) for p in POPULATIONS)])
        found = also["coverage"][surrogate][quantity][set_]
        out["coverage"].append([*head, *(share_over(found[p]) for p in POPULATIONS)])
    for (surrogate, what), (quantity, name), set_, population in product(
        ENSEMBLES, QUANTITIES, SETS, POPULATIONS
    ):
        members = also["members"][surrogate][quantity][set_][population]
        cases, left_out = members[0]["cases"], members[0]["left_out"]
        out["members"].append(
            [
                named(surrogate, what),
                name,
                set_,
                f"{population}, {taken(cases, left_out)}",
                *(interval(member, 1.0) for member in members),
            ]
        )
    out["curve"] = []
    out["moment"] = []
    for (surrogate, what), (quantity, name) in product(SCALAR, QUANTITIES):
        curve = also["learning_curve"][surrogate][quantity]
        for prefix in sorted(curve, key=int):
            found = curve[prefix]
            out["curve"].append(
                [named(surrogate, what), name, prefix]
                + [counted_over(found[p], 1.0) for p in POPULATIONS]
            )
    for (surrogate, what), set_, population in product(SCALAR, SETS, POPULATIONS):
        found = also["moment"][surrogate][set_][population]
        error = found["error"]
        out["moment"].append(
            [
                named(surrogate, what),
                set_,
                f"{population}, {taken(error['cases'], error['left_out'])}",
                interval(error),
                counted_over(found["ratio"], 1.0),
            ]
        )
    fields = also["fields"]
    out["fields"] = [
        [label, *(counted_over(fields[key][p]) for p in POPULATIONS)] for key, label in FIELDS
    ]
    cost = also["cost"]
    out["cost"] = [
        [
            named(surrogate, what),
            number(cost[surrogate]["training_cpu_hours"]),
            number(cost[surrogate]["training_gpu_hours"])
            if "training_gpu_hours" in cost[surrogate]
            else "none",
            number(cost[surrogate]["upfront_core_hours"]),
            number(cost[surrogate]["prediction_core_hours"]),
            number(cost[surrogate]["prediction_gpu_seconds"])
            if "prediction_gpu_seconds" in cost[surrogate]
            else "no GPU",
            break_even(cost[surrogate]["break_even"]),
        ]
        for surrogate, what in SURROGATES
    ]
    kernels = also["length_scales"]
    out["kernels"] = [
        [
            name,
            f"`{kernels[quantity]['kernel']}`",
            number(kernels[quantity]["constant"]),
            ", ".join(number(scale) for scale in kernels[quantity]["length_scales"]),
            number(kernels[quantity]["noise_level"]),
        ]
        for quantity, name in KERNELS
    ]
    return out


def also_part(results: Json, every_case: int) -> list[str]:
    rows = also_rows(results)
    cost = results["also"]["cost"]
    dataset, case = number(cost["dataset_core_hours"]), number(cost["case_core_hours"])
    width = number(COVERAGE_WIDTH)
    per_set = ("Surrogate", "Quantity", "Set", "All cases", "Unflagged cases")
    return [
        "## Also reported, without an answer",
        "",
        "### Spearman's rank correlation of the prediction and the fine grid's value",
        "",
        "The measure AirfRANS reports, given without an interval.",
        "",
        *markdown(per_set, "lllrr", rows["spearman"]),
        "",
        f"### The coverage of S ± {width}σ",
        "",
        f"The cases whose |E| is within {width}σ, σ the prediction's spread: a band that would",
        "hold 95% of the errors if they were normal with that spread.",
        "",
        *markdown(per_set, "lllrr", rows["coverage"]),
        "",
        "### Each member's median |E|/U",
        "",
        "How much an ensemble's members differ from one another.",
        "",
        *markdown(
            ("Surrogate", "Quantity", "Set", "Cases", *(f"Member {k}" for k in range(5))),
            "llllrrrrr",
            rows["members"],
        ),
        "",
        "### The learning curve",
        "",
        "The median |E|/U on the test set of S0 and S1 fitted to the first cases of the training",
        "set, in the configuration chosen on the whole of it.",
        "",
        *markdown(
            ("Surrogate", "Quantity", "Training cases", "All test cases", "Unflagged test cases"),
            "lllrr",
            rows["curve"],
        ),
        "",
        "### Cm",
        "",
        "S0's and S1's moment: the median |E|, and the median |E|/U_num over the cases whose Cm",
        "has a U_num. There is no tolerance for it and no answer.",
        "",
        *markdown(
            ("Surrogate", "Set", "Cases", "Median \\|E\\|", "Median \\|E\\|/U_num"),
            "lllrr",
            rows["moment"],
        ),
        "",
        "### S2's field errors",
        "",
        "On each test case and field, the L2 norm of S − φ1 over the points S2 is evaluated on,",
        "over that of φ1, S being the members' mean: the median over the test cases.",
        "",
        *markdown(("Field", "All test cases", "Unflagged test cases"), "lrr", rows["fields"]),
        "",
        "### Cost",
        "",
        "The dataset's solver time, at the caps and in the run-ons:",
        f"{dataset} core-hours. A case's, its three grids at their caps together, averaged over",
        f"the {every_case} cases: {case} core-hours. The break-even is N = C_up/(C_case − C_inf),",
        "where a surrogate's cost (its upfront core-hours, then C_inf a prediction) meets the",
        "CFD's (C_case a case), worked out as a continuous number: the surrogate costs less from",
        "the first whole number of predictions above it. S2's is worked out from its CPU time",
        "alone, with its GPU hours, its recipe search's and its members' training, beside it.",
        "",
        *markdown(
            (
                "Surrogate",
                "Tuning and training, CPU hours",
                "Search and training, GPU hours",
                "Upfront, core-hours",
                "One prediction, CPU core-hours",
                "One prediction on the GPU, s",
                "Break-even, predictions",
            ),
            "lrrrrrr",
            rows["cost"],
        ),
        "",
        "### S0's kernels",
        "",
        "Each quantity's fitted kernel as scikit-learn writes it. The constant is a variance, and",
        "the length scales are in the inputs as `fit.py` scales them, each to [0, 1] over the",
        "training cases.",
        "",
        *markdown(
            (
                "Quantity",
                "Kernel",
                "Constant",
                "Length scales: m, p, t, α, log10 Re",
                "Noise level",
            ),
            "llrrr",
            rows["kernels"],
        ),
    ]


#: What ``checked()``, and nothing else, hands ``Checked`` as it makes one.
_BY_CHECKED = object()


@dataclass(frozen=True)
class Checked:
    """Copies of results that ``checked()`` has found to hold together and of the gates' records,
    and each set's cases in the dataset's manifest: what everything this script writes is written
    from. Only ``checked()`` makes one."""

    results: Json
    gates: Json
    sizes: Sizes
    by: InitVar[object] = None

    def __post_init__(self, by: object) -> None:
        if by is not _BY_CHECKED:
            raise TypeError("a Checked is made by checked() alone")

    @property
    def cases(self) -> int:
        """Every case in the dataset's manifest."""
        return sum(n for (_, population), n in self.sizes.items() if population == "all")


def checked(results: Json, gates: Json, sizes: Sizes) -> Checked:
    """Copies of ``results`` and ``gates``, refused unless they hold together (``results`` in the
    parts it checks, ``CHECKED``; ``sizes``: each set's cases in the dataset's manifest, all of
    them and the unflagged ones): every count a whole number of cases, every number over its
    row's cases and its set's, each count within the cases it counts and each interval with its
    value, every answer the one its number or interval gives and none where the prereg asks for
    none, each gate the gates' files', an AUROC with its interval exactly where enough
    predictions fail and pass, S2 alone with its OODGuard and each ensemble with its five
    members. The copies are checked, and returned, before anything is made from them, so that
    what is written is what was checked."""
    results, gates, sizes = copy.deepcopy(results), copy.deepcopy(gates), dict(sizes)
    for part in CHECKED:
        check_counts(results[part], part, "results.json")
    for surrogate, _ in SURROGATES:
        check_counts(gates[surrogate], surrogate, gate_file(surrogate))
    check_question1(results, sizes)
    check_question2(results, sizes)
    check_question3(results, gates, sizes)
    check_gates(gates, sizes)
    check_also(results, sizes)
    return Checked(results, gates, sizes, _BY_CHECKED)


def document(checked: Checked) -> str:
    """``results.md``: every number of questions 1 to 3 and of what is reported beside them."""
    results = checked.results
    parts = [intro(results), question1_part(results), question2_part(results)]
    parts += [question3_part(results, checked.gates), also_part(results, checked.cases)]
    lines: list[str] = []
    for part in parts:
        lines += [*([""] if lines else []), *part]
    return "\n".join(lines) + "\n"


def gate_files(here: Path | None = None) -> dict[str, Any]:
    """The gates' records: ``gate.json`` (S0 and S1) and ``gate-S2.json`` (S2 and its OODGuard),
    in ``here`` (``HERE`` if none is given)."""
    out: dict[str, Any] = {}
    for name in ("gate.json", "gate-S2.json"):
        out.update(json.loads(((here or HERE) / name).read_text()))
    return out


def main() -> None:
    found = checked(json.loads((HERE / "results.json").read_text()), gate_files(), set_sizes())
    path = ROOT / "README.md"
    # Both written only once both are made, so that a refusal leaves neither changed.
    readme = written(path.read_text(), found)
    report = document(found)
    path.write_text(readme)
    RESULTS_MD.write_text(report)
    print(f"wrote the tables into {path}, and {RESULTS_MD}")


if __name__ == "__main__":
    main()
