"""The first table of the top README, question 1 on the test set for S0, S1 and S2 (prereg.md,
"Question 1"), and ``results.md``, every number of questions 1 to 3 and of what is reported beside
them, from ``results.json`` as ``judge.py`` writes it.

For each surrogate and quantity: the cases within the engineering tolerance (0.01 in lift, 2% of
the fine-grid value in drag); those within the case's numerical error bar U, of the cases that
have one; the median of |E|/U with its 95% interval, the number question 1's answer is read from,
and that answer; and the same median and answer over the unflagged test cases, given beside the
headline (prereg.md, "Which cases enter each number"). A number with no value is written so.

It rewrites the table between its two marker lines in ``README.md`` at the repository's root, and
nothing else; it refuses a README without them, or with either twice.

It writes ``results.md`` beside this file whole: questions 1, 2 and 3 on every judged set, the
gates' thresholds and what they flag on the validation cases (``gate.json`` and
``gate-S2.json``), and the numbers reported without an answer, each over all of a set's cases and
over its unflagged ones, with the cases it takes and those it leaves out. It refuses results whose
numbers are over other cases than their set's or their row's, an answer that does not follow from
the number or the interval it is read from (or one where the prereg asks for none), a gate the
gates' files do not hold, an AUROC where too few predictions fail or pass (or none where enough
do), and an ensemble without its five members or S2 without its OODGuard.

Usage: python studies/surrogates/table.py
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Mapping, Sequence
from itertools import product
from pathlib import Path
from typing import Any

from foam_surrogate.judge import (
    CLASS_CASES,
    COVERAGE_WIDTH,
    PERCENTILE_CASES,
    Estimate,
    averaged_out,
    compared,
)
from foam_surrogate.scalar import DRAG_TOLERANCE, LIFT_TOLERANCE, MEMBERS, NEAREST

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
MANIFEST = ROOT / "studies" / "dataset" / "manifest.csv"
#: The surrogates, in the table's order, each with what it is.
SURROGATES = (("S0", "Gaussian process"), ("S1", "MLP ensemble"), ("S2", "Transolver ensemble"))
QUANTITIES = (("Cl", "lift"), ("Cd", "drag"))
START = "<!-- question 1 on the test set, written by studies/surrogates/table.py -->"
END = "<!-- end of the table written by studies/surrogates/table.py -->"
#: The judged sets, in the manifest's order, and the cases each number is given over.
SETS = ("test", "thick", "high-alpha", "230xx")
POPULATIONS = ("all", "unflagged")
#: Question 2: the fits trained again, the grids they are trained on, and where it is asked.
TRAINED_AGAIN = SURROGATES[:2]
GRIDS = (("coarse", "coarse grid"), ("medium", "medium grid"))
ASKED = ("coarse", "test")
#: Question 3's answers, from the interval of the AUROC of g (prereg.md, "Question 3").
KNOWS = "knows when it is wrong"
NOT_SHOWN = "not shown to rank its failures"
#: What is reported beside the answers: the fits it is reported for, and S2's fields and S0's
#: kernels, each with what it is.
SCALAR = SURROGATES[:2]
ENSEMBLES = SURROGATES[1:]
FIELDS = (
    ("box_u", "u in the box"),
    ("box_v", "v in the box"),
    ("box_p", "p in the box"),
    ("box_nut", "ν_t in the box"),
    ("surface_p", "p on the section"),
    ("surface_tau_x", "the wall shear stress's x on the section"),
    ("surface_tau_y", "the wall shear stress's y on the section"),
)
KERNELS = (("Cl", "lift"), ("Cd", "drag"), ("Cm", "moment"))
RESULTS_MD = HERE / "results.md"
HEADER = (
    "| Surrogate | Quantity | Within the tolerance | Within U | Median \\|E\\|/U (95% interval)"
    " | Error bigger than the CFD's? | Unflagged cases: median, answer |",
    "|---|---|--:|--:|--:|---|---|",
)

Json = Mapping[str, Any]
#: Each set's cases, all of them and the unflagged ones, keyed by the set and the population.
Sizes = Mapping[tuple[str, str], int]


def side(found: float, about: float) -> tuple[bool, bool]:
    return found > about, found < about


def number(found: float | None, about: float | None = None) -> str:
    """A number to three significant figures, or to as many more as it takes to show which side of
    ``about`` it lies on; from 1,000 up, the whole number, or as many decimals as that takes;
    ``no value`` where there is none. (Three significant figures never hide which side of 0 a
    number lies on.)"""
    if found is None:
        return "no value"
    if found == 0.0:
        found = 0.0  # a negative zero is written as zero
    for digits in range(3, 18):
        text = f"{found:.{digits}g}"
        if "e+" in text or abs(found) >= 1000.0:
            text = f"{found:,.{digits - 3}f}"
        if about is None or side(float(text.replace(",", "")), about) == side(found, about):
            return text
    return repr(found)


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


def interval(found: Json | None, about: float | None = None, unit: str = "") -> str:
    """An estimate with its 95% interval, each end to as many figures as show which side of
    ``about`` it lies on; alone where it has no interval; ``no value`` where it has no value."""
    if found is None or found["value"] is None:
        return "no value"
    text = number(found["value"], about) + unit
    if found["low"] is None or found["high"] is None:
        return text
    return f"{text} ({number(found['low'], about)}{unit} to {number(found['high'], about)}{unit})"


def share(found: Json) -> str:
    """A share as its count of the cases it counts; ``no value`` where it has none."""
    return "no value" if found["value"] is None else f"{found['count']} of {found['cases']}"


def estimate(found: Json) -> str:
    """A median of |E|/U with its 95% interval, or alone where it has none."""
    return interval(found, about=1.0)


def answer(found: Json) -> str:
    return "no answer" if found["answer"] is None else str(found["answer"])


def rows(results: Json) -> list[str]:
    """The table's rows: each surrogate's lift, then its drag, over the test set's cases."""
    question1 = results["question1"]
    out: list[str] = []
    for surrogate, what in SURROGATES:
        for quantity, name in QUANTITIES:
            if surrogate not in question1:
                cells = [f"{surrogate} ({what})", name, *(["not predicted"] * 5)]
                out.append("| " + " | ".join(cells) + " |")
                continue
            test = question1[surrogate][quantity]["test"]
            every, unflagged = test["all"], test["unflagged"]
            cells = [
                f"{surrogate} ({what})",
                name,
                share(every["within_tolerance"]),
                share(every["within_error_bar"]),
                estimate(every["ratio_median"]),
                answer(every),
                f"{estimate(unflagged['ratio_median'])}, {answer(unflagged)}",
            ]
            out.append("| " + " | ".join(cells) + " |")
    return out


def table(results: Json) -> str:
    return "\n".join([*HEADER, *rows(results)])


def written(readme: str, results: Json) -> str:
    """``readme`` with the table between its markers made from ``results``."""
    lines = readme.split("\n")
    if lines.count(START) != 1 or lines.count(END) != 1:
        raise ValueError("README.md: not one start and one end marker of the table")
    start, end = lines.index(START), lines.index(END)
    if end < start:
        raise ValueError("README.md: the table's end marker comes before its start")
    return "\n".join([*lines[: start + 1], table(results), *lines[end:]])


def markdown(header: Sequence[str], align: str, rows: Iterable[Sequence[str]]) -> list[str]:
    """A Markdown table: its header, its columns' alignment (``l`` or ``r`` each), its rows."""
    if len(align) != len(header):
        raise ValueError("a table's alignment is not one letter a column")
    rule = "|" + "|".join("--:" if a == "r" else "---" for a in align) + "|"
    return [
        "| " + " | ".join(header) + " |",
        rule,
        *("| " + " | ".join(row) + " |" for row in rows),
    ]


def refused(where: str, what: str, source: str = "results.json") -> ValueError:
    return ValueError(f"{source}: {where}: {what}")


def over(found: Json, cases: int, left_out: int, where: str) -> Json:
    """``found``, refused unless it is over ``cases`` with ``left_out`` left out."""
    if (found["cases"], found["left_out"]) != (cases, left_out):
        raise refused(where, "a number over other cases than its row's")
    return found


def whole(found: Json, size: int, where: str) -> Json:
    """``found``, refused unless the cases it takes and those it leaves out are its set's."""
    if found["cases"] + found["left_out"] != size:
        raise refused(where, "a number over more or fewer cases than its set has")
    return found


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


def named(surrogate: str, what: str) -> str:
    return f"{surrogate} ({what})"


def question1_rows(results: Json, sizes: Sizes) -> list[list[str]]:
    """Question 1 on every judged set: a row for each surrogate, quantity, set and population."""
    out: list[list[str]] = []
    for (surrogate, what), (quantity, name), set_, population in product(
        SURROGATES, QUANTITIES, SETS, POPULATIONS
    ):
        where = f"question1/{surrogate}/{quantity}/{set_}/{population}"
        found = results["question1"][surrogate][quantity][set_][population]
        size = found["cases"]
        if size != sizes[(set_, population)]:
            raise refused(where, "a number over more or fewer cases than its set has")
        within, closer = found["within_error_bar"], found["closer_than_fine"]
        over(found["within_tolerance"], size, 0, where)
        for share_ in (within, closer):
            whole(share_, size, where)
        for key in ("ratio_median", "ratio_high", "u_median"):
            over(found[key], within["cases"], within["left_out"], where)
        median = found["ratio_median"]["value"]
        if found["answer"] != (
            None if median is None else "bigger" if median > 1.0 else "not bigger"
        ):
            raise refused(where, "an answer that does not follow from the median of |E|/U")
        high_is = "95th percentile" if within["cases"] >= PERCENTILE_CASES else "maximum"
        if found["ratio_high_is"] != high_is:
            wrong = f"a {found['ratio_high_is']} of |E|/U over {within['cases']} cases"
            raise refused(where, f"{wrong}, not its {high_is}")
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


def question2_rows(results: Json, sizes: Sizes) -> tuple[list[list[str]], list[list[str]]]:
    """Question 2: the rows of its answer and of its hypothesis, for each fit trained again,
    quantity, grid, set and population; the prereg asks for both on the coarse grid's test set
    only."""
    answers: list[list[str]] = []
    hypotheses: list[list[str]] = []
    for (surrogate, what), (quantity, name), (grid, trained), set_, population in product(
        TRAINED_AGAIN, QUANTITIES, GRIDS, SETS, POPULATIONS
    ):
        where = f"question2/{surrogate}/{quantity}/{grid}/{set_}/{population}"
        found = results["question2"][surrogate][quantity][grid][set_][population]
        size, left_out = found["cases"], found["left_out"]
        whole(found, sizes[(set_, population)], where)
        for key in (
            "closer",
            "mean_surrogate",
            "mean_grid",
            "mean_abs_surrogate",
            "mean_abs_grid",
            "mean_abs_difference",
            "sd_difference",
            "mean_difference",
        ):
            over(found[key], size, left_out, where)
        asked = (grid, set_) == ASKED
        if not asked and (found["answer"] is not None or found["hypothesis"] is not None):
            raise refused(where, "an answer where the prereg asks for none")
        if asked:
            spread, shift = Estimate(**found["sd_difference"]), Estimate(**found["mean_difference"])
            if found["answer"] != compared(Estimate(**found["mean_abs_difference"])):
                raise refused(where, "an answer that does not follow from the interval beside it")
            if found["hypothesis"] != averaged_out(spread, shift):
                raise refused(
                    where, "a hypothesis that does not follow from the intervals beside it"
                )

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


def gate_file(surrogate: str) -> str:
    return "gate-S2.json" if surrogate == "S2" else "gate.json"


def gate_rows(gates: Json, sizes: Sizes) -> list[list[str]]:
    """Each gate's thresholds, and how many validation predictions fail and how many it and each
    signal alone flag (``gate.json``, ``gate-S2.json``)."""
    out: list[list[str]] = []
    for (surrogate, what), (quantity, name), population in product(
        SURROGATES, QUANTITIES, POPULATIONS
    ):
        found = gates[surrogate][quantity]
        counts = found[population]
        if counts["cases"] != sizes[("validation", population)]:
            where = f"{surrogate}/{quantity}/{population}"
            wrong = "counts over more or fewer cases than the validation set has"
            raise refused(where, wrong, gate_file(surrogate))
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


def none_because(found: Json) -> list[str]:
    """Why a set has no answer to question 3, if it has none (prereg.md, "Question 3")."""
    reasons = ["no gate"] if found["gate"] is None else []
    if found["failing"] < CLASS_CASES:
        reasons.append(f"fewer than {CLASS_CASES} failing")
    if found["others"] < CLASS_CASES:
        reasons.append(f"fewer than {CLASS_CASES} not failing")
    return reasons


def rates(found: Json | None, failing: int, others: int, where: str) -> list[str]:
    """A signal's catch and false-alarm rates, each refused unless over the failing predictions
    or the others, and its AUROC, refused unless over every case."""
    if found is None:
        return ["no gate"] * 3
    out: list[str] = []
    for key, cases, none, called in (
        ("catch", failing, "none fail", "catch"),
        ("false_alarm", others, "all fail", "false-alarm"),
    ):
        share_ = found[key]
        if (share_ is None) != (cases == 0):
            raise refused(where, f"a {called} rate that does not fit its counts")
        out.append(none if share_ is None else counted(over(share_, cases, 0, where)))
    auroc = found["auroc"]
    out.append(interval(None if auroc is None else over(auroc, failing + others, 0, where), 0.5))
    return out


def ranked(auroc: Json | None) -> bool:
    """Whether an AUROC has its value and both ends of its interval, as ``judge.py`` gives one
    exactly where at least 5 predictions fail and 5 pass."""
    return auroc is not None and None not in (auroc["value"], auroc["low"], auroc["high"])


def question3_rows(
    results: Json, gates: Json, sizes: Sizes
) -> tuple[list[list[str]], list[list[str]]]:
    """Question 3 on every judged set, and S2's OODGuard scored beside it."""
    scored: list[list[str]] = []
    guard: list[list[str]] = []
    for (surrogate, what), (quantity, name), set_, population in product(
        SURROGATES, QUANTITIES, SETS, POPULATIONS
    ):
        where = f"question3/{surrogate}/{quantity}/{set_}/{population}"
        found = results["question3"][surrogate][quantity][set_][population]
        size, failing = found["cases"], found["failing"]
        if size != sizes[(set_, population)] or failing + found["others"] != size:
            raise refused(where, "failing and other predictions that are not its set's cases")
        gate = found["gate"]
        if (gate is None) != (gates[surrogate][quantity]["gate"] is None):
            raise refused(where, "a gate where the gates' file has none, or none where it has one")
        if ("OODGuard" in found["extra"]) != (surrogate == "S2"):
            raise refused(where, "S2 without its OODGuard, or another surrogate with one")
        ood = found["extra"].get("OODGuard")
        aurocs = [found["sigma"], found["distance"]]
        aurocs += [signal["auroc"] for signal in (gate, ood) if signal is not None]
        enough = failing >= CLASS_CASES and found["others"] >= CLASS_CASES
        if any(not ranked(auroc) if enough else auroc is not None for auroc in aurocs):
            raise refused(
                where, "an AUROC where too few predictions fail or pass, or none or no interval"
            )
        reasons = none_because(found)
        expected = None
        if not reasons:
            expected = KNOWS if gate["auroc"]["low"] > 0.5 else NOT_SHOWN
        if found["answer"] != expected:
            raise refused(where, "an answer that does not follow from the interval of g's AUROC")
        signals = [
            interval(None if found[key] is None else over(found[key], size, 0, where), 0.5)
            for key in ("sigma", "distance")
        ]
        said = found["answer"] or "no answer: " + "; ".join(reasons)
        head = [f"{population}, {size}", str(failing)]
        scored.append(
            [
                named(surrogate, what),
                name,
                set_,
                *head,
                *rates(gate, failing, found["others"], where),
                *signals,
                said,
            ]
        )
        if ood is not None:
            guard.append([name, set_, *head, *rates(ood, failing, found["others"], where)])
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
        "  whole number a break-even; from 1,000 up, the whole number.",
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


def question1_part(results: Json, sizes: Sizes) -> list[str]:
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
        *markdown(header, "llllrrrrrrll", question1_rows(results, sizes)),
    ]


def question2_part(results: Json, sizes: Sizes) -> list[str]:
    answers, hypotheses = question2_rows(results, sizes)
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


def question3_part(results: Json, gates: Json, sizes: Sizes) -> list[str]:
    scored, guard = question3_rows(results, gates, sizes)
    ood = gates["S2"]["OODGuard"]
    for population in POPULATIONS:
        if ood[population]["cases"] != sizes[("validation", population)]:
            wrong = "counts over more or fewer cases than the validation set has"
            raise refused(f"S2/OODGuard/{population}", wrong, gate_file("S2"))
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
            gate_rows(gates, sizes),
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


def also_rows(results: Json, sizes: Sizes) -> dict[str, list[list[str]]]:
    """The rows of each table of what is reported beside the answers."""
    also = results["also"]
    out: dict[str, list[list[str]]] = {key: [] for key in ("spearman", "coverage", "members")}
    for (surrogate, what), (quantity, name), set_ in product(SURROGATES, QUANTITIES, SETS):
        head = [named(surrogate, what), name, set_]
        where = f"also/{{}}/{surrogate}/{quantity}/{set_}"
        found = also["spearman"][surrogate][quantity][set_]
        for p in POPULATIONS:
            whole(found[p], sizes[(set_, p)], where.format("spearman") + f"/{p}")
        out["spearman"].append([*head, *(counted_over(found[p], 1.0) for p in POPULATIONS)])
        found = also["coverage"][surrogate][quantity][set_]
        for p in POPULATIONS:
            whole(found[p], sizes[(set_, p)], where.format("coverage") + f"/{p}")
        out["coverage"].append([*head, *(share_over(found[p]) for p in POPULATIONS)])
    for (surrogate, what), (quantity, name), set_, population in product(
        ENSEMBLES, QUANTITIES, SETS, POPULATIONS
    ):
        where = f"also/members/{surrogate}/{quantity}/{set_}/{population}"
        members = also["members"][surrogate][quantity][set_][population]
        if len(members) != MEMBERS:
            raise refused(where, f"an ensemble without its {MEMBERS} members")
        cases, left_out = members[0]["cases"], members[0]["left_out"]
        whole(members[0], sizes[(set_, population)], where)
        out["members"].append(
            [
                named(surrogate, what),
                name,
                set_,
                f"{population}, {taken(cases, left_out)}",
                *(interval(over(member, cases, left_out, where), 1.0) for member in members),
            ]
        )
    out["curve"] = []
    out["moment"] = []
    for (surrogate, what), (quantity, name) in product(SCALAR, QUANTITIES):
        curve = also["learning_curve"][surrogate][quantity]
        for prefix in sorted(curve, key=int):
            found = curve[prefix]
            for p in POPULATIONS:
                where = f"also/learning_curve/{surrogate}/{quantity}/{prefix}/{p}"
                whole(found[p], sizes[("test", p)], where)
            out["curve"].append(
                [named(surrogate, what), name, prefix]
                + [counted_over(found[p], 1.0) for p in POPULATIONS]
            )
    for (surrogate, what), set_, population in product(SCALAR, SETS, POPULATIONS):
        found = also["moment"][surrogate][set_][population]
        error = found["error"]
        for key in ("error", "ratio"):
            where = f"also/moment/{surrogate}/{set_}/{population}/{key}"
            whole(found[key], sizes[(set_, population)], where)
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
    for (key, _), p in product(FIELDS, POPULATIONS):
        whole(fields[key][p], sizes[("test", p)], f"also/fields/{key}/{p}")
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


def also_part(results: Json, sizes: Sizes) -> list[str]:
    rows = also_rows(results, sizes)
    every_case = sum(n for (_, population), n in sizes.items() if population == "all")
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


def document(results: Json, gates: Json, sizes: Sizes) -> str:
    """``results.md``: every number of questions 1 to 3 and of what is reported beside them,
    each checked against the sizes of the sets in the dataset's manifest."""
    parts = [intro(results), question1_part(results, sizes), question2_part(results, sizes)]
    parts += [question3_part(results, gates, sizes), also_part(results, sizes)]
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
    results = json.loads((HERE / "results.json").read_text())
    path = ROOT / "README.md"
    # Both written only once both are made, so that a refusal leaves neither changed.
    readme = written(path.read_text(), results)
    report = document(results, gate_files(), set_sizes())
    path.write_text(readme)
    RESULTS_MD.write_text(report)
    print(f"wrote the table into {path}, and {RESULTS_MD}")


if __name__ == "__main__":
    main()
