"""The first table of the top README: question 1 on the test set for S0, S1 and S2 (prereg.md,
"Question 1"), from ``results.json`` as ``judge.py`` writes it.

For each surrogate and quantity: the cases within the engineering tolerance (0.01 in lift, 2% of
the fine-grid value in drag); those within the case's numerical error bar U, of the cases that
have one; the median of |E|/U with its 95% interval, the number question 1's answer is read from,
and that answer; and the same median and answer over the unflagged test cases, given beside the
headline (prereg.md, "Which cases enter each number"). A number with no value is written so.

It rewrites the table between its two marker lines in ``README.md`` at the repository's root, and
nothing else; it refuses a README without them, or with either twice.

Usage: python studies/surrogates/table.py
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
#: The surrogates, in the table's order, each with what it is.
SURROGATES = (("S0", "Gaussian process"), ("S1", "MLP ensemble"), ("S2", "Transolver ensemble"))
QUANTITIES = (("Cl", "lift"), ("Cd", "drag"))
START = "<!-- question 1 on the test set, written by studies/surrogates/table.py -->"
END = "<!-- end of the table written by studies/surrogates/table.py -->"
HEADER = (
    "| Surrogate | Quantity | Within the tolerance | Within U | Median \\|E\\|/U (95% interval)"
    " | Error bigger than the CFD's? | Unflagged cases: median, answer |",
    "|---|---|--:|--:|--:|---|---|",
)

Json = Mapping[str, Any]


def ratio(found: float | None) -> str:
    """A ratio to three significant figures, or to as many more as it takes to show which side of
    1 it lies on (question 1's answer is read from that); ``no value`` where there is none."""
    if found is None:
        return "no value"
    for digits in range(3, 18):
        text = f"{found:.{digits}g}"
        if (float(text) > 1.0, float(text) < 1.0) == (found > 1.0, found < 1.0):
            return text
    return repr(found)


def share(found: Json) -> str:
    """A share as its count of the cases it counts; ``no value`` where it has none."""
    return "no value" if found["value"] is None else f"{found['count']} of {found['cases']}"


def estimate(found: Json) -> str:
    """A median of |E|/U with its 95% interval, or alone where it has none."""
    if found["value"] is None or found["low"] is None or found["high"] is None:
        return ratio(found["value"])
    return f"{ratio(found['value'])} ({ratio(found['low'])} to {ratio(found['high'])})"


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


def main() -> None:
    results = json.loads((HERE / "results.json").read_text())
    path = ROOT / "README.md"
    path.write_text(written(path.read_text(), results))
    print(f"wrote the table into {path}")


if __name__ == "__main__":
    main()
