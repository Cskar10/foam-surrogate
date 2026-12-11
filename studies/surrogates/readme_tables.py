"""The top README's tables of questions 1 to 3 (prereg.md), each made anew between its two marker
lines from the results ``table.py`` has checked (``checked()``), and written by ``table.py``, the
one command that writes them.

For each surrogate and quantity, over all of a set's cases and over its unflagged ones (prereg.md,
"Which cases enter each number"), on each judged set: question 1's median of |E|/U and its answer,
with the cases it takes where some have no U; question 2's interval of mean |e_S| − mean |e_C| and
its answer, and the intervals the hypothesis is read from and the hypothesis, for the
coarse-trained fits on the test set, where the prereg asks it, with the cases each row takes and
those without a φ_ext; and question 3's interval of the AUROC of g and its answer, or the failing
predictions where too few fail or pass for one.

This file imports ``table.py`` for the type checker alone (``Checked``), so that ``table.py`` can
import it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import product
from typing import TYPE_CHECKING

from layout import (
    ASKED,
    POPULATIONS,
    QUANTITIES,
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

if TYPE_CHECKING:
    from table import Checked

#: The marker lines of each of the README's tables, questions 1, 2 and 3 in the README's order.
MARKERS = tuple(
    (
        f"<!-- question {k}, written by studies/surrogates/table.py -->",
        f"<!-- end of question {k}, written by studies/surrogates/table.py -->",
    )
    for k in (1, 2, 3)
)


def set_heads(sizes: Sizes) -> list[str]:
    """Each judged set as a column of the README's tables: its name, its cases and its unflagged
    ones."""
    return [f"{s}: {sizes[(s, 'all')]} cases, {sizes[(s, 'unflagged')]} unflagged" for s in SETS]


def by_population(label: Sequence[str], population: str) -> list[str]:
    """A README table's row's first cells: what it is, once, over all of a set's cases, then
    blank over the unflagged ones beneath it."""
    return [*(label if population == POPULATIONS[0] else [""] * len(label)), population]


def by_set(question: Json, cell: Callable[[Json], str], sizes: Sizes) -> list[str]:
    """A README table of question 1 or 3: for each surrogate and quantity, a row over all of a
    set's cases and one over its unflagged ones, a column for each judged set headed with its
    cases, and in each cell ``cell`` of its record."""
    rows: list[list[str]] = []
    for (surrogate, what), (quantity, name), population in product(
        SURROGATES, QUANTITIES, POPULATIONS
    ):
        cells = [cell(question[surrogate][quantity][s][population]) for s in SETS]
        rows.append([*by_population([named(surrogate, what), name], population), *cells])
    header = ("Surrogate", "Quantity", "Cases", *set_heads(sizes))
    return markdown(header, "lll" + "l" * len(SETS), rows)


def median_of(found: Json) -> str:
    """Question 1 on a set: the median of |E|/U and the answer read from it, with the cases it
    takes and those without a U where some have none (prereg.md, "Which cases enter each
    number")."""
    median = found["ratio_median"]
    taken = (
        f" over {median['cases']} ({median['left_out']} without U)" if median["left_out"] else ""
    )
    return f"{number(median['value'], 1.0)}{taken}, {answer(found)}"


def readme_question1(results: Json, sizes: Sizes) -> list[str]:
    """Question 1 for the README: on each judged set, for each surrogate and quantity, over all
    of the set's cases and over its unflagged ones, the median of |E|/U and the answer read from
    it."""
    return by_set(results["question1"], median_of, sizes)


def readme_question2(results: Json) -> list[str]:
    """Question 2 for the README, where the prereg asks it (the fits trained on the coarse grid,
    on the test set): over all of its cases and over its unflagged ones, with the cases each row
    takes and those without a φ_ext, the interval of mean |e_S| − mean |e_C| and the answer read
    from it, and the intervals the hypothesis is read from and the hypothesis."""
    grid, set_ = ASKED
    rows: list[list[str]] = []
    for (surrogate, what), (quantity, name), population in product(
        TRAINED_AGAIN, QUANTITIES, POPULATIONS
    ):
        found = results["question2"][surrogate][quantity][grid][set_][population]
        cases = f"{population}, {found['cases']}"
        cases += f" ({found['left_out']} without φ_ext)" if found["left_out"] else ""
        rows.append(
            [
                *by_population([named(surrogate, what), name], population)[:-1],
                cases,
                interval(found["mean_abs_difference"]),
                answer(found),
                interval(found["sd_difference"]),
                interval(found["mean_difference"]),
                found["hypothesis"] or "no hypothesis",
            ]
        )
    header = (
        "Fit",
        "Quantity",
        "Test cases",
        "Mean \\|e_S\\| − mean \\|e_C\\|",
        "Beats the coarse CFD?",
        "SD of e_S − SD of e_C",
        "Mean e_S − mean e_C",
        "Less scatter, the same bias?",
    )
    return markdown(header, "llllllll", rows)


def ranked_by_g(found: Json) -> str:
    """Question 3 on a set: the interval of the AUROC of g and the answer read from it, or why
    there is none (no gate; or the failing predictions, where fewer than 5 fail or 5 pass)."""
    if found["answer"] is not None:
        return f"{interval(found['gate']['auroc'], 0.5)}, {found['answer']}"
    if found["gate"] is None:
        return "no gate, no answer"
    return f"{found['failing']} of {found['cases']} fail, no answer"


def readme_question3(results: Json, sizes: Sizes) -> list[str]:
    """Question 3 for the README: on each judged set, for each surrogate and quantity, over all
    of the set's cases and over its unflagged ones, the interval of the AUROC of g and the answer
    read from it, or why there is none."""
    return by_set(results["question3"], ranked_by_g, sizes)


def readme_tables(checked: Checked) -> list[list[str]]:
    """The README's tables of questions 1, 2 and 3, in its order."""
    results, sizes = checked.results, checked.sizes
    return [
        readme_question1(results, sizes),
        readme_question2(results),
        readme_question3(results, sizes),
    ]


def written(readme: str, checked: Checked) -> str:
    """``readme`` with each of its tables made anew between its two marker lines; refused unless
    each of the six markers is there once and they are in order, all of them looked at before any
    table is put in."""
    lines = readme.split("\n")
    markers = [marker for pair in MARKERS for marker in pair]
    for marker in markers:
        if lines.count(marker) != 1:
            raise ValueError(f"README.md: not one {marker!r}")
    at = [lines.index(marker) for marker in markers]
    if at != sorted(at):
        raise ValueError("README.md: its tables' markers out of order")
    for (start, end), table in zip(MARKERS, readme_tables(checked), strict=True):
        lines = [*lines[: lines.index(start) + 1], *table, *lines[lines.index(end) :]]
    return "\n".join(lines)
