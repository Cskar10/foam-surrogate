"""How the README's tables (``readme_tables.py``) and those of ``results.md`` (``table.py``) are
laid out: the surrogates, quantities, judged sets and populations their rows are given for, in
their order; question 2's fits, the grids they are trained on and where it is asked; what is
reported beside the answers (the fits it is reported for, S2's fields and S0's kernels); and how a
number, an interval, an answer, a surrogate's name and a Markdown table are written.
``table.py``, ``readme_tables.py`` and ``checks.py`` import them from here (``GRIDS``, and what is
reported beside the answers, are not the README's; how a number is written, and ``KERNELS``, are
not ``checks.py``'s; ``side``, ``figures`` and ``read`` serve ``number`` and ``together``), and
this file imports none of them.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

#: The surrogates, in the table's order, each with what it is.
SURROGATES = (("S0", "Gaussian process"), ("S1", "MLP ensemble"), ("S2", "Transolver ensemble"))
QUANTITIES = (("Cl", "lift"), ("Cd", "drag"))
#: The judged sets, in the manifest's order, and the cases each number is given over.
SETS = ("test", "thick", "high-alpha", "230xx")
POPULATIONS = ("all", "unflagged")
#: Question 2: the fits trained again, the grids they are trained on, and where it is asked.
TRAINED_AGAIN = SURROGATES[:2]
GRIDS = (("coarse", "coarse grid"), ("medium", "medium grid"))
ASKED = ("coarse", "test")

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

Json = Mapping[str, Any]
#: Each set's cases, all of them and the unflagged ones, keyed by the set and the population.
Sizes = Mapping[tuple[str, str], int]


def side(found: float, about: float) -> tuple[bool, bool]:
    return found > about, found < about


def figures(found: float, digits: int) -> str:
    """``found`` to ``digits`` significant figures; from 1,000 up, the whole number and
    ``digits - 3`` decimals."""
    text = f"{found:.{digits}g}"
    if "e+" in text or abs(found) >= 1000.0:
        text = f"{found:,.{digits - 3}f}"
    return text


def read(text: str) -> float:
    """A number as ``figures`` writes it."""
    return float(text.replace(",", ""))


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
        text = figures(found, digits)
        if about is None or side(read(text), about) == side(found, about):
            return text
    return repr(found)


def together(found: float, ends: Sequence[float]) -> tuple[str, list[str]]:
    """A number and the ends it is judged against (question 4's verified L/D and its band), all
    to three significant figures, or all to as many more as show, as written, which side of each
    end the number lies on, or that it meets it. (A negative zero is written as zero.)"""
    found, ends = found + 0.0, [end + 0.0 for end in ends]  # -0.0 + 0.0 is 0.0
    for digits in range(3, 18):
        shown = [figures(value, digits) for value in (found, *ends)]
        if all(
            side(read(shown[0]), read(text)) == side(found, end)
            for text, end in zip(shown[1:], ends, strict=True)
        ):
            return shown[0], shown[1:]
    return repr(found), [repr(end) for end in ends]


def interval(found: Json | None, about: float | None = None, unit: str = "") -> str:
    """An estimate with its 95% interval, each end to as many figures as show which side of
    ``about`` it lies on; alone where it has no interval; ``no value`` where it has no value."""
    if found is None or found["value"] is None:
        return "no value"
    text = number(found["value"], about) + unit
    if found["low"] is None or found["high"] is None:
        return text
    return f"{text} ({number(found['low'], about)}{unit} to {number(found['high'], about)}{unit})"


def answer(found: Json) -> str:
    return "no answer" if found["answer"] is None else str(found["answer"])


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


def named(surrogate: str, what: str) -> str:
    return f"{surrogate} ({what})"
