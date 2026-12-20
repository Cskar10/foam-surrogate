"""The camber study's figure, drawn from committed files only.

    uv run --group plots python studies/camber/figure.py

writes ``lift.png`` beside this file. For each of the four mean lines, a panel of its solved cases'
lift errors, E = S − φ1, by the committed S0 and by S0-thin, against the angle of attack, each with
the CFD's error bar U about it, drawn in black over its marker so that a bar shorter than the
marker is seen (none where the case has no U), the engineering tolerance shaded and a case the run
flags hollow; under each panel the line's section, drawn at 12% thickness at its true aspect with
its mean line dashed. Above each panel, the line's numbers as ``results.md`` writes them in its
rows (each model's median of |E|/U and its share within the tolerance, and the comparison of the
two models' mean |E|), which describe the line and answer nothing for it (README.md, "Limits");
above the figure, the answer in lift over all the cases, with the three readings it is made of.

The values drawn and every number written come from one reading of the committed files
(``answer.Inputs``): each case's values as ``answer.py`` judged them, and each number a cell of
``results.md`` as ``answer.py`` writes it from the numbers it works out from that reading
(``answer.numbers``), so that the points and the numbers above them cannot come from two states of
the files. Needs matplotlib (the plots group).

Usage: uv run --group plots python studies/camber/figure.py
"""

# matplotlib annotates the keyword arguments of some of its functions only in part, which a
# strict type check reports at every call.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import importlib.util
import io
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from foam_surrogate.geometry import Naca5
from foam_surrogate.judge import Array, Mask
from foam_surrogate.scalar import LIFT_TOLERANCE

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
#: The figure, written beside this file.
FIGURE = HERE / "lift.png"
#: The figure's resolution, at which it is drawn and saved.
DPI = 150
#: The thickness each line's section is drawn at, in chords.
THICKNESS = 0.12
#: Each model's colour and marker, and its name in the legend.
STYLE = {"S0": ("tab:blue", "o"), "S0-thin": ("tab:purple", "s")}
LEGEND = {
    "S0": "S0, as committed (m and p: its line's peak)",
    "S0-thin": "S0-thin (the zero-lift angle and the moment)",
}

Json = Mapping[str, Any]


@cache
def answer() -> Any:
    """``answer.py``, beside this file: the run's readers and the text of its numbers."""
    spec = importlib.util.spec_from_file_location("camber_answer", HERE / "answer.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {HERE / 'answer.py'}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass(frozen=True)
class Errors:
    """A mean line's solved cases, in the design's order: each one's angle of attack in degrees,
    each model's lift error E = S − φ1, the CFD's error bar U (NaN where the case has none) and
    whether the run flags the case."""

    line: str
    alpha: Array
    errors: Mapping[str, Array]
    u: Array
    flagged: Mask


def lift_errors(inputs: Any) -> list[Errors]:
    """Each line's lift errors, read as ``answer.py`` reads them (``answer.Inputs``)."""
    found = answer()
    for model in found.MODELS:
        if inputs.not_finite(model):
            raise ValueError(f"{model}'s predictions are not all finite: it has no numbers")
    fine = inputs.values("Cl_fine")
    u = inputs.error_bar("Cl")
    masks = inputs.masks()
    alpha = np.array([float(row["alpha_deg"]) for row in inputs.solved])
    errors = {model: inputs.prediction(model, "Cl") - fine for model in found.MODELS}
    return [
        Errors(
            line,
            alpha[masks[line]],
            {model: error[masks[line]] for model, error in errors.items()},
            u[masks[line]],
            ~masks["unflagged"][masks[line]],
        )
        for line in found.LINES
    ]


def rows_of(results: Json) -> tuple[dict[tuple[str, str, str], list[str]], dict[str, list[str]]]:
    """``results.md``'s rows in lift, as ``answer.py`` writes them: question 1's by population and
    model, the comparison's by population."""
    found = answer()
    q1: dict[tuple[str, str, str], list[str]] = {}
    for row in found.question1_rows(results):
        if row[1] == "lift":
            q1[(row[0], row[1], row[2])] = row
    compared = {row[0]: row for row in found.comparison_rows(results) if row[1] == "lift"}
    return q1, compared


def model_text(row: list[str]) -> str:
    """A model's numbers from its row of question 1's table: the median of |E|/U with its interval
    and reading, and its share within the tolerance."""
    return f"{row[2]}: median |E|/U {row[3]}, {row[4]}; within {LIFT_TOLERANCE:g}: {row[8]}"


def compared_text(row: list[str]) -> str:
    """The comparison's numbers from its row: S0-thin's mean |E| less S0's and the reading."""
    return f"S0-thin's mean |E| less S0's: {row[4]}, {row[5]}"


def panel_title(results: Json, line: str) -> str:
    """A line's panel title: its cases and section, then its rows' numbers in lift."""
    found = answer()
    q1, compared = rows_of(results)
    cell = found.cases_cell(results, line)
    cases = results["populations"][line]
    failed = f", {len(cases['failed'])} failed" if cases["failed"] else ""
    head = f"The {line} mean line: {cases['cases']} cases{failed} (NACA {line}12 below)"
    return "\n".join(
        [
            head,
            *(model_text(q1[(cell, "lift", model)]) for model in found.MODELS),
            compared_text(compared[cell]),
        ]
    )


def title(results: Json) -> str:
    """The figure's title: what it shows, and the answer in lift over all the cases with its
    three readings, from their rows."""
    found = answer()
    q1, compared = rows_of(results)
    cell = found.cases_cell(results, "all")
    given = results["answer"]["Cl"]["all"]
    said = given["answer"] or f"no answer ({given['why']})"
    cases = results["populations"]["all"]["cases"]
    return "\n".join(
        [
            "The camber study in lift: each case's error E = S − φ1 by the committed S0 and by"
            " S0-thin, on each mean line",
            f"Over all {cases} cases, by the rule: {said}",
            *(model_text(q1[(cell, "lift", model)]) for model in ("S0-thin", "S0")),
            compared_text(compared[cell]),
        ]
    )


def outline(line: str) -> tuple[Array, Array, Array, Array]:
    """The line's section at ``THICKNESS``: its outline (x and y, round from the trailing edge
    over the upper surface) and its mean line (x and y)."""
    section = Naca5(THICKNESS, line=line)
    x = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, 201)))
    xu, yu = section.surface(x, upper=True)
    xl, yl = section.surface(x, upper=False)
    camber = section.camber(x)[0]
    return np.concatenate([xu[::-1], xl[1:]]), np.concatenate([yu[::-1], yl[1:]]), x, camber


def figure(cases: list[Errors], results: Json) -> Figure:
    """Each line's panel of lift errors and its section below it, two lines a row."""
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig = Figure(figsize=(13.0, 12.0), dpi=DPI, layout="constrained")
    grid = fig.add_gridspec(4, 2, height_ratios=[3.0, 1.0, 3.0, 1.0])
    first: Axes | None = None
    for k, case in enumerate(cases):
        i, j = divmod(k, 2)
        ax: Axes = fig.add_subplot(grid[2 * i, j], sharex=first, sharey=first)
        first = first or ax
        ax.axhspan(-LIFT_TOLERANCE, LIFT_TOLERANCE, color="0.9", linewidth=0.0)
        ax.axhline(0.0, color="0.6", linewidth=0.6)
        with_u = np.isfinite(case.u)
        for model, (colour, marker) in STYLE.items():
            e = case.errors[model]
            for flagged in (False, True):
                kept = case.flagged == flagged
                ax.scatter(
                    case.alpha[kept],
                    e[kept],
                    marker=marker,
                    s=22,
                    facecolors="none" if flagged else colour,
                    edgecolors=colour,
                    linewidths=1.0,
                    zorder=2,
                )
            # Over the markers, in black, so that a bar shorter than a marker is seen.
            ax.errorbar(
                case.alpha[with_u],
                e[with_u],
                yerr=case.u[with_u],
                fmt="none",
                ecolor="black",
                elinewidth=0.8,
                capsize=2.0,
                capthick=0.8,
                zorder=3,
            )
        ax.set_title(panel_title(results, case.line), fontsize=8.5, loc="left")
        ax.tick_params(labelsize=8)
        ax.set_xlabel("angle of attack α (degrees)", fontsize=9)
        if j == 0:
            ax.set_ylabel("E in lift (Cl)", fontsize=9)
        shape: Axes = fig.add_subplot(grid[2 * i + 1, j])
        x, y, xc, yc = outline(case.line)
        shape.fill(x, y, color="0.82", edgecolor="0.3", linewidth=0.8)
        shape.plot(xc, yc, color="0.3", linestyle="--", linewidth=0.8)
        shape.set_aspect("equal", adjustable="datalim")
        shape.set_xlim(-0.04, 1.04)
        shape.set_yticks([])
        shape.tick_params(labelsize=8)
        shape.set_xlabel("x / c", fontsize=9)
    assert first is not None
    first.set_xlim(-4.6, 10.6)
    first.set_ylim(-0.015, 0.068)
    handles = [
        *(
            Line2D([], [], color=colour, marker=marker, linestyle="none", label=LEGEND[model])
            for model, (colour, marker) in STYLE.items()
        ),
        Line2D(
            [],
            [],
            color="0.4",
            marker="o",
            markerfacecolor="none",
            linestyle="none",
            label="a case the stop rule flags",
        ),
        Line2D(
            [],
            [],
            color="black",
            marker="|",
            markersize=10,
            linestyle="none",
            label="E ± U, the CFD's error bar, where the case has one",
        ),
        Patch(color="0.9", label=f"the engineering tolerance, |E| ≤ {LIFT_TOLERANCE:g}"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle(title(results), fontsize=10)
    return fig


def save(fig: Figure, path: Path) -> None:
    """``fig`` as a PNG at ``path``, drawn once into memory and written whole."""
    drawn = io.BytesIO()
    fig.savefig(drawn, format="png", dpi=DPI, metadata={"Software": "foam-surrogate"})
    path.write_bytes(drawn.getvalue())


def main() -> None:
    inputs = answer().Inputs(ROOT)
    save(figure(lift_errors(inputs), answer().numbers(inputs)), FIGURE)
    print(f"wrote {FIGURE}")


if __name__ == "__main__":
    main()
