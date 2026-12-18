"""The headline figures of questions 1 to 4 (prereg.md), drawn from committed files only.

    uv run --group plots python studies/surrogates/headline.py

- ``question1.png``: for each fine-trained surrogate, quantity and judged set, the median of |E|/U
  with its 95% interval, over the set's cases with a U (filled) and over its unflagged ones
  (hollow), on a log axis against the line at 1, with the cases each row's two medians take beside
  it and each set's cases and unflagged ones beside its name, from ``results.json``.
- ``question2.png``: on each test case with a φ_ext, the coarse-trained S0's and S1's error,
  e_S = S − φ_ext, against the coarse grid's, e_C = φ3 − φ_ext, in lift and in drag, with the bias
  and the scatter of each beside, and below each panel the numbers the answer and the hypothesis
  are read from, with the answer and the hypothesis over the unflagged cases beside them, from
  ``results.json``.
- ``question3.png``: on each case of each judged set, each fine-trained surrogate's gate score g
  against |E| over the engineering tolerance, in lift and in drag, the gate's threshold and the
  tolerance at 1 and the failing predictions marked, with each set's counts, the AUROC of g and the
  answer or why there is none, with the answer over the set's unflagged cases beside it, from
  ``results.json``.
- ``question4.png``: each of question 4's candidates, a row a search (S0's and S2's, plain and
  gated) and a column a seed: Cp around its section from the re-run in CFD and from S2 (the members'
  mean) against x, with the section's shape below it at its true aspect, from ``rerun/surfaces.csv``
  (``surfaces.py``); above it its finder's predicted L/D, its band, its verified L/D and whether it
  survives, as ``table.py`` writes them in the candidate's row of ``results.md``, and "flagged"
  where its re-run is flagged.

In figures 2 and 3 every case is drawn, a case the dataset flags hollow, and a number written in
them is over all of a set's cases, the headline (``results.md`` gives each over the unflagged ones
too). Every number is rounded as ``table.py`` rounds it, and figure 4's as ``table.py`` writes
each candidate's row. The numbers on each case come through
``judge.py``'s readers (``judge.Inputs``) and the package's rules (``scalar.fails``,
``Gate.score`` and ``Gate.flags``), as the numbers in ``results.json`` were worked out, and
``tests/test_headline_study.py`` checks that they summarise to them. The figures need matplotlib
(the plots group); the numbers do not.
"""

# matplotlib annotates the keyword arguments of some of its functions only in part, which a
# strict type check reports at every call.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import csv
import io
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import judge  # the numbers script, beside this file
import numpy as np
import table  # the tables' script, beside this file: its rounding

from foam_surrogate.judge import Array, Mask
from foam_surrogate.scalar import DRAG_TOLERANCE, LIFT_TOLERANCE, fails
from foam_surrogate.search import SEARCHES, SEEDS

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
#: The figures, each written beside this file.
FIGURES = {
    name: HERE / f"{name}.png" for name in ("question1", "question2", "question3", "question4")
}
#: Question 4's surfaces, as ``surfaces.py`` wrote them from the re-run and S2's kept predictions.
SURFACES = HERE / "rerun" / "surfaces.csv"
#: The figures' resolution, at which they are drawn and saved.
DPI = 150
#: The fine-trained and the scalar surrogates, the quantities, the judged sets and the populations,
#: as judge.py takes them; what each surrogate and quantity is, as table.py names them.
SURROGATES, SCALAR = judge.FINE_TRAINED, judge.SCALAR
QUANTITIES, SETS, POPULATIONS = judge.QUANTITIES, judge.JUDGED, judge.POPULATIONS
NAMES, WORDS = dict(table.SURROGATES), dict(table.QUANTITIES)
#: Each surrogate's colour in every figure.
COLOURS = {"S0": "tab:blue", "S1": "tab:orange", "S2": "tab:green"}
#: Question 3's failing predictions and the others, in the colours figure 3 draws them in.
FAILING, PASSING = "tab:red", "0.55"

Json = Mapping[str, Any]


@dataclass(frozen=True)
class Errors:
    """Question 2 on a coarse-trained fit and a quantity: on each test case with a φ_ext, in the
    manifest's order, the fit's error e_S = S − φ_ext and the coarse grid's e_C = φ3 − φ_ext, and
    whether the case is flagged; ``left_out`` counts the test cases without a φ_ext."""

    surrogate: str
    quantity: str
    e_s: Array
    e_c: Array
    flagged: Mask
    left_out: int


def question2_cases(inputs: judge.Inputs) -> list[Errors]:
    """Question 2's errors on each test case, for S0 and S1 trained on the coarse grid's values,
    in lift and in drag."""
    test = inputs.populations["test"]["all"]
    flagged = ~inputs.populations["test"]["unflagged"][test]
    out: list[Errors] = []
    for surrogate in SCALAR:
        found = inputs.predictions(surrogate, "coarse", 500)
        if found is None:
            raise ValueError(f"no predictions of {surrogate} trained on the coarse grid")
        for quantity in QUANTITIES:
            ext = inputs.ext(quantity)[test]
            taken = np.isfinite(ext)
            e_s = (found[quantity][test] - ext)[taken]
            e_c = (inputs.label(quantity, "coarse")[test] - ext)[taken]
            left_out = int(np.count_nonzero(~taken))
            out.append(Errors(surrogate, quantity, e_s, e_c, flagged[taken], left_out))
    return out


@dataclass(frozen=True)
class Scored:
    """Question 3 on a fine-trained surrogate, a quantity and a judged set: on each of the set's
    cases, in the manifest's order, the gate's score g, |E| over the engineering tolerance, whether
    the prediction fails (|E| beyond the tolerance) and whether the gate flags it (g above 1), and
    whether the case is flagged."""

    surrogate: str
    quantity: str
    set: str
    g: Array
    over: Array
    fails: Mask
    gated: Mask
    flagged: Mask


def question3_cases(inputs: judge.Inputs) -> list[Scored]:
    """Question 3's score and error on each case of each judged set, for each fine-trained
    surrogate and quantity, the gate the one set on the validation cases (``judge.Inputs.gate``)."""
    out: list[Scored] = []
    for surrogate in SURROGATES:
        found = inputs.predictions(surrogate, "fine", 500)
        if found is None:
            raise ValueError(f"no predictions of {surrogate} trained on the fine grid")
        for quantity in QUANTITIES:
            _, gate = inputs.gate(surrogate, quantity)
            if gate is None:
                raise ValueError(f"{surrogate} has no gate on {quantity} to draw")
            fine = inputs.label(quantity, "fine")
            for set_ in SETS:
                m = inputs.populations[set_]["all"]
                predicted, phi1 = found[quantity][m], fine[m]
                sigma, distance = found[f"{quantity}_sigma"][m], inputs.distance[m]
                tolerance = LIFT_TOLERANCE if quantity == "Cl" else DRAG_TOLERANCE * np.abs(phi1)
                out.append(
                    Scored(
                        surrogate=surrogate,
                        quantity=quantity,
                        set=set_,
                        g=gate.score(sigma, distance),
                        over=np.abs(predicted - phi1) / tolerance,
                        fails=fails(predicted, phi1, quantity),
                        gated=gate.flags(sigma, distance),
                        flagged=~inputs.populations[set_]["unflagged"][m],
                    )
                )
    return out


def median_of(results: Json, surrogate: str, quantity: str, set_: str, population: str) -> Json:
    """Question 1's median of |E|/U with its interval, refused without one."""
    found = results["question1"][surrogate][quantity][set_][population]["ratio_median"]
    if None in (found["value"], found["low"], found["high"]):
        raise ValueError(f"question1/{surrogate}/{quantity}/{set_}/{population}: no median")
    return found


def figure1(results: Json) -> Figure:
    """Question 1: the median of |E|/U with its 95% interval for each surrogate, quantity and
    judged set, over the set's cases with a U (filled) and over its unflagged ones (hollow), on a
    log axis against the line at 1, with the cases each takes beside its row and each set's own
    beside its name."""
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig = Figure(figsize=(13.0, 8.0), dpi=DPI, layout="constrained")
    axes: list[Axes] = list(fig.subplots(1, 2, sharey=True))
    # A row for each set and surrogate, the sets from the top, a gap between them.
    rows = {
        (set_, surrogate): -(k * (len(SURROGATES) + 1.0) + j)
        for k, set_ in enumerate(SETS)
        for j, surrogate in enumerate(SURROGATES)
    }
    shift = {"all": 0.18, "unflagged": -0.18}
    ends = [
        median_of(results, s, q, set_, p)[end]
        for s in SURROGATES
        for q in QUANTITIES
        for set_ in SETS
        for p in POPULATIONS
        for end in ("low", "high")
    ]
    if min(ends) <= 0.0:
        raise ValueError("question 1: a median or an end of zero cannot be drawn on a log axis")
    low, high = min(ends) / 1.6, max(ends) * 1.6
    for ax, quantity in zip(axes, QUANTITIES, strict=True):
        ax.axvspan(1.0, high, color=FAILING, alpha=0.07, linewidth=0)
        ax.axvline(1.0, color="black", linestyle="--", linewidth=1.0)
        for (set_, surrogate), y in rows.items():
            colour = COLOURS[surrogate]
            for population in POPULATIONS:
                found = median_of(results, surrogate, quantity, set_, population)
                value = found["value"]
                ax.errorbar(
                    [value],
                    [y + shift[population]],
                    xerr=[[value - found["low"]], [found["high"] - value]],
                    fmt="o",
                    color=colour,
                    markerfacecolor=colour if population == "all" else "white",
                    markersize=6,
                    elinewidth=1.4 if population == "all" else 0.9,
                    capsize=2.5,
                )
        for k in range(1, len(SETS)):
            ax.axhline(-(k * (len(SURROGATES) + 1.0) - 1.0), color="0.85", linewidth=0.8)
        ax.set_xscale("log")
        ax.set_xlim(low, high)
        ax.set_title(f"{WORDS[quantity].capitalize()} ({quantity})")
        ax.set_xlabel("median |E|/U, with its 95% interval (log scale)")
        # Beside each row, the cases its two medians take: those with a U.
        taken = [
            ", ".join(
                str(median_of(results, surrogate, quantity, set_, p)["cases"]) for p in POPULATIONS
            )
            for set_, surrogate in rows
        ]
        right = ax.secondary_yaxis("right")
        right.set_ticks(list(rows.values()), taken)
        right.tick_params(length=0, labelsize=8)
        right.set_ylabel("cases with a U: all, unflagged", fontsize=9)
    left = axes[0]
    left.set_yticks(list(rows.values()), [surrogate for _, surrogate in rows], minor=True)
    centres = [rows[(set_, SURROGATES[1])] for set_ in SETS]
    sizes = {
        set_: [
            results["question1"][SURROGATES[0]][QUANTITIES[0]][set_][p]["cases"]
            for p in POPULATIONS
        ]
        for set_ in SETS
    }
    left.set_yticks(
        centres,
        [f"{set_} set\n{sizes[set_][0]} cases,\n{sizes[set_][1]} unflagged" for set_ in SETS],
    )
    left.tick_params(axis="y", which="major", length=0, pad=34)
    left.tick_params(axis="y", which="minor", length=3)
    left.yaxis.remove_overlapping_locs = False  # S1's row shares its place with its set's name
    left.set_ylim(min(rows.values()) - 0.8, max(rows.values()) + 0.8)
    handles = [
        *(
            Line2D([], [], color=COLOURS[s], marker="o", linestyle="", label=f"{s}, {NAMES[s]}")
            for s in SURROGATES
        ),
        Line2D(
            [], [], color="black", marker="o", linestyle="", label="over a set's cases with a U"
        ),
        Line2D(
            [],
            [],
            color="black",
            marker="o",
            markerfacecolor="white",
            linestyle="",
            label="over its unflagged cases",
        ),
        Line2D([], [], color="black", linestyle="--", label="|E|/U = 1"),
        Patch(color=FAILING, alpha=0.07, label="the error bigger than the CFD's"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False)
    fig.suptitle(
        "Question 1: is the surrogate's error bigger than the CFD's? On each judged set, the"
        " median of |E|/U,\nE the prediction less the fine grid's value and U the case's"
        " numerical error bar"
    )
    return fig


def figure2(cases: list[Errors], results: Json) -> Figure:
    """Question 2: on each test case with a φ_ext, the coarse-trained fit's error e_S against the
    coarse grid's e_C, with the bias and the scatter of each, and the answer and the hypothesis
    with those over the unflagged cases beside them, from ``results.json``; a flagged case
    hollow."""
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=(12.0, 14.0), dpi=DPI, layout="constrained")
    panels: list[Axes] = list(fig.subplots(2, 2).flat)
    for ax, c in zip(panels, cases, strict=True):
        found = results["question2"][c.surrogate][c.quantity]["coarse"]["test"]["all"]
        colour, flagged = COLOURS[c.surrogate], c.flagged
        ax.scatter(c.e_c[~flagged], c.e_s[~flagged], s=16, color=colour, linewidths=0)
        ax.scatter(c.e_c[flagged], c.e_s[flagged], s=16, facecolors="none", edgecolors=colour)
        values = np.concatenate([c.e_s, c.e_c])
        reach = float(values.max() - values.min())
        low, high = float(values.min()) - 0.06 * reach, float(values.max()) + 0.06 * reach
        ax.plot([low, high], [low, high], color="0.35", linestyle="--", linewidth=1.0)
        bias = (found["mean_grid"]["value"], found["mean_surrogate"]["value"])
        ax.errorbar(
            [bias[0]],
            [bias[1]],
            xerr=[found["sd_grid"]],
            yerr=[found["sd_surrogate"]],
            fmt="s",
            color="black",
            markersize=6,
            elinewidth=1.6,
            capsize=4,
        )
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
        ax.set_aspect("equal")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MaxNLocator(nbins=5))
        ax.ticklabel_format(axis="both", style="plain")
        ax.set_title(f"{c.surrogate}, {NAMES[c.surrogate]}: {WORDS[c.quantity]} ({c.quantity})")
        ax.set_xlabel(f"e_C = φ3 − φ_ext, the coarse grid's error in {c.quantity}")
        ax.set_ylabel(f"e_S = S − φ_ext, the surrogate's error in {c.quantity}")
        # Beside the data, below the axis's label, where no case is drawn.
        ax.annotate(
            "\n".join(errors_lines(results, c.surrogate, c.quantity)),
            xy=(0.0, 0.0),
            xycoords=("axes fraction", ax.xaxis.label),
            xytext=(0.0, -8.0),
            textcoords="offset points",
            va="top",
            ha="left",
            fontsize=9,
            linespacing=1.4,
        )
    handles = [
        Line2D([], [], color="0.4", marker="o", linestyle="", label="a test case"),
        Line2D(
            [],
            [],
            color="0.4",
            marker="o",
            markerfacecolor="white",
            linestyle="",
            label="a test case the dataset flags",
        ),
        Line2D([], [], color="0.35", linestyle="--", label="e_S = e_C"),
        Line2D(
            [],
            [],
            color="black",
            marker="s",
            linestyle="-",
            label="the mean of each (bias) ± its SD (scatter), over all the cases",
        ),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle(
        "Question 2: can it beat the CFD it learned from? S0 and S1 trained on the coarse grid's"
        " values,\nagainst the coarse grid's own values, both measured to φ_ext on each test case"
    )
    return fig


def errors_lines(results: Json, surrogate: str, quantity: str) -> list[str]:
    """A panel's lines: question 2's numbers, answer and hypothesis over the test cases with a
    φ_ext, and the answer and the hypothesis over the unflagged ones beside them, from
    results.json."""
    test = results["question2"][surrogate][quantity]["coarse"]["test"]
    found, unflagged, closer = test["all"], test["unflagged"], test["all"]["closer"]
    cases_ = f"{found['cases']} test cases" + (
        f" ({found['left_out']} without φ_ext left out)" if found["left_out"] else ""
    )
    return [
        cases_,
        f"e_S: mean {table.number(found['mean_surrogate']['value'])},"
        f" SD {table.number(found['sd_surrogate'])}",
        f"e_C: mean {table.number(found['mean_grid']['value'])},"
        f" SD {table.number(found['sd_grid'])}",
        f"the surrogate closer on {closer['count']} of {closer['cases']}",
        f"mean |e_S| − mean |e_C|: {table.interval(found['mean_abs_difference'])}",
        f"answer: {found['answer'] or 'none'}",
        f"SD of e_S − SD of e_C: {table.interval(found['sd_difference'])}",
        f"mean e_S − mean e_C: {table.interval(found['mean_difference'])}",
        f"hypothesis: {found['hypothesis'] or 'none'}",
        f"unflagged ({unflagged['cases']}): {unflagged['answer'] or 'none'};"
        f" hypothesis {unflagged['hypothesis'] or 'none'}",
    ]


def said(found: Json) -> str:
    """Question 3's answer on a set, or why it has none (``table.none_because``)."""
    return found["answer"] or "no answer, " + "; ".join(table.none_because(found))


def scored_title(results: Json, surrogate: str, quantity: str, set_: str) -> list[str]:
    """A panel's lines: question 3's numbers and answer over all of a set's cases, and the answer
    over its unflagged ones beside it, from results.json."""
    found = results["question3"][surrogate][quantity][set_]
    every, unflagged = found["all"], found["unflagged"]
    gate = every["gate"]
    rates = [
        f"{called} {share['count']} of {share['cases']}"
        for called, share in (("caught", gate["catch"]), ("false alarms", gate["false_alarm"]))
        if share is not None
    ]
    lines = [f"{every['failing']} of {every['cases']} fail", "; ".join(rates)]
    if every["answer"] is not None:
        lines.append(f"AUROC of g {table.interval(gate['auroc'], 0.5)}")
    return [*lines, said(every), f"unflagged ({unflagged['cases']}): {said(unflagged)}"]


def figure3(cases: list[Scored], results: Json) -> Figure:
    """Question 3: on each case of each judged set, the gate's score g against |E| over the
    tolerance for each fine-trained surrogate and quantity, the lines at 1, the failing
    predictions in red and a flagged case hollow, with each set's numbers from results.json."""
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    rows = [(s, q) for s in SURROGATES for q in QUANTITIES]
    fig = Figure(figsize=(13.0, 19.0), dpi=DPI, layout="constrained")
    grid = fig.subplots(len(rows), len(SETS), sharex=True, sharey=True)
    by = {(c.surrogate, c.quantity, c.set): c for c in cases}
    g = np.concatenate([c.g for c in cases])
    over = np.concatenate([c.over for c in cases])
    if (g <= 0.0).any() or (over <= 0.0).any():
        raise ValueError("question 3: a g or an |E| of zero cannot be drawn on a log axis")
    for i, (surrogate, quantity) in enumerate(rows):
        for j, set_ in enumerate(SETS):
            ax: Axes = grid[i, j]
            c = by[(surrogate, quantity, set_)]
            for failing, colour in ((False, PASSING), (True, FAILING)):
                for flagged in (False, True):
                    pick = (c.fails == failing) & (c.flagged == flagged)
                    ax.scatter(
                        c.g[pick],
                        c.over[pick],
                        s=11,
                        facecolors="none" if flagged else colour,
                        edgecolors=colour,
                        linewidths=0.7,
                    )
            ax.axvline(1.0, color="black", linestyle="--", linewidth=0.8)
            ax.axhline(1.0, color="black", linestyle=":", linewidth=0.9)
            head = [f"{set_} set"] if i == 0 else []
            lines = scored_title(results, surrogate, quantity, set_)
            ax.set_title("\n".join([*head, *lines]), fontsize=8)
            if j == 0:
                ax.set_ylabel(f"{surrogate}, {WORDS[quantity]}: |E| / tolerance", fontsize=9)
            if i == len(rows) - 1:
                ax.set_xlabel("g = max(σ/σ_95, d/d_95)", fontsize=9)
            ax.tick_params(labelsize=8)
    first: Axes = grid[0, 0]
    first.set_xscale("log")
    first.set_yscale("log")
    first.set_xlim(float(g.min()) / 1.5, float(g.max()) * 1.5)
    first.set_ylim(float(over.min()) / 2.0, float(over.max()) * 2.0)
    handles = [
        Line2D([], [], color=FAILING, marker="o", linestyle="", label="a failing prediction"),
        Line2D([], [], color=PASSING, marker="o", linestyle="", label="one that does not fail"),
        Line2D(
            [],
            [],
            color="black",
            marker="o",
            markerfacecolor="white",
            linestyle="",
            label="hollow: a case the dataset flags",
        ),
        Line2D([], [], color="black", linestyle="--", label="g = 1: the gate flags beyond it"),
        Line2D([], [], color="black", linestyle=":", label="|E| = the tolerance"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle(
        "Question 3: does it know when it is wrong? On each case of each judged set, the gate's"
        " score g against |E| over\nthe tolerance (0.01 in lift, 2% of the fine grid's value in"
        " drag); the numbers over all of the set's cases, the answer over the unflagged ones too"
    )
    return fig


class Surface(NamedTuple):
    """A candidate's section as ``rerun/surfaces.csv`` holds it, face by face in the section's
    order: each face's centre, and Cp there from the CFD and from S2."""

    x: Array
    y: Array
    cfd: Array
    s2: Array


def read_surfaces(path: Path) -> dict[str, Surface]:
    """Each candidate's surface from ``rerun/surfaces.csv``, by its name."""
    columns: dict[str, dict[str, list[float]]] = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            found = columns.setdefault(row["name"], {"x": [], "y": [], "cfd": [], "s2": []})
            for key, column in (("x", "x"), ("y", "y"), ("cfd", "Cp_CFD"), ("s2", "Cp_S2")):
                found[key].append(float(row[column]))
    return {name: Surface(**{k: np.array(v) for k, v in c.items()}) for name, c in columns.items()}


def candidate_title(row: list[str]) -> str:
    """A candidate's panel title from its row as ``table.candidate_rows`` writes it: its name, its
    finder's predicted L/D and its band, and its verified L/D and whether it survives, with
    "flagged" where its re-run is flagged (the row's "yes")."""
    name, ratio, band, verified, flagged, said = row[0], row[4], row[5], row[10], row[11], row[12]
    flag = ", flagged" if flagged == "yes" else ""
    return "\n".join(
        [name, f"predicted L/D {ratio}", f"band {band}", f"verified L/D {verified}{flag}: {said}"]
    )


def figure4(results: Json, surfaces: Mapping[str, Surface]) -> Figure:
    """Question 4: each candidate's Cp around its section from the CFD and from S2, a row a search
    and a column a seed, with its section's shape below it and its numbers above, as
    ``results.md`` writes them."""
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    found = results["question4"]
    rows = table.candidate_rows(found, True)
    fig = Figure(figsize=(13.0, 18.0), dpi=DPI, layout="constrained")
    grid = fig.add_gridspec(2 * len(SEARCHES), len(SEEDS), height_ratios=[3.0, 1.1] * len(SEARCHES))
    cfd_colour, s2_colour = "black", COLOURS["S2"]
    for candidate, row in zip(found["candidates"], rows, strict=True):
        i = SEARCHES.index((candidate["surrogate"], candidate["search"]))
        j = SEEDS.index(candidate["seed"])
        surface = surfaces[candidate["name"]]
        ax: Axes = fig.add_subplot(grid[2 * i, j])
        shape: Axes = fig.add_subplot(grid[2 * i + 1, j], sharex=ax)
        ax.plot(surface.x, surface.cfd, color=cfd_colour, linewidth=1.1)
        ax.plot(surface.x, surface.s2, color=s2_colour, linestyle="--", linewidth=1.1)
        ax.invert_yaxis()  # suction up, as Cp is drawn
        ax.axhline(0.0, color="0.75", linewidth=0.6)
        ax.set_title(candidate_title(row), fontsize=8)
        ax.tick_params(labelsize=8, labelbottom=False)
        if j == 0:
            ax.set_ylabel("Cp", fontsize=9)
        shape.fill(surface.x, surface.y, color="0.82", edgecolor="0.3", linewidth=0.8)
        shape.set_aspect("equal", adjustable="datalim")  # each box as wide as its panel
        shape.set_xlim(-0.04, 1.04)
        shape.set_yticks([])
        shape.tick_params(labelsize=8)
        if i == len(SEARCHES) - 1:
            shape.set_xlabel("x / c", fontsize=9)
    handles = [
        Line2D([], [], color=cfd_colour, label="Cp from the re-run in CFD (its fine grid)"),
        Line2D([], [], color=s2_colour, linestyle="--", label="Cp from S2 (its members' mean)"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle(
        "Question 4: does its optimum survive a re-run in CFD? Each candidate, a row a search and"
        " a column a seed:\nCp around its section from the CFD and from S2, with its finder's"
        " predicted L/D, its band and its verified L/D"
    )
    return fig


def save(fig: Figure, path: Path) -> None:
    """``fig`` as a PNG at ``path``, drawn once into memory and written whole."""
    drawn = io.BytesIO()
    fig.savefig(drawn, format="png", dpi=DPI, metadata={"Software": "foam-surrogate"})
    path.write_bytes(drawn.getvalue())


def main() -> None:
    results = json.loads((HERE / "results.json").read_text())
    inputs = judge.Inputs(ROOT)
    made = {
        "question1": figure1(results),
        "question2": figure2(question2_cases(inputs), results),
        "question3": figure3(question3_cases(inputs), results),
        "question4": figure4(results, read_surfaces(SURFACES)),
    }
    for name, fig in made.items():
        save(fig, FIGURES[name])
        print(f"wrote {FIGURES[name]}")


if __name__ == "__main__":
    main()
