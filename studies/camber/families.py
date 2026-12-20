"""Both models' errors, case by case, on the dataset's judged sets and on the camber study's lines.

    uv run --group plots python studies/camber/families.py

writes ``families.png`` beside this file, the top README's figure under "Camber lines it was not
trained on". Two panels, lift above and drag below. For each of the dataset's four judged sets
(``SETS``) and the study's four mean lines, each case's |E| = |S − φ1| by the committed S0 and by
S0-thin, side by side on a log scale (in Cl for lift, in per cent of φ1 for drag), each model's
median a bar; the set's median U, the CFD's error bar, a dashed segment; the engineering tolerance
a line, with the region past it shaded; and above each set, outside the panel so that no point lies
under them, the numbers of each model's cases within the tolerance (``scalar.fails``), S0's above
S0-thin's. The sets stand under two headings: the 4-digit sections, the family both models were
trained on, and the 5-digit camber lines, where no training case lies. The four judged sets are
marked (†) as seen before the camber study's rule: the probe that chose S0-thin's inputs had judged
them, and chose those inputs knowing the 230xx set's errors.

S0's points are its committed predictions: of the judged cases, ``S0-fine-500.csv`` in
``studies/surrogates/predictions/``, refused unless its SHA-256 is the one ``predictions.json``
names there; of the lines' cases, ``predictions.csv`` as ``answer.Inputs`` reads and checks it,
with the run's manifest. S0-thin's of the lines' cases are the same file's. Its predictions of the
judged cases are ``judged.csv`` (``predict_judged.py``), made after the study's answer and judged
by no rule, as the figure's footnote says. The judged cases' fine values and U are the dataset
manifest's, read as ``judge.py`` reads them. The numbers written in the figure are counted from
the values it draws. Needs matplotlib (the plots group).

Usage: uv run --group plots python studies/camber/families.py
"""

# matplotlib annotates the keyword arguments of some of its functions only in part, which a
# strict type check reports at every call.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import csv
import hashlib
import importlib.util
import io
import json
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from foam_surrogate.judge import Array
from foam_surrogate.scalar import DRAG_TOLERANCE, LIFT_TOLERANCE, fails

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
#: The figure, written beside this file.
FIGURE = HERE / "families.png"
#: The figure's resolution, at which it is drawn and saved.
DPI = 150
#: The dataset's judged sets, in the order they stand, and the study's lines after them.
SETS = ("test", "thick", "high-alpha", "230xx")
LINES = ("210", "220", "240", "250")
MODELS = ("S0", "S0-thin")
QUANTITIES = ("Cl", "Cd")
#: The committed S0's predictions of the judged cases, and their record.
PREDICTIONS = ROOT / "studies" / "surrogates" / "predictions"
#: Each model's colour and marker, and its name in the legend.
STYLE = {"S0": ("tab:blue", "o"), "S0-thin": ("tab:purple", "s")}
LEGEND = {
    "S0": "S0, as committed (m and p)",
    "S0-thin": "S0-thin (the zero-lift angle and the moment)",
}
#: Each set's place along the axis: the 4-digit sets, a gap, then the 5-digit ones.
PLACES = {"test": 0.0, "thick": 1.0, "high-alpha": 2.0, "230xx": 3.6} | {
    f"{line}xx": 4.6 + k for k, line in enumerate(LINES)
}
#: Each panel's quantity, its axis label and its limits on the axis.
PANELS = (
    ("Cl", "|E| in lift, Cl (log scale)", (1e-6, 0.6)),
    ("Cd", "|E| in drag, % of the CFD's value (log scale)", (1e-4, 60.0)),
)
FOOTNOTE = (
    "Above each set: each model's cases within the engineering tolerance, S0's above and S0-thin's"
    " below. Errors below an axis lie at its floor.\n"
    "S0: its committed predictions. S0-thin: on the camber study's four lines, its committed"
    " predictions, judged by that study's rule; on the\n"
    "dataset's four judged sets, those of predict_judged.py, made after that study's answer and"
    " judged by no rule. † Seen before the camber\n"
    "study's rule: the probe that chose S0-thin's inputs had judged these four sets, and chose"
    " those inputs knowing the 230xx set's errors."
)


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@cache
def answer() -> Any:
    """``answer.py``: the run's manifest and both models' predictions as it reads and checks them,
    and (``reader``) how ``judge.py`` reads a manifest's cells and a case's U."""
    return load("camber_answer", HERE / "answer.py")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def rows_of(data: bytes) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(data.decode())))


class Group(NamedTuple):
    """One set's or line's cases: its key and label, each quantity's fine values and U, and each
    model's predictions of each quantity."""

    key: str
    label: str
    fine: dict[str, Array]
    u: dict[str, Array]
    predicted: dict[str, dict[str, Array]]


def finite(values: Array, where: str) -> Array:
    if not np.isfinite(values).all():
        raise ValueError(f"{where}: a value that is not finite")
    return values


def judged_groups() -> list[Group]:
    """The dataset's judged sets, each case's fine values and U from the manifest, S0's
    predictions from its committed file and S0-thin's from ``judged.csv``, each refused unless it
    holds the judged cases (``judged.csv`` in the manifest's order)."""
    reader = answer().reader()
    manifest = reader.read_csv(ROOT / "studies" / "dataset" / "manifest.csv", reader.MANIFEST)
    rows = [row for row in manifest if row["set"] in SETS]
    data = (PREDICTIONS / "S0-fine-500.csv").read_bytes()
    record = json.loads((PREDICTIONS / "predictions.json").read_text())
    if sha256(data) != record["files"]["S0-fine-500.csv"]:
        raise ValueError("S0-fine-500.csv: not the file predictions.json names")
    s0 = {row["name"]: row for row in rows_of(data)}
    thin = rows_of((HERE / "judged.csv").read_bytes())
    if [row["name"] for row in thin] != [row["name"] for row in rows]:
        raise ValueError("judged.csv: not the judged cases in the manifest's order")
    missing = [row["name"] for row in rows if row["name"] not in s0]
    if missing:
        raise ValueError(f"S0-fine-500.csv: no prediction of {', '.join(missing)}")
    labels = {
        "test": "test ({})†\nin range",
        "thick": "thick ({})†\nt past range",
        "high-alpha": "high-α ({})†\nα past range",
        "230xx": "230 ({})†",
    }
    out: list[Group] = []
    for key in SETS:
        index = [k for k, row in enumerate(rows) if row["set"] == key]
        cases = [rows[k] for k in index]
        fine = {
            "Cl": reader.column(cases, "Cl_fine"),
            "Cd": reader.column(cases, "Cd_fine", low=0.0, above=True),
        }
        predicted = {
            "S0": {
                q: finite(np.array([float(s0[row["name"]][q]) for row in cases]), "S0-fine-500.csv")
                for q in QUANTITIES
            },
            "S0-thin": {
                q: finite(np.array([float(thin[k][f"S0-thin_{q}"]) for k in index]), "judged.csv")
                for q in QUANTITIES
            },
        }
        u = {q: reader.error_bar(cases, q) for q in QUANTITIES}
        out.append(Group(key, labels[key].format(len(cases)), fine, u, predicted))
    return out


def line_groups() -> list[Group]:
    """The study's four lines: their solved cases' fine values, U and both models' predictions,
    as ``answer.Inputs`` reads and checks them."""
    inputs = answer().Inputs(ROOT)
    masks = inputs.masks()
    fine = {"Cl": inputs.values("Cl_fine"), "Cd": inputs.values("Cd_fine", low=0.0, above=True)}
    u = {q: inputs.error_bar(q) for q in QUANTITIES}
    predicted = {m: {q: inputs.prediction(m, q) for q in QUANTITIES} for m in MODELS}
    out: list[Group] = []
    for line in LINES:
        mask = masks[line]
        out.append(
            Group(
                f"{line}xx",
                f"{line} ({int(mask.sum())})",
                {q: fine[q][mask] for q in QUANTITIES},
                {q: u[q][mask] for q in QUANTITIES},
                {m: {q: predicted[m][q][mask] for q in QUANTITIES} for m in MODELS},
            )
        )
    return out


def shown(group: Group, model: str, quantity: str) -> Array:
    """A model's |E| on a group's cases as the figure draws it: in Cl for lift, in per cent of φ1
    for drag."""
    error = np.abs(group.predicted[model][quantity] - group.fine[quantity])
    return 100.0 * error / np.abs(group.fine[quantity]) if quantity == "Cd" else error


def u_level(group: Group, quantity: str) -> float:
    """The group's median U over its cases with one, in the units ``shown`` draws."""
    u, fine = group.u[quantity], group.fine[quantity]
    with_u = np.isfinite(u)
    level = 100.0 * u[with_u] / np.abs(fine[with_u]) if quantity == "Cd" else u[with_u]
    return float(np.median(level))


def within(group: Group, model: str, quantity: str) -> int:
    """How many of a group's cases a model predicts within the engineering tolerance."""
    return int((~fails(group.predicted[model][quantity], group.fine[quantity], quantity)).sum())


def figure(groups: list[Group]) -> Figure:
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.transforms import blended_transform_factory

    if [group.key for group in groups] != list(PLACES):
        raise ValueError(f"not the sets and lines in their order: {[g.key for g in groups]}")
    rng = np.random.default_rng(2026)  # the points' spread along each strip, the same each draw
    fig = Figure(figsize=(12.5, 10.2), dpi=DPI)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.845, bottom=0.2, hspace=0.3)
    axes: list[Axes] = [fig.add_subplot(2, 1, 1)]
    axes.append(fig.add_subplot(2, 1, 2, sharex=axes[0]))
    for ax, (quantity, label, (low, high)) in zip(axes, PANELS, strict=True):
        tolerance = 100.0 * DRAG_TOLERANCE if quantity == "Cd" else LIFT_TOLERANCE
        ax.set_yscale("log")
        ax.set_ylim(low, high)
        ax.axhspan(tolerance, high, color="tab:red", alpha=0.07, linewidth=0.0, zorder=0)
        ax.axhline(tolerance, color="tab:red", linewidth=1.1, zorder=1)
        ax.axvline(3.3, color="0.55", linewidth=0.8, linestyle=":", zorder=1)
        top = blended_transform_factory(ax.transData, ax.transAxes)
        for group in groups:
            x = PLACES[group.key]
            ax.hlines(
                u_level(group, quantity),
                x - 0.42,
                x + 0.42,
                color="0.25",
                linewidth=1.3,
                linestyle=(0, (4, 2)),
                zorder=3,
            )
            for model, dx, at in (("S0", -0.19, 1.075), ("S0-thin", 0.19, 1.015)):
                colour, marker = STYLE[model]
                values = shown(group, model, quantity)
                if (values > high).any():
                    raise ValueError(f"{group.key}: an error of {model}'s above the axis")
                values = np.maximum(values, low * 1.05)
                spread = rng.uniform(-0.085, 0.085, values.size)
                ax.scatter(
                    x + dx + spread,
                    values,
                    s=9 if values.size > 60 else 16,
                    marker=marker,
                    facecolors=colour,
                    edgecolors="none",
                    alpha=0.6,
                    zorder=2,
                )
                ax.hlines(
                    np.median(values),
                    x + dx - 0.15,
                    x + dx + 0.15,
                    color="black",
                    linewidth=2.0,
                    zorder=4,
                )
                count = f"{within(group, model, quantity)}/{values.size}"
                ax.text(
                    x,
                    at,
                    count,
                    transform=top,
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color=colour,
                    fontweight="bold",
                )
        ax.set_ylabel(label, fontsize=9.5)
        ax.tick_params(axis="y", labelsize=8.5)
    axes[0].tick_params(axis="x", labelbottom=False)
    axes[1].set_xticks(list(PLACES.values()), [group.label for group in groups], fontsize=9)
    axes[1].set_xlim(-0.55, max(PLACES.values()) + 0.55)
    heads = blended_transform_factory(axes[0].transData, axes[0].transAxes)
    for x, text in (
        (1.0, "4-digit sections: the family both were trained on"),
        (5.1, "5-digit camber lines: no training case"),
    ):
        axes[0].text(
            x,
            1.16,
            text,
            transform=heads,
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
        )
    fig.suptitle(
        "S0 and S0-thin, case by case: the error in lift and in drag against the CFD's fine grid",
        fontsize=13,
        y=0.975,
    )
    handles = [
        *(
            Line2D([], [], color=colour, marker=marker, linestyle="none", label=LEGEND[model])
            for model, (colour, marker) in STYLE.items()
        ),
        Line2D([], [], color="black", linewidth=2.0, label="each model's median"),
        Line2D(
            [],
            [],
            color="0.25",
            linewidth=1.3,
            linestyle=(0, (4, 2)),
            label="the CFD's error bar U (the set's median)",
        ),
        Line2D(
            [],
            [],
            color="tab:red",
            linewidth=1.1,
            label=f"the engineering tolerance: {LIFT_TOLERANCE:g} in lift,"
            f" {100.0 * DRAG_TOLERANCE:g}% of the CFD's value in drag",
        ),
        Patch(facecolor="tab:red", alpha=0.15, edgecolor="tab:red", label="outside it"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        fontsize=8.8,
        frameon=False,
        bbox_to_anchor=(0.5, 0.082),
    )
    fig.text(
        0.075, 0.008, FOOTNOTE, fontsize=8, va="bottom", ha="left", color="0.25", linespacing=1.35
    )
    return fig


def save(fig: Figure, path: Path) -> None:
    """``fig`` as a PNG at ``path``, drawn once into memory and written whole."""
    drawn = io.BytesIO()
    fig.savefig(drawn, format="png", dpi=DPI, metadata={"Software": "foam-surrogate"})
    path.write_bytes(drawn.getvalue())


def main() -> None:
    save(figure([*judged_groups(), *line_groups()]), FIGURE)
    print(f"wrote {FIGURE}")


if __name__ == "__main__":
    main()
