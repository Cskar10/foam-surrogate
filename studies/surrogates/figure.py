"""The field figure: the CFD against S2's prediction on one test case, the case chosen by a rule
fixed before any judged case was predicted (prereg.md, its entry of 8 December): the test cases
ordered by S2's error in the pressure in the box (``box_p`` in ``S2-fine-500-fields.csv``), ties
in the manifest's order, and the lower of the two middle ones taken, the median case of the 150.

    uv run --extra ml --group plots python studies/surrogates/figure.py

Reads ``predictions/S2-fine-500-fields.csv`` and ``predictions/predictions.json``, refused unless
``predictions/fields.json`` names the first by its SHA-256 and was made from the second, and the
first has a row for each test case in the record's order; S2's kept prediction of the case
(``build/s2/predicted/<case>.npz``, refused unless its SHA-256 is the record's); and the case's
fine level of record at S2's points (``predict.cfd``), which ``predict.py fields`` has read. It
writes
``s2-fields.png`` beside this file: the pressure coefficient Cp = 2p (unit freestream speed,
freestream pressure 0) around the section from the CFD, from S2 (the members' mean) and their
difference, and Cp along the section from the CFD, S2 and each of its five members.
"""

# matplotlib annotates the keyword arguments of some of its functions only in part, which a
# strict type check reports at every call.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any, NamedTuple, cast

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import predict  # noqa: E402  the judged predictions' script, beside this file
from matplotlib.path import Path as Outline  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from matplotlib.tri import Triangulation  # noqa: E402

from foam_surrogate import s2  # noqa: E402

Array = s2.Array

HERE = Path(__file__).resolve().parent
OUT = HERE / "s2-fields.png"
#: The figure's resolution, at which it is drawn and saved.
DPI = 150
#: The field the case is chosen by, and the window the fields are drawn in (chords).
FIELD = "box_p"
WINDOW = ((-0.3, 1.3), (-0.4, 0.4))


def chosen(rows: list[dict[str, str]], field: str = FIELD) -> int:
    """The index in ``rows`` (the test cases' field errors, in the manifest's order) of the case
    the figure shows: ordered by its error in ``field``, ties in the rows' order, the lower of the
    two middle cases, or the middle one of an odd count."""
    if not rows:
        raise ValueError("no test case's field errors")
    order = sorted(range(len(rows)), key=lambda k: (float(rows[k][field]), k))
    return order[(len(rows) - 1) // 2]


class Shown(NamedTuple):
    """What the figure draws: Cp at the box cells (CFD and S2) and at the section's faces (CFD,
    S2 and each member), with the points' positions."""

    title: str
    cells: Array
    cfd: Array
    s2: Array
    faces: Array
    cfd_faces: Array
    s2_faces: Array
    members: Array


def draw(shown: Shown, path: Path) -> None:
    (x0, x1), (y0, y1) = WINDOW
    x, y = shown.cells[:, 0], shown.cells[:, 1]
    near = (x > x0 - 0.1) & (x < x1 + 0.1) & (y > y0 - 0.1) & (y < y1 + 0.1)
    tri = Triangulation(x[near], y[near])
    middle = np.column_stack(
        [x[near][tri.triangles].mean(axis=1), y[near][tri.triangles].mean(axis=1)]
    )
    outline = Outline(shown.faces, closed=True)
    tri.set_mask(outline.contains_points(middle))
    cfd, s2_cp = shown.cfd[near], shown.s2[near]
    bounds = np.percentile(cfd, [1.0, 99.0])
    levels = np.linspace(float(bounds[0]), float(bounds[1]), 41)
    difference = s2_cp - cfd
    reach = float(np.percentile(np.abs(difference), 99.0)) or 1e-12
    fig = plt.figure(figsize=(13.0, 7.0), dpi=DPI, constrained_layout=True)
    grid = fig.add_gridspec(2, 3, height_ratios=(1.0, 1.25))  # the fields' panels are wide
    panels = (
        (cfd, "CFD, fine grid", levels, "RdBu_r"),
        (s2_cp, "S2, the members' mean", levels, "RdBu_r"),
        (difference, "S2 - CFD", np.linspace(-reach, reach, 41), "PuOr_r"),
    )
    bars: list[tuple[Any, Array]] = []
    for column, (values, title, steps, colours) in enumerate(panels):
        ax = fig.add_subplot(grid[0, column])
        filled = ax.tricontourf(tri, values, levels=steps, cmap=colours, extend="both")
        ax.fill(shown.faces[:, 0], shown.faces[:, 1], color="0.75")
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        ax.set_title(f"Cp: {title}")
        # A few round ticks within the levels: the levels' own, with their long decimals, overlap,
        # and a tick in an end's triangle crowds the next.
        ticks = cast(Array, MaxNLocator(nbins=5).tick_values(steps[0], steps[-1]))
        ticks = ticks[(ticks >= steps[0]) & (ticks <= steps[-1])]
        bar = fig.colorbar(filled, ax=ax, orientation="horizontal", shrink=0.9, ticks=ticks)
        bars.append((bar, ticks))
    ax = fig.add_subplot(grid[1, :])
    along = shown.faces[:, 0]
    for k, member in enumerate(shown.members):
        label = "S2's members" if k == 0 else None
        ax.plot(along, member, color="tab:red", linewidth=0.6, alpha=0.45, label=label)
    ax.plot(along, shown.cfd_faces, color="black", linewidth=1.5, label="CFD, fine grid")
    ax.plot(along, shown.s2_faces, color="tab:red", linestyle="--", label="S2, the members' mean")
    ax.invert_yaxis()
    ax.set_xlabel("x/c")
    ax.set_ylabel("Cp along the section")
    ax.legend()
    fig.suptitle(shown.title)
    # Every other tick dropped from a bar until its labels no longer overlap at the saved size: a
    # narrow range's round ticks can still carry long labels. Drawn into memory first, so that a
    # figure whose labels fit is drawn once, as before.
    while True:
        drawn = io.BytesIO()
        fig.savefig(drawn, format="png", dpi=DPI, metadata={"Software": "foam-surrogate"})
        renderer = cast(Any, fig.canvas).get_renderer()
        thinned = [
            (bar, ticks[::2] if len(ticks) > 2 and crowded(bar.ax, renderer) else ticks)
            for bar, ticks in bars
        ]
        if all(len(new) == len(old) for (_, new), (_, old) in zip(thinned, bars, strict=True)):
            break
        for bar, ticks in thinned:
            bar.set_ticks(ticks)
        bars = thinned
    path.write_bytes(drawn.getvalue())
    plt.close(fig)


def crowded(ax: Any, renderer: Any) -> bool:
    """Whether any two of an axis's shown tick labels overlap."""
    labels = [text for text in ax.get_xticklabels() if text.get_visible() and text.get_text()]
    spans = sorted((box.x0, box.x1) for box in (t.get_window_extent(renderer) for t in labels))
    return any(right >= left for (_, right), (left, _) in zip(spans, spans[1:], strict=False))


def checked() -> tuple[list[dict[str, str]], dict[str, Any]]:
    """The test cases' field errors and the predictions' record, refused unless the errors are
    the file ``predict.py fields`` wrote (``fields.json``'s SHA-256 of it) from this record (its
    SHA-256 of ``predictions.json``), with a row for each test case in the record's order."""
    folder = predict.PREDICTIONS
    if not (folder / predict.FIELDS_RECORD).exists():
        raise SystemExit("no field errors yet: run `predict.py fields` first")
    data = (folder / predict.RECORD).read_bytes()
    made = json.loads((folder / predict.FIELDS_RECORD).read_bytes())
    errors = (folder / predict.FIELDS_FILE).read_bytes()
    if predict.sha256(errors) != made["sha256"]:
        raise ValueError(f"{predict.FIELDS_FILE}: not the file fields.json names (its SHA-256)")
    if predict.sha256(data) != made["predictions"]:
        raise ValueError(f"fields.json: not made from this {predict.RECORD} (its SHA-256)")
    record = json.loads(data)
    rows = list(csv.DictReader(io.StringIO(errors.decode())))
    if [row["name"] for row in rows] != list(record["cases"]["test"]):
        raise ValueError(f"{predict.FIELDS_FILE}: its rows are not the test cases in order")
    return rows, record


def shown_case(name: str, error: dict[str, str], record: dict[str, Any]) -> Shown:
    """The chosen case's CFD and S2's kept prediction of it, as Cp; ``record`` is the
    predictions'."""
    digest = record["kept"]["files"][f"{name}.npz"]
    kept = predict.load_kept(predict.PREDICTED / f"{name}.npz", digest)
    (row,) = predict.manifest_rows([name])
    fitted = json.loads((HERE / "fits-S2.json").read_bytes())
    found, cells, faces = predict.cfd(row, s2.BOXES[fitted["recipe"]["box"]])
    if not np.array_equal(kept["cells_index"], found.cells):
        raise ValueError(f"{name}: its kept prediction is not at the case's box cells")
    n = found.n_cells
    shape = (
        f"m {float(row['m']):.3g}, p {float(row['p']):.3g}, t {float(row['t']):.3g}"
        if row["m"]
        else f"NACA 230, t {float(row['t']):.3g}"
    )
    title = (
        f"{name} ({shape}, alpha {float(row['alpha_deg']):.3g} deg, Re"
        f" {float(row['reynolds']):.3g}): the median test case by S2's error in p in the box"
        f" ({float(error[FIELD]):.3g}; on the section {float(error['surface_p']):.3g})"
    )
    return Shown(
        title=title,
        cells=found.position[:n],
        cfd=2.0 * cells[:, 2],
        s2=2.0 * kept["cells"][:, 2],
        faces=found.position[n:],
        cfd_faces=2.0 * faces[:, 0],
        s2_faces=2.0 * kept["faces"][:, 0],
        members=2.0 * kept["faces_members"][:, :, 0],
    )


def main() -> None:
    rows, record = checked()
    row = rows[chosen(rows)]
    draw(shown_case(row["name"], row, record), OUT)
    print(f"wrote {OUT}: {row['name']}")


if __name__ == "__main__":
    main()
