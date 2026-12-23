"""The demo page's live curves end to end, in headless Chrome, against S0-thin worked out in numpy.

The page is read as ``test_demo_page.py`` reads it, at the same 334 designs. At each it runs S0-thin
on the design's section at its Reynolds number over every half degree of the angle of attack's
slider, and draws lift and drag against it. Every point of each curve, read back through the ticks
of its axes as drawn, is held to S0-thin's posterior worked out here in numpy from its committed fit
and training cases, apart from model.js and from scikit-learn; and that posterior to S0-thin's
committed predictions. So is every point of the band S +- 1.96 sigma about it; where a stretch of a
curve is dashed, and where solid, to ``scalar.Gate`` on that posterior; and the dot to S0-thin's
prediction of the design itself, the one the page's cards give, in the paint of the gate's verdict
there. At the last design the curves are looked for on the screen, where a reader would meet them.
The page's count of its predictions is held to the angles drawn, on opening and on each change of a
control; the time it says they took is its own, and only read. Skipped where ``node`` or Chrome is
not found.
"""

from __future__ import annotations

import functools
import json
import re
from typing import Any, NamedTuple

import numpy as np
import pytest
from numpy.typing import NDArray

from foam_surrogate import judge, scalar, thin_airfoil
from foam_surrogate.judge import Array
from test_demo_page import (
    CAMBER,
    DATASET,
    DISTANCE,
    MEAN,
    SIGMA,
    SLIDERS,
    Case,
    Failures,
    Page,
    cases,
    gates,
    read,
    rows,
)
from test_demo_pressure import DRAWN, Axis, runs

#: The quantities the page draws, in the order it draws them, and their plots' titles.
QUANTITIES = ("Cl", "Cd")
TITLES = {"Cl": "Lift at every angle of attack", "Cd": "Drag at every angle of attack"}
#: The angles of attack each section is predicted at: every half degree of the slider's range.
ANGLES = np.arange(float(SLIDERS["alpha"][1]), float(SLIDERS["alpha"][2]) + 0.25, 0.5)
#: What scikit-learn's GaussianProcessRegressor adds to its kernel matrix's diagonal.
JITTER = 1e-10
#: The curve's names in a plot: where the gate calls the prediction trusted, and where possible.
VERDICTS = ("trusted", "possible")


@pytest.fixture(scope="module")
def page() -> Page:
    return read()


class Predicted(NamedTuple):
    """A quantity's mean and its spread, sigma, at each of some designs."""

    mean: Array
    sigma: Array


def posterior(theta: Array, train: Array, labels: Array, x: Array) -> Predicted:
    """A Gaussian process at the inputs ``x``, given its training cases' inputs and labels: the
    kernel c Matern_5/2 + white noise at its fitted ``theta`` (log c, a log length scale an input,
    log noise), the labels normalised by their mean and standard deviation, the noise in sigma."""
    c, scales, noise = np.exp(theta[0]), np.exp(theta[1:-1]), np.exp(theta[-1])

    def kernel(a: Array) -> Array:
        r = np.sqrt(5.0) * np.linalg.norm((a[:, None] - train) / scales, axis=2)
        return c * (1.0 + r + r**2 / 3.0) * np.exp(-r)

    factor = np.linalg.cholesky(kernel(train) + (noise + JITTER) * np.eye(len(train)))
    centre, spread = labels.mean(), labels.std()
    weights = np.linalg.solve(factor.T, np.linalg.solve(factor, (labels - centre) / spread))
    across = np.concatenate([kernel(part) for part in np.array_split(x, len(x) // 100 + 1)])
    explained = (np.linalg.solve(factor, across.T) ** 2).sum(axis=0)
    sigma = np.sqrt(np.maximum(c + noise - explained, 0.0))
    return Predicted(centre + spread * across @ weights, spread * sigma)


def s0_thin(x: Array) -> tuple[dict[str, Predicted], Array]:
    """S0-thin's lift and drag at the inputs ``x`` (``thin_airfoil.INPUTS``, a row a design), from
    the kernels, the scaling and the training cases the camber study committed; and d there."""
    scaling: dict[str, Any] = json.loads((CAMBER / "fits.json").read_text())["inputs"]
    low, high = np.array(scaling["low"]), np.array(scaling["high"])
    fits: dict[str, Any] = json.loads((CAMBER / "fits" / "s0-thin-fine-500.json").read_text())
    train = [row for row in rows(DATASET / "manifest.csv") if row["set"] == "train"]
    given = (thin_airfoil.inputs(train) - low) / (high - low)
    x = (x - low) / (high - low)
    found = {
        q: posterior(
            np.array(fits[q]["theta"]),
            given,
            np.array([float(row[f"{q}_fine"]) for row in train]),
            x,
        )
        for q in QUANTITIES
    }
    parts = np.array_split(x, len(x) // 100 + 1)
    return found, np.concatenate([scalar.distance(part, given) for part in parts])


def test_s0_thin_worked_out_in_numpy_gives_its_committed_predictions():
    committed = cases(None)[:322]
    assert all(case.predicted for case in committed)
    found, distance = s0_thin(thin_airfoil.inputs([case.design for case in committed]))
    assert np.abs(distance - [case.predicted["d"] for case in committed]).max() <= DISTANCE
    for q in QUANTITIES:
        mean = np.array([case.predicted[q] for case in committed])
        sigma = np.array([case.predicted[f"{q}_sigma"] for case in committed])
        assert np.abs(found[q].mean - mean).max() <= MEAN[q]
        assert np.abs(found[q].sigma / sigma - 1.0).max() <= SIGMA


class Swept(NamedTuple):
    """A quantity of every design's section, a row a design and a column an angle: S0-thin's mean,
    the half width of its band S +- 1.96 sigma, and the trust gate's score, which flags the
    prediction above 1."""

    mean: Array
    half: Array
    score: Array


@functools.cache
def swept() -> dict[str, Swept]:
    """S0-thin's lift and drag of every design's section at each of the angles."""
    given = thin_airfoil.inputs([case.design for case in cases(None)])
    x = np.repeat(given, len(ANGLES), axis=0)
    x[:, thin_airfoil.INPUTS.index("alpha_deg")] = np.tile(ANGLES, len(given))
    shape = (len(given), len(ANGLES))
    found, distance = s0_thin(x)
    return {
        q: Swept(
            mean.reshape(shape),
            judge.COVERAGE_WIDTH * sigma.reshape(shape),
            gates()[q].score(sigma, distance).reshape(shape),
        )
        for q, (mean, sigma) in found.items()
    }


class Plot(NamedTuple):
    """A quantity's plot at a design, as drawn: its axes; each of its curves by name, in the order
    they are painted, a list of runs of points, each (points, 2) in degrees and the quantity; each
    of its marks, its name, its middle in the same and its height, over the way from the lowest
    label's line to the highest's; and the paint of each of its parts."""

    along: Axis
    up: Axis
    curves: dict[str, list[Array]]
    marks: list[tuple[str, Array, float]]
    paints: dict[str, dict[str, str]]


def plotted(case: Case, figure: dict[str, Any], q: str) -> Plot:
    """A quantity's plot, under its title, read back through its ticks: the angle runs to the right
    and the quantity upwards, and nothing in it is hidden, cut off or in the colour of the card
    behind it."""
    drawing = figure["drawing"]
    assert drawing is not None, f"{case.name} {q}: no plot shown"
    assert figure["title"] == TITLES[q]
    assert not drawing["unread"], f"{case.name} {q}: a reader cannot make out {drawing['unread']}"
    assert list(drawing["charts"]) == [q]
    chart = drawing["charts"][q]
    assert all(label.endswith("°") for label, _, _ in drawing["ticks"]), drawing["ticks"]
    along = Axis.of([(label[:-1], line, text) for label, line, text in drawing["ticks"]])
    up = Axis.of(chart["ticks"])
    assert along.step > 0 > up.step
    scale, start = np.array([along.step, up.step]), np.array([along.start, up.start])
    curves = {name: [start + scale * run for run in runs(d)] for name, d in chart["curves"]}
    assert len(curves) == len(chart["curves"]), f"{case.name} {q}: a curve is drawn twice"
    labelled = float(np.ptp([line for _, line, _ in chart["ticks"]]))
    marks = [
        (name, start + scale * np.array([x, y]), height / labelled)
        for name, x, y, height in chart["marks"]
    ]
    return Plot(along, up, curves, marks, dict(chart["paints"]))


def plots(page: Page, q: str) -> list[tuple[Case, Plot]]:
    """A quantity's plot at every design."""
    at = QUANTITIES.index(q)
    found = zip(page.readings, page.curves, strict=True)
    return [(case, plotted(case, figures[at], q)) for (case, _), figures in found]


@pytest.mark.parametrize("q", QUANTITIES)
def test_the_axes_stay_put_from_design_to_design(page: Page, q: str):
    """So that what a reader sees move is the curve: each axis reads the same at every design, at
    the drawing's corner and 400 pixels from it, to a line's rounding."""
    drawn = [plot for _, plot in plots(page, q)]
    for axes in ([plot.along for plot in drawn], [plot.up for plot in drawn]):
        values = np.array([[axis.start, axis.start + 400 * axis.step] for axis in axes])
        assert np.ptp(values, axis=0).max() <= DRAWN * abs(axes[0].step)


@pytest.mark.parametrize("q", QUANTITIES)
def test_the_page_draws_s0_thin_s_curve_at_every_half_degree_of_the_section(page: Page, q: str):
    """Between them the curve's stretches join every two neighbouring angles once, each end at
    S0-thin's prediction of the design's section there."""
    wrong: list[str] = []
    assert len(ANGLES) == 37
    for (case, plot), mean in zip(plots(page, q), swept()[q].mean, strict=True):
        stretches = [run for name in VERDICTS for run in plot.curves.get(name, [])]
        ends = [pair for run in stretches for pair in zip(run[:-1], run[1:], strict=True)]
        got = np.array(sorted(ends, key=lambda pair: pair[0][0])).reshape(-1, 4)
        want = np.column_stack([ANGLES[:-1], mean[:-1], ANGLES[1:], mean[1:]])
        if got.shape != want.shape:
            wrong.append(f"{case.name}: {len(got)} stretches, not {len(want)}")
            continue
        off = np.abs(got - want) / np.abs([plot.along.step, plot.up.step] * 2)
        if off.max() > DRAWN:
            at = ANGLES[off.max(axis=1).argmax()]
            wrong.append(f"{case.name}: {off.max():.3g} px off by {at} degrees")
    assert not wrong, f"{len(wrong)} wrong: " + "; ".join(wrong[:6])


def apart(plot: Plot, got: Array, want: Array) -> float:
    """How far, in pixels, the furthest of some points of a plot is from where it should be."""
    return float((np.abs(got - want) / np.abs([plot.along.step, plot.up.step])).max())


@pytest.mark.parametrize("q", QUANTITIES)
def test_the_band_is_drawn_about_the_curve_and_under_it(page: Page, q: str):
    """One outline, along the band's upper edge and back along its lower one."""
    wrong: list[str] = []
    for (case, plot), mean, half in zip(plots(page, q), *swept()[q][:2], strict=True):
        upper, lower = (np.column_stack([ANGLES, mean + side * half]) for side in (1, -1))
        want = np.concatenate([upper, lower[::-1]])
        outlines = plot.curves.get("band", [])
        if [len(outline) for outline in outlines] != [len(want)]:
            wrong.append(f"{case.name}: outlines of {[len(one) for one in outlines]} points")
        elif list(plot.curves)[0] != "band":
            wrong.append(f"{case.name}: the band is painted over the curve")
        elif (off := apart(plot, outlines[0], want)) > DRAWN:
            wrong.append(f"{case.name}: {off:.3g} px off")
    assert not wrong, f"{len(wrong)} wrong: " + "; ".join(wrong[:6])


@pytest.mark.parametrize("q", QUANTITIES)
def test_the_dot_stands_at_the_design_s_own_prediction_with_a_line_at_its_angle(page: Page, q: str):
    """The dot at the design's angle and S0-thin's prediction there, named for the gate's verdict on
    it, over a line at that angle as tall as the plot's labels reach."""
    wrong: list[str] = []
    verdicts: set[bool] = set()
    for case, plot in plots(page, q):
        angle, mean = float(case.design["alpha_deg"]), case.predicted[q]
        sigma, distance = (np.array([case.predicted[key]]) for key in (f"{q}_sigma", "d"))
        flagged = bool(gates()[q].flags(sigma, distance)[0])
        verdicts.add(flagged)
        names = [name for name, _, _ in plot.marks]
        if names != ["now", "dot flagged" if flagged else "dot"]:
            wrong.append(f"{case.name}: marks {names}, the gate's flag {flagged}")
            continue
        (_, line, tall), (_, dot, _) = plot.marks
        off = max(apart(plot, dot, np.array([angle, mean])), abs(line[0] - angle) / plot.along.step)
        if tall < 1.0:
            wrong.append(f"{case.name}: a line {tall:.2f} of the labels' reach")
        elif off > DRAWN:
            wrong.append(f"{case.name}: {off:.3g} px off")
    assert verdicts == {True, False}
    assert not wrong, f"{len(wrong)} wrong: " + "; ".join(wrong[:6])


def stretches(runs: list[Array]) -> NDArray[np.bool_]:
    """Which of the stretches between two neighbouring angles some runs of points cover."""
    found = np.zeros(len(ANGLES) - 1, dtype=bool)
    for run in runs:
        found[np.rint((run[:-1, 0] - ANGLES[0]) / 0.5).astype(int)] = True
    return found


@pytest.mark.parametrize("q", QUANTITIES)
def test_the_curve_is_dashed_wherever_the_gate_flags_an_end_of_a_stretch(page: Page, q: str):
    """But for the stretches that end at an angle whose score is as near 1 as model.js and numpy may
    differ, where rounding could decide the verdict: test-046's lift at 10 degrees alone."""
    score = swept()[q].score
    tied = np.abs(score - 1.0) <= SIGMA
    names = [case.name for case, _ in page.readings]
    where: list[list[int]] = np.argwhere(tied).tolist()
    ties = [(names[row], float(ANGLES[column])) for row, column in where]
    assert ties == {"Cl": [("test-046", 10.0)], "Cd": []}[q]
    decided = ~(tied[:, :-1] | tied[:, 1:])
    flagged = score > 1.0
    want = flagged[:, :-1] | flagged[:, 1:]
    # Every kind of section is among them: trusted throughout, possible throughout, and both.
    assert {(bool(row.any()), bool(row.all())) for row in want} >= {(True, True), (True, False)}
    found = plots(page, q)
    got = np.array([stretches(plot.curves.get("possible", [])) for _, plot in found])
    amiss = (got != want) & decided
    wrong = [case.name for (case, _), row in zip(found, amiss, strict=True) if row.any()]
    assert not wrong, f"{len(wrong)} wrong: {wrong[:6]}"


def test_the_paint_tells_the_verdicts_apart_and_shows_the_band(page: Page):
    """One paint for each part of the plots at every design: a dashed line where the gate calls the
    prediction possible and a solid one of another colour where it calls it trusted, the dot in the
    colour of its own verdict, the line at its angle in neither colour, and so the band, filled."""
    paints: dict[str, set[tuple[tuple[str, str], ...]]] = {}
    for q in QUANTITIES:
        for _, plot in plots(page, q):
            for name, paint in plot.paints.items():
                paints.setdefault(name, set()).add(tuple(sorted(paint.items())))
    assert set(paints) == {*VERDICTS, "band", "now", "dot", "dot flagged"}
    assert {name: len(found) for name, found in paints.items()} == dict.fromkeys(paints, 1)
    one = {name: dict(found.pop()) for name, found in paints.items()}
    trusted, possible, band, now = (one[name] for name in (*VERDICTS, "band", "now"))
    assert (trusted["strokeDasharray"], possible["strokeDasharray"]) == ("none", "5px, 5px")
    for line in (trusted, possible):
        assert (line["strokeOpacity"], line["strokeWidth"], line["fill"]) == ("1", "2.5px", "none")
    assert one["dot"]["fill"] == trusted["stroke"]
    assert one["dot flagged"]["fill"] == possible["stroke"]
    assert one["dot"]["fillOpacity"] == one["dot flagged"]["fillOpacity"] == "1"
    assert len({trusted["stroke"], possible["stroke"], band["fill"], "none"}) == 4
    assert (band["stroke"], float(band["fillOpacity"]) >= 0.5) == ("none", True)
    assert (now["strokeOpacity"], now["strokeWidth"]) == ("1", "1px")
    assert len({trusted["stroke"], possible["stroke"], now["stroke"], "none"}) == 4


def test_the_page_counts_the_predictions_it_makes_on_each_change_of_a_control(page: Page):
    """One run of its angles and of the design itself on opening, and one more each time a control
    is given another value: none where it is given the one it has, and none when it is let go of."""
    failures = Failures()
    totals: list[int] = []
    for case, out in page.readings:
        failures.text(case, out, "live-angles", str(len(ANGLES)))
        failures.text(case, out, "live-count", str(len(ANGLES) + 1))  # and the design's own
        took, total = out.get("live-took", ""), out.get("live-total", "")
        assert re.fullmatch(r"under 1 ms|[1-9]\d* ms", took), f"{case.name}: {took!r}"
        assert re.fullmatch(r"\d{1,3}(,\d{3})*", total), f"{case.name}: {total!r}"
        totals.append(int(total.replace(",", "")))
    opened = int(page.opened["total"])
    assert opened == len(ANGLES) + 1
    assert min(page.changes) >= 3
    made = np.diff([opened, *totals]).tolist()
    assert made == [(len(ANGLES) + 1) * changes for changes in page.changes]
    failures.assert_none()


def test_a_reader_meets_the_curve_and_its_band_where_they_are_drawn(page: Page):
    """On the screen at the last design: the curve halfway between each two neighbouring angles,
    under nothing but the plot's own marks, and its band there wherever it is a pixel tall or
    more. Both are read stretch by stretch, the solid ones and then the dashed, whose gaps the
    paint alone tells (the test above)."""
    for q in QUANTITIES:
        _, plot = plots(page, q)[-1]
        dashed = stretches(plot.curves.get("possible", []))
        assert dashed.any() and not dashed.all()
        found = page.met[q]
        for name, count in (("trusted", (~dashed).sum()), ("possible", dashed.sum())):
            assert len(found[name]) == count
            assert all(found[name]), f"{q} {name}: not met at {found[name].count(False)} places"
        half = swept()[q].half[-1]
        tall = (half[1:] + half[:-1]) / abs(plot.up.step) >= 1.0
        tall = tall[np.argsort(dashed, kind="stable")]
        assert tall.sum() >= 2
        assert np.array(found["band"])[tall].all(), f"{q}: the band is not filled"
