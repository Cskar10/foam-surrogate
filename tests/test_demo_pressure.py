"""The demo page's pressure panel end to end, in headless Chrome, against the committed files.

The page is read as ``test_demo_page.py`` reads it, at the same 334 designs. At each, the panel
shows S2's pressure around the section, and the CFD's, at the nearest of the 162 cases S2's was kept
for, which no design's own prediction enters: the case it names, with its design, its stop rule's
flag and its distance, is held to the nearest worked out from the manifests by ``thin_airfoil``,
apart from the page (172 of the designs are not among the cases); every point of every curve, read
back through the ticks of its axes as drawn, to ``demo/data/pressure.bin``, as is the count of
points where S2's band holds the CFD's; and the key's samples to the paint of the curves they name.
At the last design each curve is looked for on the screen, where a reader would meet it; one drawn
all but clear, or lying under another of the plot's own curves, would pass.
What it takes as given is the binary itself, which ``studies/demo/pressure.py`` wrote from files
outside git (studies/demo/README.md says how it was checked). Skipped where ``node`` or Chrome is
not found.
"""

from __future__ import annotations

import json
import re
from typing import Any, NamedTuple

import numpy as np
import pytest

from foam_surrogate import judge
from foam_surrogate.judge import Array
from foam_surrogate.scalar import ensemble
from test_demo_page import DEMO, DISTANCE, MINUS, Failures, Page, pressed, read

#: The pressure panel's data, as studies/demo/pressure.py wrote them.
PRESSURE = DEMO / "data" / "pressure.json"
#: A solved case's numbers as the page places it, each its column and its kind (``FIGURES``).
PLACED = (("m", "m"), ("p", "p"), ("t", "t"), ("alpha_deg", "alpha"), ("reynolds", "re"))
#: The pressure plots' titles, by what each draws, and the chord's below them; and the words of
#: the key to their curves.
TITLES = {
    "Cp": "Pressure coefficient, suction up",
    "upper": f"S2 {MINUS} CFD, upper surface",
    "lower": f"S2 {MINUS} CFD, lower surface",
}
CHORD = "Distance along the chord"
KEY = {
    "cfd": "the CFD, on its fine grid",
    "s2": "S2, the mean of its five members",
    "band": f"S2's band, S ± {judge.COVERAGE_WIDTH}σ",
}
#: How far, in pixels, a point of a pressure plot may lie from where the axes' ticks put its
#: number: the page writes each place to 0.01 px.
DRAWN = 0.02
#: How far, in pixels, the middle of a tick's label as drawn may lie from its line.
BESIDE = 2.0


@pytest.fixture(scope="module")
def page() -> Page:
    return read()


def test_the_pressure_panel_shows_the_nearest_of_the_cases_s2_s_pressure_was_kept_for(page: Page):
    failures = Failures()
    names: list[str] = []
    for (case, out), (row, distance) in zip(
        page.readings, pressed([case for case, _ in page.readings]), strict=True
    ):
        names.append(row["name"])
        failures.text(case, out, "cp-count", "162")
        failures.text(case, out, "cp-name", row["name"])
        failures.text(case, out, "cp-set", row["set"])
        failures.text(case, out, "cp-family", row["family"])
        for column, kind in PLACED:
            failures.number(case, out, f"cp-{kind}", kind, float(row[column]))
        flagged = {"True": True, "False": False}[row["flagged"]]
        failures.text(case, out, "cp-flag", "flagged" if flagged else "not flagged")
        if flagged:
            failures.text(case, out, "cp-reason", row["flag_reason"])
        failures.number(case, out, "cp-distance", "d", distance, DISTANCE)
    # At its own cases the panel's case is the case itself; at the other 172 it is another.
    own = [case.name == name for (case, _), name in zip(page.readings, names, strict=True)]
    assert (sum(own), len(set(names))) == (162, 162)
    failures.assert_none()


class Surface(NamedTuple):
    """One of the panel's cases as the committed data give it, a number a face: x, the CFD's Cp,
    S2's, and the half width of S2's band, 1.96 standard deviations of its members."""

    x: Array
    cfd: Array
    s2: Array
    half: Array


def surfaces() -> dict[str, Surface]:
    index: dict[str, Any] = json.loads(PRESSURE.read_text())
    cases, columns, faces = index["cases"], index["columns"], index["faces"]
    data = np.fromfile(PRESSURE.with_name(index["file"]), dtype="<f4").astype(float)
    found: dict[str, Surface] = {}
    for name, table in zip(cases, data.reshape(len(cases), len(columns), faces), strict=True):
        by: dict[str, Array] = dict(zip(columns, table, strict=True))
        _, sigma = ensemble(np.array([by[f"Cp_S2_{k}"] for k in range(5)]))
        found[name] = Surface(by["x"], by["Cp_CFD"], by["Cp_S2"], judge.COVERAGE_WIDTH * sigma)
    return found


def curves(case: Surface) -> dict[str, dict[str, list[Array]]]:
    """The runs of points of each curve the panel should draw of a case, each (points, 2) in x and
    the chart's own quantity, by chart: Cp around the whole section; and S2's less the CFD's along
    the upper and the lower surface, the CFD there a line at zero. A line is one run. A band is an
    outline of the faces up to the frontmost one and another of those from it on, each along one
    edge and back along the other. The faces run from the trailing edge along the lower surface to
    the leading edge, half of them, and back along the upper one."""

    def line(x: Array, y: Array) -> Array:
        return np.column_stack([x, y])

    def band(x: Array, middle: Array, half: Array) -> list[Array]:
        front = int(x.argmin())
        outlines: list[Array] = []
        for part, side in ((slice(None, front + 1), -1), (slice(front, None), 1)):
            if len(x[part]) > 1:
                out, back = (line(x, middle + to * half)[part] for to in (side, -side))
                outlines.append(np.concatenate([out, back[::-1]]))
        return outlines

    x, cfd, s2, half = case
    nose = len(x) // 2
    drawn = {"Cp": {"band": band(x, s2, half), "cfd": [line(x, cfd)], "s2": [line(x, s2)]}}
    for chart, part in (("upper", slice(nose, None)), ("lower", slice(None, nose))):
        apart = (s2 - cfd)[part]
        drawn[chart] = {
            "band": band(x[part], apart, half[part]),
            "cfd": [np.array([[0.0, 0.0], [1.0, 0.0]])],
            "s2": [line(x[part], apart)],
        }
    return drawn


def turns(outline: Array) -> int:
    """Which way a band's outline turns, 1 or -1, as the sign of its area gives it; 0 where its
    edge doubles back along the chord, so that it turns both ways and part of it is not filled."""
    along = np.diff(outline[: len(outline) // 2, 0])
    if (along > 0).any() and (along < 0).any():
        return 0
    x, y = outline.T
    return int(np.sign((x * np.roll(y, -1) - np.roll(x, -1) * y).sum()))


class Axis(NamedTuple):
    """A drawn axis as its ticks give it: the value at pixel 0, and the values a pixel spans."""

    start: float
    step: float

    @classmethod
    def of(cls, ticks: list[tuple[str, float, float]]) -> Axis:
        """The axis through its ticks, each its label and where its line and its label are drawn,
        refused unless there are at least two, each label stands beside its line, and every label
        is the value there, with the page's minus sign."""
        assert len(ticks) >= 2, f"{len(ticks)} ticks"
        assert not any("-" in label for label, _, _ in ticks), ticks
        assert all(abs(label - line) <= BESIDE for _, line, label in ticks), ticks
        at = np.array([line for _, line, _ in ticks])
        values = np.array([float(label.replace(MINUS, "-")) for label, _, _ in ticks])
        step, start = np.polyfit(at, values, 1)
        assert (np.abs(start + step * at - values) <= DRAWN * abs(step)).all(), ticks
        return cls(float(start), float(step))


def runs(path: str) -> list[Array]:
    """An SVG path's runs of points, each (points, 2) in pixels, refused unless straight-lined."""
    place = r"-?\d+\.\d\d -?\d+\.\d\d"
    found = re.findall(rf"M {place}(?: L {place})+(?: Z)?", path)
    assert " ".join(found) == path, path[:80]
    numbers = [re.sub(r"[MLZ]", " ", run).split() for run in found]
    return [np.array(run, dtype=float).reshape(-1, 2) for run in numbers]


def test_the_pressure_plots_draw_every_point_of_the_committed_data(page: Page):
    """Each curve's points, read back through the ticks of the axes it stands on; the chord's axis
    runs to the right, each plot's curves stay clear of the next plot's, below it, and the two
    lower plots are to one scale, larger than the first's. A band's outlines all turn one way: a
    browser leaves unfilled where two that turn against each other overlap. Nothing drawn is
    hidden, cut off or in the colour of the card behind it, and no text lies across a curve."""
    held = surfaces()
    wrong: list[str] = []
    cases = [case for case, _ in page.readings]
    for case, (row, _), plots in zip(cases, pressed(cases), page.plots, strict=True):
        assert plots is not None, f"{case.name}: no plots shown"
        assert plots["titles"] == [CHORD]
        assert not plots["unread"], f"{case.name}: a reader cannot make out {plots['unread']}"
        along = Axis.of(plots["ticks"])
        assert along.step > 0
        steps: dict[str, float] = {}
        want = curves(held[row["name"]])
        assert set(plots["charts"]) == set(want)
        above = 0.0
        for chart, expected in want.items():
            assert plots["charts"][chart]["titles"] == [TITLES[chart]]
            up = Axis.of(plots["charts"][chart]["ticks"])
            # Suction is drawn upwards in Cp, and S2's excess over the CFD upwards below it.
            assert (up.step > 0) == (chart == "Cp"), chart
            steps[chart] = abs(up.step)
            # One curve of each name, S2's line over the CFD's and both over the band.
            painted = plots["charts"][chart]["curves"]
            assert [name for name, _ in painted] == ["band", "cfd", "s2"], chart
            drawn = {name: runs(d) for name, d in painted}
            # An outline of points all at one place along the chord has nothing in it to fill.
            wide = [outline for outline in drawn["band"] if np.ptp(outline[:, 0]) > 0]
            if {turns(outline) for outline in wide} not in ({1}, {-1}):
                wrong.append(f"{case.name} {chart}: S2's band is not filled where it overlaps")
            heights = np.concatenate([run[:, 1] for got in drawn.values() for run in got])
            if heights.min() <= above or heights.max() > plots["height"]:
                wrong.append(f"{case.name} {chart}: drawn over another plot, or outside them")
            above = float(heights.max())
            for name, want_runs in expected.items():
                where = f"{case.name} {chart} {name}"
                lengths = [[len(run) for run in found] for found in (drawn[name], want_runs)]
                if lengths[0] != lengths[1]:
                    wrong.append(f"{where}: runs of {lengths[0]} points, not {lengths[1]}")
                    continue
                got, curve = np.concatenate(drawn[name]), np.concatenate(want_runs)
                if got[:, 0].min() < 0 or got[:, 0].max() > plots["width"]:
                    wrong.append(f"{where}: drawn outside the plots")
                read = got * [along.step, up.step] + [along.start, up.start]
                off = np.abs(read - curve) / np.abs([along.step, up.step])
                if off.max() > DRAWN:
                    wrong.append(f"{where}: {off.max():.3g} px off at point {off.argmax() // 2}")
        if not np.isclose(steps["upper"], steps["lower"], rtol=1e-3):
            wrong.append(f"{case.name}: the two lower plots are to different scales")
        if max(steps["upper"], steps["lower"]) >= steps["Cp"]:
            wrong.append(f"{case.name}: the lower plots are not to a larger scale")
    assert not wrong, f"{len(wrong)} wrong: " + "; ".join(wrong[:6])


def test_a_reader_meets_every_curve_of_the_plots_where_it_is_drawn(page: Page):
    """On the screen at the last design: S2's curve and the CFD's between each two of their points,
    under nothing but the plot's other curves, and S2's band about its curve wherever it is at
    least a pixel tall and the two points a tenth of a pixel apart along the chord."""
    plots = page.plots[-1]
    assert plots is not None
    (row, _) = pressed([case for case, _ in page.readings])[-1]
    want = curves(surfaces()[row["name"]])
    along = Axis.of(plots["ticks"])
    for chart, expected in want.items():
        found = {name: np.array(there) for name, there in page.met[chart].items()}
        for name in ("s2", "cfd"):
            assert len(found[name]) == len(expected[name][0]) - 1
            assert found[name].all(), f"{chart} {name}: not met at {(~found[name]).sum()} places"
        up = Axis.of(plots["charts"][chart]["ticks"])
        half = surfaces()[row["name"]].half
        half = {"Cp": half, "upper": half[len(half) // 2 :], "lower": half[: len(half) // 2]}[chart]
        tall = (half[1:] + half[:-1]) / abs(up.step) >= 1
        apart = np.abs(np.diff(expected["s2"][0][:, 0])) / along.step >= 0.1
        assert (tall & apart).sum() >= 100, chart
        gaps = tall & apart & ~found["band"]
        assert not gaps.any(), f"{chart}: S2's band is not filled at {gaps.sum()} places"


def test_the_page_counts_the_points_where_s2_s_band_holds_the_cfd_s_pressure(page: Page):
    held = surfaces()
    failures = Failures()
    cases = [case for case, _ in page.readings]
    for (case, out), (row, _) in zip(page.readings, pressed(cases), strict=True):
        _, cfd, s2, half = held[row["name"]]
        room = half - np.abs(cfd - s2)
        assert (np.abs(room) > 1e-12).all()  # so no rounding decides whether a point is held
        failures.text(case, out, "cp-held", str(int((room > 0).sum())))
        failures.text(case, out, "cp-faces", str(len(room)))
    failures.assert_none()


def test_the_key_names_each_curve_of_the_plots_by_the_paint_it_is_drawn_in(page: Page):
    key, drawn = page.painted["key"], page.painted["curves"]
    assert {name: sample.pop("words") for name, sample in key.items()} == KEY
    assert drawn == {f"{chart} {name}": key[name] for chart in TITLES for name in key}
    # Each is to be seen, and told from the others.
    inks = {name: key[name]["fill" if name == "band" else "stroke"] for name in key}
    assert "none" not in inks.values() and len(set(inks.values())) == len(KEY)
    for sample in key.values():
        assert (sample["strokeOpacity"], float(sample["fillOpacity"]) > 0) == ("1", True)
    # S2's line lies on the CFD's: it is the thinner, so that both show where the two agree.
    cfd, s2 = (float(key[name]["strokeWidth"].removesuffix("px")) for name in ("cfd", "s2"))
    assert 0 < s2 < cfd
    # The rule by which outlines that all turn one way stay filled where they overlap.
    assert key["band"]["fillRule"] == "nonzero"
