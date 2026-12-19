"""The airfoil definition: NASA TMR's closed NACA 0012, and the 4-digit and 5-digit mean lines."""

import math

import numpy as np
import pytest
from numpy.typing import NDArray

from foam_surrogate.geometry import (
    CLOSURE,
    Naca4,
    Naca5,
    from_designation,
    half_thickness,
    leading_edge_radius,
)

#: NACA's tables of the five mean lines of the 5-digit series (NACA Report 824, Abbott, von
#: Doenhoff and Stivers, 1945, "NACA mean line 210" to "250" on its pages 92 and 93; NTRS
#: 19930090976, read from the scan): the stations and heights in percent of the chord, and the
#: slopes, the last printed once for every station from the one named with it on, where the mean
#: line is straight.
STATIONS = (
    0.0, 1.25, 2.5, 5.0, 7.5, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0,
    95.0, 100.0,
)  # fmt: skip
HEIGHTS = {
    "210": (
        0.0, 0.596, 0.928, 1.114, 1.087, 1.058, 0.999, 0.940, 0.881, 0.823, 0.705, 0.588, 0.470,
        0.353, 0.235, 0.118, 0.059, 0.0,
    ),
    "220": (
        0.0, 0.442, 0.793, 1.257, 1.479, 1.535, 1.463, 1.377, 1.291, 1.205, 1.033, 0.861, 0.689,
        0.516, 0.344, 0.172, 0.086, 0.0,
    ),
    "230": (
        0.0, 0.357, 0.666, 1.155, 1.492, 1.701, 1.838, 1.767, 1.656, 1.546, 1.325, 1.104, 0.883,
        0.662, 0.442, 0.221, 0.110, 0.0,
    ),
    "240": (
        0.0, 0.301, 0.572, 1.035, 1.397, 1.671, 1.991, 2.079, 2.018, 1.890, 1.620, 1.350, 1.080,
        0.810, 0.540, 0.270, 0.135, 0.0,
    ),
    "250": (
        0.0, 0.258, 0.498, 0.922, 1.277, 1.570, 1.982, 2.199, 2.263, 2.212, 1.931, 1.609, 1.287,
        0.965, 0.644, 0.322, 0.161, 0.0,
    ),
}  # fmt: skip
SLOPES = {
    "210": ((0.59613, 0.36236, 0.18504, -0.00018), (7.5, -0.01175)),
    "220": ((0.39270, 0.31541, 0.24618, 0.13192, 0.04994, 0.00024), (15.0, -0.01722)),
    "230": (
        (0.30508, 0.26594, 0.22929, 0.16347, 0.10762, 0.06174, -0.00009, -0.02203),
        (25.0, -0.02208),
    ),
    "240": (
        (0.25233, 0.22877, 0.20625, 0.16432, 0.12653, 0.09290, 0.03810, -0.00010, -0.02169),
        (30.0, -0.02700),
    ),
    "250": (
        (
            0.21472, 0.19920, 0.18416, 0.15562, 0.12909, 0.10458, 0.06162, 0.02674, -0.00007,
            -0.01880,
        ),
        (40.0, -0.03218),
    ),
}  # fmt: skip
#: The table's values that depart from the equations of the mean line (NACA Report 537, Jacobs and
#: Pinkerton, 1935) by more than one unit of their last digit, and by less than three, all near a
#: nose: (line, station in percent of the chord, which). By the equations the 210's heights at
#: 1.25% and 2.5% are 0.5932 and 0.9294 and its slope at 1.25% is 0.36234, the 220's height at
#: 2.5% is 0.7919, and the 250's slope at 1.25% is 0.19919.
DEPARTURES = {
    ("210", 1.25, "height"),
    ("210", 1.25, "slope"),
    ("210", 2.5, "height"),
    ("220", 2.5, "height"),
    ("250", 1.25, "slope"),
}
LINES = tuple(HEIGHTS)


def tmr_naca0012(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """TMR's scaled NACA 0012 formula, copied from its validation page (the corrected one)."""
    return 0.594689181 * (
        0.298222773 * np.sqrt(x)
        - 0.127125232 * x
        - 0.357907906 * x**2
        + 0.291984971 * x**3
        - 0.105174606 * x**4
    )


def test_thickness_matches_tmr_formula():
    x = np.linspace(0.0, 1.0, 2001)[1:-1]
    assert np.max(np.abs(half_thickness(x, 0.12) - tmr_naca0012(x))) < 5e-10


def test_trailing_edge_is_closed():
    assert half_thickness(1.0, 0.12) == 0.0
    assert half_thickness(0.0, 0.12) == 0.0
    # The polynomial itself reaches zero at the closure point, so nothing is clipped away.
    assert 0.0 < half_thickness(1.0 - 1e-9, 0.12) < 1e-9


def test_maximum_thickness_is_scaled_like_tmr():
    # The standard polynomial peaks at 12.003% of its own chord; scaled back, TMR quotes
    # "approximately 11.894%" of the closed chord.
    x = np.linspace(0.2, 0.4, 20001)
    assert math.isclose(2.0 * half_thickness(x, 0.12).max(), 0.11894, abs_tol=5e-5)
    assert math.isclose(2.0 * half_thickness(x, 0.12).max() * CLOSURE, 0.12003, abs_tol=5e-6)


def test_thickness_scales_linearly():
    x = np.linspace(0.01, 0.99, 50)
    assert np.allclose(half_thickness(x, 0.18), 1.5 * half_thickness(x, 0.12), rtol=1e-14)


def test_leading_edge_radius():
    # Near the nose the half thickness is sqrt(2 r x).
    x = 1e-8
    assert math.isclose(
        half_thickness(x, 0.12), math.sqrt(2 * leading_edge_radius(0.12) * x), rel_tol=1e-3
    )
    assert math.isclose(leading_edge_radius(0.12), 1.1019 * 0.12**2 / CLOSURE, rel_tol=1e-4)


def test_designations():
    assert Naca4.from_designation("0012") == Naca4(0.0, 0.4, 0.12)
    assert Naca4.from_designation("2412") == Naca4(0.02, 0.4, 0.12)
    assert Naca4.from_designation("0012").symmetric
    for bad in ("012", "24120", "abcd", "2012", "0412"):
        with pytest.raises(ValueError):
            Naca4.from_designation(bad)
    # The 230 mean line unless another is named.
    assert Naca5.from_designation("23012") == Naca5(0.12) == Naca5(0.12, line="230")
    assert not Naca5(0.12).symmetric
    for line in ("210", "220", "240", "250"):
        assert Naca5.from_designation(line + "15") == Naca5(0.15, line=line)
    for bad in ("2301", "230123", "abcde", "23112", "26012", "20012", "13012"):
        with pytest.raises(ValueError):
            Naca5.from_designation(bad)
    for line in ("260", "200", "231", "23", "2300"):
        with pytest.raises(ValueError):
            Naca5(0.12, line=line)
    # Either family by its designation: four digits, or five for the 5-digit series.
    assert from_designation("2412") == Naca4(0.02, 0.4, 0.12)
    assert from_designation("23018") == Naca5(0.18)
    assert from_designation("24012") == Naca5(0.12, line="240")
    with pytest.raises(ValueError):
        from_designation("26012")


def table_slopes(line: str) -> list[float]:
    """The slope at every station of ``STATIONS`` as the line's table gives it."""
    listed, (start, straight) = SLOPES[line]
    return [*listed, *(straight for station in STATIONS if station >= start)]


@pytest.mark.parametrize("line", LINES)
def test_each_mean_line_is_naca_s_table(line: str):
    af = Naca5(0.12, line=line)
    yc, dyc = af.camber(np.array(STATIONS) / 100.0)
    slopes = table_slopes(line)
    assert len(slopes) == len(STATIONS)
    # The table gives heights to 0.001% of the chord and slopes to 0.00001. Each of its values is
    # the equations' to one unit of that last digit, but those of DEPARTURES, each by less than
    # three units.
    for station, height, slope, made, made_slope in zip(
        STATIONS, HEIGHTS[line], slopes, 100.0 * yc, dyc, strict=True
    ):
        off = {"height": abs(made - height) / 0.001, "slope": abs(made_slope - slope) / 1e-5}
        for which, units in off.items():
            if (line, station, which) in DEPARTURES:
                assert 1.0 < units < 3.0, (line, station, which, units)
            else:
                assert units <= 1.0, (line, station, which, units)
    # The maximum camber lies at 5, 10, 15, 20 or 25% of the chord: half the number that the
    # designation's second and third digits make.
    x = np.linspace(0.0, 1.0, 100001)
    assert x[af.camber(x)[0].argmax()] == pytest.approx(int(line[1:]) / 200.0, abs=2e-4)


def test_camber_line_of_the_2412():
    af = Naca4.from_designation("2412")
    yc, dyc = af.camber(np.array([0.0, 0.4, 1.0]))
    assert np.allclose(yc, [0.0, 0.02, 0.0], atol=1e-15)
    assert np.allclose(dyc, [0.1, 0.0, -2 * 0.02 / 0.6], atol=1e-15)


@pytest.mark.parametrize("p", [0.2, 0.3, 0.5, 0.6])
def test_the_camber_line_peaks_at_its_position_wherever_that_is(p: float):
    # The outside checks of the 4-digit mean line (PALMO's 2412 and 4412) all have the camber at
    # 40% of the chord; the dataset's sections have it anywhere from 20% to 60%.
    af = Naca4(0.04, p, 0.12)
    yc, dyc = af.camber(np.array([0.0, p, 1.0]))
    assert np.allclose(yc, [0.0, 0.04, 0.0], atol=1e-15)
    assert np.allclose(dyc, [2 * 0.04 / p, 0.0, -2 * 0.04 / (1 - p)], atol=1e-12)
    x = np.linspace(0.0, 1.0, 100001)
    assert x[af.camber(x)[0].argmax()] == pytest.approx(p, abs=1e-4)


@pytest.mark.parametrize(
    "name", ["2412", "4412", "6309", "2718", "23012", "23018", "21012", "22018", "24012", "25018"]
)
def test_camber_extension_is_smooth_and_decays(name: str):
    af = from_designation(name)
    # One-sided limits at each end of the section, a hair either side of it: fixed steps would
    # take the 210's own curvature (a slope falling by 21 a chord at its nose) for a jump.
    eps, h = 1e-9, 1e-6
    for x0 in (0.0, 1.0):
        x = np.array([x0 - eps - h, x0 - eps, x0, x0 + eps, x0 + eps + h])
        yc, dyc = af.camber(x)
        assert abs(yc[1] - yc[2]) < 1e-8 and abs(yc[3] - yc[2]) < 1e-8  # the height is continuous
        assert abs(dyc[1] - dyc[3]) < 1e-6  # so is the slope
        before, after = (dyc[1] - dyc[0]) / h, (dyc[4] - dyc[3]) / h
        assert abs(before - after) < 1e-3  # and the second derivative
    far, _ = af.camber(np.array([-30.0, 31.0]))
    assert np.all(np.abs(far) < 1e-20)


@pytest.mark.parametrize(
    "name", ["2412", "4412", "6218", "6610", "2718", "23012", "21012", "22012", "24012", "25012"]
)
def test_curvature_radius_is_the_smallest_on_the_mean_line(name: str):
    af = from_designation(name)
    x = np.linspace(0.0, 1.0, 200001)
    _, dyc = af.camber(x)
    curvature = np.abs(np.gradient(dyc, x)) / (1.0 + dyc**2) ** 1.5
    assert 1.0 / curvature.max() == pytest.approx(af.curvature_radius(), rel=1e-3)
    assert Naca4.from_designation("0012").curvature_radius() == math.inf


def test_the_210_mean_line_is_most_curved_behind_its_leading_edge():
    # Ahead of x = r the radius is (1 + slope^2)^1.5 / (k1 (r - x)). Going aft, the denominator
    # falls, which grows the radius, and so does the slope, which shrinks it. On the 230 and the
    # other lines the first wins from the leading edge. The 210's nose is so steep (a slope of
    # 0.596) that the second wins at first: its radius is smallest at x = 0.007988, 0.072165
    # chords, against 0.075278 at x = 0 and 0.079702 at x = 0.02 (worked from the formula; the
    # place found by a search over two million points).
    af = Naca5(0.12, line="210")
    assert af.curvature_radius() == pytest.approx(0.072165, abs=1e-6)
    h = 1e-6
    for x, radius in ((0.007988, 0.072165), (0.0, 0.075278), (0.02, 0.079702)):
        _, dyc = af.camber(np.array([x, x + h, x + 2 * h]))
        second = (dyc[2] - dyc[0]) / (2.0 * h)
        assert (1.0 + dyc[1] ** 2) ** 1.5 / abs(second) == pytest.approx(radius, abs=1e-5)


def test_the_230_mean_line_is_most_curved_at_the_leading_edge():
    # Its slope there is 0.30508 (NACA's table) and its second derivative -k1 r = -3.2313, so the
    # radius is (1 + 0.30508^2)^1.5 / 3.2313 = 0.3537 chords, a little more than the 6218's 0.333
    # at its maximum camber. Along the chord the radius only grows, worked the same way: 0.3744
    # at x = 0.02 and 0.4275 at 0.05, and without bound towards x = r, where the line is straight.
    af = Naca5(0.12)
    assert af.curvature_radius() == pytest.approx(0.353671, abs=1e-6)
    h = 1e-5
    for x, radius in ((0.02, 0.374416), (0.05, 0.427521)):
        _, dyc = af.camber(np.array([x - h, x, x + h]))
        second = (dyc[2] - dyc[0]) / (2.0 * h)
        assert (1.0 + dyc[1] ** 2) ** 1.5 / abs(second) == pytest.approx(radius, abs=1e-5)


def test_camber_slope_is_the_derivative():
    af = Naca4.from_designation("4412")
    x = np.array([-1.3, -0.2, 0.1, 0.39, 0.41, 0.8, 1.2, 3.0])
    h = 1e-6
    numerical = (af.camber(x + h)[0] - af.camber(x - h)[0]) / (2 * h)
    assert np.allclose(af.camber(x)[1], numerical, atol=1e-8)


@pytest.mark.parametrize("name", ["4412", "23012", "21012", "25012"])
def test_surface_is_offset_at_right_angles_to_the_mean_line(name: str):
    af = from_designation(name)
    x = np.linspace(0.05, 0.95, 19)
    xu, yu = af.surface(x, upper=True)
    xl, yl = af.surface(x, upper=False)
    yc, dyc = af.camber(x)
    assert np.allclose(0.5 * (xu + xl), x) and np.allclose(0.5 * (yu + yl), yc)
    assert np.allclose(np.hypot(xu - xl, yu - yl), 2 * half_thickness(x, 0.12))
    assert np.allclose((xu - xl) * 1.0 + (yu - yl) * dyc, 0.0, atol=1e-15)


def test_invalid_sections_are_refused():
    for args in ((0.3, 0.4, 0.12), (0.02, 0.0, 0.12), (0.0, 0.4, 0.5), (0.0, 0.4, 0.12, 0.0)):
        with pytest.raises(ValueError):
            Naca4(*args)
