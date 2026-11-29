"""The airfoil definition: NASA TMR's closed NACA 0012, and the 4-digit and 230 mean lines."""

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

#: NACA's table of the 230 mean line (NACA Report 824, Abbott, von Doenhoff and Stivers, 1945,
#: "NACA mean line 230"; NTRS 19930090976): heights in percent of the chord at stations in
#: percent of the chord, and its slopes, at the stations where the scan reads clearly and behind
#: x = r, where the mean line is straight.
MEAN_LINE_230 = {
    0.0: 0.0, 1.25: 0.357, 2.5: 0.666, 5.0: 1.155, 7.5: 1.492, 10.0: 1.701, 15.0: 1.838,
    20.0: 1.767, 25.0: 1.656, 30.0: 1.546, 40.0: 1.325, 50.0: 1.104, 60.0: 0.883, 70.0: 0.662,
    80.0: 0.442, 90.0: 0.221, 100.0: 0.0,
}  # fmt: skip
SLOPE_230 = {
    0.0: 0.30508, 1.25: 0.26594, 2.5: 0.22929, 5.0: 0.16347, 30.0: -0.02208, 70.0: -0.02208,
}  # fmt: skip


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
    assert Naca5.from_designation("23012") == Naca5(0.12) and not Naca5(0.12).symmetric
    for bad in ("2301", "230123", "abcde", "23112", "24012", "13012"):
        with pytest.raises(ValueError):
            Naca5.from_designation(bad)
    # Either family by its designation: four digits, or five for the 230 series.
    assert from_designation("2412") == Naca4(0.02, 0.4, 0.12)
    assert from_designation("23018") == Naca5(0.18)
    with pytest.raises(ValueError):
        from_designation("24012")


def test_the_230_mean_line_is_naca_s_table():
    af = Naca5(0.12)
    x = np.array(list(MEAN_LINE_230)) / 100.0
    yc, _ = af.camber(x)
    # The table gives heights to 0.001% of the chord and slopes to 0.00001.
    assert np.allclose(100.0 * yc, list(MEAN_LINE_230.values()), rtol=0, atol=0.001)
    _, dyc = af.camber(np.array(list(SLOPE_230)) / 100.0)
    assert np.allclose(dyc, list(SLOPE_230.values()), rtol=0, atol=1e-5)
    # The maximum camber lies at 15% of the chord, where the designation's second digit puts it.
    x = np.linspace(0.0, 1.0, 100001)
    assert x[af.camber(x)[0].argmax()] == pytest.approx(0.15, abs=2e-4)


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


@pytest.mark.parametrize("name", ["2412", "4412", "6309", "2718", "23012", "23018"])
def test_camber_extension_is_smooth_and_decays(name: str):
    af = from_designation(name)
    h = 1e-5
    for x0 in (0.0, 1.0):
        x = np.array([x0 - 2 * h, x0 - h, x0, x0 + h, x0 + 2 * h])
        yc, dyc = af.camber(x)
        assert abs(dyc[1] - dyc[3]) < 10 * h  # the slope is continuous
        curvature_before = (yc[0] - 2 * yc[1] + yc[2]) / h**2
        curvature_after = (yc[2] - 2 * yc[3] + yc[4]) / h**2
        assert abs(curvature_before - curvature_after) < 1e-3  # and so is the second derivative
    far, _ = af.camber(np.array([-30.0, 31.0]))
    assert np.all(np.abs(far) < 1e-20)


@pytest.mark.parametrize("name", ["2412", "4412", "6218", "6610", "2718", "23012"])
def test_curvature_radius_is_the_smallest_on_the_mean_line(name: str):
    af = from_designation(name)
    x = np.linspace(0.0, 1.0, 200001)
    _, dyc = af.camber(x)
    curvature = np.abs(np.gradient(dyc, x)) / (1.0 + dyc**2) ** 1.5
    assert 1.0 / curvature.max() == pytest.approx(af.curvature_radius(), rel=1e-3)
    assert Naca4.from_designation("0012").curvature_radius() == math.inf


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


@pytest.mark.parametrize("name", ["4412", "23012"])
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
