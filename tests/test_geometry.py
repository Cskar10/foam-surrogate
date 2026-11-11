"""The airfoil definition: NASA TMR's closed NACA 0012, and the 4-digit mean line."""

import math

import numpy as np
import pytest
from numpy.typing import NDArray

from foam_surrogate.geometry import CLOSURE, Naca4, half_thickness, leading_edge_radius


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


def test_camber_line_of_the_2412():
    af = Naca4.from_designation("2412")
    yc, dyc = af.camber(np.array([0.0, 0.4, 1.0]))
    assert np.allclose(yc, [0.0, 0.02, 0.0], atol=1e-15)
    assert np.allclose(dyc, [0.1, 0.0, -2 * 0.02 / 0.6], atol=1e-15)


@pytest.mark.parametrize("name", ["2412", "4412", "6309", "2718"])
def test_camber_extension_is_smooth_and_decays(name: str):
    af = Naca4.from_designation(name)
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


@pytest.mark.parametrize("name", ["2412", "4412", "6218", "6610", "2718"])
def test_curvature_radius_is_the_smallest_on_the_mean_line(name: str):
    af = Naca4.from_designation(name)
    x = np.linspace(0.0, 1.0, 200001)
    _, dyc = af.camber(x)
    curvature = np.abs(np.gradient(dyc, x)) / (1.0 + dyc**2) ** 1.5
    assert 1.0 / curvature.max() == pytest.approx(af.curvature_radius(), rel=1e-3)
    assert Naca4.from_designation("0012").curvature_radius() == math.inf


def test_camber_slope_is_the_derivative():
    af = Naca4.from_designation("4412")
    x = np.array([-1.3, -0.2, 0.1, 0.39, 0.41, 0.8, 1.2, 3.0])
    h = 1e-6
    numerical = (af.camber(x + h)[0] - af.camber(x - h)[0]) / (2 * h)
    assert np.allclose(af.camber(x)[1], numerical, atol=1e-8)


def test_surface_is_offset_at_right_angles_to_the_mean_line():
    af = Naca4.from_designation("4412")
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
