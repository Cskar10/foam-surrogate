"""Thin-airfoil theory's numbers of a mean line (``foam_surrogate.thin_airfoil``), against closed
forms worked out by hand from each mean line's equation, and the inputs S0 takes from them.

The closed forms: at x = (1 - cos theta)/2, a mean line's slope is a sum of cos(k theta) for k up
to 2 on each of its pieces, so each integral thin-airfoil theory takes over theta is a sum of
integrals of cos(k theta) cos(n theta), whose antiderivatives are elementary (``integral``).
Theory: alpha_L0 = -(1/pi) int slope (cos theta - 1), A_n = (2/pi) int slope cos(n theta),
Cm about the quarter chord (pi/4)(A2 - A1), and the design lift, at the angle where A0 is zero,
pi A1.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest

from foam_surrogate import scalar, thin_airfoil
from foam_surrogate.geometry import MEAN_LINES, Naca4, Naca5

DESIGN = Path(__file__).resolve().parent.parent / "studies" / "dataset" / "design.csv"

#: A piece of a mean line's slope: its cosine coefficients (of cos 0, cos theta and cos 2 theta)
#: between two angles.
Piece = tuple[tuple[float, float, float], float, float]


def integral(pieces: list[Piece], n: int) -> float:
    """The integral over the pieces of the slope times cos(n theta), from the antiderivatives of
    cos(k theta) cos(n theta)."""

    def antiderivative(k: int, theta: float) -> float:
        if k == n == 0:
            return theta
        if k == n:
            return theta / 2.0 + math.sin(2 * n * theta) / (4 * n)
        return math.sin((k - n) * theta) / (2 * (k - n)) + math.sin((k + n) * theta) / (2 * (k + n))

    return sum(
        c * (antiderivative(k, b) - antiderivative(k, a))
        for coefficients, a, b in pieces
        for k, c in enumerate(coefficients)
    )


def closed_form(pieces: list[Piece]) -> tuple[float, float, float]:
    """The zero-lift angle in degrees, the quarter-chord moment and the design lift."""
    i0, i1, i2 = (integral(pieces, n) for n in range(3))
    a1, a2 = 2.0 / math.pi * i1, 2.0 / math.pi * i2
    return math.degrees(-(i1 - i0) / math.pi), math.pi / 4.0 * (a2 - a1), math.pi * a1


def four_digit(m: float, p: float) -> list[Piece]:
    """The 4-digit mean line: slope K (p - x) with K = 2m/p^2 ahead of p and 2m/(1 - p)^2 behind
    it; at x = (1 - cos theta)/2 that is K (p - 1/2) + (K/2) cos theta, and x = p at
    theta = acos(1 - 2p)."""
    knot = math.acos(1.0 - 2.0 * p)
    fore, aft = 2.0 * m / p**2, 2.0 * m / (1.0 - p) ** 2
    return [
        ((fore * (p - 0.5), fore / 2.0, 0.0), 0.0, knot),
        ((aft * (p - 0.5), aft / 2.0, 0.0), knot, math.pi),
    ]


@pytest.mark.parametrize(
    ("m", "p"),
    [(0.02, 0.4), (0.04, 0.4), (0.06, 0.2), (0.01, 0.6), (0.0347, 0.2731), (0.0599, 0.5996)],
)
def test_a_4_digit_line_s_numbers_are_the_closed_form_s(m: float, p: float):
    found = thin_airfoil.numbers(Naca4(m, p, 0.12))
    expected = closed_form(four_digit(m, p))
    assert found.zero_lift_deg == pytest.approx(expected[0], rel=1e-12, abs=1e-15)
    assert found.moment == pytest.approx(expected[1], rel=1e-12, abs=1e-15)
    assert found.design_lift == pytest.approx(expected[2], rel=1e-12, abs=1e-15)


def test_the_zero_lift_angles_are_those_of_the_palmo_study_s_table():
    # studies/palmo/README.md's table gives thin-airfoil theory's zero-lift angle of the NACA 2412
    # and 4412 as -2.077 and -4.154 degrees, by the trapezoidal rule on 20,001 points.
    assert round(thin_airfoil.numbers(Naca4(0.02, 0.4, 0.12)).zero_lift_deg, 3) == -2.077
    assert round(thin_airfoil.numbers(Naca4(0.04, 0.4, 0.12)).zero_lift_deg, 3) == -4.154


@pytest.mark.parametrize("p", [0.0, 0.4, 1.1])
def test_a_symmetric_section_has_no_zero_lift_angle_moment_or_design_lift(p: float):
    found = thin_airfoil.numbers(Naca4(0.0, p, 0.12))  # p is unused, and Naca4 takes any
    assert (found.zero_lift_deg, found.moment, found.design_lift) == (0.0, 0.0, 0.0)
    for value in found:
        assert math.copysign(1.0, value) == 1.0  # not -0.0


def five_digit(line: str) -> list[Piece]:
    """A 5-digit simple mean line: slope (k1/6)(3x^2 - 6rx + r^2 (3 - r)) ahead of r and
    -k1 r^3/6 behind it. At x = (1 - cos theta)/2, 3x^2 = 9/8 - (3/2) cos theta + (3/8) cos 2 theta
    and -6rx = -3r + 3r cos theta, so the slope ahead of r is (k1/6)((9/8 - 3r + 3r^2 - r^3)
    + (3r - 3/2) cos theta + (3/8) cos 2 theta); x = r at theta = acos(1 - 2r)."""
    r, k1 = MEAN_LINES[line]
    knot = math.acos(1.0 - 2.0 * r)
    k = k1 / 6.0
    fore = (k * (9.0 / 8.0 - 3.0 * r + 3.0 * r**2 - r**3), k * (3.0 * r - 1.5), k * 3.0 / 8.0)
    return [(fore, 0.0, knot), ((-k * r**3, 0.0, 0.0), knot, math.pi)]


@pytest.mark.parametrize("line", sorted(MEAN_LINES))
def test_each_5_digit_line_s_numbers_are_the_closed_form_s(line: str):
    for t in (0.08, 0.18):  # the thickness plays no part
        found = thin_airfoil.numbers(Naca5(t, line=line))
        expected = closed_form(five_digit(line))
        assert found.zero_lift_deg == pytest.approx(expected[0], rel=1e-12)
        assert found.moment == pytest.approx(expected[1], rel=1e-12)
        assert found.design_lift == pytest.approx(expected[2], rel=1e-12)


def test_the_230_s_design_lift_is_0_3():
    # The 5-digit series' mean lines are scaled to a design lift coefficient of 0.3 (NACA Report
    # 537); with the 230's constants as written (r 0.2025, k1 15.957) it is 0.30004.
    assert thin_airfoil.numbers(Naca5(0.12)).design_lift == pytest.approx(0.3, abs=1e-4)


def test_a_4_digit_section_s_peak_is_its_m_and_p():
    assert thin_airfoil.peak(Naca4(0.0347, 0.2731, 0.12)) == (0.0347, 0.2731)


@pytest.mark.parametrize("line", sorted(MEAN_LINES))
def test_a_5_digit_line_s_peak_is_its_highest_point(line: str):
    # Found on a grid of 2,000,001 stations, apart from the slope's root the code takes.
    x = np.linspace(0.0, 1.0, 2_000_001)
    height = Naca5(0.12, line=line).camber(x)[0]
    m, p = thin_airfoil.peak(Naca5(0.12, line=line))
    assert p == pytest.approx(x[np.argmax(height)], abs=1e-6)
    assert m == pytest.approx(height.max(), abs=1e-12)
    assert thin_airfoil.peak(Naca5(0.18, line=line)) == (m, p)  # the thickness plays no part


def test_the_230_s_peak_is_the_one_the_committed_s0_was_given():
    # prereg.md, "The data": the scalar surrogates take the 230 mean line's peak, as
    # scalar.mean_line_peak works it out; the same numbers, to the bit.
    assert thin_airfoil.peak(Naca5(0.12)) == scalar.mean_line_peak()


def row(family: str, m: str = "", p: str = "", t: str = "0.12") -> dict[str, str]:
    return {"family": family, "m": m, "p": p, "t": t, "alpha_deg": "3.5", "reynolds": "2500000.0"}


def test_a_row_s_section_is_its_family_s():
    assert thin_airfoil.section_of(row("4-digit", "0.02", "0.4")) == Naca4(0.02, 0.4, 0.12)
    assert thin_airfoil.section_of(row("230xx", t="0.15")) == Naca5(0.15)
    for line in ("210", "220", "240", "250"):
        assert thin_airfoil.section_of(row(f"{line}xx")) == Naca5(0.12, line=line)


@pytest.mark.parametrize(
    ("given", "refusal"),
    [
        (row("4-digit", "0.02", ""), "a 4-digit row needs m and p"),
        (row("4-digit", "", "0.4"), "a 4-digit row needs m and p"),
        (row("210xx", "0.02", "0.4"), "a 5-digit row has no m or p"),
        (row("210xx", "", "0.4"), "a 5-digit row has no m or p"),
        (row("260xx"), "not a family"),
        (row("5-digit"), "not a family"),
        (row("210"), "not a family"),
    ],
)
def test_a_row_of_no_family_or_with_the_wrong_camber_inputs_is_refused(
    given: dict[str, str], refusal: str
):
    with pytest.raises(ValueError, match=refusal):
        thin_airfoil.section_of(given)


def test_s0_thin_s_inputs_are_the_zero_lift_angle_the_moment_t_the_angle_and_log10_re():
    rows = [row("4-digit", "0.02", "0.4", t="0.1"), row("220xx", t="0.16")]
    found = thin_airfoil.inputs(rows)
    assert found.shape == (2, 5)
    for k, pieces in enumerate((four_digit(0.02, 0.4), five_digit("220"))):
        zero_lift, moment, _ = closed_form(pieces)
        assert found[k, 0] == pytest.approx(zero_lift, rel=1e-12)
        assert found[k, 1] == pytest.approx(moment, rel=1e-12)
    assert found[:, 2:].tolist() == [[0.1, 3.5, math.log10(2.5e6)], [0.16, 3.5, math.log10(2.5e6)]]
    assert thin_airfoil.INPUTS == ("zero_lift_deg", "moment", "t", "alpha_deg", "log10_reynolds")


def test_the_committed_s0_s_inputs_give_each_5_digit_line_its_own_peak():
    rows = [row(f"{line}xx") for line in ("210", "220", "240", "250")]
    found = thin_airfoil.peak_inputs(rows)
    for k, line in enumerate(("210", "220", "240", "250")):
        m, p = thin_airfoil.peak(Naca5(0.12, line=line))
        assert found[k].tolist() == [m, p, 0.12, 3.5, math.log10(2.5e6)]
    # Not the 230's, which scalar.inputs gives every row with no m and p.
    assert not np.isin(found[:, :2], scalar.inputs([row("230xx")])[:, :2]).any()


def test_the_committed_s0_s_inputs_of_the_dataset_s_rows_are_those_it_was_given():
    # The design holds no label: its 230xx rows, and the first 50 training rows, through both.
    with DESIGN.open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["set"] == "230xx" or (r["set"] == "train" and int(r["name"][-3:]) <= 50)
        ]
    assert len(rows) == 80
    assert np.array_equal(thin_airfoil.peak_inputs(rows), scalar.inputs(rows))
