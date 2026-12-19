"""Thin-airfoil theory's numbers of a mean line, and the inputs the camber study's two scalar
surrogates take (``studies/camber/README.md``).

Inviscid thin-airfoil theory reduces a mean line to a few integrals of its slope over
x = (1 - cos theta)/2, theta from 0 to pi: the zero-lift angle
alpha_L0 = -(1/pi) int slope (cos theta - 1), the coefficients A_n = (2/pi) int slope cos(n theta),
the moment about the quarter chord (pi/4)(A2 - A1), and the design lift, the lift at the angle
where A0 is zero, pi A1. Each is worked out here from the section's own ``camber``, the mean line
the grid generator builds the section on, by Gauss-Legendre quadrature in theta on each piece of
the mean line, split where it changes from one formula to the next (at p on a 4-digit line, where
its curvature jumps; at r on a 5-digit one, where the rate of change of its curvature does), so
that each piece's integrand is smooth and the quadrature exact to rounding. A symmetric section's
mean line is the chord, and its numbers are zero.

The study's two surrogates are S0's recipe (prereg.md, "The surrogates") on two sets of inputs.
The committed S0 takes m, p, t, alpha and log10 Re, and a 5-digit section, which has no m or p of
its own, its mean line's peak (``peak_inputs``): for the 230 that is what ``scalar.inputs``
gives it, and for the other lines their own peak, where ``scalar.inputs`` would give every row
with no m and p the 230's. S0-thin takes the mean line's zero-lift angle and quarter-chord moment
in place of m and p (``inputs``).
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from functools import cache
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from foam_surrogate.geometry import MEAN_LINES, Naca4, Naca5, Section

Array = NDArray[np.float64]

#: Gauss-Legendre points on each piece of a mean line.
POINTS = 64
#: S0-thin's inputs, in their column order.
INPUTS = ("zero_lift_deg", "moment", "t", "alpha_deg", "log10_reynolds")


class ThinAirfoil(NamedTuple):
    """A mean line's numbers in thin-airfoil theory: its zero-lift angle in degrees, its moment
    coefficient about the quarter chord, and its design lift coefficient."""

    zero_lift_deg: float
    moment: float
    design_lift: float


def knot(section: Section) -> float:
    """Where the section's mean line changes from one formula to the next, in chords: p on a
    4-digit line, r on a 5-digit one."""
    if isinstance(section, Naca4):
        return section.p
    return MEAN_LINES[section.line][0]


def peak(section: Section) -> tuple[float, float]:
    """The section's maximum camber and its position, in chords: m and p for a 4-digit section.
    A 5-digit mean line is k1/6 (x^3 - 3 r x^2 + r^2 (3 - r) x) ahead of x = r, whose slope is
    zero at x = r (1 - sqrt(r / 3)), and the height there is what ``Naca5`` gives: for the 230,
    to the bit what ``scalar.mean_line_peak`` gives the committed surrogates (prereg.md, "The
    data")."""
    if isinstance(section, Naca4):
        return section.m, section.p
    r = MEAN_LINES[section.line][0]
    x = r * (1.0 - math.sqrt(r / 3.0))
    height = section.camber(np.array([x]))[0]
    return float(height[0]), x


@cache
def _gauss_legendre() -> tuple[Array, Array]:
    return np.polynomial.legendre.leggauss(POINTS)


def numbers(section: Section) -> ThinAirfoil:
    """The section's mean line's zero-lift angle, quarter-chord moment and design lift."""
    if isinstance(section, Naca4) and section.m == 0.0:  # its p, unused, may lie anywhere
        return ThinAirfoil(0.0, 0.0, 0.0)
    nodes, weights = _gauss_legendre()
    split = math.acos(1.0 - 2.0 * knot(section))
    integrals = [0.0, 0.0, 0.0]  # of slope, slope cos(theta) and slope cos(2 theta)
    for a, b in ((0.0, split), (split, math.pi)):
        theta = 0.5 * (b - a) * nodes + 0.5 * (b + a)
        slope = section.camber(0.5 * (1.0 - np.cos(theta)))[1]
        for n in range(3):
            integrals[n] += 0.5 * (b - a) * float(np.sum(weights * slope * np.cos(n * theta)))
    a1, a2 = 2.0 / math.pi * integrals[1], 2.0 / math.pi * integrals[2]
    zero_lift = -math.degrees((integrals[1] - integrals[0]) / math.pi)
    # + 0.0: a symmetric section's -0.0 is 0.0.
    return ThinAirfoil(zero_lift + 0.0, math.pi / 4.0 * (a2 - a1) + 0.0, math.pi * a1 + 0.0)


def section_of(row: Mapping[str, str]) -> Section:
    """The section of a row of a design or a manifest, by its family: ``4-digit`` (its m, p and
    t), or one of the 5-digit series' simple mean lines, ``230xx`` as the dataset names its set
    and ``210xx``, ``220xx``, ``240xx`` and ``250xx`` as the camber study names its own (its t,
    and no m or p)."""
    family = row["family"]
    t = float(row["t"])
    if family == "4-digit":
        if not (row["m"] and row["p"]):
            raise ValueError(f"a 4-digit row needs m and p: {dict(row)!r}")
        return Naca4(float(row["m"]), float(row["p"]), t)
    found = re.fullmatch(r"(\d{3})xx", family)
    if found is None or found[1] not in MEAN_LINES:
        raise ValueError(f"not a family of the 4-digit or 5-digit series: {family!r}")
    if row["m"] or row["p"]:
        raise ValueError(f"a 5-digit row has no m or p of its own: {dict(row)!r}")
    return Naca5(t, line=found[1])


def _rest(row: Mapping[str, str]) -> list[float]:
    """t, the angle of attack and log10 Re, as ``scalar.inputs`` gives them."""
    return [float(row["t"]), float(row["alpha_deg"]), math.log10(float(row["reynolds"]))]


def inputs(rows: Iterable[Mapping[str, str]]) -> Array:
    """S0-thin's five inputs of rows (``INPUTS``), one row each: the zero-lift angle in degrees and
    the quarter-chord moment of the row's mean line, t, the angle of attack and log10 Re."""
    out: list[list[float]] = []
    for row in rows:
        found = numbers(section_of(row))
        out.append([found.zero_lift_deg, found.moment, *_rest(row)])
    return np.array(out, dtype=float).reshape(-1, len(INPUTS))


def peak_inputs(rows: Iterable[Mapping[str, str]]) -> Array:
    """The committed S0's five inputs of rows (``scalar.INPUTS``), one row each: m, p, t, the angle
    of attack and log10 Re, a 5-digit row's m and p its own mean line's peak."""
    out = [[*peak(section_of(row)), *_rest(row)] for row in rows]
    return np.array(out, dtype=float).reshape(-1, len(INPUTS))
