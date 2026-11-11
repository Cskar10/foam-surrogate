"""NACA 4-digit airfoils with a sharp, closed trailing edge.

The thickness distribution is closed the way NASA's Turbulence Modeling Resource (TMR) closes
its NACA 0012: the standard polynomial is evaluated out to x = 1.008930411365, where it reaches
zero, and the result is scaled back to unit chord. A "12% thick" section is then 11.894% thick,
exactly as TMR's is, so the NACA 0012 check and the dataset share one definition.

Camber is the standard 4-digit mean line, with the thickness applied at right angles to it. The
mean line is also defined ahead of the leading edge and behind the trailing edge, where it leaves
with the section's slope and curvature and decays back to the chord line. The mesh generator
uses that extension as the spine of the grid and as the wake cut.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

#: The x at which the standard thickness polynomial closes; TMR scales the chord back by this.
CLOSURE = 1.008930411365

_A0, _A1, _A2, _A3, _A4 = 0.2969, -0.1260, -0.3516, 0.2843, -0.1015

Array = NDArray[np.float64]


def half_thickness(x: ArrayLike, t: float) -> Array:
    """Half thickness at chord fraction ``x`` (0 to 1) for a nominal thickness ``t`` (0.12 = 12%).

    Zero at x = 1 by construction; ``x`` outside [0, 1] gives zero.
    """
    x = np.asarray(x, dtype=float)
    xs = CLOSURE * np.clip(x, 0.0, 1.0)
    poly = _A0 * np.sqrt(xs) + xs * (_A1 + xs * (_A2 + xs * (_A3 + xs * _A4)))
    y = (5.0 * t / CLOSURE) * poly
    return np.where((x <= 0.0) | (x >= 1.0), 0.0, np.maximum(y, 0.0))


def leading_edge_radius(t: float) -> float:
    """Radius of the leading edge: the half thickness starts as sqrt(2 r x)."""
    a = 5.0 * t * _A0 / np.sqrt(CLOSURE)
    return float(0.5 * a * a)


@dataclass(frozen=True)
class Naca4:
    """A NACA 4-digit section on unit chord: maximum camber ``m`` at ``p``, thickness ``t``.

    ``Naca4(0.02, 0.4, 0.12)`` is the NACA 2412. ``decay`` is the length, in chords, over which
    the extended mean line returns to the chord line outside the section; the mesh generator
    shortens it for a strongly curved mean line (``cgrid.GridFamily.bend_extent``).
    """

    m: float
    p: float
    t: float
    decay: float = 0.5

    def __post_init__(self) -> None:
        if not 0.0 <= self.m < 0.2:
            raise ValueError(f"maximum camber m = {self.m} is outside [0, 0.2)")
        if self.m > 0.0 and not 0.05 <= self.p <= 0.95:
            raise ValueError(f"camber position p = {self.p} is outside [0.05, 0.95]")
        if not 0.02 <= self.t <= 0.4:
            raise ValueError(f"thickness t = {self.t} is outside [0.02, 0.4]")
        if self.decay <= 0.0:
            raise ValueError("decay must be positive")

    @classmethod
    def from_designation(cls, digits: str) -> Naca4:
        """``"2412"`` gives 2% camber at 40% chord, 12% thick."""
        if len(digits) != 4 or not digits.isdigit():
            raise ValueError(f"not a NACA 4-digit designation: {digits!r}")
        m, p, t = int(digits[0]) / 100.0, int(digits[1]) / 10.0, int(digits[2:]) / 100.0
        if (m == 0.0) != (p == 0.0):
            raise ValueError(f"camber and its position must both be zero or neither: {digits!r}")
        return cls(m, p if m > 0.0 else 0.4, t)

    @property
    def symmetric(self) -> bool:
        return self.m == 0.0

    def curvature_radius(self) -> float:
        """Smallest radius of curvature of the mean line on the section, in chords.

        The mean line is two parabolas, with second derivatives -2m/p^2 ahead of ``p`` and
        -2m/(1-p)^2 behind it. The curvature of each is largest where its slope is zero, at
        x = p, so the smallest radius is min(p, 1-p)^2 / (2m). Infinite for a symmetric section.
        """
        if self.symmetric:
            return math.inf
        return min(self.p, 1.0 - self.p) ** 2 / (2.0 * self.m)

    def camber(self, x: ArrayLike) -> tuple[Array, Array]:
        """Mean line ``yc`` and its slope at any real ``x``, on and beyond the section."""
        x = np.asarray(x, dtype=float)
        yc = np.zeros_like(x)
        dyc = np.zeros_like(x)
        if self.symmetric:
            return yc, dyc
        m, p, lam = self.m, self.p, self.decay

        fore = (x >= 0.0) & (x <= p)
        yc[fore] = m / p**2 * (2.0 * p * x[fore] - x[fore] ** 2)
        dyc[fore] = 2.0 * m / p**2 * (p - x[fore])

        aft = (x > p) & (x <= 1.0)
        q = m / (1.0 - p) ** 2
        yc[aft] = q * ((1.0 - 2.0 * p) + 2.0 * p * x[aft] - x[aft] ** 2)
        dyc[aft] = 2.0 * q * (p - x[aft])

        # Ahead of the leading edge: (a x + b x^2) exp(x / lam) matches the slope 2m/p and the
        # second derivative -2m/p^2 at x = 0 and decays upstream.
        ahead = x < 0.0
        a = 2.0 * m / p
        b = 0.5 * (-2.0 * m / p**2 - 2.0 * a / lam)
        xa = x[ahead]
        e = np.exp(xa / lam)
        yc[ahead] = (a * xa + b * xa**2) * e
        dyc[ahead] = (a + 2.0 * b * xa) * e + (a * xa + b * xa**2) * e / lam

        # Behind the trailing edge, in u = x - 1: (a u + b u^2) exp(-u / lam), matching the slope
        # -2m/(1-p) and the second derivative -2m/(1-p)^2 at the trailing edge.
        behind = x > 1.0
        a = -2.0 * m / (1.0 - p)
        b = 0.5 * (-2.0 * q + 2.0 * a / lam)
        u = x[behind] - 1.0
        e = np.exp(-u / lam)
        yc[behind] = (a * u + b * u**2) * e
        dyc[behind] = (a + 2.0 * b * u) * e - (a * u + b * u**2) * e / lam
        return yc, dyc

    def surface(self, x: ArrayLike, upper: bool = True) -> tuple[Array, Array]:
        """Surface point for the mean-line station ``x`` (0 to 1) on the upper or lower side."""
        x = np.asarray(x, dtype=float)
        yt = half_thickness(x, self.t)
        yc, dyc = self.camber(x)
        theta = np.arctan(dyc)
        sign = 1.0 if upper else -1.0
        return x - sign * yt * np.sin(theta), yc + sign * yt * np.cos(theta)
