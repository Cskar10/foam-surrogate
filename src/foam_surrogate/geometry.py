"""NACA 4-digit and 5-digit airfoils with a sharp, closed trailing edge.

The thickness distribution is closed the way NASA's Turbulence Modeling Resource (TMR) closes
its NACA 0012: the standard polynomial is evaluated out to x = 1.008930411365, where it reaches
zero, and the result is scaled back to unit chord. A "12% thick" section is then 11.894% thick,
exactly as TMR's is, so the NACA 0012 check and the dataset share one definition.

Camber is the standard 4-digit mean line (``Naca4``) or one of the five simple mean lines of the
5-digit sections, the 210 to the 250 (``Naca5``), with the thickness applied at right angles to
it. The mean line is also defined ahead of the leading edge and behind the trailing edge, where
it leaves with the section's slope and curvature and decays back to the chord line. The mesh
generator uses that extension as the spine of the grid and as the wake cut.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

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
        m, p = self.m, self.p

        fore = (x >= 0.0) & (x <= p)
        yc[fore] = m / p**2 * (2.0 * p * x[fore] - x[fore] ** 2)
        dyc[fore] = 2.0 * m / p**2 * (p - x[fore])

        aft = (x > p) & (x <= 1.0)
        q = m / (1.0 - p) ** 2
        yc[aft] = q * ((1.0 - 2.0 * p) + 2.0 * p * x[aft] - x[aft] ** 2)
        dyc[aft] = 2.0 * q * (p - x[aft])

        nose = _MeanLineEnd(slope=2.0 * m / p, second_derivative=-2.0 * m / p**2)
        tail = _MeanLineEnd(slope=-2.0 * m / (1.0 - p), second_derivative=-2.0 * q)
        _extend(x, yc, dyc, nose, tail, self.decay)
        return yc, dyc

    def surface(self, x: ArrayLike, upper: bool = True) -> tuple[Array, Array]:
        """Surface point for the mean-line station ``x`` (0 to 1) on the upper or lower side."""
        x = np.asarray(x, dtype=float)
        return _offset(x, self.t, self.camber(x), upper)


#: The 230 mean line: a cubic ahead of x = R230 and a straight line behind it, scaled by K1_230
#: so that the design lift coefficient is 0.3; its maximum camber, 1.84% of the chord, lies at 15%
#: of it. With these standard constants it is NACA's table of the 230 mean line (NACA Report 824,
#: 1945) to one unit of the table's last digit, as a test checks.
R230 = 0.2025
K1_230 = 15.957

#: The simple mean lines of the 5-digit series by the three digits that name them, each a cubic
#: ahead of x = r and a straight line behind it, scaled by k1 so that its design lift coefficient
#: is 0.3: (r, k1) as NACA Report 537 (Jacobs and Pinkerton, 1935) gives them in its Table I, where
#: r is called m. Their maximum camber lies at 5, 10, 15, 20 and 25% of the chord. Each is NACA's
#: table of it (NACA Report 824) to one unit of the table's last digit, but for five values at
#: four stations near the noses of the 210, 220 and 250, which depart from the equations by less
#: than three units, as a test checks.
MEAN_LINES: dict[str, tuple[float, float]] = {
    "210": (0.0580, 361.4),
    "220": (0.1260, 51.64),
    "230": (R230, K1_230),
    "240": (0.2900, 6.643),
    "250": (0.3910, 3.230),
}


@dataclass(frozen=True)
class Naca5:
    """A NACA 5-digit section on unit chord, thickness ``t``, with the simple mean line ``line``:
    ``Naca5(0.12)`` is the NACA 23012, ``Naca5(0.12, line="210")`` the NACA 21012.

    The mean line is the 230 unless another of ``MEAN_LINES`` is named; the 230 series is the
    dataset's out-of-distribution family. The thickness is the 4-digit one, closed as TMR closes
    it, at right angles to the mean line. ``decay`` is as for ``Naca4``, except that the mesh
    generator keeps it as it is for the 210 and 220, which it bends in a layer (``cgrid.bend``).
    """

    t: float
    decay: float = 0.5
    line: str = "230"

    def __post_init__(self) -> None:
        if not 0.02 <= self.t <= 0.4:
            raise ValueError(f"thickness t = {self.t} is outside [0.02, 0.4]")
        if self.decay <= 0.0:
            raise ValueError("decay must be positive")
        if self.line not in MEAN_LINES:
            raise ValueError(f"not a simple 5-digit mean line: {self.line!r}")

    @classmethod
    def from_designation(cls, digits: str) -> Naca5:
        """``"23012"`` gives the 230 mean line, 12% thick; ``"21012"`` the 210."""
        if len(digits) != 5 or not digits.isdigit() or digits[:3] not in MEAN_LINES:
            raise ValueError(f"not a NACA 5-digit designation with a simple mean line: {digits!r}")
        return cls(int(digits[3:]) / 100.0, line=digits[:3])

    @property
    def symmetric(self) -> bool:
        return False

    def curvature_radius(self) -> float:
        """Smallest radius of curvature of the mean line on the section, in chords.

        Behind x = r the mean line is straight. Ahead of it, in u = r - x, its slope is
        k1 (u^2 / 2 - r^3 / 6) and its second derivative -k1 u, so the radius is
        (1 + slope^2)^1.5 / (k1 u), without bound as u falls to zero. It has one turning point in
        u > 0, a minimum, where 3 slope k1 u^2 = 1 + slope^2: with c = k1 r^3 / 6, at
        k1 u^2 = 2 (2c + sqrt(9c^2 + 5)) / 5. That lies on the section (u < r) for the 210 alone,
        whose nose is the steepest. For the other lines it lies ahead of the leading edge, so the
        radius grows all the way from the leading edge and is smallest there.
        """
        r, k1 = MEAN_LINES[self.line]
        c = k1 * r**3 / 6.0
        turn = 2.0 * (2.0 * c + math.sqrt(9.0 * c * c + 5.0)) / 5.0  # k1 u^2 at the minimum
        if turn < k1 * r * r:
            slope = turn / 2.0 - c
            return float((1.0 + slope**2) ** 1.5 / math.sqrt(turn * k1))
        slope = k1 / 6.0 * r**2 * (3.0 - r)
        return float((1.0 + slope**2) ** 1.5 / (k1 * r))

    def camber(self, x: ArrayLike) -> tuple[Array, Array]:
        """Mean line ``yc`` and its slope at any real ``x``, on and beyond the section."""
        x = np.asarray(x, dtype=float)
        yc = np.zeros_like(x)
        dyc = np.zeros_like(x)
        r, k1 = MEAN_LINES[self.line]
        k = k1 / 6.0

        fore = (x >= 0.0) & (x < r)
        xf = x[fore]
        yc[fore] = k * (xf**3 - 3.0 * r * xf**2 + r**2 * (3.0 - r) * xf)
        dyc[fore] = k * (3.0 * xf**2 - 6.0 * r * xf + r**2 * (3.0 - r))

        aft = (x >= r) & (x <= 1.0)
        yc[aft] = k * r**3 * (1.0 - x[aft])
        dyc[aft] = -k * r**3

        nose = _MeanLineEnd(slope=k * r**2 * (3.0 - r), second_derivative=-6.0 * k * r)
        tail = _MeanLineEnd(slope=-k * r**3, second_derivative=0.0)
        _extend(x, yc, dyc, nose, tail, self.decay)
        return yc, dyc

    def surface(self, x: ArrayLike, upper: bool = True) -> tuple[Array, Array]:
        """Surface point for the mean-line station ``x`` (0 to 1) on the upper or lower side."""
        x = np.asarray(x, dtype=float)
        return _offset(x, self.t, self.camber(x), upper)


#: A section the grid generator takes: one of the 4-digit family or of the 5-digit series.
Section = Naca4 | Naca5


def from_designation(digits: str) -> Section:
    """A section by its NACA designation: four digits, or five for the 5-digit series."""
    if len(digits) == 5:
        return Naca5.from_designation(digits)
    return Naca4.from_designation(digits)


class _MeanLineEnd(NamedTuple):
    """The slope and the second derivative of a mean line at one end of its section."""

    slope: float
    second_derivative: float


def _offset(x: Array, t: float, camber: tuple[Array, Array], upper: bool) -> tuple[Array, Array]:
    """The surface points of the stations ``x``: the half thickness at right angles to the mean
    line, whose height and slope there are ``camber``."""
    yt = half_thickness(x, t)
    yc, dyc = camber
    theta = np.arctan(dyc)
    sign = 1.0 if upper else -1.0
    return x - sign * yt * np.sin(theta), yc + sign * yt * np.cos(theta)


def _extend(
    x: Array, yc: Array, dyc: Array, nose: _MeanLineEnd, tail: _MeanLineEnd, decay: float
) -> None:
    """Extend a mean line ahead of the leading edge and behind the trailing edge, in place.

    Each extension leaves with the mean line's slope and second derivative at its end of the
    section, ``nose`` at x = 0 and ``tail`` at x = 1, and decays back to the chord line over
    ``decay`` chords.
    """
    # Ahead of the leading edge: (a x + b x^2) exp(x / decay) matches the slope a and the second
    # derivative at x = 0 and decays upstream.
    ahead = x < 0.0
    a = nose.slope
    b = 0.5 * (nose.second_derivative - 2.0 * a / decay)
    xa = x[ahead]
    e = np.exp(xa / decay)
    yc[ahead] = (a * xa + b * xa**2) * e
    dyc[ahead] = (a + 2.0 * b * xa) * e + (a * xa + b * xa**2) * e / decay

    # Behind the trailing edge, in u = x - 1: (a u + b u^2) exp(-u / decay), matching the slope a
    # and the second derivative at the trailing edge.
    behind = x > 1.0
    a = tail.slope
    b = 0.5 * (tail.second_derivative + 2.0 * a / decay)
    u = x[behind] - 1.0
    e = np.exp(-u / decay)
    yc[behind] = (a * u + b * u**2) * e
    dyc[behind] = (a + 2.0 * b * u) * e - (a * u + b * u**2) * e / decay
