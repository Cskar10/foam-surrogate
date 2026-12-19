"""Structured C-grids around NACA 4-digit and 5-digit sections, as exact refinement families.

The grid is a closed-form mapping from the unit square to the flow domain, so every level of a
family samples one continuous grid and the levels are geometrically similar by construction.

The mapping has three steps:

1. Index space to the ``w`` plane. Streamwise, ``xi`` runs from the lower outflow, around the
   section, to the upper outflow, clustered at the leading and trailing edges. Wall-normal,
   ``eta`` runs from the surface (or the wake cut) to the outer boundary with a constant growth
   rate, started so that the first cell has the same height all along the section.
2. ``w`` plane to the straightened plane, ``zeta = x0 + w**2``, with ``x0`` at the focus of the
   leading-edge parabola. This is the conformal map of parabolic coordinates: lines of constant
   ``eta`` wrap the section as a C, lines of constant ``xi`` cross them at right angles, and the
   square-root shape of the leading edge becomes nearly flat in ``w``.
3. Straightened plane to the physical plane: the real axis is bent onto the extended mean line
   and the offset is applied at right angles to it, which is exactly how a NACA 4-digit or
   5-digit section is built. The bend applies in full up to ``blend_inner`` chords from the
   mean line and fades out by ``blend_outer``, or sooner where the mean line is strongly curved
   (see ``GridFamily.bend_extent``). Around a mean line too curved for that (the 210 and 220 of
   the 5-digit series), it applies in full inside the parabola that osculates the leading edge
   and fades out beyond it, along the lines of constant ``eta`` (see ``bend``). For a symmetric
   section this step is the identity.

The outer boundary is the parabola ``eta = sqrt(farfield)`` and the outflow boundaries are the
parabolas ``xi = +-sqrt(farfield)``: the domain reaches ``farfield`` chords upstream and
downstream of the section and twice that to each side.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from foam_surrogate.geometry import Naca5, Section, half_thickness, leading_edge_radius

Array = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]

#: Cell-count multipliers of the three levels: refinement ratios 10/7 = 1.43 and 7/5 = 1.40,
#: the closest whole-number family to sqrt(2).
LEVELS: dict[str, int] = {"coarse": 5, "medium": 7, "fine": 10}


@dataclass(frozen=True)
class GridFamily:
    """The continuous grid. Spacings are quoted at the ``reference`` multiplier (the fine level).

    Cell counts on a level are the unit counts times its multiplier: the defaults give
    960 x 260 cells on the fine level (multiplier 10), 672 x 182 on the medium and 480 x 130 on
    the coarse.
    """

    unit_surface: int = 30  # cells along each side of the section, per unit of multiplier
    unit_wake: int = 18  # cells along the wake cut, each side
    unit_normal: int = 26  # cells from the wall to the outer boundary
    reference: int = 10
    farfield: float = 500.0
    le_sliver: float = 0.25  # see le_spacing(): how curved the first cells at the nose may be
    te_spacing: float = 1.0e-4  # streamwise cell size at the trailing edge, in chords
    wall_spacing: float = 1.5e-6  # first cell height on the section, in chords
    wall_blend: float = 0.5  # index fraction over which the wall rows return to the conformal grid
    blend_inner: float = 0.15  # the bend applies in full up to here from the mean line
    blend_outer: float = 1.0  # and is gone by here, or sooner (bend_extent)
    band_per_radius: float = 0.9  # see bend_extent()
    decay_per_radius: float = 0.45
    layer_radius: float = 0.3  # a 5-digit mean line more curved than this: see bend()
    layer_width: float = 0.15  # in eta, over which the layer's bend fades out

    def le_spacing(self, radius: float) -> float:
        """Streamwise cell size at a leading edge of the given radius.

        A wall cell of length L and height h on a wall of radius R bulges by L^2 / (8 R); when
        that is several times h the cell is a curved sliver, and second-order finite-volume
        gradients in it are poor. ``le_sliver`` is that ratio at the reference level, so
        L = sqrt(8 le_sliver R h). It doubles on a level with half the cells.
        """
        return math.sqrt(8.0 * self.le_sliver * radius * self.wall_spacing)

    def bend_extent(self, airfoil: Section) -> tuple[float, float]:
        """Where the bend has faded out, and the decay length of the extended mean line, for a
        section bent in the band of ``bend``: a 5-digit mean line bent in a layer takes neither.

        Lines parallel to a curved mean line converge on its concave side and cross at its
        centre of curvature, so the bend must fade out well inside the mean line's smallest
        radius of curvature R: by ``blend_inner + band_per_radius * R``. As the bend fades, it
        also takes back the extended mean line's offset from the chord line, which squeezes
        the cells when that offset is large against the width of the fade; the extensions
        ahead of and behind the section are therefore shortened to ``decay_per_radius * R``.

        Neither applies unless R is below about one chord: the moderately cambered sections
        keep ``blend_outer`` and the airfoil's own ``decay``. With the defaults, the smallest
        Jacobian of the bend over the planned design space (camber up to 6% at 0.2 to 0.6
        chord) is about 0.47, at the 6218 corner; for the 230 series, most curved at its
        leading edge (R = 0.354), it is about 0.42, just below the nose.
        """
        radius = airfoil.curvature_radius()
        outer = min(self.blend_outer, self.blend_inner + self.band_per_radius * radius)
        return outer, min(airfoil.decay, self.decay_per_radius * radius)

    def counts(self, multiplier: int) -> tuple[int, int, int]:
        """Cells along one side of the section, along the wake cut, and wall-normal."""
        if multiplier < 1:
            raise ValueError("multiplier must be a positive integer")
        return (
            self.unit_surface * multiplier,
            self.unit_wake * multiplier,
            self.unit_normal * multiplier,
        )


@dataclass(frozen=True)
class CGrid:
    """Node coordinates ``x[i, j]``, ``y[i, j]``: ``i`` wraps the section, ``j`` leaves the wall.

    Along ``j = 0`` the first and last ``n_wake`` cells lie on the wake cut, where node ``i``
    coincides with node ``ni - i``; the cells between them lie on the section.
    """

    x: Array
    y: Array
    n_wake: int

    @property
    def shape(self) -> tuple[int, int]:
        """Cells in ``i`` and in ``j``."""
        return self.x.shape[0] - 1, self.x.shape[1] - 1

    @property
    def n_cells(self) -> int:
        ni, nj = self.shape
        return ni * nj


def _solve(f: Callable[[float], float], lo: float, hi: float) -> float:
    """Root of an increasing or decreasing ``f`` bracketed by ``lo`` and ``hi``, by bisection."""
    f_lo = f(lo)
    if f_lo * f(hi) > 0.0:
        raise ValueError("root is not bracketed")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f_lo * f(mid) <= 0.0:
            hi = mid
        else:
            lo, f_lo = mid, f(mid)
    return 0.5 * (lo + hi)


def two_sided(u: Array, slope0: float, slope1: float) -> Array:
    """Vinokur's two-sided stretching of [0, 1] with end slopes ``slope0`` and ``slope1``.

    Both slopes are ds/du of the normalised distribution, and their geometric mean must be
    below one (clustering at both ends on balance).
    """
    b = 1.0 / math.sqrt(slope0 * slope1)
    if b <= 1.0:
        raise ValueError("end spacings are too coarse for a two-sided stretching")
    a = math.sqrt(slope1 / slope0)
    delta = _solve(lambda d: math.sinh(d) / d - b, 1e-6, 50.0)
    v = 0.5 * (1.0 + np.tanh(delta * (u - 0.5)) / math.tanh(0.5 * delta))
    return v / (a + (1.0 - a) * v)


def one_sided(u: Array, slope0: float) -> Array:
    """Stretching of [0, 1] with slope ``slope0`` < 1 at u = 0: sinh(b u) / sinh(b)."""
    if not 0.0 < slope0 < 1.0:
        raise ValueError("the initial slope must lie between 0 and 1")
    b = _solve(lambda b: b / math.sinh(b) - slope0, 1e-6, 50.0)
    return np.sinh(b * u) / math.sinh(b)


def _exponential(t: Array, b: float) -> Array:
    """(exp(b t) - 1) / (exp(b) - 1): constant growth rate, slope b / (exp(b) - 1) at t = 0."""
    return np.expm1(b * t) / math.expm1(b)


def surface_in_w(xi: Array, t: float, x0: float) -> tuple[Array, Array]:
    """For ``xi`` >= 0 on the section, the mean-line station ``x`` and the surface ``eta``.

    The upper surface in the straightened plane is ``zeta = x + i yt(x)``; in the ``w`` plane it
    is the curve ``eta = eta_s(xi)``. ``xi`` grows monotonically with ``x``, so ``x`` is found
    by bisection on s = sqrt(x).
    """
    lo = np.zeros_like(xi)
    hi = np.ones_like(xi)
    for _ in range(64):
        s = 0.5 * (lo + hi)
        w: ComplexArray = np.sqrt((s * s - x0) + 1j * half_thickness(s * s, t))
        low = w.real < xi
        lo = np.where(low, s, lo)
        hi = np.where(low, hi, s)
    x = (0.5 * (lo + hi)) ** 2
    w: ComplexArray = np.sqrt((x - x0) + 1j * half_thickness(x, t))
    return x, w.imag


def _smoothstep(s: Array) -> Array:
    """Quintic step from 0 at s <= 0 to 1 at s >= 1, with two continuous derivatives."""
    s = np.clip(s, 0.0, 1.0)
    return s * s * s * (10.0 + s * (-15.0 + 6.0 * s))


def _smoothstep3(s: Array) -> Array:
    """Cubic step from 0 at s <= 0 to 1 at s >= 1; its slope never exceeds 1.5."""
    s = np.clip(s, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


def bend(zeta: ComplexArray, airfoil: Section, family: GridFamily) -> ComplexArray:
    """Straightened plane to physical plane: wrap the real axis onto the extended mean line.

    A point at distance ``n`` from the real axis lands at distance ``n`` from the mean line, at
    right angles to it, where the bend applies in full (``beta`` = 1): while ``|n|`` is below
    ``blend_inner``. The bend then fades out over the band of ``GridFamily.bend_extent``, and with
    it the mean line's height and turn.

    Lines parallel to a curved mean line cross at its centre of curvature, inside that band for a
    5-digit mean line more curved than ``layer_radius``: the 210's (0.072 chords below it just
    behind its nose, and about as close ahead of the nose, where its extension turns back to the
    chord line) folds the grid, and the 220's leaves the bend's Jacobian at 0.083. Such a line is
    bent in a layer instead (``_layer``), which is thinnest at the nose, where these lines are
    most curved. A 4-digit line is most curved at its maximum camber, where the layer is wide, so
    every 4-digit section is bent in the band (for the 8218, outside the design space, the layer
    folds the grid where the band does not).
    """
    if airfoil.symmetric:
        return zeta
    x, n = zeta.real, zeta.imag
    if isinstance(airfoil, Naca5) and airfoil.curvature_radius() < family.layer_radius:
        beta, extended = _layer(zeta, airfoil, family), airfoil
    else:
        outer, decay = family.bend_extent(airfoil)
        beta = 1.0 - _smoothstep((np.abs(n) - family.blend_inner) / (outer - family.blend_inner))
        extended = replace(airfoil, decay=decay)
    yc, dyc = extended.camber(x)
    return x + 1j * yc * beta + 1j * n * np.exp(1j * np.arctan(dyc) * beta)


def _layer(zeta: ComplexArray, airfoil: Naca5, family: GridFamily) -> Array:
    """How much of the bend applies around a strongly curved 5-digit mean line: all of it inside
    the parabola through the leading edge on which ``eta = sqrt(x0)``, none beyond
    ``eta = sqrt(x0) + layer_width``. The extended mean line keeps the section's own decay.

    That parabola is n^2 = 2 rho x in the straightened plane, the one that osculates the leading
    edge (radius rho). It holds the whole section, whose half thickness is below sqrt(2 rho x)
    behind the nose, and the wake cut, where eta is zero, so the wall lands on the section and the
    cut on the extended mean line, as in the band. A band of constant width in eta is 2 |w| times
    as wide in the plane, so the layer is thinnest at the nose: for a 12% section the bend is gone
    0.049 chords ahead of the leading edge, while at the trailing edge it holds in full to 0.18
    chords from the mean line and is gone by 0.49.

    The parabola widens with the thickness. Around the 210 the bend's Jacobian stays above 0.4 up
    to 20% thickness (0.47 at 18%, the camber study's thickest), falls to 0.05 at 30% and is
    negative from 32%, where ``generate`` refuses the grid; around the 220 it stays above 0.37 up
    to 40%.
    """
    x0 = 0.5 * leading_edge_radius(airfoil.t)
    w: ComplexArray = 1j * np.sqrt(x0 - zeta)  # zeta = x0 + w**2, on the branch with eta >= 0
    return 1.0 - _smoothstep((w.imag - math.sqrt(x0)) / family.layer_width)


def generate(airfoil: Section, family: GridFamily, multiplier: int) -> CGrid:
    """The C-grid of ``family`` around ``airfoil`` at one refinement level."""
    ns, nw, nn = family.counts(multiplier)
    ns_ref, nw_ref, nn_ref = family.counts(family.reference)

    x0 = 0.5 * leading_edge_radius(airfoil.t)
    eta_le = math.sqrt(x0)  # surface eta at the leading edge
    xi_te = math.sqrt(1.0 - x0)
    h = math.sqrt(family.farfield)  # outer eta and outflow xi

    # Streamwise, upper half (xi >= 0): the section, then the wake cut. A physical spacing ds
    # at a point of the w plane is 2 |w| d(xi).
    dxi_le = family.le_spacing(leading_edge_radius(airfoil.t)) / (2.0 * eta_le)
    dxi_te = family.te_spacing / (2.0 * xi_te)
    u = np.linspace(0.0, 1.0, ns + 1)
    xi_surface = xi_te * two_sided(u, dxi_le * ns_ref / xi_te, dxi_te * ns_ref / xi_te)
    xi_surface[-1] = xi_te
    v = np.linspace(0.0, 1.0, nw + 1)
    xi_wake = xi_te + (h - xi_te) * one_sided(v, dxi_te * nw_ref / (h - xi_te))
    xi_wake[-1] = h
    xi_half = np.concatenate([xi_surface, xi_wake[1:]])

    # The surface in the w plane.
    x_surface, eta_surface = surface_in_w(xi_surface, airfoil.t, x0)
    x_surface[0], x_surface[-1] = 0.0, 1.0
    eta_surface[0], eta_surface[-1] = eta_le, 0.0
    eta_s = np.concatenate([eta_surface, np.zeros(nw)])

    # Wall-normal: constant growth rate b per unit index. In the conformal grid a row of cells
    # is |w| times thicker at the trailing edge than at the leading edge, which leaves slivers
    # at the nose a tenth as high as the cells at the trailing edge. Starting the distribution
    # later by `lift` (in index units) makes the first cell the same height all along the
    # section; the rows return to the conformal grid over `wall_blend` of the index range.
    # Along the wake cut the rows keep the conformal grid, and thicken as sqrt(x).
    deta_wall = family.wall_spacing / (2.0 * xi_te)
    b = _solve(lambda b: h * b / math.expm1(b) - deta_wall * nn_ref, 1e-3, 60.0)
    t = np.linspace(0.0, 1.0, nn + 1)
    lift = np.zeros(ns + nw + 1)
    fade = np.zeros_like(t)
    if family.wall_blend > 0.0:
        lift[: ns + 1] = np.log(xi_te / np.hypot(xi_surface, eta_surface)) / b
        if lift.max() >= family.wall_blend / 1.5:
            raise ValueError("wall_blend is too small for this section's leading edge")
        fade = 1.0 - _smoothstep3(t / family.wall_blend)
        fade[0] = 1.0
    e0 = _exponential(lift, b)[:, None]
    stretch = (_exponential(t[None, :] + lift[:, None] * fade[None, :], b) - e0) / (1.0 - e0)
    stretch[:, 0], stretch[:, -1] = 0.0, 1.0
    eta_half = eta_s[:, None] + (h - eta_s[:, None]) * stretch

    # Mirror to the lower half and map to the physical plane.
    xi = np.concatenate([-xi_half[:0:-1], xi_half])
    eta = np.concatenate([eta_half[:0:-1], eta_half])
    zeta = x0 + (xi[:, None] + 1j * eta) ** 2

    # Put the wall and wake-cut nodes exactly on the section and the cut.
    n_half = ns + nw
    x_cut = x0 + xi_wake[1:] ** 2
    yt = half_thickness(x_surface, airfoil.t)
    upper = np.concatenate([x_surface + 1j * yt, x_cut + 0j])
    lower = np.concatenate([x_surface - 1j * yt, x_cut + 0j])
    zeta[n_half:, 0] = upper
    zeta[: n_half + 1, 0] = lower[::-1]

    z = bend(zeta, airfoil, family)
    grid = CGrid(np.ascontiguousarray(z.real), np.ascontiguousarray(z.imag), nw)

    # A folded grid fails in the solver, at best at its first iteration; refuse to make one.
    # Nodes that are not finite numbers, which a setting that is not a number or a zero
    # `layer_width` (0 / 0 at the nose) can give, are refused first: the fold check's comparison
    # would let their cells through.
    if not (np.isfinite(grid.x).all() and np.isfinite(grid.y).all()):
        raise ValueError("the grid has nodes that are not finite numbers")
    bad = int(np.count_nonzero(corner_areas(grid) <= 0.0))
    if bad:
        raise ValueError(f"the grid folds: {bad} cells are inverted or not convex")
    return grid


def cell_areas(grid: CGrid) -> Array:
    """Signed area of every cell; all positive for a valid grid."""
    x, y = grid.x, grid.y
    dx1, dy1 = x[1:, 1:] - x[:-1, :-1], y[1:, 1:] - y[:-1, :-1]
    dx2, dy2 = x[:-1, 1:] - x[1:, :-1], y[:-1, 1:] - y[1:, :-1]
    return 0.5 * (dx1 * dy2 - dx2 * dy1)


def corner_areas(grid: CGrid) -> Array:
    """Smallest of the four corner triangles of every cell, signed (twice its area).

    Positive for a convex cell with its corners in the grid's order. A negative cell area or a
    concave cell makes it zero or negative; OpenFOAM's ``checkMesh`` reports the same cells as
    negative volumes or wrongly oriented face pyramids.
    """
    corners = [
        (grid.x[:-1, :-1], grid.y[:-1, :-1]),  # (i, j)
        (grid.x[1:, :-1], grid.y[1:, :-1]),  # (i + 1, j)
        (grid.x[1:, 1:], grid.y[1:, 1:]),  # (i + 1, j + 1)
        (grid.x[:-1, 1:], grid.y[:-1, 1:]),  # (i, j + 1)
    ]
    smallest = np.full(grid.shape, np.inf)
    for k in range(4):
        (xp, yp), (xc, yc), (xn, yn) = corners[k - 1], corners[k], corners[(k + 1) % 4]
        cross = (xn - xc) * (yp - yc) - (yn - yc) * (xp - xc)
        smallest = np.minimum(smallest, cross)
    return smallest


def wall_spacing(grid: CGrid) -> Array:
    """Height of the first cell at each wall node of the section."""
    nw = grid.n_wake
    ni, _ = grid.shape
    sl = slice(nw, ni - nw + 1)
    return np.hypot(grid.x[sl, 1] - grid.x[sl, 0], grid.y[sl, 1] - grid.y[sl, 0])
