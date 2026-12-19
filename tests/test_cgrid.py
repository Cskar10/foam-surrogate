"""The C-grid family: valid cells, the intended spacings, and exact similarity between levels."""

import math

import numpy as np
import pytest

from foam_surrogate import cgrid, polymesh
from foam_surrogate.cgrid import LEVELS, GridFamily, generate
from foam_surrogate.geometry import (
    Naca4,
    Naca5,
    Section,
    from_designation,
    half_thickness,
    leading_edge_radius,
)

SMALL = GridFamily(unit_surface=6, unit_wake=4, unit_normal=6, reference=10)
SECTIONS = [
    "0012", "0008", "0024", "2412", "4412", "6218", "6612", "23012", "21008", "21018", "22008",
    "22018", "24008", "24018", "25008", "25018",
]  # fmt: skip
#: The 5-digit series' simple mean lines other than the 230, the camber study's (week 6).
NEW_LINES = ("210", "220", "240", "250")

#: Camber and its position at the corners of the planned design space (camber 0 to 6% at 0.2 to
#: 0.6 chord), each at the thinnest and thickest section planned (8%, 18%) and at the thick
#: out-of-distribution set's limit (24%); the 230 series, the third out-of-distribution set, at
#: the thinnest and thickest of its range (8%, 18%); and the other four simple mean lines of the
#: 5-digit series at the same two thicknesses.
CORNERS: list[Section] = [
    Naca4(m, p, t) for m, p in ((0.0, 0.4), (0.06, 0.2), (0.06, 0.6)) for t in (0.08, 0.18, 0.24)
] + [Naca5(t, line=line) for line in ("230", *NEW_LINES) for t in (0.08, 0.18)]


def corner(airfoil: Section) -> str:
    if isinstance(airfoil, Naca5):
        return f"{airfoil.line}-t{airfoil.t}"
    return f"m{airfoil.m}-p{airfoil.p}-t{airfoil.t}"


def bend_jacobian(airfoil: Section, family: GridFamily) -> np.ndarray:
    """Jacobian of the bend over the region it acts on, by central differences."""
    s, n = np.meshgrid(np.linspace(-2.0, 3.0, 801), np.linspace(-1.05, 1.05, 421), indexing="ij")
    h = 1e-6

    def z(ds: float, dn: float) -> np.ndarray:
        return cgrid.bend((s + ds) + 1j * (n + dn), airfoil, family)

    zs = (z(h, 0.0) - z(-h, 0.0)) / (2 * h)
    zn = (z(0.0, h) - z(0.0, -h)) / (2 * h)
    return (np.conj(zs) * zn).imag


def assert_wall_on_section(grid: cgrid.CGrid, af: Section) -> None:
    """Each wall node is the surface point of some mean-line station: its offset from the mean
    line is the half thickness there, applied at right angles to it. Each lies within 1e-12 of
    the surface: the nearest of 40,001 stations is refined in five rounds, each of 201 stations
    between the neighbours of the last round's nearest. The trailing edge's nodes are at (1, 0)
    and the leading edge's at the origin."""
    ni, _ = grid.shape
    nw = grid.n_wake
    xs, ys = grid.x[nw : ni - nw + 1, 0], grid.y[nw : ni - nw + 1, 0]
    stations = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, 40001)))  # dense at both ends
    last, across = len(stations) - 1, np.linspace(0.0, 1.0, 201)
    for upper in (False, True):
        sx, sy = af.surface(stations, upper=upper)
        side = slice(0, ni // 2 - nw + 1) if not upper else slice(ni // 2 - nw, None)
        px, py = xs[side], ys[side]
        for k in range(0, len(px), 64):  # in blocks of nodes, to keep the distances small
            bx, by = px[k : k + 64, None], py[k : k + 64, None]
            near = np.hypot(bx - sx[None, :], by - sy[None, :]).argmin(axis=1)
            lo, hi = stations[np.maximum(near - 1, 0)], stations[np.minimum(near + 1, last)]
            rows = np.arange(len(near))
            gap = np.full(len(near), np.inf)
            for _ in range(5):
                at = lo[:, None] + (hi - lo)[:, None] * across[None, :]
                fx, fy = af.surface(at.ravel(), upper=upper)
                d = np.hypot(bx - fx.reshape(at.shape), by - fy.reshape(at.shape))
                j = d.argmin(axis=1)
                gap = d[rows, j]
                lo, hi = at[rows, np.maximum(j - 1, 0)], at[rows, np.minimum(j + 1, 200)]
            assert gap.max() < 1e-12
    assert (xs[0], ys[0]) == (1.0, 0.0) and (xs[-1], ys[-1]) == (1.0, 0.0)
    assert math.hypot(xs[ni // 2 - nw], ys[ni // 2 - nw]) < 1e-15  # the leading edge


def test_levels_refine_by_about_root_two():
    assert LEVELS == {"coarse": 5, "medium": 7, "fine": 10}
    assert 1.3 < LEVELS["fine"] / LEVELS["medium"] < 1.5  # Celik et al. ask for r > 1.3
    assert 1.3 < LEVELS["medium"] / LEVELS["coarse"] < 1.5


def test_default_family_sizes():
    family = GridFamily()
    sizes = {
        name: generate(Naca4.from_designation("0012"), family, m).shape
        for name, m in LEVELS.items()
    }
    assert sizes == {"coarse": (480, 130), "medium": (672, 182), "fine": (960, 260)}


@pytest.mark.parametrize("name", SECTIONS)
@pytest.mark.parametrize("multiplier", [5, 7, 10])
def test_cells_are_valid(name: str, multiplier: int):
    grid = generate(from_designation(name), SMALL, multiplier)
    assert np.all(cgrid.cell_areas(grid) > 0.0)
    assert np.all(np.isfinite(grid.x)) and np.all(np.isfinite(grid.y))


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("airfoil", CORNERS, ids=corner)
def test_design_space_corners_give_valid_meshes_on_every_level(airfoil: Section, level: str):
    grid = generate(airfoil, GridFamily(), LEVELS[level])
    assert cgrid.corner_areas(grid).min() > 0.0  # every cell convex, none inverted
    report = polymesh.check(polymesh.build(grid))
    assert report["min_volume"] > 0.0
    assert report["wrong_normals"] == 0
    assert_wall_on_section(grid, airfoil)


@pytest.mark.parametrize("m", [0.02, 0.04, 0.06])
@pytest.mark.parametrize("p", [0.2, 0.25, 0.3, 0.4, 0.6])
def test_bend_keeps_its_jacobian_well_above_zero_across_the_design_space(m: float, p: float):
    # Lines parallel to the mean line cross at its centre of curvature, 0.33 chords below the
    # 6218's at its maximum camber; the band and the extensions shrink with that radius.
    assert bend_jacobian(Naca4(m, p, 0.12), GridFamily()).min() > 0.4


@pytest.mark.parametrize("t", [0.08, 0.18])
@pytest.mark.parametrize("line", ["230", *NEW_LINES])
def test_bend_keeps_its_jacobian_well_above_zero_for_the_5_digit_series(line: str, t: float):
    # The 230's mean line is most curved at the leading edge, where its extension starts upstream
    # with a slope of 0.305 (a radius of 0.354 chords, against the 6218's 0.333 at its maximum
    # camber). The 210's and 220's are curved more (0.072 and 0.191 chords), and are bent in a
    # layer whose shape depends on the leading edge's radius, so on the thickness.
    assert bend_jacobian(Naca5(t, line=line), GridFamily()).min() > 0.4


@pytest.mark.parametrize("t", [0.08, 0.12, 0.18])
def test_a_5_digit_mean_line_more_curved_than_layer_radius_is_bent_in_a_layer(t: float):
    # Lines parallel to a mean line cross at its centre of curvature, 0.072 chords below the 210's
    # just behind its nose, and its extension turns back to the chord line as tightly just ahead
    # of it: bent in full out to blend_inner (0.15 chords) the grid would fold there. A 5-digit
    # mean line whose smallest radius is below layer_radius is bent in full only inside the
    # parabola that osculates the leading edge, n^2 = 2 rho x (rho its radius), which holds the
    # whole section and the wake cut, and not at all beyond eta = sqrt(x0) + layer_width in the w
    # plane.
    family = GridFamily()
    assert (family.layer_radius, family.layer_width) == (0.3, 0.15)
    rho = leading_edge_radius(t)
    x0 = 0.5 * rho
    x = np.concatenate([np.geomspace(1e-6, 1.0, 200), np.linspace(1.0, 3.0, 50)])
    w = np.linspace(-6.0, 6.0, 241) + 1j * 1.0001 * (math.sqrt(x0) + family.layer_width)
    beyond = x0 + w * w
    for line in ("210", "220"):
        af = Naca5(t, line=line)
        assert af.curvature_radius() < family.layer_radius
        yc, dyc = af.camber(x)
        theta = np.arctan(dyc)
        for side in (1.0, -1.0):
            n = side * 0.999 * np.sqrt(2.0 * rho * x)
            full = (x - n * np.sin(theta)) + 1j * (yc + n * np.cos(theta))
            assert np.allclose(cgrid.bend(x + 1j * n, af, family), full, rtol=0, atol=1e-12)
        assert np.array_equal(cgrid.bend(beyond, af, family), beyond)
    # Across the fade, at eta = sqrt(x0) + s * layer_width, the quintic step leaves 1 - s^3 (10 -
    # 15 s + 6 s^2) of the bend, of the mean line's height and of its turn: half at the middle,
    # as any step symmetric about it would, and 459/512 a quarter of the way across.
    for s, beta in ((0.5, 0.5), (0.25, 459 / 512)):
        w_fade = np.linspace(-6.0, 6.0, 241) + 1j * (math.sqrt(x0) + s * family.layer_width)
        fade = x0 + w_fade * w_fade
        for line in ("210", "220"):
            af = Naca5(t, line=line)
            yc, dyc = af.camber(fade.real)
            turn, nf = beta * np.arctan(dyc), fade.imag
            bent = (fade.real - nf * np.sin(turn)) + 1j * (beta * yc + nf * np.cos(turn))
            assert np.allclose(cgrid.bend(fade, af, family), bent, rtol=0, atol=1e-12)
    # The extended mean line keeps the section's own decay: the wake cut lands on it.
    af = Naca5(t, decay=0.3, line="210")
    cut = np.linspace(1.0, 3.0, 201).astype(np.complex128)
    assert np.array_equal(cgrid.bend(cut, af, family), cut.real + 1j * af.camber(cut.real)[0])
    # The other lines, the 230 among them, are bent as before: in full out to blend_inner, here
    # at a point just behind the nose 0.1 chords below the mean line, well outside the parabola,
    # where the 210's bend keeps less than half of its full displacement.
    point = np.array([0.01 - 0.1j], dtype=np.complex128)
    for line in ("230", "240", "250", "210"):
        af = Naca5(t, line=line)
        yc, dyc = af.camber(point.real)
        theta = np.arctan(dyc)
        full = point.real + 0.1 * np.sin(theta) + 1j * (yc - 0.1 * np.cos(theta))
        if line != "210":
            assert af.curvature_radius() >= family.layer_radius
            assert np.allclose(cgrid.bend(point, af, family), full, rtol=0, atol=1e-12)
        else:
            moved = abs(cgrid.bend(point, af, family)[0] - point[0])
            assert moved < 0.5 * abs(full[0] - point[0])
    # A 4-digit line is most curved at its maximum camber, where the layer is wide: every 4-digit
    # section is bent as before, the 8218 among them (a radius of 0.25, outside the design space).
    af4 = Naca4(0.08, 0.2, t)
    assert af4.curvature_radius() < family.layer_radius
    points = np.concatenate([x + 0.05j, x - 0.05j, x + 0.3j, beyond], dtype=np.complex128)
    before = cgrid.bend(points, af4, GridFamily(layer_radius=0.0))
    assert np.array_equal(cgrid.bend(points, af4, family), before)


def test_bend_extent_shrinks_only_for_strongly_curved_mean_lines():
    family = GridFamily()
    for name in ("0012", "2412", "4412", "6409", "6610"):
        assert family.bend_extent(Naca4.from_designation(name)) == (family.blend_outer, 0.5)
    curved = [(Naca4.from_designation("6218"), 0.2**2 / (2 * 0.06)), (Naca5(0.12), 0.353671)]
    for airfoil, radius in curved:
        outer, decay = family.bend_extent(airfoil)
        assert outer == pytest.approx(family.blend_inner + 0.9 * radius)
        assert decay == pytest.approx(0.45 * radius)


def test_a_folded_grid_is_refused():
    # Without the limits of bend_extent, the bend of the 6218 reaches past the mean line's
    # centre of curvature, about 0.4 chords below the section at its maximum camber.
    unlimited = GridFamily(band_per_radius=math.inf, decay_per_radius=math.inf)
    assert bend_jacobian(Naca4.from_designation("6218"), unlimited).min() < 0.0
    with pytest.raises(ValueError, match="folds"):
        generate(Naca4.from_designation("6218"), unlimited, LEVELS["medium"])


def test_a_grid_with_nodes_that_are_not_numbers_is_refused():
    # A setting that is not a number gives nodes that are not numbers, and cells whose areas the
    # fold check's comparison lets through: every node of the 210's grid with a NaN layer_width,
    # and 38,870 of the 63,011 of the 0012's with a NaN wall_spacing, none of them on the wall.
    with pytest.raises(ValueError, match="not finite"):
        generate(Naca5(0.12, line="210"), GridFamily(layer_width=math.nan), LEVELS["coarse"])
    zero = Naca4.from_designation("0012")
    with pytest.raises(ValueError, match="not finite"):
        generate(zero, GridFamily(wall_spacing=math.nan), LEVELS["coarse"])


@pytest.mark.parametrize("name", SECTIONS)
def test_wall_nodes_lie_on_the_section(name: str):
    af = from_designation(name)
    assert_wall_on_section(generate(af, SMALL, 5), af)


@pytest.mark.parametrize("name", ["0012", "4412"])
def test_wake_cut_sides_coincide_exactly(name: str):
    grid = generate(Naca4.from_designation(name), SMALL, 7)
    nw = grid.n_wake
    assert np.array_equal(grid.x[: nw + 1, 0], grid.x[::-1, 0][: nw + 1])
    assert np.array_equal(grid.y[: nw + 1, 0], grid.y[::-1, 0][: nw + 1])


def test_symmetric_section_gives_a_symmetric_grid():
    grid = generate(Naca4.from_designation("0012"), SMALL, 5)
    assert np.allclose(grid.x, grid.x[::-1], rtol=0, atol=1e-12)
    assert np.allclose(grid.y, -grid.y[::-1], rtol=0, atol=1e-12)


def test_domain_extent():
    grid = generate(Naca4.from_designation("0012"), SMALL, 5)
    assert math.isclose(grid.x.min(), -500.0, abs_tol=0.01)
    assert math.isclose(grid.x.max(), 500.0, abs_tol=0.01)
    assert math.isclose(grid.y.max(), 1000.0, abs_tol=0.01)
    # No boundary point is closer than the farfield distance to the section.
    ni, nj = grid.shape
    edge_x = np.concatenate([grid.x[:, nj], grid.x[0, :], grid.x[ni, :]])
    edge_y = np.concatenate([grid.y[:, nj], grid.y[0, :], grid.y[ni, :]])
    assert np.hypot(edge_x - 0.5, edge_y).min() > 499.0


def test_spacings_at_the_reference_level():
    family = GridFamily()
    af = Naca4.from_designation("0012")
    grid = generate(af, family, family.reference)
    ni, _ = grid.shape
    nw = grid.n_wake
    s = np.hypot(np.diff(grid.x[:, 0]), np.diff(grid.y[:, 0]))
    radius = leading_edge_radius(af.t)
    le = family.le_spacing(radius)
    assert math.isclose(le**2 / (8 * radius * family.wall_spacing), family.le_sliver)
    assert math.isclose(s[ni // 2], le, rel_tol=0.03)  # first cell from the leading edge
    assert math.isclose(s[ni - nw - 1], family.te_spacing, rel_tol=0.05)  # last cell on the section
    assert math.isclose(s[ni - nw], family.te_spacing, rel_tol=0.05)  # first cell of the wake
    wall = cgrid.wall_spacing(grid)
    assert np.allclose(wall, family.wall_spacing, rtol=0.05)  # the same height all along the wall


def test_levels_sample_one_continuous_grid():
    # Multipliers 5 and 10 share every node of the coarser grid; if the three levels are samples
    # of one mapping, the fine grid's every-other node is the coarse grid to rounding error.
    af = Naca4.from_designation("4412")
    coarse = generate(af, SMALL, 5)
    fine = generate(af, SMALL, 10)
    assert np.allclose(fine.x[::2, ::2], coarse.x, rtol=0, atol=1e-9)
    assert np.allclose(fine.y[::2, ::2], coarse.y, rtol=0, atol=1e-9)


def test_grid_lines_meet_the_wall_nearly_at_right_angles():
    grid = generate(Naca4.from_designation("0012"), GridFamily(), 5)
    ni, _ = grid.shape
    nw = grid.n_wake
    sl = slice(nw + 1, ni - nw)  # wall nodes without the trailing edge
    tx = grid.x[nw + 2 : ni - nw + 1, 0] - grid.x[nw : ni - nw - 1, 0]
    ty = grid.y[nw + 2 : ni - nw + 1, 0] - grid.y[nw : ni - nw - 1, 0]
    nx, ny = grid.x[sl, 1] - grid.x[sl, 0], grid.y[sl, 1] - grid.y[sl, 0]
    cos = (tx * nx + ty * ny) / np.hypot(tx, ty) / np.hypot(nx, ny)
    # The largest departure is the half angle of the trailing edge, about 8 degrees for a 0012.
    assert np.degrees(np.arcsin(np.abs(cos))).max() < 9.0


def test_stretching_functions():
    u = np.linspace(0.0, 1.0, 2001)
    s = cgrid.two_sided(u, 0.3, 0.02)
    assert s[0] == 0.0 and math.isclose(s[-1], 1.0) and np.all(np.diff(s) > 0)
    assert math.isclose((s[1] - s[0]) / (u[1] - u[0]), 0.3, rel_tol=0.01)
    assert math.isclose((s[-1] - s[-2]) / (u[1] - u[0]), 0.02, rel_tol=0.01)
    s = cgrid.one_sided(u, 0.001)
    assert s[0] == 0.0 and math.isclose(s[-1], 1.0) and np.all(np.diff(s) > 0)
    assert math.isclose((s[1] - s[0]) / (u[1] - u[0]), 0.001, rel_tol=0.01)
    with pytest.raises(ValueError):
        cgrid.two_sided(u, 2.0, 1.5)
    with pytest.raises(ValueError):
        cgrid.one_sided(u, 1.5)


def test_surface_curve_in_the_w_plane():
    t = 0.12
    x0 = 0.5 * leading_edge_radius(t)
    xi = np.array([0.0, 0.2, 0.7])
    x, eta = cgrid.surface_in_w(xi, t, x0)
    w = xi + 1j * eta
    zeta = x0 + w**2
    assert np.allclose(zeta.real, x, atol=1e-14)
    assert np.allclose(zeta.imag, half_thickness(x, t), atol=1e-14)


@pytest.mark.parametrize("name", ["0012", "4412"])
def test_mesh_is_closed_and_ordered(name: str):
    grid = generate(Naca4.from_designation(name), SMALL, 5)
    mesh = polymesh.build(grid)
    report = polymesh.check(mesh)
    assert report["closure"] < 1e-12
    assert report["min_volume"] > 0.0
    assert report["wrong_normals"] == 0
    assert report["upper_triangular"] == 1
    assert report["faces_per_cell"] == 6
