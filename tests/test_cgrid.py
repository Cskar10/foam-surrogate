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
SECTIONS = ["0012", "0008", "0024", "2412", "4412", "6218", "6612", "23012"]

#: Camber and its position at the corners of the planned design space (camber 0 to 6% at 0.2 to
#: 0.6 chord), each at the thinnest and thickest section planned (8%, 18%) and at the thick
#: out-of-distribution set's limit (24%); and the 230 series, the third out-of-distribution set,
#: at the thinnest and thickest of its range (8%, 18%).
CORNERS: list[Section] = [
    Naca4(m, p, t) for m, p in ((0.0, 0.4), (0.06, 0.2), (0.06, 0.6)) for t in (0.08, 0.18, 0.24)
] + [Naca5(t) for t in (0.08, 0.18)]


def corner(airfoil: Section) -> str:
    if isinstance(airfoil, Naca5):
        return f"230-t{airfoil.t}"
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


@pytest.mark.parametrize("m", [0.02, 0.04, 0.06])
@pytest.mark.parametrize("p", [0.2, 0.25, 0.3, 0.4, 0.6])
def test_bend_keeps_its_jacobian_well_above_zero_across_the_design_space(m: float, p: float):
    # Lines parallel to the mean line cross at its centre of curvature, 0.33 chords below the
    # 6218's at its maximum camber; the band and the extensions shrink with that radius.
    assert bend_jacobian(Naca4(m, p, 0.12), GridFamily()).min() > 0.4


def test_bend_keeps_its_jacobian_well_above_zero_for_the_230_series():
    # Its mean line is most curved at the leading edge, where its extension starts upstream with
    # a slope of 0.305 (a radius of 0.354 chords, against the 6218's 0.333 at its maximum camber).
    assert bend_jacobian(Naca5(0.12), GridFamily()).min() > 0.4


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


@pytest.mark.parametrize("name", SECTIONS)
def test_wall_nodes_lie_on_the_section(name: str):
    af = from_designation(name)
    grid = generate(af, SMALL, 5)
    ni, _ = grid.shape
    nw = grid.n_wake
    xs, ys = grid.x[nw : ni - nw + 1, 0], grid.y[nw : ni - nw + 1, 0]
    # Each wall node is the surface point of some mean-line station: its offset from the mean
    # line is the half thickness there, applied at right angles to it.
    stations = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, 40001)))  # dense at both ends
    for upper in (False, True):
        sx, sy = af.surface(stations, upper=upper)
        side = slice(0, ni // 2 - nw + 1) if not upper else slice(ni // 2 - nw, None)
        d = np.hypot(xs[side, None] - sx[None, :], ys[side, None] - sy[None, :]).min(axis=1)
        assert d.max() < 3e-5  # limited by the spacing of the comparison stations
    assert (xs[0], ys[0]) == (1.0, 0.0) and (xs[-1], ys[-1]) == (1.0, 0.0)
    assert math.hypot(xs[ni // 2 - nw], ys[ni // 2 - nw]) < 1e-15  # the leading edge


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
