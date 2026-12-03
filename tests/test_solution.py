"""A solved level read from its files, and its lift and drag integrated as ``forceCoeffs`` does."""

import math
import shutil
from pathlib import Path

import numpy as np
import pytest

from foam_files import nonuniform, shear_file, write_time
from foam_surrogate import case, fields, polymesh, solution
from foam_surrogate.cgrid import CGrid, GridFamily, generate
from foam_surrogate.geometry import Naca4
from foam_surrogate.polymesh import cell_labels

# Three faces of a made-up section, area vectors pointing out of the flow (into the section):
# the upper and lower sides of a unit flat plate, and a unit face looking downstream.
AREA = np.array([[0.0, -1.0], [0.0, 1.0], [1.0, 0.0]])
PRESSURE = np.array([-0.5, 0.5, 0.25])
# The shear the flow feels (OpenFOAM's wallShearStress): along -x on both sides of the plate, along
# +y on the third face. The section feels the opposite: (0.02, -0.002) in all.
SHEAR = np.array([[-0.01, 0.0], [-0.01, 0.0], [0.0, 0.002]])
# The force on the section: pressure (0.25, 1.0) plus shear (0.02, -0.002).
FORCE = (0.27, 0.998)


def test_lift_and_drag_are_the_force_along_the_turned_directions_over_half_the_span():
    # At zero incidence lift is along +y and drag along +x: a coefficient is twice the force.
    assert solution.coefficients(AREA, PRESSURE, SHEAR, 0.0) == pytest.approx(
        (1.996, 0.54), rel=1e-12, abs=1e-15
    )
    # At 30 degrees the freestream comes from below: drag along (cos, sin), lift along (-sin, cos).
    # Lift 2 (-0.27 sin 30 + 0.998 cos 30), drag 2 (0.27 cos 30 + 0.998 sin 30).
    lift = 2 * (-0.27 * 0.5 + 0.998 * 0.8660254037844386)
    drag = 2 * (0.27 * 0.8660254037844386 + 0.998 * 0.5)
    assert (lift, drag) == pytest.approx((1.4585867059537396, 1.4656537180435968), rel=1e-15)
    assert solution.coefficients(AREA, PRESSURE, SHEAR, 30.0) == pytest.approx(
        (1.4585867059537396, 1.4656537180435968), rel=1e-12
    )
    # A span of 2 doubles the reference area and halves each coefficient.
    assert solution.coefficients(AREA, PRESSURE, SHEAR, 30.0, span=2.0) == pytest.approx(
        (0.7292933529768698, 0.7328268590217984), rel=1e-12
    )


def test_an_oblique_face_at_negative_incidence_is_worked_by_hand():
    # One face whose area vector is (3, 4), 5 in size, under a pressure of 2 and a shear on the
    # flow of (-0.01, 0.02): the section feels 2 (3, 4) - 5 (-0.01, 0.02) = (6.05, 7.9). At -30
    # degrees lift is along (-sin, cos) = (1/2, sqrt 3/2) and drag along (sqrt 3/2, -1/2), each
    # over half the span: lift 6.05 + 7.9 sqrt 3, drag 6.05 sqrt 3 - 7.9.
    cl, cd = solution.coefficients(
        np.array([[3.0, 4.0]]), np.array([2.0]), np.array([[-0.01, 0.02]]), -30.0
    )
    root3 = math.sqrt(3.0)
    assert (cl, cd) == pytest.approx((6.05 + 7.9 * root3, 6.05 * root3 - 7.9), rel=1e-14)


def test_the_section_s_vectors_are_its_faces_rows_of_every_face_s_to_the_bit():
    grid = generate(
        Naca4(0.04, 0.4, 0.12), GridFamily(unit_surface=6, unit_wake=4, unit_normal=6), 2
    )
    mesh = polymesh.build(grid)
    ((_, start, count),) = [patch for patch in mesh.patches if patch[0] == "airfoil"]
    area, centre = polymesh.face_vectors(mesh)
    faces = slice(start, start + count)
    part_area, part_centre = polymesh.face_vectors(mesh, faces)
    assert np.array_equal(part_area, area[faces]) and np.array_equal(part_centre, centre[faces])
    found = solution.section(mesh)
    assert np.array_equal(found.area, area[faces, :2])
    assert np.array_equal(found.centre, centre[faces, :2])


def test_a_closed_section_under_a_uniform_pressure_feels_no_force():
    # A unit square, each side's area vector pointing into it: a uniform pressure cancels out.
    square = np.array([[0.0, 1.0], [-1.0, 0.0], [0.0, -1.0], [1.0, 0.0]])
    cl, cd = solution.coefficients(square, np.full(4, 3.0), np.zeros((4, 2)), 12.0)
    assert abs(cl) < 1e-14 and abs(cd) < 1e-14
    # The shear acts through each face's size, not its direction: the same shear on every side of
    # the square, the section feels 4 times its opposite, (0.04, 0) at zero incidence, so Cd 0.08.
    shear = np.tile([-0.01, 0.0], (4, 1))
    assert solution.coefficients(square, np.zeros(4), shear, 0.0) == pytest.approx(
        (0.0, 0.08), rel=1e-12, abs=1e-15
    )
    assert math.isfinite(cl)


def test_a_cell_centre_is_its_quadrilateral_s_centroid_in_openfoam_s_cell_order():
    # One row of four trapezoids, each of area 1.5: bottom nodes at x = 0, 2, 3, 4, 6 and top
    # nodes at x = 0, 1, 3, 5, 6, one unit up. The first cell, (0,0) (2,0) (1,1) (0,1), is a unit
    # square and a triangle (1,0) (2,0) (1,1): its centroid is (7/9, 4/9), not the corners'
    # mean (3/4, 1/2). The others, worked the same way: (20/9, 5/9), (34/9, 5/9), (47/9, 4/9).
    x = np.array([[0.0, 0.0], [2.0, 1.0], [3.0, 3.0], [4.0, 5.0], [6.0, 6.0]])
    y = np.array([[0.0, 1.0]] * 5)
    grid = CGrid(x=x, y=y, n_wake=1)
    by_i = np.array([[7, 4], [20, 5], [34, 5], [47, 4]]) / 9
    # OpenFOAM numbers the folded C's cells column by column, each lower column followed by the
    # upper one facing it: cells 0, 3, 1 and 2 in i get labels 0, 1, 2 and 3.
    assert solution.cell_centres(grid) == pytest.approx(by_i[[0, 3, 1, 2]], rel=1e-14)
    # Far from the origin the centroid keeps its precision (a cell 1e-6 across, 300 chords out).
    far = CGrid(x=300.0 + 1e-6 * x, y=-200.0 + 1e-6 * y, n_wake=1)
    expected = np.column_stack([300.0 + 1e-6 * by_i[:, 0], -200.0 + 1e-6 * by_i[:, 1]])
    assert np.abs(solution.cell_centres(far) - expected[[0, 3, 1, 2]]).max() < 1e-12


def test_the_section_is_the_airfoil_patch_its_area_vectors_pointing_out_of_the_flow():
    grid = generate(Naca4(0.04, 0.4, 0.12), GridFamily(), 1)
    ni, nj = grid.shape
    nw = grid.n_wake
    section = solution.section(polymesh.build(grid))
    assert section.area.shape == section.centre.shape == (ni - 2 * nw, 2)
    # Face k lies between nodes nw + k and nw + k + 1 of the wall, beside the wall cell of column
    # nw + k: its owner, numbered as OpenFOAM numbers the folded C.
    assert (section.owner == cell_labels(ni, nj)[nw : ni - nw, 0]).all()
    i = np.arange(nw, ni - nw)
    start = np.column_stack([grid.x[i, 0], grid.y[i, 0]])
    end = np.column_stack([grid.x[i + 1, 0], grid.y[i + 1, 0]])
    assert section.centre == pytest.approx((start + end) / 2, abs=1e-15)
    along = end - start
    assert np.abs((section.area * along).sum(axis=1)).max() < 1e-15  # normal to the face
    assert section.area == pytest.approx(
        np.hypot(along[:, 0], along[:, 1])[:, None]
        * section.area
        / np.hypot(section.area[:, 0], section.area[:, 1])[:, None],
        rel=1e-12,
    )  # as large as the face, for a unit span
    off_wall = np.column_stack([grid.x[i, 1] - grid.x[i, 0], grid.y[i, 1] - grid.y[i, 0]])
    assert ((section.area * off_wall).sum(axis=1) < 0).all()  # away from the flow's side
    assert np.abs(section.area.sum(axis=0)).max() < 1e-15  # a closed section


def write_level(level: Path, grid: CGrid) -> None:
    """A solved level as the dataset's runs leave one: the set-up, an older time and the last."""
    mesh = polymesh.build(grid)
    flow = case.Flow(reynolds=3e6, alpha_deg=4.0, iterations=3000)
    case.write(level, flow)
    label = np.arange(mesh.n_cells, dtype=float)
    faces = grid.shape[0] - 2 * grid.n_wake
    k = np.arange(faces, dtype=float)
    for time, shift in (("1500", 7.0), ("3000", 0.0)):
        write_time(
            level / time,
            flow,
            pressure=0.5 + 1e-3 * label + shift,
            velocity=np.column_stack([label + shift, -label, np.full(label.size, 1e-20)]),
            nut=1e-6 * label,
            shear=np.column_stack([1e-4 * k + shift, -1e-5 * k, np.zeros(faces)]),
        )


def test_a_solved_level_is_read_at_its_last_time_on_the_cells_and_on_the_section(tmp_path: Path):
    grid = generate(Naca4(0.04, 0.4, 0.12), GridFamily(), 1)
    ni, nj = grid.shape
    nw = grid.n_wake
    write_level(tmp_path, grid)
    read = solution.read(tmp_path, polymesh.build(grid))
    label = np.arange(ni * nj, dtype=float)
    assert read.time == 3000.0
    assert read.velocity == pytest.approx(np.column_stack([label, -label]), abs=1e-12)
    assert read.pressure == pytest.approx(0.5 + 1e-3 * label, rel=1e-11)
    assert read.nut == pytest.approx(1e-6 * label, rel=1e-11)
    # The wall is zeroGradient: the pressure on face k is its wall cell's, the cell of column
    # nw + k at the wall.
    wall_cells = cell_labels(ni, nj)[nw : ni - nw, 0]
    assert read.wall_pressure == pytest.approx(0.5 + 1e-3 * wall_cells, rel=1e-11)
    k = np.arange(ni - 2 * nw, dtype=float)
    assert read.wall_shear == pytest.approx(np.column_stack([1e-4 * k, -1e-5 * k]), abs=1e-15)


def test_a_level_the_reader_cannot_take_as_the_solver_left_it_is_refused(tmp_path: Path):
    grid = generate(Naca4(0.04, 0.4, 0.12), GridFamily(), 1)
    mesh = polymesh.build(grid)
    write_level(tmp_path, grid)
    last = tmp_path / "3000"
    faces = grid.shape[0] - 2 * grid.n_wake

    # A shear written as one value for every face is that value on each.
    good = (last / "wallShearStress").read_text()
    (last / "wallShearStress").write_text(
        shear_file("        value           uniform (0.001 0 0);\n")
    )
    assert solution.read(tmp_path, mesh).wall_shear == pytest.approx(
        np.tile([0.001, 0.0], (faces, 1))
    )
    (last / "wallShearStress").write_text(shear_file(nonuniform(np.zeros((faces - 1, 3)))))
    with pytest.raises(ValueError, match="faces"):
        solution.read(tmp_path, mesh)
    (last / "wallShearStress").write_text(good)

    # The pressure on the wall is its cells' only where the wall is zeroGradient.
    good = (last / "p").read_text()
    fixed = good.replace(
        "airfoil\n    {\n        type            zeroGradient;\n",
        "airfoil\n    {\n        type            fixedValue;\n        value           uniform 0;\n",
    )
    assert fixed != good
    (last / "p").write_text(fixed)
    with pytest.raises(ValueError, match="zeroGradient"):
        solution.read(tmp_path, mesh)
    (last / "p").write_text(good)

    # A uniform shear must be a vector.
    shear_text = (last / "wallShearStress").read_text()
    (last / "wallShearStress").write_text(shear_file("        value           uniform (0.001);\n"))
    with pytest.raises(ValueError, match="vector"):
        solution.read(tmp_path, mesh)
    (last / "wallShearStress").write_text(shear_text)

    # A field for another mesh, a field of the wrong kind, and a value that is not finite.
    flow = case.Flow(3e6, 4.0)
    for name, text in (
        ("nut", fields.with_internal(case.nut(flow), np.ones(5))),
        ("nut", fields.with_internal(case.nut(flow), np.ones((mesh.n_cells, 3)))),
        ("U", fields.with_internal(case.velocity(flow), np.ones(mesh.n_cells))),
        ("p", fields.with_internal(case.pressure(), np.ones((mesh.n_cells, 3)))),
    ):
        good = (last / name).read_text()
        (last / name).write_text(text)
        with pytest.raises(ValueError, match="shape"):
            solution.read(tmp_path, mesh)
        (last / name).write_text(good)
    velocity = np.ones((mesh.n_cells, 3))
    velocity[17, 0] = np.nan
    for name, text in (
        ("U", fields.with_internal(case.velocity(flow), velocity)),
        ("nut", fields.with_internal(case.nut(flow), np.full(mesh.n_cells, np.inf))),
        ("p", fields.with_internal(case.pressure(), np.full(mesh.n_cells, -np.inf))),
        ("wallShearStress", shear_file(nonuniform(np.full((faces, 3), np.nan)))),
    ):
        good = (last / name).read_text()
        (last / name).write_text(text)
        with pytest.raises(ValueError, match="finite"):
            solution.read(tmp_path, mesh)
        (last / name).write_text(good)
    assert solution.read(tmp_path, mesh).time == 3000.0

    # A level that never ran.
    for time in ("1500", "3000"):
        shutil.rmtree(tmp_path / time)
    with pytest.raises(ValueError, match="no solution"):
        solution.read(tmp_path, mesh)


def test_the_integration_refuses_arrays_that_do_not_match_one_another():
    with pytest.raises(ValueError, match="face"):
        solution.coefficients(AREA, PRESSURE[:2], SHEAR, 0.0)
    with pytest.raises(ValueError, match="face"):
        solution.coefficients(AREA, PRESSURE, SHEAR[:, :1], 0.0)
    with pytest.raises(ValueError, match="finite"):
        solution.coefficients(AREA, np.array([np.nan, 0.5, 0.25]), SHEAR, 0.0)
