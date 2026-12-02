"""polyMesh files, PLOT3D grids and the case dictionaries."""

import dataclasses
import gzip
import math
import re
from pathlib import Path

import numpy as np
import pytest

from foam_surrogate import case, plot3d, polymesh, runner
from foam_surrogate.cgrid import CGrid, GridFamily, generate
from foam_surrogate.geometry import Naca4

SMALL = GridFamily(unit_surface=6, unit_wake=4, unit_normal=6, reference=10)


@pytest.fixture(scope="module")
def grid() -> CGrid:
    return generate(Naca4.from_designation("2412"), SMALL, 5)


def read_list(path: Path) -> tuple[int, list[str]]:
    text = path.read_text()
    body = text[text.index("\n(\n") + 3 : text.rindex("\n)")]
    count = int(text[: text.index("\n(\n")].rsplit("\n", 1)[-1])
    return count, body.split("\n")


def test_mesh_counts(grid: CGrid):
    ni, nj = grid.shape
    nw = grid.n_wake
    mesh = polymesh.build(grid)
    assert mesh.n_cells == ni * nj
    # i-faces, j-faces and the faces across the wake cut.
    assert mesh.n_internal_faces == (ni - 1) * nj + ni * (nj - 1) + nw
    assert dict((name, n) for name, _, n in mesh.patches) == {
        "airfoil": ni - 2 * nw,
        "farfield": ni + 2 * nj,
        "frontAndBack": 2 * ni * nj,
    }
    # Two layers of nodes, with one side of the wake cut (trailing edge included) merged away.
    assert mesh.points.shape == (2 * ((ni + 1) * (nj + 1) - (nw + 1)), 3)
    assert mesh.faces.shape[0] == mesh.owner.size
    starts = [start for _, start, _ in mesh.patches]
    assert starts[0] == mesh.n_internal_faces and starts == sorted(starts)


def test_wake_cells_are_joined_across_the_cut(grid: CGrid):
    ni, nj = grid.shape
    mesh = polymesh.build(grid)
    cell = polymesh.cell_labels(ni, nj)
    own = mesh.owner[: mesh.n_internal_faces].tolist()
    pairs = set(zip(own, mesh.neighbour.tolist(), strict=True))
    for i in range(grid.n_wake):
        a, b = int(cell[i, 0]), int(cell[ni - 1 - i, 0])
        assert (min(a, b), max(a, b)) in pairs  # first row of cells: lower side joined to upper


def test_cell_labels_fold_the_c():
    cell = polymesh.cell_labels(8, 3)
    assert sorted(cell.ravel().tolist()) == list(range(24))  # every label once
    assert np.array_equal(cell[0], [0, 1, 2]) and np.array_equal(cell[7], [3, 4, 5])
    assert abs(int(cell[3, 0]) - int(cell[4, 0])) == 3  # the two columns at the leading edge
    # Neighbours are never more than two columns apart, across the wake cut included.
    assert np.abs(np.diff(cell, axis=0)).max() <= 2 * 3
    with pytest.raises(ValueError):
        polymesh.cell_labels(7, 3)


def test_span_and_reference_area(grid: CGrid):
    mesh = polymesh.build(grid, span=0.25)
    assert set(np.unique(mesh.points[:, 2])) == {0.0, 0.25}
    area, _ = polymesh.face_vectors(mesh)
    name, start, count = mesh.patches[2]
    assert name == "frontAndBack"
    # The front and back faces together cover the domain twice.
    from foam_surrogate.cgrid import cell_areas

    assert math.isclose(
        np.abs(area[start : start + count, 2]).sum(), 2 * cell_areas(grid).sum(), rel_tol=1e-12
    )
    with pytest.raises(ValueError):
        polymesh.build(grid, span=0.0)


def test_unmatched_wake_cut_is_refused(grid: CGrid):
    broken = type(grid)(grid.x.copy(), grid.y.copy(), grid.n_wake)
    broken.y[0, 0] += 1e-6
    with pytest.raises(ValueError, match="wake cut"):
        polymesh.build(broken)


def test_written_files_round_trip(grid: CGrid, tmp_path: Path):
    mesh = polymesh.build(grid)
    folder = polymesh.write(mesh, tmp_path)
    assert folder == tmp_path / "constant" / "polyMesh"
    count, rows = read_list(folder / "points")
    assert count == mesh.points.shape[0] == len(rows)
    points = np.array([[float(v) for v in row.strip("()").split()] for row in rows])
    assert np.array_equal(points, mesh.points)  # 17 significant digits: exact
    count, rows = read_list(folder / "faces")
    faces = np.array([[int(v) for v in row[2:-1].split()] for row in rows])
    assert count == mesh.faces.shape[0] and np.array_equal(faces, mesh.faces)
    for name, array in (("owner", mesh.owner), ("neighbour", mesh.neighbour)):
        count, rows = read_list(folder / name)
        assert count == array.size and np.array_equal(np.array(rows, dtype=int), array)
        assert f"nCells:{mesh.n_cells}" in (folder / name).read_text()
    boundary = (folder / "boundary").read_text()
    for name, start, n in mesh.patches:
        block = boundary[boundary.index(f"    {name}\n") :]
        assert re.search(rf"nFaces\s+{n};\s+startFace\s+{start};", block)
    assert "type            wall;" in boundary and "type            empty;" in boundary


def test_written_points_are_read_back_exactly_and_a_short_list_is_refused(
    grid: CGrid, tmp_path: Path
):
    mesh = polymesh.build(grid)
    folder = polymesh.write(mesh, tmp_path)
    points = polymesh.read_points(tmp_path)
    assert points.dtype == np.float64 and np.array_equal(points, mesh.points)
    text = (folder / "points").read_text()
    last = text.rindex("(", 0, text.rindex(")\n"))
    (folder / "points").write_text(text[:last] + ")\n")  # the last point gone, the count kept
    with pytest.raises(ValueError, match="points"):
        polymesh.read_points(tmp_path)


def test_a_written_mesh_differs_from_the_mesh_only_where_one_of_its_files_does(
    grid: CGrid, tmp_path: Path
):
    mesh = polymesh.build(grid)
    polymesh.write(mesh, tmp_path)
    assert polymesh.differences(mesh, tmp_path) == []
    # The same points with two cells' labels swapped: only the owners and neighbours tell.
    a, b = 3, mesh.n_cells - 4
    swap = np.arange(mesh.n_cells)
    swap[[a, b]] = [b, a]
    relabelled = dataclasses.replace(mesh, owner=swap[mesh.owner], neighbour=swap[mesh.neighbour])
    polymesh.write(relabelled, tmp_path)
    assert polymesh.differences(mesh, tmp_path) == ["owner", "neighbour"]
    # A face turned round (its points in the other order) and a patch moved.
    turned = mesh.faces.copy()
    turned[0] = turned[0, ::-1]
    patches = tuple((n, s + 1, k - 1) if n == "farfield" else (n, s, k) for n, s, k in mesh.patches)
    polymesh.write(dataclasses.replace(mesh, faces=turned, patches=patches), tmp_path)
    assert polymesh.differences(mesh, tmp_path) == ["faces", "boundary"]
    nudged = mesh.points.copy()
    nudged[5, 0] = np.nextafter(nudged[5, 0], np.inf)
    polymesh.write(dataclasses.replace(mesh, points=nudged), tmp_path)
    assert polymesh.differences(mesh, tmp_path) == ["points"]
    # The boundary is compared as written: a patch's type makes the case two-dimensional.
    polymesh.write(mesh, tmp_path)
    boundary = tmp_path / "constant" / "polyMesh" / "boundary"
    text = boundary.read_text()
    for old, new in (
        ("type            empty;", "type            patch;"),
        ("\n3\n(\n", "\n4\n(\n"),
    ):
        assert text.count(old) == 1
        boundary.write_text(text.replace(old, new))
        assert polymesh.differences(mesh, tmp_path) == ["boundary"]


def test_plot3d_round_trip(grid: CGrid, tmp_path: Path):
    ni, nj = grid.x.shape
    path = tmp_path / "grid.p2dfmt.gz"
    with gzip.open(path, "wt") as f:
        f.write(f"1\n{ni} {nj}\n")
        for array in (grid.x, grid.y):
            f.write("\n".join(f"{v:.17e}" for v in array.T.ravel()) + "\n")
    x, y = plot3d.read_2d(path)
    assert np.array_equal(x, grid.x) and np.array_equal(y, grid.y)
    again = plot3d.as_cgrid(x, y)
    assert again.n_wake == grid.n_wake and again.shape == grid.shape
    flipped = plot3d.as_cgrid(x[::-1], y[::-1])  # a grid wrapped the other way is turned round
    assert np.array_equal(flipped.x, grid.x)
    with pytest.raises(ValueError):
        plot3d.as_cgrid(x[:, ::-1], y[:, ::-1])  # no wake cut along j = 0


def test_plot3d_rejects_malformed_files(tmp_path: Path):
    path = tmp_path / "bad.p2dfmt"
    path.write_text("2\n3 3\n" + "0 " * 18)
    with pytest.raises(ValueError, match="single-block"):
        plot3d.read_2d(path)
    path.write_text("1\n3 3\n" + "0 " * 17)
    with pytest.raises(ValueError, match="coordinates"):
        plot3d.read_2d(path)


def test_case_files(tmp_path: Path):
    flow = case.Flow(reynolds=6e6, alpha_deg=10.0, iterations=1234)
    case.write(tmp_path, flow)
    for name in (
        "system/controlDict",
        "system/fvSchemes",
        "system/fvSolution",
        "0/U",
        "0/p",
        "0/nuTilda",
        "0/nut",
    ):
        assert (tmp_path / name).is_file()
    assert (
        "nu              1.666666666666667e-07;"
        in (tmp_path / "constant/transportProperties").read_text()
    )
    control = (tmp_path / "system/controlDict").read_text()
    c, s = math.cos(math.radians(10)), math.sin(math.radians(10))
    assert f"dragDir         ({c:.16g} {s:.16g} 0)" in control
    assert f"liftDir         ({-s:.16g} {c:.16g} 0)" in control
    assert "endTime         1234;" in control
    assert f"uniform ({c:.16g} {s:.16g} 0)" in (tmp_path / "0/U").read_text()
    # Freestream nuTilda = 3 nu, and the eddy viscosity that goes with it: 3 nu fv1(3).
    assert (
        f"freestreamValue uniform {3.0 * (1 / 6e6):.16g};" in (tmp_path / "0/nuTilda").read_text()
    )
    nut = 3.0 * (1 / 6e6) * 27 / (27 + 7.1**3)
    assert f"freestreamValue uniform {nut:.16g};" in (tmp_path / "0/nut").read_text()
    schemes = (tmp_path / "system/fvSchemes").read_text()
    assert "div(phi,nuTilda) bounded Gauss linearUpwind grad(nuTilda);" in schemes  # second order


def test_flow_validation():
    with pytest.raises(ValueError):
        case.Flow(reynolds=0.0, alpha_deg=0.0)
    with pytest.raises(ValueError):
        case.Flow(reynolds=1e6, alpha_deg=90.0)
    assert case.Flow(reynolds=1e6, alpha_deg=0.0).direction == (1.0, 0.0)


def test_container_command_and_script(tmp_path: Path):
    job = runner.Job("alpha10/fine", start_from="alpha10/medium")
    text = runner.script(job)
    assert "cd /work/alpha10/fine" in text
    assert text.index("checkMesh") < text.index("simpleFoam")
    cmd = runner.command(tmp_path, job)
    assert cmd[0] == "podman" and runner.IMAGE in cmd and f"{tmp_path}:/work:z" in cmd
    assert "@sha256:" in runner.IMAGE  # pinned by digest, not by tag


def test_compressible_case_matches_the_reynolds_and_mach_numbers(tmp_path: Path):
    gas = case.Gas(mach=0.15)
    flow = case.Flow(reynolds=6e6, alpha_deg=10.0)
    speed_of_sound = math.sqrt(gas.gamma * gas.gas_constant * gas.temperature)
    assert math.isclose(gas.speed / speed_of_sound, 0.15)
    assert math.isclose(gas.density * gas.speed * 1.0 / gas.viscosity(6e6), 6e6)
    assert math.isclose(gas.density, gas.pressure / (gas.gas_constant * gas.temperature))
    case.write_compressible(tmp_path, flow, gas)
    control = (tmp_path / "system/controlDict").read_text()
    assert "application     rhoSimpleFoam;" in control
    assert f"magUInf         {gas.speed:.16g};" in control and "magUInf         1;" not in control
    assert f"pRef            {gas.pressure:.16g};" in control
    thermo = (tmp_path / "constant/thermophysicalProperties").read_text()
    assert (
        "equationOfState perfectGas;" in thermo
        and f"mu          {gas.viscosity(6e6):.16g};" in thermo
    )
    schemes = (tmp_path / "system/fvSchemes").read_text()
    assert "div(phi,h)" in schemes and "div(((rho*nuEff)*dev2(T(grad(U)))))" in schemes
    assert "div((nuEff*dev2(T(grad(U)))))" not in schemes
    solution = (tmp_path / "system/fvSolution").read_text()
    assert '"(U|h|nuTilda)"' in solution and "rho             0.05;" in solution
    # The pressure solver is limited (it stalls at round-off in pascals); simpleFoam's is not.
    assert "maxIter         20;" in solution and "maxIter" not in case.fv_solution()
    # Freestream nuTilda is still three times the kinematic viscosity.
    nu = gas.viscosity(6e6) / gas.density
    assert (
        f"freestreamValue uniform {3.0 * gas.viscosity(6e6) / gas.density:.16g};"
        in (tmp_path / "0/nuTilda").read_text()
    )
    assert nu > 0 and (tmp_path / "0/T").is_file() and (tmp_path / "0/alphat").is_file()
