"""Carrying a solution from one level of a family to the next."""

import json
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from foam_surrogate import case, fields, polymesh
from foam_surrogate.cgrid import CGrid, GridFamily, generate
from foam_surrogate.geometry import Naca4

SMALL = GridFamily(unit_surface=6, unit_wake=4, unit_normal=6, reference=10)


def test_prolong_reproduces_linear_functions():
    i, j = np.meshgrid(np.arange(10) + 0.5, np.arange(6) + 0.5, indexing="ij")
    source = 2.0 * i / 10 - 3.0 * j / 6 + 1.0  # linear in the unit-square coordinates
    fine = fields.prolong(source, 14, 9)
    it, jt = np.meshgrid(np.arange(14) + 0.5, np.arange(9) + 0.5, indexing="ij")
    exact = 2.0 * it / 14 - 3.0 * jt / 9 + 1.0
    interior = (slice(1, -1), slice(1, -1))  # the outermost cells are held, not extrapolated
    assert np.allclose(fine[interior], exact[interior], atol=1e-12)
    assert fine.min() >= source.min() - 1e-12 and fine.max() <= source.max() + 1e-12


def test_prolong_handles_vectors_and_identity():
    rng = np.random.default_rng(1)
    source = rng.normal(size=(8, 5, 3))
    assert np.allclose(fields.prolong(source, 8, 5), source)
    assert fields.prolong(source, 16, 10).shape == (16, 10, 3)


def test_field_text_round_trip(tmp_path: Path):
    flow = case.Flow(reynolds=1e6, alpha_deg=4.0)
    template = case.velocity(flow)
    values = np.arange(12.0).reshape(4, 3) / 7.0
    path = tmp_path / "U"
    path.write_text(fields.with_internal(template, values))
    assert np.allclose(fields.read_internal(path), values, rtol=1e-11)
    assert "freestreamVelocity" in path.read_text()  # the boundary conditions are untouched
    scalars = np.linspace(-1.0, 1.0, 5)
    path.write_text(fields.with_internal(case.pressure(), scalars))
    assert np.allclose(fields.read_internal(path), scalars)
    with pytest.raises(ValueError):
        fields.with_internal("no field here", scalars)
    (tmp_path / "plain").write_text(case.pressure())
    with pytest.raises(ValueError, match="non-uniform"):
        fields.read_internal(tmp_path / "plain")  # a uniform field has no list to read


def _write_case(root: Path, multiplier: int) -> tuple[CGrid, Path]:
    grid = generate(Naca4.from_designation("2412"), SMALL, multiplier)
    target = root / f"m{multiplier}"
    polymesh.write(polymesh.build(grid), target)
    case.write(target, case.Flow(reynolds=1e6, alpha_deg=4.0))
    return grid, target


def test_initialise_moves_a_smooth_field_between_levels(tmp_path: Path):
    coarse_grid, coarse = _write_case(tmp_path, 5)
    fine_grid, fine = _write_case(tmp_path, 7)
    assert json.loads((coarse / "grid.json").read_text())["n_wake"] == coarse_grid.n_wake

    def smooth(grid: CGrid) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """A field that is smooth in index space: the cell-centre index coordinates themselves."""
        ni, nj = grid.shape
        u, v = np.meshgrid((np.arange(ni) + 0.5) / ni, (np.arange(nj) + 0.5) / nj, indexing="ij")
        return u, v

    u, v = smooth(coarse_grid)
    labels = polymesh.cell_labels(*coarse_grid.shape)
    ordered = np.empty(labels.size)
    time = coarse / "100"
    time.mkdir()
    for name, values in (("p", u + 2 * v), ("nuTilda", u * 0 + 3e-6)):
        ordered[labels.ravel()] = values.ravel()
        template = (coarse / "0" / name).read_text()
        (time / name).write_text(fields.with_internal(template, ordered))
    vec = np.empty((labels.size, 3))
    vec[labels.ravel()] = np.stack([u, v, 0 * u], axis=-1).reshape(-1, 3)
    (time / "U").write_text(fields.with_internal((coarse / "0" / "U").read_text(), vec))

    fields.initialise(coarse, fine)

    assert "uniform" in (fine / "0.orig" / "p").read_text()  # the written initial field is kept
    ut, vt = smooth(fine_grid)
    labels_t = polymesh.cell_labels(*fine_grid.shape)
    p = fields.read_internal(fine / "0" / "p")[labels_t]
    interior = (slice(1, -1), slice(1, -1))
    assert np.allclose(p[interior], (ut + 2 * vt)[interior], atol=1e-10)
    velocity = fields.read_internal(fine / "0" / "U")[labels_t]
    assert np.allclose(velocity[..., 0][interior], ut[interior], atol=1e-10)
    assert np.allclose(fields.read_internal(fine / "0" / "nuTilda"), 3e-6)


def test_initialise_refuses_unrelated_cases(tmp_path: Path):
    _, coarse = _write_case(tmp_path, 5)
    _, fine = _write_case(tmp_path, 7)
    with pytest.raises(ValueError, match="no solution"):
        fields.initialise(coarse, fine)
    shape = json.loads((fine / "grid.json").read_text())
    shape["nj"] += 1
    (fine / "grid.json").write_text(json.dumps(shape))
    with pytest.raises(ValueError, match="one family"):
        fields.initialise(coarse, fine)
