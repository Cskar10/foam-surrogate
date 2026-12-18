"""``studies/surrogates/surfaces.py`` end to end on a made-up root: each candidate's fine level of
record solved with known pressures (as ``test_fields_study.py`` writes a dataset case's), S2's
kept prediction at its faces with the SHA-256 ``candidates.json`` names, and the re-run's manifest;
then ``rerun/surfaces.csv`` read back, and the script's refusals."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import io
import json
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from foam_files import write_time
from foam_surrogate import case, polymesh, solution
from foam_surrogate.cgrid import generate
from test_fields_study import forces_file

STUDY = Path(__file__).resolve().parent.parent / "studies" / "surrogates"
#: The re-run manifest's columns the script reads: a candidate's design, and its fine level of
#: record's iterations, Cl and Cd.
COLUMNS = ("name", "set", "seed", "family", "m", "p", "t", "alpha_deg", "reynolds")
LABELS = ("fine_iterations", "Cl_fine", "Cd_fine")
#: Two made-up candidates, each its own solve, at the search's Re; their Cl and Cd at the last
#: time, as forceCoeffs and the manifest give them. In the prereg's order, plain before gated,
#: which is not their names' sorted order.
CANDIDATES = (
    (("S0-plain-0", "candidate", 0, "4-digit", 0.02, 0.4, 0.12, 2.0, 3e6), (1.2345, 0.0123)),
    (("S0-gated-1", "candidate", 1, "4-digit", 0.05, 0.3, 0.15, 4.5, 3e6), (1.4567, 0.0156)),
)
KEPT = "studies/surrogates/build/s2/candidates"


def script() -> ModuleType:
    if str(STUDY) not in sys.path:
        sys.path.insert(0, str(STUDY))  # the script imports fields.py, beside it, by name
    spec = importlib.util.spec_from_file_location("surrogates_surfaces", STUDY / "surfaces.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Root:
    """The made-up repository: ``here`` its ``studies/surrogates``, and what was written into it,
    by candidate: the section, the pressure of each cell, S2's kept faces."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        self.repo = tmp_path / "repo"
        self.here = self.repo / "studies" / "surrogates"
        self.module = module = script()
        monkeypatch.setattr(module.fields, "MULTIPLIER", 1)  # a 96 by 26 grid, not the fine one's
        monkeypatch.setattr(module, "HERE", self.here)
        monkeypatch.setattr(module, "REPO", self.repo)
        self.out = self.here / "rerun" / "surfaces.csv"
        dataset = module.fields.dataset()
        self.section: dict[str, solution.Section] = {}
        self.pressure: dict[str, np.ndarray[Any, Any]] = {}
        self.faces: dict[str, np.ndarray[Any, Any]] = {}
        files: dict[str, str] = {}
        lines = [",".join(COLUMNS + LABELS)]
        rng = np.random.default_rng(7)
        for index, (row, (cl, cd)) in enumerate(CANDIDATES):
            name = row[0]
            made = dataset.Case(*row)
            grid = generate(dataset.section(made), dataset.FAMILY, 1)
            mesh = polymesh.build(grid)
            ni, nj = grid.shape
            level = self.here / "build" / "rerun" / name / "fine"
            level.mkdir(parents=True)
            polymesh.write(mesh, level)
            record = {**made._asdict(), "level": "fine", "iterations": 3000, "modified": False}
            (level / "case.json").write_text(json.dumps(record, indent=2) + "\n")
            shape = {"ni": ni, "nj": nj, "n_wake": grid.n_wake, "cells": "folded"}
            (level / "grid.json").write_text(json.dumps(shape) + "\n")
            (level / "0").mkdir()
            # A pressure that differs from cell to cell, and not by height alone, so that a face
            # given another face's cell, or the section read in another order, shows.
            centres = solution.cell_centres(grid)
            pressure = 0.3 * index - 10.0 * centres[:, 1] + 0.7 * centres[:, 0] ** 2
            velocity = np.column_stack([1.0 + centres[:, 0], centres[:, 1], np.zeros(mesh.n_cells)])
            nut = 1e-5 * (1.0 + np.arange(mesh.n_cells) / mesh.n_cells)
            n_faces = ni - 2 * grid.n_wake
            shear = np.tile([-2e-4, 1e-5, 0.0], (n_faces, 1))
            write_time(
                level / "3000", case.Flow(row[8], row[7], 3000), pressure, velocity, nut, shear
            )
            forces_file(level, [(2999.0, 9.0, 9.0), (3000.0, cd, cl)])
            lines.append(",".join([*map(str, row), "3000", repr(cl), repr(cd)]))
            # S2's kept prediction: its pressure and shear at each face, each member's and their
            # mean, every column different, so that a column taken for another shows.
            members = rng.normal(size=(5, n_faces, 3))
            mean = members.mean(axis=0)
            folder = self.repo / KEPT
            folder.mkdir(parents=True, exist_ok=True)
            np.savez(folder / f"{name}.npz", faces=mean, faces_members=members)
            files[f"{name}.npz"] = hashlib.sha256((folder / f"{name}.npz").read_bytes()).hexdigest()
            self.section[name] = solution.section(mesh)
            self.pressure[name] = pressure
            self.faces[name] = mean
        (self.here / "rerun").mkdir(parents=True)
        (self.here / "rerun" / "manifest.csv").write_text("\n".join(lines) + "\n")
        self.record: dict[str, Any] = {
            "candidates": {"names": [row[0] for row, _ in CANDIDATES]},
            "kept": {"folder": KEPT, "files": files},
        }
        (self.here / "predictions").mkdir()
        self.write_record()

    def write_record(self) -> None:
        path = self.here / "predictions" / "candidates.json"
        path.write_text(json.dumps(self.record, indent=2) + "\n")

    def written(self) -> list[dict[str, str]]:
        with io.StringIO(self.out.read_text()) as f:
            return list(csv.DictReader(f))


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Root:
    return Root(tmp_path, monkeypatch)


def test_each_face_of_each_candidate_has_its_centre_and_the_cfd_s_and_s2_s_cp_in_order(root: Root):
    root.module.main()
    rows = root.written()
    assert list(rows[0]) == ["name", "face", "x", "y", "Cp_CFD", "Cp_S2"]
    where: list[tuple[str, int, float, float]] = []
    cfd: list[float] = []
    s2: list[float] = []
    for row, _ in CANDIDATES:
        name = row[0]
        section, pressure, faces = root.section[name], root.pressure[name], root.faces[name]
        for k in range(len(section.area)):
            where.append((name, k, float(section.centre[k, 0]), float(section.centre[k, 1])))
            # The wall is zeroGradient: a face's pressure is its wall cell's, read back from the
            # text the level holds. Cp = 2p, with the freestream at unit speed and pressure 0.
            cfd.append(2.0 * float(pressure[section.owner[k]]))
            s2.append(2.0 * float(faces[k, 0]))
    assert [(r["name"], int(r["face"]), float(r["x"]), float(r["y"])) for r in rows] == where
    assert [float(r["Cp_CFD"]) for r in rows] == pytest.approx(cfd, rel=1e-11, abs=1e-12)
    assert [float(r["Cp_S2"]) for r in rows] == s2


def nothing_written(root: Root) -> bool:
    return not root.out.exists() and not root.out.with_name("surfaces.csv.part").exists()


Rows = list[dict[str, str]]


def rewrite_manifest(root: Root, change: Callable[[Rows], Rows]) -> None:
    """The made-up re-run's manifest written again with its rows changed, its columns kept."""
    path = root.here / "rerun" / "manifest.csv"
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        columns = list(reader.fieldnames or [])
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(change(rows))


def another_prediction(root: Root, name: str) -> None:
    """Another prediction in its place, read as well as the first: only its SHA-256 tells."""
    faces = root.faces[name]
    np.savez(root.repo / KEPT / f"{name}.npz", faces=faces + 1.0, faces_members=faces[None])


def bytes_numpy_cannot_read(root: Root, name: str) -> None:
    """No numpy archive at all: refused on its SHA-256 only if that is checked before numpy reads
    it, whose own error comes first otherwise."""
    (root.repo / KEPT / f"{name}.npz").write_bytes(b"not a numpy archive\n")


def the_other_candidate_s_file(root: Root, name: str) -> None:
    """The other candidate's kept file in its place: a SHA-256 the record names, for the other."""
    other = next(row[0] for row, _ in CANDIDATES if row[0] != name)
    folder = root.repo / KEPT
    (folder / f"{name}.npz").write_bytes((folder / f"{other}.npz").read_bytes())


@pytest.mark.parametrize(
    "replace",
    [another_prediction, bytes_numpy_cannot_read, the_other_candidate_s_file],
    ids=["another prediction", "bytes numpy cannot read", "the other candidate's file"],
)
def test_a_kept_prediction_that_is_not_the_file_its_record_names_is_refused(
    root: Root, replace: Callable[[Root, str], None]
):
    name = CANDIDATES[1][0][0]
    replace(root, name)
    with pytest.raises(ValueError, match=f"{name}.npz: not the file candidates.json names"):
        root.module.main()
    assert nothing_written(root)


LABEL_CHANGES = [("fine_iterations", "3001"), ("Cl_fine", "1.2345000001"), ("Cd_fine", "0.0124")]


@pytest.mark.parametrize(("label", "value"), LABEL_CHANGES)
def test_a_level_that_does_not_hold_its_manifest_row_s_iterations_cl_and_cd_is_refused(
    root: Root, label: str, value: str
):
    # The first candidate's row, whose Cl is 1.2345 and Cd 0.0123.
    rewrite_manifest(root, lambda rows: [{**rows[0], label: value}, *rows[1:]])
    with pytest.raises(ValueError, match="not the manifest's"):
        root.module.main()
    assert nothing_written(root)


def test_a_level_that_is_not_its_manifest_row_s_case_is_refused(root: Root):
    # Its mesh, fields and forceCoeffs untouched, so that only the check of the level's own files
    # (fields.mesh_of: its case.json, grid.json and mesh against the row's case) tells.
    name = CANDIDATES[0][0][0]
    path = root.here / "build" / "rerun" / name / "fine" / "case.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "alpha_deg": 2.5}) + "\n")
    with pytest.raises(ValueError, match="case.json: alpha_deg not the manifest's"):
        root.module.main()
    assert nothing_written(root)


def test_the_surfaces_are_written_once(root: Root):
    root.out.write_text("written before\n")
    with pytest.raises(SystemExit, match="already there: the surfaces are written once"):
        root.module.main()
    assert root.out.read_text() == "written before\n"


#: The re-run's solves other than the candidates, each its own solve in their order: a candidate
#: that takes an earlier one's solve has no row of its own, and its surface would be another's.
SOLVES: dict[str, Callable[[Rows], Rows]] = {
    "a candidate without a solve of its own": lambda rows: rows[:1],
    "no solve": lambda rows: [],
    "the solves in another order": lambda rows: rows[::-1],
}


@pytest.mark.parametrize("change", SOLVES.values(), ids=list(SOLVES))
def test_the_solves_must_be_the_candidates_each_its_own_in_their_order(
    root: Root, change: Callable[[Rows], Rows]
):
    rewrite_manifest(root, change)
    with pytest.raises(ValueError, match="not the candidates, each its own solve in their order"):
        root.module.main()
    assert nothing_written(root)


@pytest.mark.parametrize("value", [np.nan, np.inf], ids=["nan", "inf"])
def test_a_kept_prediction_whose_pressure_is_not_finite_is_refused(root: Root, value: float):
    # Named by its record, so its SHA-256 holds: only its values tell. (The CFD's fields are
    # refused where not finite by solution.read.)
    name = CANDIDATES[1][0][0]
    faces = root.faces[name].copy()
    faces[7, 0] = value
    path = root.repo / KEPT / f"{name}.npz"
    np.savez(path, faces=faces, faces_members=faces[None])
    root.record["kept"]["files"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    root.write_record()
    with pytest.raises(ValueError, match=f"{name}.npz: S2's pressure is not finite"):
        root.module.main()
    assert nothing_written(root)
