"""Structured C-grids as OpenFOAM meshes, one cell thick, written directly as ``polyMesh`` files.

The wake cut is closed here: the coincident nodes along it are merged and the two rows of cells
that meet there share ordinary internal faces, so the solver sees no boundary in the wake.
Faces are written in OpenFOAM's order (internal faces by owner, then by neighbour; then the
boundary patches), with each face's normal pointing from its owner to its neighbour or out of
the domain.

Patches: ``airfoil`` (wall), ``farfield`` (the outer boundary and both outflow ends) and
``frontAndBack`` (empty, which makes the case two-dimensional).
"""

from __future__ import annotations

import gzip
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from foam_surrogate.cgrid import CGrid

IntArray = NDArray[np.int64]
Array = NDArray[np.float64]

PATCH_TYPES = {"airfoil": "wall", "farfield": "patch", "frontAndBack": "empty"}


@dataclass(frozen=True)
class PolyMesh:
    """Points, faces (four point labels each), face owners and neighbours, and the patches."""

    points: Array  # (n_points, 3)
    faces: IntArray  # (n_faces, 4)
    owner: IntArray  # (n_faces,)
    neighbour: IntArray  # (n_internal_faces,)
    patches: tuple[tuple[str, int, int], ...]  # name, first face, number of faces
    n_cells: int
    shape: tuple[int, int]  # cells in i and in j of the structured grid
    n_wake: int

    @property
    def n_internal_faces(self) -> int:
        return int(self.neighbour.size)


def cell_labels(ni: int, nj: int) -> IntArray:
    """OpenFOAM cell label of the structured cell ``[i, j]``.

    The C is folded at its middle: the cells are numbered column by column, each column on the
    lower half followed by the column facing it on the upper half. Neighbours across the wake
    cut then sit ``nj`` labels apart and neighbours along ``i`` two columns apart, so the
    matrix bandwidth is ``2 nj`` and the solver needs no renumbering.
    """
    if ni % 2:
        raise ValueError("the grid must have an even number of cells around the section")
    i = np.arange(ni)
    column = np.where(i < ni // 2, 2 * i, 2 * (ni - 1 - i) + 1)
    return (column[:, None] * nj + np.arange(nj)[None, :]).astype(np.int64)


def build(grid: CGrid, span: float = 1.0) -> PolyMesh:
    """The one-cell-thick mesh of ``grid``, from z = 0 to z = ``span``."""
    ni, nj = grid.shape
    nw = grid.n_wake
    if not 0 < nw < ni // 2:
        raise ValueError("the wake cut must be shorter than half the grid")
    if span <= 0.0:
        raise ValueError("span must be positive")

    # Point labels in the z = 0 plane, with the upper side of the wake cut (trailing edge
    # included) merged onto the lower side.
    keep = np.ones((ni + 1, nj + 1), dtype=bool)
    keep[ni - nw :, 0] = False
    label = np.cumsum(keep.ravel()).reshape(ni + 1, nj + 1) - 1
    label[ni - nw :, 0] = label[nw::-1, 0]
    if np.abs(grid.x[ni - nw :, 0] - grid.x[nw::-1, 0]).max() > 1e-12 or (
        np.abs(grid.y[ni - nw :, 0] - grid.y[nw::-1, 0]).max() > 1e-12
    ):
        raise ValueError("the two sides of the wake cut do not coincide")
    n2 = int(keep.sum())
    xy = np.column_stack([grid.x[keep], grid.y[keep]])
    points = np.vstack(
        [np.column_stack([xy, np.zeros(n2)]), np.column_stack([xy, np.full(n2, span)])]
    )

    def quad(a: IntArray, b: IntArray, c: IntArray, d: IntArray) -> IntArray:
        return np.column_stack([a.ravel(), b.ravel(), c.ravel(), d.ravel()])

    cell = cell_labels(ni, nj)
    lo, hi = label, label + n2  # the z = 0 and z = span copies of a node

    # Internal faces, each written with its normal pointing from the first cell to the second:
    # between neighbours in i, between neighbours in j, and across the wake cut (lower to upper).
    faces_i = quad(lo[1:ni, :-1], lo[1:ni, 1:], hi[1:ni, 1:], hi[1:ni, :-1])
    faces_j = quad(lo[:-1, 1:nj], hi[:-1, 1:nj], hi[1:, 1:nj], lo[1:, 1:nj])
    wake = np.arange(nw)
    faces_w = quad(lo[wake, 0], lo[wake + 1, 0], hi[wake + 1, 0], hi[wake, 0])
    faces_int = np.vstack([faces_i, faces_j, faces_w])
    first = np.concatenate([cell[:-1, :].ravel(), cell[:, :-1].ravel(), cell[wake, 0]])
    second = np.concatenate([cell[1:, :].ravel(), cell[:, 1:].ravel(), cell[ni - 1 - wake, 0]])

    # OpenFOAM wants the owner to be the lower label, with the normal pointing out of it, and
    # the internal faces sorted by owner and then by neighbour.
    swap = first > second
    faces_int[swap] = faces_int[swap][:, ::-1]
    own_int, nei_int = np.minimum(first, second), np.maximum(first, second)
    order = np.lexsort((nei_int, own_int))
    faces_int, own_int, nei_int = faces_int[order], own_int[order], nei_int[order]

    # Boundary faces, normals pointing out of the domain.
    wall = np.arange(nw, ni - nw)
    faces_wall = quad(lo[wall, 0], lo[wall + 1, 0], hi[wall + 1, 0], hi[wall, 0])
    own_wall = cell[wall, 0]

    faces_outer = quad(lo[:-1, nj], hi[:-1, nj], hi[1:, nj], lo[1:, nj])
    faces_first = quad(lo[0, :-1], hi[0, :-1], hi[0, 1:], lo[0, 1:])
    faces_last = quad(lo[ni, :-1], lo[ni, 1:], hi[ni, 1:], hi[ni, :-1])
    faces_far = np.vstack([faces_first, faces_outer, faces_last])
    own_far = np.concatenate([cell[0, :], cell[:, nj - 1], cell[ni - 1, :]])

    back = quad(lo[:-1, :-1], lo[:-1, 1:], lo[1:, 1:], lo[1:, :-1])
    front = quad(hi[:-1, :-1], hi[1:, :-1], hi[1:, 1:], hi[:-1, 1:])
    faces_fb = np.vstack([back, front])
    own_fb = np.concatenate([cell.ravel(), cell.ravel()])

    patches: list[tuple[str, int, int]] = []
    start = faces_int.shape[0]
    blocks = (("airfoil", faces_wall), ("farfield", faces_far), ("frontAndBack", faces_fb))
    for name, block in blocks:
        patches.append((name, start, block.shape[0]))
        start += block.shape[0]

    return PolyMesh(
        points=points,
        faces=np.vstack([faces_int, faces_wall, faces_far, faces_fb]),
        owner=np.concatenate([own_int, own_wall, own_far, own_fb]),
        neighbour=nei_int,
        patches=tuple(patches),
        n_cells=ni * nj,
        shape=(ni, nj),
        n_wake=nw,
    )


def face_vectors(mesh: PolyMesh, faces: slice | None = None) -> tuple[Array, Array]:
    """Area vector and centroid of every face, or of ``faces`` alone (the faces are planar or
    nearly planar quads)."""
    p = mesh.points[mesh.faces if faces is None else mesh.faces[faces]]  # (n_faces, 4, 3)
    area = 0.5 * np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
    return area, p.mean(axis=1)


def check(mesh: PolyMesh) -> dict[str, float]:
    """Topology and geometry checks that OpenFOAM's ``checkMesh`` would also make.

    Returns the largest closure error of any cell relative to its face areas (zero for a closed
    cell), the smallest cell volume, and the number of faces whose normal points the wrong way.
    """
    area, centre = face_vectors(mesh)
    n_int = mesh.n_internal_faces
    closure = np.zeros((mesh.n_cells, 3))
    total = np.zeros(mesh.n_cells)
    np.add.at(closure, mesh.owner, area)
    np.add.at(closure, mesh.neighbour, -area[:n_int])
    magnitude = np.linalg.norm(area, axis=1)
    np.add.at(total, mesh.owner, magnitude)
    np.add.at(total, mesh.neighbour, magnitude[:n_int])

    # Cell centres as the mean of the face centroids, then volumes by the divergence theorem.
    centroid = np.zeros((mesh.n_cells, 3))
    count = np.zeros(mesh.n_cells)
    np.add.at(centroid, mesh.owner, centre)
    np.add.at(centroid, mesh.neighbour, centre[:n_int])
    np.add.at(count, mesh.owner, 1.0)
    np.add.at(count, mesh.neighbour, 1.0)
    centroid /= count[:, None]
    flux = np.einsum("ij,ij->i", area, centre)
    volume = np.zeros(mesh.n_cells)
    np.add.at(volume, mesh.owner, flux)
    np.add.at(volume, mesh.neighbour, -flux[:n_int])
    volume /= 3.0

    towards = centroid[mesh.neighbour] - centroid[mesh.owner[:n_int]]
    wrong_internal = int((np.einsum("ij,ij->i", area[:n_int], towards) <= 0.0).sum())
    outwards = centre[n_int:] - centroid[mesh.owner[n_int:]]
    wrong_boundary = int((np.einsum("ij,ij->i", area[n_int:], outwards) <= 0.0).sum())

    own, nei = mesh.owner[:n_int], mesh.neighbour
    ordered = bool(np.all(own < nei)) and bool(
        np.all((np.diff(own) > 0) | ((np.diff(own) == 0) & (np.diff(nei) > 0)))
    )
    return {
        "closure": float((np.linalg.norm(closure, axis=1) / total).max()),
        "min_volume": float(volume.min()),
        "wrong_normals": float(wrong_internal + wrong_boundary),
        "upper_triangular": float(ordered),
        "faces_per_cell": float(count.min() if count.min() == count.max() else -1.0),
    }


_HEADER = """/*--------------------------------*- C++ -*----------------------------------*\\
  =========                 |
  \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\\\    /   O peration     |
    \\\\  /    A nd           | Written by foam-surrogate
     \\\\/     M anipulation  |
\\*---------------------------------------------------------------------------*/
FoamFile
{{
    version     2.0;
    format      ascii;
    class       {cls};{note}
    location    "constant/polyMesh";
    object      {obj};
}}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

"""


def _header(cls: str, obj: str, note: str = "") -> str:
    line = f'\n    note        "{note}";' if note else ""
    return _HEADER.format(cls=cls, obj=obj, note=line)


def _boundary(mesh: PolyMesh) -> str:
    """The ``boundary`` file of ``mesh``: each patch's type, face count and first face."""
    entries: list[str] = []
    for name, start, count in mesh.patches:
        kind = PATCH_TYPES[name]
        group = f"\n        inGroups        1({kind});" if kind != "patch" else ""
        entries.append(
            f"    {name}\n    {{\n        type            {kind};{group}\n"
            f"        nFaces          {count};\n        startFace       {start};\n    }}\n"
        )
    header = _header("polyBoundaryMesh", "boundary")
    return f"{header}{len(mesh.patches)}\n(\n{''.join(entries)})\n"


def write(mesh: PolyMesh, case: str | Path, compress: bool = False) -> Path:
    """Write ``constant/polyMesh`` under ``case`` and return that folder."""
    folder = Path(case) / "constant" / "polyMesh"
    folder.mkdir(parents=True, exist_ok=True)
    suffix = ".gz" if compress else ""
    opener = gzip.open if compress else open
    note = (
        f"nPoints:{mesh.points.shape[0]}  nCells:{mesh.n_cells}  "
        f"nFaces:{mesh.faces.shape[0]}  nInternalFaces:{mesh.n_internal_faces}"
    )

    def dump(name: str, cls: str, array: np.ndarray, fmt: str, with_note: bool = False) -> None:
        with opener(folder / (name + suffix), "wt", encoding="ascii") as f:
            f.write(_header(cls, name, note if with_note else ""))
            f.write(f"{array.shape[0]}\n(\n")
            np.savetxt(f, array, fmt=fmt)
            f.write(")\n")

    dump("points", "vectorField", mesh.points, "(%.17g %.17g %.17g)")
    dump("faces", "faceList", mesh.faces, "4(%d %d %d %d)")
    dump("owner", "labelList", mesh.owner, "%d", with_note=True)
    dump("neighbour", "labelList", mesh.neighbour, "%d", with_note=True)

    (folder / "boundary").write_text(_boundary(mesh), encoding="ascii")
    # The structured shape, so that fields can be moved between levels of a family.
    grid = {"ni": mesh.shape[0], "nj": mesh.shape[1], "n_wake": mesh.n_wake, "cells": "folded"}
    (Path(case) / "grid.json").write_text(json.dumps(grid) + "\n")
    return folder


def _numbers(path: Path, width: int, dtype: type[np.generic]) -> NDArray[Any]:
    """A list file's entries, ``width`` numbers each, as ``write`` wrote them; a list whose
    count is not its length is refused."""
    text = path.read_text(encoding="ascii")
    start = re.search(r"^(\d+)\n\(\n", text, flags=re.MULTILINE)
    if start is None:
        raise ValueError(f"{path}: no list")
    count = int(start.group(1))
    block = text[start.end() : text.rindex(")")]
    values = np.array(block.replace("(", " ").replace(")", " ").split(), dtype=dtype)
    if values.size != width * count:
        raise ValueError(f"{path}: {count} entries declared, {values.size / width:g} written")
    return values.reshape(count, width)


def read_points(case: str | Path) -> Array:
    """The points of ``constant/polyMesh`` under ``case`` as ``write`` wrote them: 17 significant
    digits, so exactly the points written. A list whose count is not its length is refused."""
    return _numbers(Path(case) / "constant" / "polyMesh" / "points", 3, np.float64)


def differences(mesh: PolyMesh, case: str | Path) -> list[str]:
    """The files of ``constant/polyMesh`` under ``case`` that are not ``mesh`` as ``write`` writes
    it, compared exactly: ``points``, ``faces``, ``owner``, ``neighbour`` and ``boundary``. The
    points alone do not fix the cells' order, which the fields written on the mesh follow."""
    folder = Path(case) / "constant" / "polyMesh"
    faces = _numbers(folder / "faces", 5, np.int64)
    same = {
        "points": np.array_equal(read_points(case), mesh.points),
        "faces": bool((faces[:, 0] == 4).all()) and np.array_equal(faces[:, 1:], mesh.faces),
        "owner": np.array_equal(_numbers(folder / "owner", 1, np.int64)[:, 0], mesh.owner),
        "neighbour": np.array_equal(
            _numbers(folder / "neighbour", 1, np.int64)[:, 0], mesh.neighbour
        ),
        "boundary": (folder / "boundary").read_text(encoding="ascii") == _boundary(mesh),
    }
    return [name for name, equal in same.items() if not equal]
