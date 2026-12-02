"""A solved level of a case: its fields on the cells and on the section, and the lift and drag
integrated from the section's fields as OpenFOAM's ``forceCoeffs`` integrates them.

The force on the section is, over its faces, the pressure times the face's area vector, which
points out of the flow and into the section, less the face's area times the wall shear stress
that the ``wallShearStress`` function object writes: the stress on the flow, whose opposite the
section feels. With unit density, speed and chord (``case.control_dict``), a coefficient is the
force along its direction over half the span: drag along (cos α, sin α) and lift along
(-sin α, cos α), as ``case.Flow.direction`` gives them to the solver.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from foam_surrogate import fields, polymesh
from foam_surrogate.cgrid import CGrid
from foam_surrogate.polymesh import IntArray, PolyMesh, cell_labels

Array = NDArray[np.float64]

#: The patch of the section's faces (``polymesh.build``), on which the solver's forces act.
PATCH = "airfoil"


@dataclass(frozen=True)
class Section:
    """The section's faces, in the mesh's order: each one's area vector (n, 2), out of the flow
    and into the section; its centre (n, 2); and the wall cell beside it (n,)."""

    area: Array
    centre: Array
    owner: IntArray


@dataclass(frozen=True)
class Solution:
    """A solved level's fields at its last time: on the cells, in OpenFOAM's cell order, the
    velocity's u and v (n, 2), the pressure and the eddy viscosity nut (n,); on the section's
    faces, in the mesh's order, the pressure (the wall cell's, the wall being zeroGradient) and
    the wall shear stress's x and y (n, 2)."""

    time: float
    velocity: Array
    pressure: Array
    nut: Array
    wall_pressure: Array
    wall_shear: Array


def _faces(mesh: PolyMesh) -> slice:
    """The section's faces among the mesh's."""
    (start, count), *others = [(s, n) for name, s, n in mesh.patches if name == PATCH]
    if others:
        raise ValueError(f"the mesh has more than one {PATCH} patch")
    return slice(start, start + count)


def section(mesh: PolyMesh) -> Section:
    """The faces of the ``airfoil`` patch: the third component of a side face's vectors is zero
    and is left out."""
    faces = _faces(mesh)
    area, centre = polymesh.face_vectors(mesh)
    return Section(
        area=area[faces, :2].copy(), centre=centre[faces, :2].copy(), owner=mesh.owner[faces].copy()
    )


def cell_centres(grid: CGrid) -> Array:
    """Each cell's centre in OpenFOAM's cell order, shape (n, 2): the centroid of its
    quadrilateral, which is where OpenFOAM's decomposition into pyramids puts the centre of a
    flat-sided cell one cell thick (at half the span, left out here).

    The centroid is taken about the mean of the cell's corners, so that a cell much smaller than
    its distance from the origin keeps its precision.
    """
    corners = [
        (grid.x[:-1, :-1], grid.y[:-1, :-1]),
        (grid.x[1:, :-1], grid.y[1:, :-1]),
        (grid.x[1:, 1:], grid.y[1:, 1:]),
        (grid.x[:-1, 1:], grid.y[:-1, 1:]),
    ]
    mx = sum(c[0] for c in corners) / 4
    my = sum(c[1] for c in corners) / 4
    twice_area = np.zeros_like(mx)
    sx, sy = np.zeros_like(mx), np.zeros_like(mx)
    for k in range(4):
        (x0, y0), (x1, y1) = corners[k], corners[(k + 1) % 4]
        x0, y0, x1, y1 = x0 - mx, y0 - my, x1 - mx, y1 - my
        cross = x0 * y1 - x1 * y0
        twice_area += cross
        sx += (x0 + x1) * cross
        sy += (y0 + y1) * cross
    cx = mx + sx / (3 * twice_area)
    cy = my + sy / (3 * twice_area)
    ni, nj = grid.shape
    out = np.empty((ni * nj, 2))
    out[cell_labels(ni, nj).ravel()] = np.column_stack([cx.ravel(), cy.ravel()])
    return out


def _patch(path: Path, name: str) -> tuple[str, str]:
    """A field's entry for one patch: its type and the entry's text."""
    text = path.read_text()
    found = re.compile(rf"\n\s*{re.escape(name)}\s*\n\s*\{{").search(
        text, text.index("boundaryField")
    )
    if found is None:
        raise ValueError(f"{path}: no {name} patch")
    entry = text[found.end() : text.index("}", found.end())]
    kind = re.search(r"type\s+(\w+)\s*;", entry)
    if kind is None:
        raise ValueError(f"{path}: the {name} patch has no type")
    return kind.group(1), entry


def _patch_vectors(path: Path, name: str, faces: int) -> Array:
    """A vector field's values on a patch of ``faces`` faces, (faces, 3)."""
    _, entry = _patch(path, name)
    uniform = re.search(r"value\s+uniform\s+\(([^)]*)\)\s*;", entry)
    if uniform is not None:
        vector = np.array(uniform.group(1).split(), dtype=np.float64)
        if vector.shape != (3,):
            raise ValueError(f"{path}: the {name} patch's uniform value is not a vector")
        return np.tile(vector, (faces, 1))
    listed = re.search(r"value\s+nonuniform\s+List<vector>\s*(\d+)\s*\(", entry)
    if listed is None:
        raise ValueError(f"{path}: the {name} patch has no values")
    count = int(listed.group(1))
    block = entry[listed.end() : entry.rindex(")")]
    values = np.array(block.replace("(", " ").replace(")", " ").split(), dtype=np.float64)
    if count != faces or values.size != 3 * count:
        raise ValueError(f"{path}: {values.size // 3} values on the {name} patch of {faces} faces")
    return values.reshape(count, 3)


def read(level: str | Path, mesh: PolyMesh) -> Solution:
    """The fields at the last time of a solved level, whose mesh is ``mesh``."""
    last = fields.latest_time(level)
    if float(last.name) <= 0.0:
        raise ValueError(f"{level}: no solution, only the set-up")
    n = mesh.n_cells
    cells: dict[str, Array] = {}
    for name, shape in (("U", (n, 3)), ("p", (n,)), ("nut", (n,))):
        cells[name] = fields.read_internal(last / name)
        if cells[name].shape != shape:
            raise ValueError(f"{last / name}: shape {cells[name].shape}, not {shape} for the mesh")
    kind, _ = _patch(last / "p", PATCH)
    if kind != "zeroGradient":
        raise ValueError(f"{last / 'p'}: the {PATCH} patch is {kind}, not zeroGradient")
    owner = mesh.owner[_faces(mesh)]
    shear = _patch_vectors(last / "wallShearStress", PATCH, owner.size)
    for name, values in (*cells.items(), ("wallShearStress", shear)):
        if not np.isfinite(values).all():
            raise ValueError(f"{last / name}: a value is not finite")
    return Solution(
        time=float(last.name),
        velocity=cells["U"][:, :2].copy(),
        pressure=cells["p"],
        nut=cells["nut"],
        wall_pressure=cells["p"][owner],
        wall_shear=shear[:, :2].copy(),
    )


def coefficients(
    area: Array, pressure: Array, shear: Array, alpha_deg: float, span: float = 1.0
) -> tuple[float, float]:
    """Lift and drag coefficients from the section's faces: their area vectors (n, 2), the
    pressure on each (n,) and the wall shear stress on each (n, 2), at ``alpha_deg`` degrees."""
    area, pressure, shear = (np.asarray(a, dtype=np.float64) for a in (area, pressure, shear))
    n = area.shape[0]
    if area.shape != (n, 2) or pressure.shape != (n,) or shear.shape != (n, 2):
        raise ValueError(
            f"expected each face's area vector (n, 2), pressure (n,) and shear (n, 2), got "
            f"{area.shape}, {pressure.shape} and {shear.shape}"
        )
    if not (np.isfinite(area).all() and np.isfinite(pressure).all() and np.isfinite(shear).all()):
        raise ValueError("a face's area, pressure or shear is not finite")
    magnitude = np.hypot(area[:, 0], area[:, 1])
    force = (pressure[:, None] * area).sum(axis=0) - (magnitude[:, None] * shear).sum(axis=0)
    a = math.radians(alpha_deg)
    cx, sy = math.cos(a), math.sin(a)
    half = 0.5 * span
    lift = (-sy * force[0] + cx * force[1]) / half
    drag = (cx * force[0] + sy * force[1]) / half
    return float(lift), float(drag)
