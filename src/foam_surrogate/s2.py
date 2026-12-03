"""S2's data: the points it is given and their inputs, from a case's grid and set-up alone; its
targets, from the cache of the solved fields (``studies/surrogates/fields.py cache``); their
scaling; and the rule that picks its recipe on the validation set.

S2 (prereg.md, "The surrogates") is given, for each case, the cells whose centres lie in a box
around the section, in OpenFOAM's cell order, and then the section's faces, in the mesh's order.
Each point's position (x, y) is its embedding, and its features are its distance to the wall,
the freestream's direction (cos α, sin α), log10 of the Reynolds number, the unit normal out of
the section into the flow (zero at a cell) and a flag that is 1 at a face. Nothing comes from the
case's solution. At a cell S2 predicts u, v, p and nut; at a face, p and the wall shear stress's
x and y, which ``solution.coefficients`` integrates to Cl and Cd.

Numpy only; the model and its training are in ``s2train``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from foam_surrogate import polymesh, scalar, solution
from foam_surrogate.cgrid import CGrid

Array = NDArray[np.float64]
IntArray = NDArray[np.int64]

FEATURES = ("distance", "cos_alpha", "sin_alpha", "log10_reynolds", "normal_x", "normal_y", "wall")
CELL_OUTPUTS = ("u", "v", "p", "nut")
WALL_OUTPUTS = ("p", "shear_x", "shear_y")


@dataclass(frozen=True)
class Box:
    """The cells S2 is given: those whose centres lie in ``x`` by ``y``, edges included."""

    x: tuple[float, float]
    y: tuple[float, float]

    def holds(self, xy: Array) -> NDArray[np.bool_]:
        (x0, x1), (y0, y1) = self.x, self.y
        return (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)


#: AirfRANS's box, and one that reaches further from the section.
BOXES = {"airfrans": Box(x=(-2.0, 4.0), y=(-1.5, 1.5)), "wide": Box(x=(-5.0, 10.0), y=(-5.0, 5.0))}


# ---------------------------------------------------------------------------------------------
# The distance to the wall


def wall(grid: CGrid) -> tuple[Array, Array]:
    """The section's faces as segments in the plane, in the mesh's face order: each one's start
    and end, (n, 2) each. They close on the trailing edge."""
    ni, _ = grid.shape
    nw = grid.n_wake
    nodes = np.column_stack([grid.x[nw : ni - nw + 1, 0], grid.y[nw : ni - nw + 1, 0]])
    return nodes[:-1].copy(), nodes[1:].copy()


#: The wall's segments are taken in blocks of this many consecutive ones, each inside a circle.
BLOCK = 20
#: The margin for rounding taken off each block's bound, in machine epsilons of the sizes of the
#: point's, the circle centre's and the radius's coordinates, which the rounding of each distance
#: scales with.
SLACK = 32 * float(np.finfo(np.float64).eps)


def _to_segments(p: Array, start: Array, along: Array, length2: Array) -> Array:
    """The distance from each point p[i] to each of its segments [i, k]."""
    t = np.clip(((p[:, None, :] - start) * along).sum(axis=-1) / length2, 0.0, 1.0)
    nearest = start + t[..., None] * along
    return np.hypot(p[:, None, 0] - nearest[..., 0], p[:, None, 1] - nearest[..., 1])


def wall_distance(points: Array, start: Array, end: Array) -> Array:
    """The distance from each point (n, 2) to the nearest point of the segments from ``start`` to
    ``end`` (m, 2): the nearest point of a segment, not its middle, its ends or its line.

    The segments are taken in blocks of ``BLOCK`` consecutive ones, each inside the smallest
    circle about its box that holds its ends, so that no segment of a block is nearer a point
    than the distance to the circle's centre less its radius. That bound is lowered by a margin
    for rounding (``SLACK``), so that rounding never passes over the block holding the nearest
    segment: the distance is the least of every segment's, as each is worked out on its own. A
    point tries the block whose circle comes nearest first, then every block that could still
    hold a nearer segment."""
    points = np.asarray(points, dtype=np.float64)
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    along = end - start
    length2 = (along**2).sum(axis=1)
    if not (length2 > 0.0).all():
        raise ValueError("a segment of the wall has no length")
    m = len(start)
    # Each block's segments, the last repeated to fill the block.
    blocks = np.minimum(np.arange(0, m, BLOCK)[:, None] + np.arange(BLOCK)[None, :], m - 1)
    ends = np.concatenate([start[blocks], end[blocks]], axis=1)  # (blocks, 2 BLOCK, 2)
    centre = 0.5 * (ends.min(axis=1) + ends.max(axis=1))
    radius = np.hypot(*(ends - centre[:, None, :]).transpose(2, 0, 1)).max(axis=1)
    size = np.abs(points).max(axis=1)[:, None] + np.abs(centre).max(axis=1) + radius
    low = (
        np.hypot(points[:, None, 0] - centre[None, :, 0], points[:, None, 1] - centre[None, :, 1])
        - radius
        - SLACK * size
    )
    first = np.argmin(low, axis=1)
    tried = blocks[first]
    best = _to_segments(points, start[tried], along[tried], length2[tried]).min(axis=1)
    for b, block in enumerate(blocks):
        rows = np.flatnonzero((low[:, b] < best) & (first != b))
        if rows.size:
            near = _to_segments(
                points[rows], start[block][None], along[block][None], length2[block][None]
            )
            best[rows] = np.minimum(best[rows], near.min(axis=1))
    return best


# ---------------------------------------------------------------------------------------------
# The points S2 is given


@dataclass(frozen=True, eq=False)
class Points:
    """A case's points: its box cells, then its section's faces. ``cells`` are the box cells'
    labels in OpenFOAM's order; ``position`` (n, 2) and ``features`` (n, 7) are each point's,
    cells first; ``area`` (faces, 2) are the faces' area vectors, into the section, for the
    integration of Cl and Cd."""

    cells: IntArray
    position: Array
    features: Array
    area: Array

    @property
    def n_cells(self) -> int:
        return int(self.cells.size)

    @property
    def n_faces(self) -> int:
        return int(self.area.shape[0])


def points(grid: CGrid, alpha_deg: float, reynolds: float, box: Box) -> Points:
    """The points S2 is given for a case whose fine grid is ``grid``, at ``alpha_deg`` degrees and
    Reynolds number ``reynolds``: from its grid and set-up alone."""
    if not (math.isfinite(alpha_deg) and math.isfinite(reynolds) and reynolds > 0.0):
        raise ValueError(f"no S2 inputs at alpha {alpha_deg} and Re {reynolds}")
    section = solution.section(polymesh.build(grid))
    centres = solution.cell_centres(grid)
    cells = np.flatnonzero(box.holds(centres)).astype(np.int64)
    if cells.size == 0:
        raise ValueError(f"no cell centre in the box {box}")
    n, faces = cells.size, len(section.area)
    features = np.zeros((n + faces, len(FEATURES)))
    features[:n, 0] = wall_distance(centres[cells], *wall(grid))
    a = math.radians(alpha_deg)
    features[:, 1], features[:, 2] = math.cos(a), math.sin(a)
    features[:, 3] = math.log10(reynolds)
    size = np.hypot(section.area[:, 0], section.area[:, 1])
    features[n:, 4:6] = -section.area / size[:, None]
    features[n:, 6] = 1.0
    return Points(
        cells=cells,
        position=np.vstack([centres[cells], section.centre]),
        features=features,
        area=section.area,
    )


def inputs(found: Points) -> NDArray[np.float32]:
    """The points' inputs as S2 takes them, before scaling: each point's position, then its
    features, rounded to float32. Training, validation and every later prediction start here, and
    ``Scalings.given`` scales them."""
    return np.column_stack([found.position, found.features]).astype(np.float32)


def targets(cached: Mapping[str, Array], found: Points) -> tuple[Array, Array]:
    """What S2 learns at the points: u, v, p and nut at the box cells (cells, 4), and p and the
    wall shear stress's x and y at the faces (faces, 3), from a case's cached fields, refused
    unless the cache's cell centres and faces are the grid's, to the bit."""
    n, c = found.n_cells, found.cells
    try:
        compared = {
            "centres": (np.asarray(cached["centres"])[c], found.position[:n]),
            "wall_centre": (np.asarray(cached["wall_centre"]), found.position[n:]),
            "wall_area": (np.asarray(cached["wall_area"]), found.area),
        }
    except IndexError as error:
        raise ValueError(f"the cache's centres are not the grid's: {error}") from None
    for key, (value, expected) in compared.items():
        if value.shape != expected.shape or not np.array_equal(value, expected):
            raise ValueError(f"the cache's {key} are not the grid's")
    cells = np.column_stack(
        [
            np.asarray(cached["velocity"])[c],
            np.asarray(cached["pressure"])[c],
            np.asarray(cached["nut"])[c],
        ]
    )
    faces = np.column_stack([np.asarray(cached["wall_pressure"]), np.asarray(cached["wall_shear"])])
    if cells.shape != (n, 4) or faces.shape != (found.n_faces, 3):
        raise ValueError(f"the cache's fields are {cells.shape} and {faces.shape}")
    if not (np.isfinite(cells).all() and np.isfinite(faces).all()):
        raise ValueError("a cached field is not finite")
    return cells, faces


def cache_files(folder: Path, names: Sequence[str]) -> list[Path]:
    """The cache's file for each case, refused unless the folder holds exactly those files: a
    missing case, an extra one or a file left half written would mix sets or runs."""
    present = {path.name for path in folder.iterdir()}
    expected = [f"{name}.npz" for name in names]
    missing = [name for name in expected if name not in present]
    if missing:
        raise ValueError(f"{folder}: no {', '.join(missing)}")
    extra = sorted(present - set(expected))
    if extra:
        raise ValueError(f"{folder}: {', '.join(extra)} beside the expected cases")
    return [folder / name for name in expected]


# ---------------------------------------------------------------------------------------------
# The scaling


@dataclass(frozen=True, eq=False)
class Standard:
    """Each column standardised by its mean and standard deviation (ddof = 0) over every row of
    the training cases, pooled."""

    mean: Array
    std: Array

    @classmethod
    def of(cls, blocks: Iterable[NDArray[np.floating[Any]]]) -> Standard:
        """Pooled over the blocks' rows in one pass, the blocks combined as Chan et al. do."""
        count, mean, squares = 0, np.zeros(0), np.zeros(0)
        for block in blocks:
            block = np.asarray(block, dtype=np.float64)
            if not np.isfinite(block).all():
                raise ValueError("a value to scale by is not finite")
            n = block.shape[0]
            if n == 0:
                continue
            own = block.mean(axis=0)
            own_squares = ((block - own) ** 2).sum(axis=0)
            if count == 0:
                count, mean, squares = n, own, own_squares
                continue
            delta = own - mean
            total = count + n
            mean = mean + delta * (n / total)
            squares = squares + own_squares + delta**2 * (count * n / total)
            count = total
        if count == 0:
            raise ValueError("nothing to scale by")
        std = np.sqrt(squares / count)
        if not (std > 0.0).all():
            raise ValueError("a column has no spread to scale by")
        return cls(mean, std)

    def __call__(self, x: Array) -> Array:
        return (x - self.mean) / self.std

    def undo(self, z: Array) -> Array:
        return z * self.std + self.mean


@dataclass(frozen=True, eq=False)
class Scalings:
    """S2's scalings, from the training cases: its inputs' (position, then the features), the
    cells' outputs' and the faces' outputs'."""

    inputs: Standard
    cells: Standard
    faces: Standard

    def given(self, raw: NDArray[np.float32]) -> NDArray[np.float32]:
        """The inputs a member is given: ``inputs``' float32 values standardised in float64 and
        rounded to float32 again. Values not rounded to float32 first are refused."""
        if raw.dtype != np.float32:
            raise TypeError(f"inputs of {raw.dtype}, not the float32 of s2.inputs")
        return self.inputs(raw.astype(np.float64)).astype(np.float32)

    def to_json(self) -> dict[str, dict[str, list[float]]]:
        return {
            name: {"mean": [float(v) for v in part.mean], "std": [float(v) for v in part.std]}
            for name, part in (
                ("inputs", self.inputs),
                ("cells", self.cells),
                ("faces", self.faces),
            )
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Mapping[str, Sequence[float]]]) -> Scalings:
        def part(name: str, width: int) -> Standard:
            mean = np.array(data[name]["mean"], dtype=np.float64)
            std = np.array(data[name]["std"], dtype=np.float64)
            if mean.shape != (width,) or std.shape != (width,) or not (std > 0.0).all():
                raise ValueError(f"the {name} scaling is not {width} means and spreads")
            return Standard(mean, std)

        widths = (2 + len(FEATURES), len(CELL_OUTPUTS), len(WALL_OUTPUTS))
        return cls(
            *(part(name, w) for name, w in zip(("inputs", "cells", "faces"), widths, strict=True))
        )


# ---------------------------------------------------------------------------------------------
# The recipe


class Recipe(NamedTuple):
    """How S2's members are trained: the box, the cells sampled for each step (every face is
    given too), the epochs, Adam's peak learning rate under the one-cycle schedule, and the
    precision, bf16 (autocast) or tf32 (fp32 with TensorFloat-32 products)."""

    box: str
    cells: int
    epochs: int
    lr: float
    precision: str


PRECISIONS = ("bf16", "tf32")
#: The chosen recipe trains each member for this many epochs: about the authors' 398.
EPOCHS = 400
MEMBERS = 5
#: The surface's mean squared error is added to the cells' with this weight, as in the authors'
#: AirfRANS code.
SURFACE_WEIGHT = 1.0
#: The search trains each candidate's member 0 for this many epochs.
SEARCH_EPOCHS = 100
BASE = Recipe(box="airfrans", cells=32_768, epochs=SEARCH_EPOCHS, lr=0.001, precision="bf16")
#: The search's candidates, in the order a tie is broken: the base, then one change at a time.
CANDIDATES: dict[str, Recipe] = {
    "base": BASE,
    "wide-box": BASE._replace(box="wide"),
    "cells-16384": BASE._replace(cells=16_384),
    "lr-0.0003": BASE._replace(lr=0.0003),
    "tf32": BASE._replace(precision="tf32"),
}


def score(predicted: Array, actual: Array, std: Array) -> float:
    """A candidate's score, as S1's: the mean of the validation RMSEs of Cl and of Cd, each in the
    training cases' standard deviation of it (ddof = 0). Columns: Cl, Cd."""
    return scalar.score(predicted, actual, std)


def pick(scores: Mapping[str, float | None]) -> str:
    """The candidate with the lowest score; one whose member's loss or score is not finite
    (None) is left out, and a tie goes to the one listed first."""
    kept = [(name, value) for name, value in scores.items() if value is not None]
    kept = [(name, value) for name, value in kept if math.isfinite(value)]
    if not kept:
        raise ValueError("no candidate has a finite score")
    lowest = min(value for _, value in kept)
    return next(name for name, value in kept if value == lowest)
