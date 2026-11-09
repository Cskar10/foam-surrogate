"""Read single-block 2D PLOT3D grids, the format NASA TMR posts its NACA 0012 C-grids in.

The formatted file holds the block count, the dimensions, then every x followed by every y,
with ``i`` running fastest. Files may be gzip-compressed.
"""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np

from foam_surrogate.cgrid import CGrid


def read_2d(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Node coordinates ``x[i, j]`` and ``y[i, j]`` of a one-block formatted 2D PLOT3D file."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="ascii") as f:
        values = np.array(f.read().split(), dtype=float)
    if values.size < 3 or values[0] != 1:
        raise ValueError(f"{path}: expected a single-block PLOT3D file")
    ni, nj = int(values[1]), int(values[2])
    if values.size != 3 + 2 * ni * nj:
        raise ValueError(f"{path}: expected {2 * ni * nj} coordinates for a {ni} x {nj} grid")
    x = values[3 : 3 + ni * nj].reshape(nj, ni).T
    y = values[3 + ni * nj :].reshape(nj, ni).T
    return np.ascontiguousarray(x), np.ascontiguousarray(y)


def as_cgrid(x: np.ndarray, y: np.ndarray, tolerance: float = 1e-12) -> CGrid:
    """A C-grid from node arrays whose ``j = 0`` line is the wake cut and the section.

    The wake length is found from the nodes that coincide across the cut. The grid is flipped
    if needed so that ``i`` runs from the lower outflow to the upper and ``j`` leaves the wall.
    """
    ni = x.shape[0] - 1
    same = (np.abs(x[:, 0] - x[::-1, 0]) <= tolerance) & (np.abs(y[:, 0] - y[::-1, 0]) <= tolerance)
    n_wake = 0
    while n_wake < ni // 2 and same[n_wake + 1]:
        n_wake += 1
    if not same[0] or n_wake == 0 or n_wake >= ni // 2:
        raise ValueError("no wake cut found along j = 0")
    area = 0.5 * (
        (x[1:, 1:] - x[:-1, :-1]) * (y[:-1, 1:] - y[1:, :-1])
        - (x[:-1, 1:] - x[1:, :-1]) * (y[1:, 1:] - y[:-1, :-1])
    )
    if np.all(area < 0.0):
        x, y = x[::-1], y[::-1]
    elif not np.all(area > 0.0):
        raise ValueError("the grid has cells of both orientations")
    return CGrid(np.ascontiguousarray(x), np.ascontiguousarray(y), n_wake)
