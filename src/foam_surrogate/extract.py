"""Read what a solved case wrote under ``postProcessing``.

OpenFOAM writes each function object's file in a folder named after the time the run started
from, so a run that was resumed (``runner.Job.resume``) has one file per segment. The segments
are joined in that order, and a row that a later file covers again comes from the later file,
which is how foam-verify reads the same files.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

#: The columns of the force-coefficient history that ``case.control_dict`` asks for.
COEFFICIENTS = ("Time", "Cd", "Cl", "CmPitch")


def segment_files(case: str | Path, function: str, name: str) -> list[Path]:
    """The files ``postProcessing/<function>/<start time>/<name>`` of a case, earliest first."""
    files = sorted(
        (Path(case) / "postProcessing" / function).glob(f"*/{name}"),
        key=lambda path: float(path.parent.name),
    )
    if not files:
        raise FileNotFoundError(f"{case}: no postProcessing/{function}/*/{name}")
    return files


def columns(path: Path) -> tuple[str, ...]:
    """The column names of a function-object file: its last comment line before the data."""
    names: tuple[str, ...] = ()
    with path.open() as f:
        for line in f:
            if not line.startswith("#"):
                break
            names = tuple(line.lstrip("#").split())
    return names


def joined(files: Sequence[Path]) -> NDArray[np.float64]:
    """The rows of the files in order; rows that a later file covers again come from it."""
    out: NDArray[np.float64] = np.loadtxt(files[0], comments="#", ndmin=2)
    for path in files[1:]:
        rows: NDArray[np.float64] = np.loadtxt(path, comments="#", ndmin=2)
        if rows.shape[0]:
            out = np.vstack([out[out[:, 0] < rows[0, 0]], rows])
    return out


def force_coefficients(case: str | Path) -> NDArray[np.float64]:
    """Iteration, Cd, Cl and pitching moment at every iteration of the run: shape (n, 4)."""
    files = segment_files(case, "forceCoeffs", "coefficient.dat")
    for path in files:
        if columns(path) != COEFFICIENTS:
            raise ValueError(f"{path}: columns {columns(path)}, expected {COEFFICIENTS}")
    return joined(files)


def forces(case: str | Path) -> dict[str, NDArray[np.float64]]:
    """The force on the airfoil at the last iteration written, as (x, y, z) vectors.

    ``total``, ``pressure`` and ``viscous``, in the solver's units: for unit density, speed and
    span, a coefficient is twice the force per unit chord.
    """
    row = joined(segment_files(case, "forces", "force.dat"))[-1]
    return {"total": row[1:4], "pressure": row[4:7], "viscous": row[7:10]}
