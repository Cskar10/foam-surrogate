"""NASA's PALMO airfoil database (Cornelius, NASA/TM-20240014546, 2024), as the report embeds it:
OVERFLOW's lift and drag over 16 NACA 4-digit sections, and the sections' coordinates, read from
the plain or gzipped files.
"""

from __future__ import annotations

import csv
import gzip
import io
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np
import numpy.typing as npt


class Point(NamedTuple):
    """One flow condition of one section: its NACA 4-digit designation, the Reynolds and Mach
    numbers, and the angle of attack in degrees."""

    airfoil: str
    reynolds: float
    mach: float
    alpha_deg: float


class Table(NamedTuple):
    """One of PALMO's tables: the quantity its header names (``cl``, ``cd``) at every point."""

    quantity: str
    values: dict[Point, float]


def text(path: str | Path) -> str:
    """A PALMO file's text, gunzipped if its name ends in ``.gz``."""
    path = Path(path)
    data = path.read_bytes()
    return (gzip.decompress(data) if path.suffix == ".gz" else data).decode("ascii")


#: The columns of PALMO's tables, the quantity's left out, and the quantities they give.
COLUMNS = ("Airfoil", "%Camber", "%Thickness", "Reynolds#", "Mach#", "Alpha", "ln(Reynolds#)")
QUANTITIES = ("cl", "cd", "cm")


def read_table(path: str | Path) -> Table:
    """One of PALMO's tables. Its rows follow a header line that starts with ``Airfoil,`` and
    give the section (its designation as a number: 12 for the NACA 0012), its camber and
    thickness in per cent, Re, Mach, alpha, the quantity and ln(Re). Refused: a header with other
    columns or quantity, a row with other than eight fields or a value that is not a finite
    number, a row whose camber or thickness is not its designation's, and a point given twice."""
    lines = text(path).splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("Airfoil,"))
    names = [name.strip() for name in lines[start].split(",")]
    if len(names) != 8 or (*names[:6], names[7]) != COLUMNS or names[6] not in QUANTITIES:
        raise ValueError(f"{path}: the header is not a PALMO table's: {lines[start]!r}")
    quantity = names[6]
    values: dict[Point, float] = {}
    for row in csv.reader(lines[start + 1 :]):
        if not row:
            continue
        if len(row) != 8 or not all(math.isfinite(_number(field)) for field in row):
            raise ValueError(f"{path}: a row is not eight finite numbers: {row}")
        airfoil = row[0].strip().zfill(4)
        if (int(row[1]), int(row[2])) != (int(airfoil[0]), int(airfoil[2:])):
            raise ValueError(
                f"{path}: camber and thickness {row[1:3]} are not the NACA {airfoil}'s"
            )
        point = Point(airfoil, float(row[3]), float(row[4]), float(row[5]))
        if point in values:
            raise ValueError(f"{path}: {point} is given twice")
        values[point] = float(row[6])
    return Table(quantity, values)


def read_section(path: str | Path) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """A section's coordinates (``NACA_<digits>_CFD.txt``): its upper and its lower surface, as
    ``(x, y)`` rows from the leading edge to the trailing edge.

    The file runs from the trailing edge over the upper surface to the leading edge, under the
    lower surface back to the trailing edge, and ends on the upper corner of the open trailing
    edge, which closes the outline. A file laid out otherwise is refused: two columns of finite
    numbers, the nose at x = 0, x rising along both surfaces from it, both ending at the trailing
    edge, and the upper surface above the lower at mid-chord and at the trailing edge.
    """
    xy = np.loadtxt(io.StringIO(text(path)), comments="#", ndmin=2)
    if xy.shape[1] != 2 or not np.all(np.isfinite(xy)):
        raise ValueError(f"{path}: not two columns of finite numbers")
    nose = int(np.argmin(xy[:, 0]))
    upper, lower = np.vstack([xy[nose::-1], xy[-1]]), xy[nose:-1]
    rising = all(np.all(np.diff(surface[:, 0]) > 0.0) for surface in (upper, lower))
    ends = abs(upper[-1, 0] - 1.0) < 1e-5 and abs(lower[-1, 0] - 1.0) < 1e-5
    ordered = rising and bool(
        np.interp(0.5, upper[:, 0], upper[:, 1]) > np.interp(0.5, lower[:, 0], lower[:, 1])
    )
    if not (abs(xy[nose, 0]) < 1e-4 and ends and ordered and upper[-1, 1] > lower[-1, 1]):
        raise ValueError(f"{path}: not laid out as PALMO's NACA_<digits>_CFD.txt files are")
    return upper, lower


def _number(field: str) -> float:
    try:
        return float(field)
    except ValueError:
        return math.nan
