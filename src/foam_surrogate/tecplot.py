"""Read the small result tables NASA's Turbulence Modeling Resource posts (Tecplot ASCII).

A file names its variables once, then gives rows of numbers in zones, each with a title; lines
starting with ``#`` are comments. A file with no ``zone`` line is one zone with an empty title.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

_QUOTED = re.compile(r'"([^"]*)"')


def read_zones(path: str | Path) -> tuple[tuple[str, ...], dict[str, NDArray[np.float64]]]:
    """The variable names of a file, and the rows of each zone by its title."""
    names: tuple[str, ...] = ()
    rows: dict[str, list[list[float]]] = {}
    title = ""
    for line in Path(path).read_text().splitlines():
        stripped = line.strip()
        lowered = stripped.lower()
        if not stripped or stripped.startswith("#"):
            continue
        if lowered.startswith("variables"):
            names = tuple(_QUOTED.findall(stripped))
        elif lowered.startswith("zone"):
            found = _QUOTED.findall(stripped)
            if len(found) != 1 or found[0] in rows:
                raise ValueError(f"{path}: zone line without one new title: {stripped!r}")
            title = found[0]
            rows[title] = []
        else:
            values = [float(token) for token in stripped.split()]
            if len(values) != len(names):
                raise ValueError(f"{path}: {len(values)} values for {len(names)} variables")
            rows.setdefault(title, []).append(values)
    if not names or not rows:
        raise ValueError(f"{path}: no variables or no data")
    return names, {zone: np.array(values, dtype=float) for zone, values in rows.items()}


def column(names: tuple[str, ...], table: NDArray[np.float64], name: str) -> NDArray[np.float64]:
    """The column of a zone whose variable is ``name`` (case-insensitive)."""
    lowered = [n.lower() for n in names]
    if lowered.count(name.lower()) != 1:
        raise KeyError(f"{name!r} is not one of {names}")
    return table[:, lowered.index(name.lower())]
