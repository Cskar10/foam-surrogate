"""A solved level's files, written as OpenFOAM and the dataset's runs leave them, for the tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from foam_surrogate import case, fields


def shear_file(airfoil: str) -> str:
    """``wallShearStress`` as the function object writes it, with the given airfoil entry."""
    return (
        "FoamFile\n{\n    version     2.0;\n    format      ascii;\n"
        "    class       volVectorField;\n"
        '    location    "3000";\n    object      wallShearStress;\n}\n\n'
        "dimensions      [0 2 -2 0 0 0 0];\n\ninternalField   uniform (0 0 0);\n\n"
        f"boundaryField\n{{\n    airfoil\n    {{\n        type            calculated;\n{airfoil}"
        "    }\n    farfield\n    {\n        type            calculated;\n"
        "        value           uniform (0 0 0);\n    }\n    frontAndBack\n    {\n"
        "        type            empty;\n    }\n}\n"
    )


def nonuniform(values: NDArray[np.float64]) -> str:
    """A patch's ``value`` entry listing one vector per face."""
    rows = "\n".join(f"({a:.12g} {b:.12g} {c:.12g})" for a, b, c in values)
    return f"        value           nonuniform List<vector> \n{len(values)}\n(\n{rows}\n)\n;\n"


def write_time(
    folder: Path,
    flow: case.Flow,
    pressure: NDArray[np.float64],
    velocity: NDArray[np.float64],
    nut: NDArray[np.float64],
    shear: NDArray[np.float64],
) -> None:
    """One time folder of a solved level: the cells' p, U (n, 3) and nut, and the section's shear
    (faces, 3)."""
    folder.mkdir(parents=True)
    (folder / "p").write_text(fields.with_internal(case.pressure(), pressure))
    (folder / "U").write_text(fields.with_internal(case.velocity(flow), velocity))
    (folder / "nut").write_text(fields.with_internal(case.nut(flow), nut))
    (folder / "wallShearStress").write_text(shear_file(nonuniform(shear)))
