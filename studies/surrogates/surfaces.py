"""Question 4's surfaces: each candidate's Cp around its section, from its re-run in CFD and from
S2, for question 4's figure (``headline.py``), written once into ``rerun/surfaces.csv``.

    uv run python studies/surrogates/surfaces.py

For each candidate, in ``predictions/candidates.json``'s order, refused unless the re-run's solves
(``rerun/manifest.csv``) are the candidates, each its own solve, in that order, as all twelve are (a
candidate that took an earlier one's solve would have the CFD's surface of another section): its
fine level of record in ``build/rerun/`` (the dataset's ``level_paths``: its run-on copy once that
ran on to the end, else the level at its cap), refused unless it is the manifest's case on the mesh
its design builds (``fields.mesh_of``) with the manifest's iterations, Cl and Cd at its last time,
as ``fields.load`` checks a dataset case's; and S2's prediction at its faces as ``candidates.py``
kept it (``build/s2/candidates/<name>.npz``), refused unless its bytes' SHA-256 is the one
``predictions/candidates.json`` names, checked before numpy reads it, and unless its pressure is
finite (``solution.read`` refuses the CFD's fields where they are not). ``rerun/surfaces.csv`` has a
row for each face of each candidate's section, in the section's order (``solution.section``), which
is the order S2 predicts its faces in: the candidate, the face, the face's centre (x and y, the
chord along x from 0 to 1), and Cp = 2p from the CFD (the pressure of the wall cell beside the face,
as ``solution.read`` takes it) and from S2 (the members' mean), the freestream at unit speed and
pressure 0. It refuses where the file is there already: the surfaces are written once, from the
committed re-run and predictions. It needs no extra beyond the project's base dependencies.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from pathlib import Path
from typing import Any

import fields  # S2's data script, beside this file: the dataset's reader of a solved level
import numpy as np

from foam_surrogate import solution
from foam_surrogate.judge import Array

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
#: The file's columns: the candidate, the face, its centre, the CFD's Cp and S2's.
COLUMNS = ("name", "face", "x", "y", "Cp_CFD", "Cp_S2")


def cfd(here: Path, row: dict[str, str]) -> tuple[Array, Array]:
    """A solve's section face centres (faces, 2) and the CFD's pressure at its faces (faces,),
    from its fine level of record, refused unless that is the manifest row's case and mesh, and
    holds the row's iterations, Cl and Cd at its last time."""
    found = fields.case_of(row)
    folder = here / "build" / "rerun" / found.name
    level = folder / fields.dataset().level_paths(folder)[fields.LEVEL]
    _, mesh = fields.mesh_of(level, found)
    read = solution.read(level, mesh)
    forces = fields.last_forces(level, read.time)
    manifest = (float(row["fine_iterations"]), float(row["Cl_fine"]), float(row["Cd_fine"]))
    if (read.time, *forces) != manifest:
        raise ValueError(
            f"{level}: time {read.time:g}, Cl {forces[0]!r} and Cd {forces[1]!r}, not the"
            f" manifest's {manifest[0]:g}, {manifest[1]!r} and {manifest[2]!r}"
        )
    return solution.section(mesh).centre, read.wall_pressure


def kept(repo: Path, record: dict[str, Any], name: str) -> Array:
    """S2's members' mean pressure at a candidate's faces (faces,), as ``candidates.py`` kept it,
    refused unless the file's SHA-256 is the one the record names, checked before numpy reads it,
    and unless every value is finite."""
    path = repo / record["kept"]["folder"] / f"{name}.npz"
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != record["kept"]["files"][path.name]:
        raise ValueError(f"{path.name}: not the file candidates.json names (its SHA-256)")
    with np.load(io.BytesIO(data)) as found:
        pressure = np.asarray(found["faces"])[:, 0]
    if not np.isfinite(pressure).all():
        raise ValueError(f"{path.name}: S2's pressure is not finite")
    return pressure


def rows(here: Path, repo: Path) -> list[list[str]]:
    """Each face of each candidate's section, in the candidates' order and the section's, refused
    unless the re-run's solves are the candidates, each its own solve, in their order: a
    candidate that took an earlier one's solve would have the CFD's surface of another section."""
    record = json.loads((here / "predictions" / "candidates.json").read_text())
    with (here / "rerun" / "manifest.csv").open(newline="") as f:
        solves = list(csv.DictReader(f))
    names = record["candidates"]["names"]
    if [row["name"] for row in solves] != names:
        raise ValueError(
            "the re-run's solves are not the candidates, each its own solve in their order:"
            f" {', '.join(row['name'] for row in solves) or 'none'}, not {', '.join(names)}"
        )
    out: list[list[str]] = []
    for row in solves:
        centre, pressure = cfd(here, row)
        predicted = kept(repo, record, row["name"])
        for k, (x, y, p, s) in enumerate(
            zip(centre[:, 0], centre[:, 1], pressure, predicted, strict=True)
        ):
            out.append([row["name"], str(k), *(repr(float(v)) for v in (x, y, 2 * p, 2 * s))])
    return out


def main() -> None:
    out = HERE / "rerun" / "surfaces.csv"
    if out.exists():
        raise SystemExit(f"{out} is already there: the surfaces are written once")
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(COLUMNS)
    writer.writerows(rows(HERE, REPO))
    part = out.with_name(f"{out.name}.part")
    part.write_text(text.getvalue())
    os.replace(part, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
