"""The data of the demo page's pressure panel: Cp around the section, from the CFD and from S2, at
each case S2's surface pressure was kept for (README.md beside this file).

    uv run python studies/demo/pressure.py

writes, under ``demo/data/``:

- ``pressure.bin``: little-endian float32 numbers. The cases stand one after another, the test set's
  150 (``predictions.json``'s order), then question 4's 12 candidates (``candidates.json``'s); a
  case's columns one after another (``COLUMNS``); and a column's 600 faces in the section's order
  (``solution.section``), along the lower surface from the trailing edge to the leading edge, then
  along the upper surface back. The columns are the face's centre (x and y, the chord along x from 0
  to 1) and Cp = 2p, the freestream at unit speed and pressure 0, from the CFD's fine grid, from S2
  (its five members' mean) and from each member.
- ``pressure.json``: the columns, the number of faces and the cases, in that order; the binary's
  SHA-256, which the page checks before it draws, where its browser can work one out; and the
  committed files the cases were read through, with theirs, each read once, as the commit HEAD
  names holds it (``export.Source``).

S2 predicts nothing here. Its pressure is what its judged run and question 4's kept of each
prediction (``studies/surrogates/build/s2/``), each file refused unless its bytes' SHA-256 is the
one its committed record names, checked before numpy reads it, and unless its pressure is finite. A
test case's CFD is its fine level of record (``studies/dataset/build/``), refused unless it is its
manifest row's, as ``fields.load`` checks it; a candidate's is question 4's committed surfaces
(``rerun/surfaces.csv``), written from its re-run under the same checks, refused unless its faces
stand in their order. Those two build folders are not in git, so this runs only where they are, and
``make demo`` leaves these two files as they are; the same sources give the same bytes. It needs no
extra beyond the project's base dependencies.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
from collections.abc import Iterator
from typing import Any

import export  # the page's other data, beside this file: how it reads, encodes and publishes them
import numpy as np

from foam_surrogate.judge import Array

#: The committed files the cases are read through: the test cases' rows, the records of S2's kept
#: predictions, and the candidates' surfaces from the re-run.
SOURCES = {
    "manifest": export.DATASET / "manifest.csv",
    "predictions": export.SURROGATES / "predictions" / "predictions.json",
    "candidates": export.SURROGATES / "predictions" / "candidates.json",
    "surfaces": export.SURROGATES / "rerun" / "surfaces.csv",
}
#: S2's members, 0 to 4 (prereg.md, "The surrogates").
MEMBERS = 5
#: The binary's columns: a face's centre, and Cp there from the CFD, from S2 and from each member.
COLUMNS = ("x", "y", "Cp_CFD", "Cp_S2", *(f"Cp_S2_{k}" for k in range(MEMBERS)))


def fields() -> Any:
    """S2's data script, ``studies/surrogates/fields.py``: the reader of a solved level."""
    path = export.SURROGATES / "fields.py"
    spec = importlib.util.spec_from_file_location("surrogates_fields", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def kept(record: dict[str, Any], name: str) -> Array:
    """S2's pressure at a case's faces as its run kept it, (1 + members, faces): the members' mean,
    then each member's. Refused unless the file is the one the record names (its SHA-256), checked
    before numpy reads it, and every value is finite."""
    path = export.REPO / record["kept"]["folder"] / f"{name}.npz"
    data = path.read_bytes()
    if sha256(data) != record["kept"]["files"][path.name]:
        raise ValueError(f"{path.name}: not the file its record names (its SHA-256)")
    with np.load(io.BytesIO(data)) as found:
        pressure = np.concatenate([found["faces"][None], found["faces_members"]])[:, :, 0]
    if not np.isfinite(pressure).all():
        raise ValueError(f"{path.name}: S2's pressure is not finite")
    return pressure


def cases(sources: dict[str, export.Source]) -> Iterator[tuple[str, Array]]:
    """Each case's name and its columns, (``COLUMNS``, faces), in the binary's order."""
    reader = fields()
    record = sources["predictions"].json()
    manifest = {row["name"]: row for row in sources["manifest"].rows()}
    for name in record["cases"]["test"]:
        level = reader.load(reader.DATASET, manifest[name])
        cfd = level.solution.wall_pressure
        yield name, np.vstack([level.section.centre.T, 2 * cfd, 2 * kept(record, name)])
    record = sources["candidates"].json()
    faces = sources["surfaces"].rows()
    for name in record["candidates"]["names"]:
        own = [row for row in faces if row["name"] == name]
        if [row["face"] for row in own] != [str(k) for k in range(len(own))]:
            raise ValueError(f"{sources['surfaces'].path}: {name}'s faces are not in their order")
        cfd = np.array([[float(row[c]) for row in own] for c in ("x", "y", "Cp_CFD")])
        yield name, np.vstack([cfd, 2 * kept(record, name)])


def main() -> None:
    commit = export.head()
    sources = {key: export.Source.of(path, commit) for key, path in SOURCES.items()}
    found = dict(cases(sources))
    table = np.stack(list(found.values()))
    if table.shape[1] != len(COLUMNS):
        raise ValueError(f"{table.shape[1]} columns a case, not {', '.join(COLUMNS)}")
    data = table.astype("<f4").tobytes()
    index = {
        "written_by": "studies/demo/pressure.py",
        "sources": {source.path: source.sha256() for source in sources.values()},
        "file": "pressure.bin",
        "sha256": sha256(data),
        "columns": list(COLUMNS),
        "faces": table.shape[2],
        "cases": list(found),
    }
    export.publish("pressure.bin", data)
    export.publish("pressure.json", (export.encoded(index) + "\n").encode())
    print(f"wrote {len(found)} cases of {table.shape[2]} faces ({len(data):,} bytes) from {commit}")


if __name__ == "__main__":
    main()
