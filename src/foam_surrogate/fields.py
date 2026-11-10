"""Move a converged solution from one level of a mesh family to the next as a first guess.

The levels of a family sample one continuous grid, so a cell of the target level sits at a known
place in the source level's index space and its value is a bilinear interpolation between the
four source cells around it. This only shortens the target's iteration: its converged answer
does not depend on where it started.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import numpy as np

from foam_surrogate.polymesh import cell_labels

#: The fields carried over. The eddy viscosity is recomputed by the solver from nuTilda.
FIELDS = ("U", "p", "nuTilda")

_INTERNAL = re.compile(
    r"internalField\s+nonuniform\s+List<(scalar|vector)>\s*\n?\s*(\d+)\s*\n?\s*\("
)
_UNIFORM = re.compile(r"internalField\s+uniform\s+[^;]*;")


def read_internal(path: str | Path) -> np.ndarray:
    """The cell values of an ascii OpenFOAM field: shape (n,) or (n, 3)."""
    text = Path(path).read_text()
    match = _INTERNAL.search(text)
    if match is None:
        raise ValueError(f"{path}: no non-uniform internalField")
    kind, count = match.group(1), int(match.group(2))
    end = text.index("boundaryField", match.end())
    block = text[match.end() : text.rindex(")", match.end(), end)]
    values = np.array(block.replace("(", " ").replace(")", " ").split(), dtype=float)
    width = 3 if kind == "vector" else 1
    if values.size != count * width:
        raise ValueError(f"{path}: expected {count} {kind} values, found {values.size // width}")
    return values.reshape(count, 3) if kind == "vector" else values


def with_internal(text: str, values: np.ndarray) -> str:
    """The field file ``text`` with its uniform internalField replaced by ``values``."""
    if values.ndim == 2:
        rows = "\n".join(f"({v[0]:.12g} {v[1]:.12g} {v[2]:.12g})" for v in values)
        kind = "vector"
    else:
        rows = "\n".join(f"{v:.12g}" for v in values)
        kind = "scalar"
    block = f"internalField   nonuniform List<{kind}>\n{values.shape[0]}\n(\n{rows}\n)\n;"
    new, count = _UNIFORM.subn(lambda _: block, text, count=1)
    if count != 1:
        raise ValueError("no uniform internalField to replace")
    return new


def prolong(source: np.ndarray, ni: int, nj: int) -> np.ndarray:
    """Cell values ``source[i, j, ...]`` interpolated to an ``ni`` x ``nj`` grid of cells."""

    def weights(n_source: int, n_target: int) -> tuple[np.ndarray, np.ndarray]:
        s = (np.arange(n_target) + 0.5) * (n_source / n_target) - 0.5
        s = np.clip(s, 0.0, n_source - 1.0)
        lower = np.minimum(s.astype(int), n_source - 2)
        return lower, s - lower

    i0, wi = weights(source.shape[0], ni)
    j0, wj = weights(source.shape[1], nj)
    extra = (1,) * (source.ndim - 2)
    wi = wi.reshape(-1, 1, *extra)
    wj = wj.reshape(1, -1, *extra)
    a, b = source[i0][:, j0], source[i0 + 1][:, j0]
    c, d = source[i0][:, j0 + 1], source[i0 + 1][:, j0 + 1]
    return (1 - wi) * ((1 - wj) * a + wj * c) + wi * ((1 - wj) * b + wj * d)


def latest_time(case: str | Path) -> Path:
    """The time folder with the largest time in ``case``."""
    times: list[tuple[float, Path]] = []
    for path in Path(case).iterdir():
        try:
            times.append((float(path.name), path))
        except ValueError:
            continue
    if not times:
        raise ValueError(f"{case}: no time folders")
    return max(times)[1]


def initialise(source: str | Path, target: str | Path) -> None:
    """Start ``target`` from the latest fields of ``source`` (another level of the same family).

    The target's ``0`` folder is first saved as ``0.orig``.
    """
    source, target = Path(source), Path(target)
    shape_s = json.loads((source / "grid.json").read_text())
    shape_t = json.loads((target / "grid.json").read_text())
    if shape_s["ni"] * shape_t["nj"] != shape_t["ni"] * shape_s["nj"] or (
        shape_s["ni"] * shape_t["n_wake"] != shape_t["ni"] * shape_s["n_wake"]
    ):
        raise ValueError(f"{source} and {target} are not levels of one family")
    labels_s = cell_labels(shape_s["ni"], shape_s["nj"])
    labels_t = cell_labels(shape_t["ni"], shape_t["nj"])
    time = latest_time(source)
    if time.name == "0":
        raise ValueError(f"{source} has no solution to start from")
    if not (target / "0.orig").exists():
        shutil.copytree(target / "0", target / "0.orig")
    for name in FIELDS:
        values = read_internal(time / name)[labels_s]  # to [i, j] order
        mapped = prolong(values, shape_t["ni"], shape_t["nj"])
        out = np.empty((labels_t.size, *mapped.shape[2:]))
        out[labels_t.ravel()] = mapped.reshape(labels_t.size, *mapped.shape[2:])
        template = (target / "0.orig" / name).read_text()
        (target / "0" / name).write_text(with_internal(template, out))
