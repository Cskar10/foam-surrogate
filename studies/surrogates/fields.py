"""S2's data: the fine level of each training and validation case read into arrays, and the check
prereg.md asks for before S2 is trained.

S2 integrates its Cl and Cd from its predictions on the section as OpenFOAM's ``forceCoeffs``
integrates the solver's fields (``foam_surrogate.solution``). Before S2 is trained, that
integration applied to each training case's own fine-level fields must give ``forceCoeffs``' Cl
and Cd to within 0.01% of the value or 0.000001, whichever is larger, with the largest difference
reported; if it does not, S2's Cl and Cd are not judged (prereg.md, "The surrogates").

    uv run python studies/surrogates/fields.py check   # integration.csv and integration.json
    uv run python studies/surrogates/fields.py cache   # build/fields/<case>.npz, not committed

Only the training and validation cases are parsed: the rows that head the dataset's
``manifest.csv``, each checked by name and set, and not a line after them, so no judged case's
label or solution is read before the freeze. Each case is read at its fine level of record (the
dataset's ``level_paths``: its run-on copy where that ran on to the end, else the level at its
cap), and ``load`` refuses a level that is not the one the manifest was made from: its
``case.json`` must be the row's case; its written mesh, the one rebuilt in memory from the row,
file for file and to the bit; its fields whole and finite; and its last time and
``forceCoeffs``' last Cl and Cd, the manifest's ``fine_iterations``, ``Cl_fine`` and
``Cd_fine``, exactly.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import functools
import importlib.util
import json
import os
import shutil
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from foam_surrogate import extract, manifest, polymesh, solution
from foam_surrogate.cgrid import LEVELS, CGrid, generate
from foam_surrogate.polymesh import PolyMesh

HERE = Path(__file__).resolve().parent
DATASET = HERE.parent / "dataset"
CACHE = HERE / "build" / "fields"
#: The cases this script parses: the training and the validation sets, which head the manifest.
SETS = (("train", 500), ("validation", 50))
#: The check runs on every training case (prereg.md).
CHECKED = "train"
LEVEL = "fine"
MULTIPLIER = LEVELS[LEVEL]
#: Within 0.01% of forceCoeffs' value or 0.000001, whichever is larger.
RELATIVE, ABSOLUTE = 1e-4, 1e-6
QUANTITIES = ("Cl", "Cd")
#: The largest difference of each coefficient is reported, and the largest share of a tolerance.
MEASURES = ("difference", "of_tolerance")
COLUMNS = (
    "name",
    "time",
    *(
        f"{q}_{c}"
        for q in QUANTITIES
        for c in ("forceCoeffs", "integrated", "difference", "tolerance")
    ),
    "within",
)


@functools.cache
def dataset() -> Any:
    """The dataset's own script, for its cases, their sections and the grid family it used."""
    spec = importlib.util.spec_from_file_location("dataset_generate", DATASET / "generate.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {DATASET / 'generate.py'}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def head(lines: Iterable[str]) -> list[dict[str, str]]:
    """The training and validation rows that head the manifest, each checked by name and set
    before it is taken, and not a line after them: no row of a judged set is parsed."""
    return manifest.head(lines, SETS)


def rows(root: Path) -> list[dict[str, str]]:
    with (root / "manifest.csv").open() as f:
        return head(f)


def case_of(row: dict[str, str]) -> Any:
    """A manifest row's design as the dataset's own ``Case``."""

    def number(text: str) -> float | None:
        return float(text) if text else None

    return dataset().Case(
        name=row["name"],
        set=row["set"],
        seed=int(row["seed"]),
        family=row["family"],
        m=number(row["m"]),
        p=number(row["p"]),
        t=float(row["t"]),
        alpha_deg=float(row["alpha_deg"]),
        reynolds=float(row["reynolds"]),
    )


def level_of(root: Path, name: str) -> Path:
    """The case's fine level of record, where the manifest takes it from: its run-on copy once
    that ran on to the end, else the level at its cap (the dataset's ``level_paths``)."""
    folder = root / "build" / name
    return folder / dataset().level_paths(folder)[LEVEL]


def mesh_of(level: Path, case: Any) -> tuple[CGrid, PolyMesh]:
    """The level's grid and mesh, rebuilt in memory as the dataset built them, after a check that
    the level is the case at this level and that its written mesh is the rebuilt one."""
    record = json.loads((level / "case.json").read_text())
    expected = {**case._asdict(), "level": LEVEL}
    differ = [key for key, value in expected.items() if record.get(key) != value]
    if differ:
        raise ValueError(f"{level / 'case.json'}: {', '.join(differ)} not the manifest's")
    grid = generate(dataset().section(case), dataset().FAMILY, MULTIPLIER)
    shape = json.loads((level / "grid.json").read_text())
    if (shape["ni"], shape["nj"], shape["n_wake"]) != (*grid.shape, grid.n_wake):
        raise ValueError(f"{level / 'grid.json'}: not the grid rebuilt from the manifest")
    mesh = polymesh.build(grid)
    differ = polymesh.differences(mesh, level)
    if differ:
        raise ValueError(f"{level}: its {', '.join(differ)} are not the mesh rebuilt from it")
    return grid, mesh


def last_forces(level: Path, time: float) -> tuple[float, float]:
    """``forceCoeffs``' Cl and Cd at its last row, which must be at the fields' time and finite."""
    last = extract.force_coefficients(level)[-1]
    if last[0] != time:
        raise ValueError(
            f"{level}: forceCoeffs' last row is at time {last[0]}, the fields at {time}"
        )
    if not np.isfinite(last[1:3]).all():
        raise ValueError(f"{level}: forceCoeffs' last Cl or Cd is not finite")
    return float(last[2]), float(last[1])


class Level(NamedTuple):
    """A case's fine level of record, read and checked against its manifest row."""

    case: Any
    grid: CGrid
    section: solution.Section
    solution: solution.Solution
    #: ``forceCoeffs``' Cl and Cd at the solution's time.
    forces: tuple[float, float]


def load(root: Path, row: dict[str, str]) -> Level:
    """A manifest row's fine level of record, refused unless it is the level the manifest was
    made from (a lost run-on record, for one, would make the cap the level of record, whose own
    fields and forces agree with each other)."""
    case = case_of(row)
    level = level_of(root, case.name)
    grid, mesh = mesh_of(level, case)
    read = solution.read(level, mesh)
    forces = last_forces(level, read.time)
    manifest = (float(row["fine_iterations"]), float(row["Cl_fine"]), float(row["Cd_fine"]))
    if (read.time, *forces) != manifest:
        raise ValueError(
            f"{level}: time {read.time:g}, Cl {forces[0]!r} and Cd {forces[1]!r}, not the "
            f"manifest's {manifest[0]:g}, {manifest[1]!r} and {manifest[2]!r}"
        )
    return Level(case, grid, solution.section(mesh), read, forces)


def tolerance(reference: float) -> float:
    return max(RELATIVE * abs(reference), ABSOLUTE)


def within(value: float, reference: float) -> bool:
    """The prereg's rule, its ends included."""
    return abs(value - reference) <= tolerance(reference)


def compared(level: Level) -> dict[str, Any]:
    """One case's Cl and Cd, integrated and from ``forceCoeffs``, and whether they agree. The
    mesh is one unit deep, ``polymesh.build``'s span and the one the written points must match,
    so the integration takes ``coefficients``' span of 1."""
    found = level.solution
    integrated = solution.coefficients(
        level.section.area, found.wall_pressure, found.wall_shear, level.case.alpha_deg
    )
    out: dict[str, Any] = {"name": level.case.name, "time": found.time}
    for q, value, reference in zip(QUANTITIES, integrated, level.forces, strict=True):
        out |= {
            f"{q}_forceCoeffs": reference,
            f"{q}_integrated": value,
            f"{q}_difference": value - reference,
            f"{q}_tolerance": tolerance(reference),
        }
    out["within"] = all(map(within, integrated, level.forces))
    return out


def measured(result: dict[str, Any], q: str) -> dict[str, float]:
    """A case's difference in ``q``, signed, and its share of its tolerance."""
    difference = float(result[f"{q}_difference"])
    return {"difference": difference, "of_tolerance": abs(difference) / result[f"{q}_tolerance"]}


def check(root: Path = DATASET, out: Path = HERE) -> dict[str, Any]:
    """The prereg's check on every training case: ``integration.csv``, a row per case, and
    ``integration.json``, the count within the rule and, for each coefficient, the largest
    difference (signed) and the largest share of a tolerance, each with its case. Both are
    worked out before either file is written."""
    results = [compared(load(root, row)) for row in rows(root) if row["set"] == CHECKED]
    largest: dict[str, dict[str, dict[str, Any]]] = {}
    for q in QUANTITIES:
        sized = [(str(result["name"]), measured(result, q)) for result in results]
        largest[q] = {}
        for measure in MEASURES:
            k = int(np.argmax(np.abs([sizes[measure] for _, sizes in sized])))
            name, sizes = sized[k]
            largest[q][measure] = {"case": name, "value": sizes[measure]}
    within = sum(result["within"] for result in results)
    summary: dict[str, Any] = {
        "check": "Cl and Cd integrated from each training case's own fine-level fields on the "
        "section, against forceCoeffs' last row (prereg.md, The surrogates)",
        "rule": "within 0.01% of forceCoeffs' value or 0.000001, whichever is larger",
        "set": CHECKED,
        "level": LEVEL,
        "cases": len(results),
        "within": within,
        "judged": within == len(results),
        "largest": largest,
    }
    report = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    with (out / "integration.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows({key: str(value) for key, value in result.items()} for result in results)
    (out / "integration.json").write_text(report)
    return summary


def recover(out: Path) -> None:
    """Finish a swap of the cache (``cache``'s) that was stopped part-way, so that ``out`` holds
    one whole run again. Stopped after it moved the last cache aside, the swap is finished with the
    staged cache, which was whole before that move (a run finishes any such swap before it stages
    anything); stopped after the staged cache was swapped in, the last one is removed; and with
    neither, the last one is put back."""
    staging = out.with_name(out.name + ".staging")
    old = out.with_name(out.name + ".old")
    if not old.exists():
        return
    if not out.exists():
        os.replace(staging if staging.exists() else old, out)
    shutil.rmtree(old, ignore_errors=True)


def cache(root: Path = DATASET, out: Path = CACHE) -> list[Path]:
    """Each training and validation case's fine level as ``<case>.npz``: its cell centres,
    velocity (u, v), pressure and nut in OpenFOAM's cell order; its section's area vectors,
    centres, pressure and shear in the mesh's face order; and ``forceCoeffs``' Cl and Cd.

    The cases are written into a folder beside ``out`` and swapped in only once every one is
    written, so that ``out`` holds one whole run: a run stopped part-way leaves the last whole
    cache as it was, and no file of an earlier run is left beside a later run's; a swap stopped
    part-way is finished by the next run (``recover``) before it writes anything. One run at a
    time, under a lock beside ``out``, which a search holds shared while it reads the cache, so
    that no run swaps a cache in under it."""
    staging = out.with_name(out.name + ".staging")
    old = out.with_name(out.name + ".old")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_name(out.name + ".lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"another run is writing {out}, or a search is reading it") from None
        recover(out)
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir()
        names: list[str] = []
        for row in rows(root):
            level = load(root, row)
            found, section, case = level.solution, level.section, level.case
            np.savez(
                staging / f"{case.name}.npz",
                name=np.array(case.name),
                set=np.array(case.set),
                time=np.array(found.time),
                alpha_deg=np.array(case.alpha_deg),
                reynolds=np.array(case.reynolds),
                centres=solution.cell_centres(level.grid),
                velocity=found.velocity,
                pressure=found.pressure,
                nut=found.nut,
                wall_area=section.area,
                wall_centre=section.centre,
                wall_pressure=found.wall_pressure,
                wall_shear=found.wall_shear,
                Cl=np.array(level.forces[0]),
                Cd=np.array(level.forces[1]),
            )
            names.append(f"{case.name}.npz")
        if out.exists():
            os.replace(out, old)
        os.replace(staging, out)
        shutil.rmtree(old, ignore_errors=True)
    return [out / name for name in names]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("command", choices=("check", "cache"))
    args = parser.parse_args(argv)
    if args.command == "check":
        summary = check()
        print(json.dumps(summary, indent=2))
        return 0 if summary["judged"] else 1
    written = cache()
    size = sum(path.stat().st_size for path in written)
    print(f"{len(written)} cases, {size:,} bytes, in {CACHE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
