"""S2's data script (``studies/surrogates/fields.py``) end to end on a made-up dataset: the prereg's
check that integrating each training case's own section fields gives ``forceCoeffs``' Cl and Cd
(within 0.01% of the value or 0.000001, whichever is larger), and the arrays of the training and
validation cases. The integration itself is tested in test_solution.py."""

from __future__ import annotations

import csv
import dataclasses
import fcntl
import importlib.util
import json
import math
import os
import shutil
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

from foam_files import write_time
from foam_surrogate import case, polymesh, runner, solution
from foam_surrogate.cgrid import generate

STUDY = Path(__file__).resolve().parent.parent / "studies" / "surrogates"


def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("surrogates_fields", STUDY / "fields.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    setattr(module, "SETS", (("train", 3), ("validation", 2)))  # noqa: B010
    setattr(module, "MULTIPLIER", 1)  # noqa: B010  (a 96 by 26 grid, not the fine level's)
    return module


COLUMNS = ("name", "set", "seed", "family", "m", "p", "t", "alpha_deg", "reynolds")
#: The manifest's columns of each case's fine level of record that the script checks.
LABELS = ("fine_iterations", "Cl_fine", "Cd_fine")
#: The made-up design: small angles, so that each drag is under 0.01 and the 0.000001 floor is
#: the larger tolerance on it, while each lift is near 1 and the 0.01% is the larger on it.
ROWS = (
    ("train-001", "train", 1, "4-digit", 0.02, 0.4, 0.12, 0.2, 3e6),
    ("train-002", "train", 1, "4-digit", 0.04, 0.3, 0.18, 0.15, 5e6),
    ("train-003", "train", 1, "4-digit", 0.0, 0.4, 0.15, 0.1, 2e6),
    ("validation-001", "validation", 2, "4-digit", 0.03, 0.5, 0.11, 0.25, 4e6),
    ("validation-002", "validation", 2, "4-digit", 0.01, 0.2, 0.13, 0.15, 2.5e6),
)
TRAIN = ("train-001", "train-002", "train-003")
#: A judged row after them, which the script must never parse: its last field is longer than csv
#: parses, so a reader that reaches it fails.
JUDGED = "test-001,test,3,4-digit," + "9" * 200_000 + "\n"


def forces_file(level: Path, rows: list[tuple[float, float, float]], start: str = "0") -> None:
    """``forceCoeffs``' history from ``start`` (a run's first time, or a restart's): iteration,
    Cd and Cl, one row each."""
    folder = level / "postProcessing" / "forceCoeffs" / start
    folder.mkdir(parents=True, exist_ok=True)
    body = "".join(f"{t!r}\t{cd!r}\t{cl!r}\t0.1\n" for t, cd, cl in rows)
    (folder / "coefficient.dat").write_text(
        f"# Force coefficients\n# Time\tCd\tCl\tCmPitch\n{body}"
    )


def write_manifest(root: Path, made: dict[str, Any]) -> None:
    """The made-up manifest: each case's design and its level of record's iterations, Cl and Cd
    (``made[name]["labels"]``), then a judged row."""
    lines = [",".join(COLUMNS + LABELS)]
    for row in ROWS:
        iterations, cl, cd = made[row[0]]["labels"]
        lines.append(",".join([*map(str, row), str(iterations), repr(float(cl)), repr(float(cd))]))
    (root / "manifest.csv").write_text("\n".join(lines) + "\n" + JUDGED)


def made_up(
    root: Path, module: ModuleType, offsets: dict[str, tuple[float, float]]
) -> dict[str, Any]:
    """The made-up dataset: each case's fine level solved, with ``forceCoeffs``' last row the
    integrated Cl and Cd less the case's offsets (so the differences are the offsets), and the
    manifest made from them."""
    root.mkdir(parents=True, exist_ok=True)
    dataset = module.dataset()
    made: dict[str, Any] = {}
    for index, row in enumerate(ROWS):
        name = row[0]
        level = root / "build" / name / "fine"
        row_case = dataset.Case(*row)
        grid = generate(dataset.section(row_case), dataset.FAMILY, 1)
        mesh = polymesh.build(grid)
        ni, nj = grid.shape
        level.mkdir(parents=True)
        polymesh.write(mesh, level)
        record = {**row_case._asdict(), "level": "fine", "iterations": 3000, "modified": False}
        (level / "case.json").write_text(json.dumps(record, indent=2) + "\n")
        shape = {"ni": ni, "nj": nj, "n_wake": grid.n_wake, "cells": "folded"}
        (level / "grid.json").write_text(json.dumps(shape) + "\n")
        (level / "0").mkdir()
        # A pressure falling with height lifts the section; a shear along -x drags it.
        centres = solution.cell_centres(grid)
        pressure = 0.3 * index - 10.0 * centres[:, 1]
        velocity = np.column_stack([1.0 + centres[:, 0], centres[:, 1], np.zeros(mesh.n_cells)])
        nut = 1e-5 * (1.0 + index + np.arange(mesh.n_cells) / mesh.n_cells)
        faces = ni - 2 * grid.n_wake
        shear = np.tile([-2e-4 * (1 + index), 1e-5, 0.0], (faces, 1))
        flow = case.Flow(row[8], row[7], iterations=3000)
        write_time(level / "3000", flow, pressure, velocity, nut, shear)
        section = solution.section(mesh)
        cl, cd = solution.coefficients(section.area, pressure[section.owner], shear[:, :2], row[7])
        d_cl, d_cd = offsets.get(name, (0.0, 0.0))
        forces_file(level, [(2999.0, 9.0, 9.0), (3000.0, cd - d_cd, cl - d_cl)])
        made[name] = {
            "grid": grid,
            "cl": cl,
            "cd": cd,
            "pressure": pressure,
            "velocity": velocity[:, :2],
            "nut": nut,
            "shear": shear[:, :2],
            "section": section,
            "labels": (3000, cl - d_cl, cd - d_cd),
        }
    write_manifest(root, made)
    return made


def ran_on(root: Path, made: dict[str, Any], name: str, returncode: int) -> dict[str, Any]:
    """A run-on of a case's fine level as the dataset leaves one: the level copied to
    ``runon/fine``, solved on from 3000 to 6000 iterations (a new time, and forceCoeffs' second
    segment from the restart), with its final record. Its pressure falls faster with height than
    the level's, so it lifts more. A run-on that solved is the manifest's level of record."""
    row = next(row for row in ROWS if row[0] == name)
    copy = root / "build" / name / "runon" / "fine"
    shutil.copytree(root / "build" / name / "fine", copy)
    segments = [{"from_time": "0", "returncode": 0}, {"from_time": "3000", "returncode": 0}]
    (copy / "run.json").write_text(json.dumps({"returncode": returncode, "segments": segments}))
    pressure = made[name]["pressure"] - 5.0 * solution.cell_centres(made[name]["grid"])[:, 1]
    velocity = np.column_stack([made[name]["velocity"], np.zeros(pressure.size)])
    shear = np.column_stack([made[name]["shear"], np.zeros(len(made[name]["shear"]))])
    flow = case.Flow(row[8], row[7], iterations=6000)
    write_time(copy / "6000", flow, pressure, velocity, made[name]["nut"], shear)
    section = made[name]["section"]
    cl, cd = solution.coefficients(section.area, pressure[section.owner], shear[:, :2], row[7])
    forces_file(copy, [(5999.0, 9.0, 9.0), (6000.0, cd, cl)], start="3000")
    if returncode == 0:
        made[name]["labels"] = (6000, cl, cd)
        write_manifest(root, made)
    return {"cl": cl, "cd": cd, "pressure": pressure}


def test_the_manifest_is_read_to_its_last_validation_case_and_not_a_line_further(
    tmp_path: Path,
):
    module = script()
    root = tmp_path / "dataset"
    made_up(root, module, {})
    lines = (root / "manifest.csv").read_text().splitlines(keepends=True)
    assert lines[-1] == JUDGED

    def stream() -> Iterator[str]:
        yield from lines[:-1]
        raise AssertionError("the judged row was asked for")

    assert [row["name"] for row in module.head(stream())] == [row[0] for row in ROWS]
    # The training cases, then the validation cases, by name and set, in order.
    for i, j in ((2, 3), (3, 4)):
        swapped = lines.copy()
        swapped[i], swapped[j] = swapped[j], swapped[i]
        with pytest.raises(ValueError, match="expected"):
            module.head(iter(swapped))
    with pytest.raises(ValueError, match="expected"):
        module.head(iter(lines[:-2]))


def test_the_rule_is_0_01_percent_of_the_value_or_0_000001_whichever_is_larger_ends_in():
    module = script()
    assert module.tolerance(0.0) == 1e-6 and module.tolerance(0.005) == 1e-6
    assert module.tolerance(-0.02) == 1e-4 * 0.02
    # 0.01% of 10,000 is 1 exactly, and 10,001 less 10,000 is 1 exactly: the ends are inside.
    assert module.tolerance(10000.0) == 1.0
    assert module.within(10001.0, 10000.0) and module.within(9999.0, 10000.0)
    assert not module.within(np.nextafter(10001.0, np.inf), 10000.0)
    assert module.within(1e-6, 0.0) and module.within(-1e-6, 0.0)
    assert not module.within(np.nextafter(1e-6, 1.0), 0.0)
    assert not module.within(-1.0, 1.0)  # a lift of the wrong sign


def test_the_report_is_worked_out_before_either_file_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    module = script()
    root = tmp_path / "dataset"
    made_up(root, module, {})
    out = tmp_path / "out"
    out.mkdir()

    def refuse(*args: Any, **kwargs: Any) -> str:
        raise ValueError("the report cannot be written")

    monkeypatch.setattr(module.json, "dumps", refuse)
    with pytest.raises(ValueError, match="report"):
        module.check(root, out)
    assert list(out.iterdir()) == []


def offsets_at_the_edges(root: Path, module: ModuleType) -> dict[str, Any]:
    probe = made_up(root / "probe", module, {})
    lift = {name: abs(probe[name]["cl"]) for name in probe}
    drag = {name: abs(probe[name]["cd"]) for name in probe}
    # The design's small angles keep every drag under 0.01 and every lift over 0.01.
    assert max(drag.values()) < 0.01 < min(lift.values())
    return {
        # Inside: 0.99 of the lift's 0.01%; the drag 0.0000009 off, inside the 0.000001 floor
        # though 0.009% of a drag under 0.01 is less than that.
        "train-001": (0.99e-4 * lift["train-001"], -0.9e-6),
        # Outside: the drag 0.0000011 off. Its lift, the thickest section's, is the furthest
        # off of the three (0.95 of its 0.01%), yet the nearest its tolerance is train-003's.
        "train-002": (0.95e-4 * lift["train-002"], 1.1e-6),
        # Outside, the other way: the lift 1.01 of its 0.01% under.
        "train-003": (-1.01e-4 * lift["train-003"], 0.0),
        # The validation cases are far off, and are not the check's.
        "validation-001": (0.5, 0.5),
        "validation-002": (0.5, 0.5),
    }


def test_the_check_takes_every_training_case_and_only_those(tmp_path: Path):
    module = script()
    offsets = offsets_at_the_edges(tmp_path, module)
    root = tmp_path / "dataset"
    made = made_up(root, module, offsets)
    summary = module.check(root, tmp_path)
    with (tmp_path / "integration.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [row["name"] for row in rows] == ["train-001", "train-002", "train-003"]
    for row in rows:
        d_cl, d_cd = offsets[row["name"]]
        cl, cd = made[row["name"]]["cl"], made[row["name"]]["cd"]
        assert float(row["Cl_forceCoeffs"]) == pytest.approx(cl - d_cl, rel=1e-15)
        assert float(row["Cl_integrated"]) == pytest.approx(cl, rel=1e-11)
        assert float(row["Cl_difference"]) == pytest.approx(d_cl, rel=1e-6, abs=1e-12)
        assert float(row["Cd_difference"]) == pytest.approx(d_cd, rel=1e-4, abs=1e-12)
        assert float(row["Cl_tolerance"]) == pytest.approx(1e-4 * abs(cl - d_cl), rel=1e-12)
        assert float(row["Cd_tolerance"]) == 1e-6  # the floor, every drag being under 0.01
        assert float(row["time"]) == 3000.0
    assert [row["within"] for row in rows] == ["True", "False", "False"]
    assert summary["cases"] == 3 and summary["within"] == 1
    assert summary["judged"] is False
    # The largest of each coefficient's differences, and the largest share of its tolerance.
    assert summary["largest"]["Cd"] == {
        "difference": {"case": "train-002", "value": pytest.approx(1.1e-6, rel=1e-4)},
        "of_tolerance": {"case": "train-002", "value": pytest.approx(1.1, rel=1e-4)},
    }
    assert abs(offsets["train-002"][0]) > abs(offsets["train-003"][0])
    assert summary["largest"]["Cl"] == {
        "difference": {
            "case": "train-002",
            "value": pytest.approx(offsets["train-002"][0], rel=1e-6),
        },
        "of_tolerance": {
            "case": "train-003",
            "value": pytest.approx(1.01 / (1 + 1.01e-4), rel=1e-6),
        },
    }
    assert json.loads((tmp_path / "integration.json").read_text()) == summary

    # With the forces as integrated, every case is within and S2's Cl and Cd are judged.
    for name in ("train-002", "train-003"):
        level = root / "build" / name / "fine"
        cl, cd = made[name]["cl"], made[name]["cd"]
        forces_file(level, [(2999.0, 9.0, 9.0), (3000.0, cd, cl)])
        made[name]["labels"] = (3000, cl, cd)
    write_manifest(root, made)
    summary = module.check(root, tmp_path)
    assert summary["within"] == 3 and summary["judged"] is True
    nearest = summary["largest"]["Cl"]["of_tolerance"]
    assert nearest["case"] == "train-001"
    assert math.isclose(nearest["value"], 0.99 / (1 - 0.99e-4), rel_tol=1e-6)
    # The largest difference keeps its sign: train-001's drag is integrated under forceCoeffs'.
    assert summary["largest"]["Cd"]["difference"] == {
        "case": "train-001",
        "value": pytest.approx(-0.9e-6, rel=1e-4),
    }


def test_the_check_refuses_a_level_that_is_not_the_manifest_s_case_mesh_or_solution(
    tmp_path: Path,
):
    module = script()
    root = tmp_path / "dataset"
    made = made_up(root, module, {})
    level = root / "build" / "train-002" / "fine"

    # forceCoeffs' last row must be the iteration whose fields are read, even with the values the
    # manifest has.
    history = (level / "postProcessing" / "forceCoeffs" / "0" / "coefficient.dat").read_text()
    _, cl, cd = made["train-002"]["labels"]
    forces_file(level, [(2998.0, 9.0, 9.0), (2999.0, cd, cl)])
    with pytest.raises(ValueError, match="last row is at time"):
        module.check(root, tmp_path)
    (level / "postProcessing" / "forceCoeffs" / "0" / "coefficient.dat").write_text(history)

    # The level must be the manifest's case: its record, then its grid.
    record = json.loads((level / "case.json").read_text())
    (level / "case.json").write_text(json.dumps({**record, "alpha_deg": 0.31}))
    with pytest.raises(ValueError, match="case.json"):
        module.check(root, tmp_path)
    (level / "case.json").write_text(json.dumps({**record, "level": "medium"}))
    with pytest.raises(ValueError, match="case.json"):
        module.check(root, tmp_path)
    (level / "case.json").write_text(json.dumps(record))
    shape = json.loads((level / "grid.json").read_text())
    (level / "grid.json").write_text(json.dumps({**shape, "ni": shape["ni"] + 2}))
    with pytest.raises(ValueError, match="grid"):
        module.check(root, tmp_path)
    (level / "grid.json").write_text(json.dumps(shape))
    # The grid rebuilt in memory must be the mesh the solver was given, to the bit: here one
    # coordinate of one point is a float64 step off.
    points = polymesh.read_points(level)
    nudged = points.copy()
    nudged[7, 1] = np.nextafter(nudged[7, 1], np.inf)
    mesh = polymesh.build(made["train-002"]["grid"])
    polymesh.write(dataclasses.replace(mesh, points=nudged), level)
    with pytest.raises(ValueError, match="points"):
        module.check(root, tmp_path)
    # The same points with two cells' labels swapped: the fields would follow the written cells.
    swap = np.arange(mesh.n_cells)
    swap[[3, mesh.n_cells - 4]] = [mesh.n_cells - 4, 3]
    relabelled = dataclasses.replace(mesh, owner=swap[mesh.owner], neighbour=swap[mesh.neighbour])
    polymesh.write(relabelled, level)
    with pytest.raises(ValueError, match="owner"):
        module.check(root, tmp_path)
    polymesh.write(mesh, level)
    assert module.check(root, tmp_path)["within"] == 3

    # The level read must be the one the manifest was made from: its iterations, Cl and Cd.
    labels = made["train-002"]["labels"]
    for wrong in (
        (6000, *labels[1:]),
        (labels[0], np.nextafter(labels[1], np.inf), labels[2]),
        (*labels[:2], np.nextafter(labels[2], -np.inf)),
    ):
        made["train-002"]["labels"] = wrong
        write_manifest(root, made)
        with pytest.raises(ValueError, match="manifest"):
            module.check(root, tmp_path)
    made["train-002"]["labels"] = labels
    write_manifest(root, made)

    # forceCoeffs' Cl and Cd must be finite, even where the manifest agrees.
    forces_file(level, [(2999.0, 9.0, 9.0), (3000.0, labels[2], np.inf)])
    made["train-002"]["labels"] = (3000, np.inf, labels[2])
    write_manifest(root, made)
    with pytest.raises(ValueError, match="finite"):
        module.check(root, tmp_path)
    (level / "postProcessing" / "forceCoeffs" / "0" / "coefficient.dat").write_text(history)
    made["train-002"]["labels"] = labels
    write_manifest(root, made)
    assert module.check(root, tmp_path)["within"] == 3


def test_a_case_that_ran_on_is_read_at_its_run_on_and_one_whose_run_on_failed_at_its_cap(
    tmp_path: Path,
):
    # The level of record is the manifest's: a run-on copy once it ran on to the end, else the
    # level at its cap.
    module = script()
    root = tmp_path / "dataset"
    made = made_up(root, module, {})
    on = ran_on(root, made, "train-003", 0)
    ran_on(root, made, "train-002", runner.SOLVER_FAILED)
    on_validation = ran_on(root, made, "validation-001", 0)
    summary = module.check(root, tmp_path)
    with (tmp_path / "integration.csv").open() as f:
        rows = {row["name"]: row for row in csv.DictReader(f)}
    assert float(rows["train-003"]["time"]) == 6000.0
    assert float(rows["train-003"]["Cl_forceCoeffs"]) == on["cl"]
    assert float(rows["train-003"]["Cd_forceCoeffs"]) == on["cd"]
    assert float(rows["train-003"]["Cl_integrated"]) == pytest.approx(on["cl"], rel=1e-11)
    assert on["cl"] != pytest.approx(made["train-003"]["cl"], rel=1e-3)
    assert float(rows["train-002"]["time"]) == 3000.0
    assert float(rows["train-002"]["Cl_forceCoeffs"]) == made["train-002"]["cl"]
    assert summary["within"] == 3 and summary["judged"] is True

    # A run-on whose record is lost would make the cap the level of record, which still passes
    # its own check: the manifest refuses it.
    record = root / "build" / "train-003" / "runon" / "fine" / "run.json"
    kept = record.read_text()
    record.unlink()
    with pytest.raises(ValueError, match="manifest"):
        module.check(root, tmp_path)
    record.write_text(kept)

    out = tmp_path / "fields"
    module.cache(root, out)
    for name, expected in (("train-003", on), ("validation-001", on_validation)):
        with np.load(out / f"{name}.npz") as arrays:
            assert float(arrays["time"]) == 6000.0
            assert float(arrays["Cl"]) == expected["cl"] and float(arrays["Cd"]) == expected["cd"]
            assert arrays["pressure"] == pytest.approx(expected["pressure"], rel=1e-11)
    with np.load(out / "train-002.npz") as arrays:
        assert float(arrays["time"]) == 3000.0 and float(arrays["Cl"]) == made["train-002"]["cl"]
        assert arrays["pressure"] == pytest.approx(made["train-002"]["pressure"], rel=1e-11)


def test_the_cache_holds_each_training_and_validation_case_s_arrays(tmp_path: Path):
    module = script()
    root = tmp_path / "dataset"
    made = made_up(root, module, {"validation-002": (0.5, 0.5)})
    out = tmp_path / "fields"
    written = module.cache(root, out)
    names = [row[0] for row in ROWS]
    assert [path.name for path in written] == [f"{name}.npz" for name in names]
    assert sorted(path.name for path in out.iterdir()) == sorted(f"{n}.npz" for n in names)
    for row in ROWS:
        name = row[0]
        with np.load(out / f"{name}.npz") as arrays:
            assert str(arrays["name"]) == name and str(arrays["set"]) == row[1]
            assert float(arrays["time"]) == 3000.0
            assert float(arrays["alpha_deg"]) == row[7] and float(arrays["reynolds"]) == row[8]
            grid = made[name]["grid"]
            assert np.array_equal(arrays["centres"], solution.cell_centres(grid))
            assert arrays["velocity"] == pytest.approx(made[name]["velocity"], rel=1e-11)
            assert arrays["pressure"] == pytest.approx(made[name]["pressure"], rel=1e-11)
            assert arrays["nut"] == pytest.approx(made[name]["nut"], rel=1e-11)
            section = made[name]["section"]
            assert np.array_equal(arrays["wall_area"], section.area)
            assert np.array_equal(arrays["wall_centre"], section.centre)
            assert arrays["wall_pressure"] == pytest.approx(
                made[name]["pressure"][section.owner], rel=1e-11
            )
            assert arrays["wall_shear"] == pytest.approx(made[name]["shear"], rel=1e-11)
            # The labels are forceCoeffs' last row, the solver's own Cl and Cd.
            d = 0.5 if name == "validation-002" else 0.0
            assert float(arrays["Cl"]) == made[name]["cl"] - d
            assert float(arrays["Cd"]) == made[name]["cd"] - d
            assert arrays["velocity"].dtype == np.float64


def test_the_cache_is_swapped_in_whole_so_a_run_stopped_part_way_leaves_the_last_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    module = script()
    root = tmp_path / "dataset"
    made = made_up(root, module, {})
    out = tmp_path / "fields"
    module.cache(root, out)
    before = {path.name: path.read_bytes() for path in out.iterdir()}
    # A file an earlier run left that this one would not write is gone after a whole run.
    (out / "train-999.npz").write_bytes(b"stale")
    module.cache(root, out)
    assert {path.name: path.read_bytes() for path in out.iterdir()} == before
    # A run that fails on its fourth case leaves the last whole cache as it was, though its
    # first case's fields have changed since.
    first = made["train-001"]
    level = root / "build" / "train-001" / "fine" / "3000"
    shutil.rmtree(level)
    write_time(
        level,
        case.Flow(ROWS[0][8], ROWS[0][7], iterations=3000),
        first["pressure"] + 1.0,
        np.column_stack([first["velocity"], np.zeros(first["grid"].n_cells)]),
        first["nut"],
        np.column_stack([first["shear"], np.zeros(len(first["shear"]))]),
    )
    load = module.load

    def fails_late(root: Path, row: dict[str, str]) -> Any:
        if row["name"] == "validation-001":
            raise ValueError("stopped part-way")
        return load(root, row)

    monkeypatch.setattr(module, "load", fails_late)
    with pytest.raises(ValueError, match="part-way"):
        module.cache(root, out)
    assert {path.name: path.read_bytes() for path in out.iterdir()} == before
    monkeypatch.setattr(module, "load", load)
    assert module.cache(root, out) and {p.name for p in out.iterdir()} == set(before)
    assert (out / "train-001.npz").read_bytes() != before["train-001.npz"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["dataset", "fields", "fields.lock"]


def test_one_cache_run_at_a_time_and_none_while_a_search_reads_the_cache(tmp_path: Path):
    module = script()
    root = tmp_path / "dataset"
    made_up(root, module, {})
    out = tmp_path / "fields"
    for held in (fcntl.LOCK_EX, fcntl.LOCK_SH):  # another cache run's; a search's
        with (tmp_path / "fields.lock").open("a") as handle:
            fcntl.flock(handle, held | fcntl.LOCK_NB)
            with pytest.raises(RuntimeError, match="another run"):
                module.cache(root, out)
    assert not out.exists()


@pytest.mark.parametrize("stop", ["moved aside", "swapped in"])
def test_a_swap_stopped_part_way_is_finished_before_anything_else(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop: str
):
    module = script()
    root = tmp_path / "dataset"
    made_up(root, module, {})
    out, staging, old = (tmp_path / f"fields{suffix}" for suffix in ("", ".staging", ".old"))
    module.cache(root, out)
    replace, rmtree = os.replace, shutil.rmtree

    def stopping_replace(source: Any, target: Any) -> None:
        if stop == "moved aside" and Path(source) == staging:
            raise RuntimeError("stopped")
        replace(source, target)

    def stopping_rmtree(path: Any, ignore_errors: bool = False) -> None:
        if stop == "swapped in" and Path(path) == old:
            raise RuntimeError("stopped")
        rmtree(path, ignore_errors=ignore_errors)

    for finish in ("recover", "cache"):
        with monkeypatch.context() as patch:
            patch.setattr(
                module, "os", SimpleNamespace(**{**vars(os), "replace": stopping_replace})
            )
            patch.setattr(
                module, "shutil", SimpleNamespace(**{**vars(shutil), "rmtree": stopping_rmtree})
            )
            with pytest.raises(RuntimeError, match="stopped"):
                module.cache(root, out)
        # Stopped after the last cache was moved aside, no cache is there; after the swap, both.
        assert old.exists() and out.exists() == (stop == "swapped in")
        newer = staging if stop == "moved aside" else out
        expected = {path.name: path.read_bytes() for path in newer.iterdir()}
        if finish == "recover":
            module.recover(out)
            assert {path.name: path.read_bytes() for path in out.iterdir()} == expected
        else:
            assert {path.name for path in module.cache(root, out)} == set(expected)
        assert sorted(p.name for p in tmp_path.iterdir()) == ["dataset", "fields", "fields.lock"]
