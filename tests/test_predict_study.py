"""``studies/surrogates/predict.py`` on a made-up root: S2's gate run of
``test_s2gate_study`` (five tiny members, 12 training and 3 validation cases, S2 on the CPU on a
coarser grid) and ``fit.py``'s own run on the same cases (a few epochs, prefixes of 4, 6 and 8),
then the judged predictions of five real design rows (two test cases, one of each other set) and
S2's field errors with made-up CFD values. No label or solution of a judged case is read."""

# torch annotates some of its own functions only in part.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
import shutil
import sys
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path
from types import ModuleType
from typing import Any, NamedTuple, cast

import numpy as np
import pytest

pytest.importorskip("sklearn")
torch = pytest.importorskip("torch")
pytest.importorskip("physicsnemo")

from foam_surrogate import s2, s2ensemble, s2train, scalar  # noqa: E402
from test_s2gate_study import (  # noqa: E402
    BOX,
    IDENTITY,
    PRECISION,
    SCALING,
    TINY,
    Gate,
    by_members,
    git,
)

STUDY = Path(__file__).resolve().parent.parent / "studies" / "surrogates"
DESIGN = STUDY.parent / "dataset" / "design.csv"
#: The made-up root's scalar fits, as its ``fit.py`` run makes them from 12 training cases.
SIZES = (("fine", 12), ("coarse", 12), ("medium", 12), ("fine", 4), ("fine", 6), ("fine", 8))
JUDGED = ("test", "thick", "high-alpha", "230xx")
#: The made-up judged cases: real rows of the design, which holds no label.
TAKEN = ("test-001", "test-002", "thick-001", "high-alpha-001", "230xx-001")


def script() -> ModuleType:
    if str(STUDY) not in sys.path:
        sys.path.insert(0, str(STUDY))  # the script imports fit.py, judge.py, s2fit.py, search.py
    spec = importlib.util.spec_from_file_location("surrogates_predict", STUDY / "predict.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def number(value: float) -> str:
    return repr(float(value))


def design_rows(names: tuple[str, ...]) -> list[dict[str, str]]:
    with DESIGN.open() as f:
        rows = {row["name"]: row for row in csv.DictReader(f)}
    return [rows[name] for name in names]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open() as f:
        return list(csv.DictReader(f))


class Template(NamedTuple):
    root: Path
    train: list[dict[str, str]]
    validation: list[dict[str, str]]


@pytest.fixture(scope="module")
def template(tmp_path_factory: pytest.TempPathFactory) -> Template:
    """The made-up root, made once: the gate's run and ``fit.py``'s, their outputs where
    ``predict.py`` reads them, in a pushed repository with nothing of its code modified."""
    base = tmp_path_factory.mktemp("made-up")
    with pytest.MonkeyPatch.context() as patch:
        gate = Gate(base, patch)
        here = gate.repo / "studies" / "surrogates"
        here.mkdir(parents=True)
        patch.setattr(gate.module, "HERE", here)
        gate.module.main()
        fit = gate.module.fit
        patch.setattr(scalar, "EPOCHS", 3)
        patch.setattr(fit, "PREFIXES", (4, 6, 8))
        threads = torch.get_num_threads()
        deterministic = torch.are_deterministic_algorithms_enabled()
        try:
            fit.run(here)
        finally:
            torch.set_num_threads(threads)
            torch.use_deterministic_algorithms(deterministic)
        return Template(base, gate.train, gate.validation)


class Root:
    """A copy of the made-up root, and ``predict.py`` pointed at it."""

    def __init__(self, template: Template, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        base = tmp_path / "made-up"
        shutil.copytree(template.root, base, symlinks=True)
        self.repo = base / "repo"
        self.here = self.repo / "studies" / "surrogates"
        self.members = base / "members"
        self.train, self.validation = template.train, template.validation
        self.judged = design_rows(TAKEN)
        self.module = module = script()
        self.fit, self.judge, self.cases = module.fit, module.judge, module.s2fit
        monkeypatch.setattr(self.cases, "MULTIPLIER", 1)
        monkeypatch.setattr(s2ensemble, "SENSITIVITY", 0.55)
        monkeypatch.setattr(s2ensemble, "GUARD", {"knn_k": 10, "sensitivity": 0.55})

        def read() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
            return self.train, self.validation

        def judged() -> list[dict[str, str]]:
            return self.judged

        def gpu() -> Any:
            return torch.device("cpu")  # the GPU's stand-in

        monkeypatch.setattr(self.fit, "read", read)
        monkeypatch.setattr(module, "judged", judged)
        monkeypatch.setattr(module, "gpu", gpu)
        monkeypatch.setattr(module, "PLAN", SIZES)
        monkeypatch.setattr(module, "REPO", self.repo)
        monkeypatch.setattr(module, "HERE", self.here)
        monkeypatch.setattr(module, "MEMBERS", self.members)
        monkeypatch.setattr(module, "PREDICTIONS", self.here / "predictions")
        monkeypatch.setattr(module, "PREDICTED", self.here / "build" / "s2" / "predicted")
        monkeypatch.setattr(module, "FREEZE", git(self.repo, "rev-parse", "HEAD"))
        self.predictions = self.here / "predictions"
        self.predicted = self.here / "build" / "s2" / "predicted"

    def nothing_written(self) -> bool:
        return not (
            self.predictions.exists()
            or self.predicted.exists()
            or any(self.here.glob(".predict-*"))
        )

    def commit_predictions(self, push: bool = True) -> None:
        git(self.repo, "add", "studies/surrogates/predictions")
        git(self.repo, *IDENTITY, "commit", "-q", "--no-verify", "-m", "predictions")
        if push:
            git(self.repo, "update-ref", "refs/remotes/origin/main", "HEAD")


@pytest.fixture
def root(template: Template, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Root:
    return Root(template, tmp_path, monkeypatch)


def scalar_expected(root: Root, labels: str, cases: int) -> dict[str, dict[str, str]]:
    """A scalar fit's predictions of the made-up judged cases as ``fit.py`` predicts a set: from
    its files, each set in one batch, in ``fit.py``'s settings."""
    fit, train = root.fit, root.train
    raw = scalar.inputs(train)
    scale = scalar.Scaling.of(raw)
    x, y = scale(raw), fit.labels(train, labels)
    s0 = json.loads((root.here / "fits" / f"s0-{labels}-{cases:03d}.json").read_text())
    s1 = fit.S1.load(root.here / "fits" / f"s1-{labels}-{cases:03d}.pt")
    out: dict[str, dict[str, str]] = {}
    with root.module.as_fitted():
        for kind in JUDGED:
            rows = [row for row in root.judged if row["set"] == kind]
            x_set = scale(scalar.inputs(rows))
            mean, sigma = fit.predict_s0(s0, x[:cases], y[:cases], x_set)
            members = s1.members(x_set)
            s1_mean, s1_sigma = members.mean(axis=0), members.std(axis=0, ddof=1)
            for k, row in enumerate(rows):
                for surrogate, m, s in (("S0", mean, sigma), ("S1", s1_mean, s1_sigma)):
                    cells = {
                        f"{q}{part}": number(table[k, j])
                        for j, q in enumerate(("Cl", "Cd", "Cm"))
                        for part, table in (("", m), ("_sigma", s))
                    }
                    if surrogate == "S1":
                        cells |= {
                            f"{q}_member_{n}": number(members[n, k, j])
                            for j, q in enumerate(("Cl", "Cd"))
                            for n in range(5)
                        }
                    out[f"{surrogate} {row['name']}"] = cells
    return out


def test_every_fit_predicts_every_judged_case_once_as_it_predicted_the_validation_cases(
    root: Root,
):
    root.module.main(["predictions"])
    names = [row["name"] for row in root.judged]
    scalar_files = {
        f"{s}-{labels}-{cases:03d}.csv" for s in ("S0", "S1") for labels, cases in SIZES
    }
    files = scalar_files | {"S2-fine-500.csv"}
    assert {p.name for p in root.predictions.iterdir()} == files | {"predictions.json"}
    assert not any(root.here.glob(".predict-*"))

    # Each file is one judge.py reads: its columns, a row for each judged case in order, every
    # number written in decimal and finite, a spread at least zero, a flag True or False.
    judge = root.judge
    for name in sorted(files):
        surrogate = name.split("-")[0]
        columns = judge.predicted_columns(surrogate)
        rows = judge.read_csv(root.predictions / name, ["name", *columns])
        assert [row["name"] for row in rows] == names
        for key in columns:
            if key == "ood_flag":
                judge.truth(rows, key)
            else:
                judge.column(rows, key, low=0.0 if key.endswith("_sigma") else -np.inf)

    # S0 and S1: each fit's predictions, each set in one batch, from its file.
    for labels, cases in SIZES:
        expected = scalar_expected(root, labels, cases)
        for surrogate in ("S0", "S1"):
            rows = read_csv(root.predictions / f"{surrogate}-{labels}-{cases:03d}.csv")
            for row in rows:
                want = expected[f"{surrogate} {row['name']}"]
                assert {key: row[key] for key in row if key != "name"} == {
                    key: want[key] for key in judge.predicted_columns(surrogate)
                }

    # S2: each member's Cl and Cd from the members' own files, their mean and spread (ddof 1),
    # and the guards' score and flag: the mean over the members of each guard's score.
    found = by_members(root.judged, root.members, root.cases)
    record = json.loads((root.here / "fits-S2.json").read_text())
    guards = s2ensemble.Guards.load(root.here / "guards-S2.pt", record["guards"]["sha256"])
    rows = read_csv(root.predictions / "S2-fine-500.csv")
    flags: list[str] = []
    for row, (members, latents) in zip(rows, found, strict=True):
        mean, sigma = members.mean(axis=0), members.std(axis=0, ddof=1)
        for j, q in enumerate(("Cl", "Cd")):
            assert (row[q], row[f"{q}_sigma"]) == (number(mean[j]), number(sigma[j]))
            for n in range(5):
                assert row[f"{q}_member_{n}"] == number(members[n, j])
        score = guards.score(latents)
        assert row["ood_score"] == number(score)
        flags.append(row["ood_flag"])
        assert row["ood_flag"] == str(score > float(np.mean(guards.thresholds())))
    assert set(flags) <= {"True", "False"}

    # The test cases' predictions kept: the members' mean at the box cells and at the faces, and
    # each member's at the faces, at the points S2 was given.
    nets = [s2train.load(root.members / f"member-{m}" / s2train.MEMBER, TINY) for m in range(5)]
    tests = [row for row in root.judged if row["set"] == "test"]
    assert sorted(p.name for p in root.predicted.iterdir()) == [f"{r['name']}.npz" for r in tests]
    for row in tests:
        case = root.cases.FIELDS.case_of(row)
        points = s2.points(root.cases.grid_of(row), case.alpha_deg, case.reynolds, s2.BOXES[BOX])
        x = s2train.given(points, SCALING)
        made = [s2train.predict(n, x, points.n_cells, SCALING, PRECISION) for n in nets]
        with np.load(root.predicted / f"{row['name']}.npz") as kept:
            assert np.array_equal(kept["cells_index"], points.cells)
            assert np.array_equal(kept["cells"], np.mean([m.cells for m in made], axis=0))
            assert np.array_equal(kept["faces"], np.mean([m.faces for m in made], axis=0))
            assert np.array_equal(kept["faces_members"], np.stack([m.faces for m in made]))

    # The record: the commit, the cases, each fit by its file and SHA-256, every file written and
    # kept by its SHA-256.
    written = json.loads((root.predictions / "predictions.json").read_text())
    assert written["code"] == {"commit": git(root.repo, "rev-parse", "HEAD"), "modified": False}
    assert written["cases"] == {
        k: [r["name"] for r in root.judged if r["set"] == k] for k in JUDGED
    }
    fits = json.loads((root.here / "fits.json").read_text())["fits"]
    expected_fits = [
        {
            "surrogate": e["surrogate"],
            "labels": e["labels"],
            "cases": e["cases"],
            "file": f"studies/surrogates/{e['file']}",
            "sha256": e["sha256"],
        }
        for e in fits
    ]
    assert sorted(written["fits"][:-1], key=str) == sorted(expected_fits, key=str)
    assert written["fits"][-1]["sha256"] == digest(root.here / "fits-S2.json")
    assert written["files"] == {name: digest(root.predictions / name) for name in sorted(files)}
    kept_files = {p.name: digest(p) for p in root.predicted.iterdir()}
    assert written["kept"]["files"] == kept_files
    assert written["not_finite"] == {}
    assert written["environment"]["device"] == "cpu"


def last_bit(text: str) -> str:
    """A number as a file holds it, moved by one unit in its last place."""
    return number(np.nextafter(float(text), np.inf))


@pytest.mark.parametrize(
    ("file", "column"),
    [
        ("validation.csv", "S1_Cl"),
        ("validation.csv", "S0_Cd_sigma"),
        ("validation-S2.csv", "Cd_member_3"),
        ("validation-S2.csv", "ood_score"),
    ],
)
def test_no_judged_case_is_predicted_unless_the_validation_cases_come_out_as_frozen(
    root: Root, file: str, column: str
):
    path = root.here / file
    rows = read_csv(path)
    rows[1][column] = last_bit(rows[1][column])
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(SystemExit, match="validation predictions differ from the frozen ones"):
        root.module.main(["predictions"])
    assert root.nothing_written()


def test_the_validation_flag_of_s2_s_guards_is_checked_too(root: Root):
    path = root.here / "validation-S2.csv"
    rows = read_csv(path)
    rows[0]["ood_flag"] = "True" if rows[0]["ood_flag"] == "False" else "False"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(SystemExit, match="ood_flag"):
        root.module.main(["predictions"])
    assert root.nothing_written()


@pytest.mark.parametrize("name", ["s1-fine-004.pt", "s0-medium-012.json"])
def test_a_fit_whose_file_is_not_the_one_fits_json_names_stops_the_predictions(
    root: Root, name: str
):
    path = root.here / "fits" / name
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match=f"fits/{name}: not the file fits.json names"):
        root.module.main(["predictions"])
    assert root.nothing_written()


def test_a_member_whose_file_is_not_the_one_fits_s2_json_names_stops_the_predictions(root: Root):
    path = root.members / "member-2" / s2train.MEMBER
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="not the file its record names"):
        root.module.main(["predictions"])
    assert root.nothing_written()


def test_the_judged_sets_are_predicted_once_and_only_from_a_pushed_commit_unmodified(
    root: Root,
):
    (root.repo / "README.md").write_text("changed\n")
    with pytest.raises(SystemExit, match="README.md differs from the commit"):
        root.module.main(["predictions"])
    git(root.repo, *IDENTITY, "commit", "-q", "--no-verify", "-am", "local")
    with pytest.raises(SystemExit, match="HEAD is not pushed"):
        root.module.main(["predictions"])
    git(root.repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    (root.here / "stray.py").write_text("")
    with pytest.raises(SystemExit, match="stray.py is not committed"):
        root.module.main(["predictions"])
    (root.here / "stray.py").unlink()
    assert root.nothing_written()

    left = root.here / ".predict-left"
    left.mkdir()
    with pytest.raises(SystemExit, match=r"\.predict-left, left by a run"):
        root.module.main(["predictions"])
    left.rmdir()
    for there in (root.predictions, root.predicted):
        there.mkdir(parents=True)
        with pytest.raises(SystemExit, match="the judged sets are predicted once"):
            root.module.main(["predictions"])
        there.rmdir()
    assert root.nothing_written()


def made_up_design(folder: Path, judged: list[dict[str, str]]) -> None:
    with DESIGN.open() as f:
        reader = csv.DictReader(f)
        header = list(reader.fieldnames or [])
        head = [row for row, _ in zip(reader, range(550), strict=False)]
    with (folder / "design.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header, lineterminator="\n")
        writer.writeheader()
        writer.writerows(head + judged)


def test_the_judged_cases_are_the_design_s_judged_sets_whole_and_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    module = script()
    monkeypatch.setattr(module, "DATASET", tmp_path)
    rows = design_rows(TAKEN)
    more = [*rows, {**rows[4], "name": "230xx-002"}]  # a set may hold any number of cases
    for right in (rows, more):
        made_up_design(tmp_path, right)
        assert module.judged() == right
    for wrong, match in (
        ([rows[2], *rows[:2], *rows[3:]], "not the judged sets in order"),
        ([*rows, {**rows[0], "name": "x-001", "set": "x"}], "not the judged sets in order"),
        ([*rows[:3], rows[4], rows[3]], "not the judged sets in order"),
        ([rows[0], rows[0], *rows[2:]], "named twice"),
        ([], "not the judged sets in order"),
    ):
        made_up_design(tmp_path, wrong)
        with pytest.raises(ValueError, match=match):
            module.judged()


def test_a_field_s_error_is_the_l2_norm_of_s_minus_phi1_over_phi1_s_in_judge_fields_order():
    module = script()
    # Worked by hand. At the cells: u, S (3, 4) against phi1 (3, 5), |(0, 1)| / |(3, 5)| =
    # 1/sqrt(34); v 1% off everywhere; p exact; nu_t twice phi1, so 1. At the faces: p, S (6, 8.5)
    # against (6, 8), 0.5 / 10; the shear's x 25% short; its y exact.
    phi_cells = np.array([[3.0, 2.0, 1.0, 1e-4], [5.0, -1.0, 2.0, 3e-4]])
    s_cells = np.array([[3.0, 2.02, 1.0, 2e-4], [4.0, -1.01, 2.0, 6e-4]])
    phi_faces = np.array([[6.0, 0.004, 1e-3], [8.0, -0.002, 2e-3]])
    s_faces = np.array([[6.0, 0.003, 1e-3], [8.5, -0.0015, 2e-3]])
    errors = module.field_errors({"cells": s_cells, "faces": s_faces}, phi_cells, phi_faces)
    assert module.judge.FIELDS == (
        "box_u",
        "box_v",
        "box_p",
        "box_nut",
        "surface_p",
        "surface_tau_x",
        "surface_tau_y",
    )
    assert errors == pytest.approx([1 / np.sqrt(34), 0.01, 0.0, 1.0, 0.05, 0.25, 0.0], abs=1e-15)
    with pytest.raises(ValueError, match="S2's fields are"):
        module.field_errors({"cells": s_cells[:1], "faces": s_faces}, phi_cells, phi_faces)


CFD = Callable[[dict[str, str], s2.Box], tuple[s2.Points, np.ndarray, np.ndarray]]


def made_up_cfd(root: Root, factors: tuple[float, ...]) -> CFD:
    """``predict.cfd``'s stand-in: each test case's points, and as its CFD values the members'
    kept mean at them times ``factors`` (u, v, p, nu_t, then p and the shear's x and y)."""

    def cfd(row: dict[str, str], box: s2.Box) -> tuple[s2.Points, np.ndarray, np.ndarray]:
        case = root.cases.FIELDS.case_of(row)
        points = s2.points(root.cases.grid_of(row), case.alpha_deg, case.reynolds, box)
        with np.load(root.predicted / f"{row['name']}.npz") as kept:
            cells, faces = kept["cells"] * factors[:4], kept["faces"] * factors[4:]
        return points, cells, faces

    return cfd


def test_s2_s_field_errors_read_no_solution_until_its_predictions_are_committed_and_pushed(
    root: Root, monkeypatch: pytest.MonkeyPatch
):
    with pytest.raises(SystemExit, match="no predictions yet"):
        root.module.main(["fields"])
    root.module.main(["predictions"])
    factors = (1.25, 0.8, 1.0, 2.0, 0.5, 1.1, 1.0)
    monkeypatch.setattr(root.module, "cfd", made_up_cfd(root, factors))
    tests = [row for row in root.judged if row["set"] == "test"]

    def manifest_rows(names: list[str]) -> list[dict[str, str]]:
        assert names == [row["name"] for row in tests]
        return tests

    monkeypatch.setattr(root.module, "manifest_rows", manifest_rows)
    with pytest.raises(SystemExit, match="predictions/S0-coarse-012.csv is not committed"):
        root.module.main(["fields"])
    root.commit_predictions(push=False)
    with pytest.raises(SystemExit, match="HEAD is not pushed"):
        root.module.main(["fields"])
    git(root.repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    root.module.main(["fields"])

    # Each field's error: |S - phi1| / |phi1| with phi1 = S f, so |1 - f| / |f|.
    rows = read_csv(root.predictions / "S2-fine-500-fields.csv")
    assert [row["name"] for row in rows] == [row["name"] for row in tests]
    for row in rows:
        assert list(row) == ["name", *root.judge.FIELDS]
        found = [float(row[name]) for name in root.judge.FIELDS]
        assert found == pytest.approx([abs(1 - f) / abs(f) for f in factors], rel=1e-12)
        root.judge.column([row], "box_u", low=0.0)
    written = json.loads((root.predictions / "fields.json").read_text())
    assert written["code"] == {"commit": git(root.repo, "rev-parse", "HEAD"), "modified": False}
    assert written["predictions"] == digest(root.predictions / "predictions.json")
    assert written["sha256"] == digest(root.predictions / "S2-fine-500-fields.csv")
    root.commit_predictions()  # the field errors committed and pushed in their turn
    with pytest.raises(SystemExit, match="already there: they are worked out once"):
        root.module.main(["fields"])


def untouched(*args: Any) -> Any:
    raise AssertionError("a test case's manifest row or solution was read")


def test_a_kept_prediction_not_the_one_recorded_stops_the_field_errors_before_any_solution(
    root: Root, monkeypatch: pytest.MonkeyPatch
):
    root.module.main(["predictions"])
    root.commit_predictions()
    monkeypatch.setattr(root.module, "cfd", untouched)
    monkeypatch.setattr(root.module, "manifest_rows", untouched)
    path = root.predicted / "test-002.npz"  # the last test case's
    path.write_bytes(path.read_bytes() + b"\0")
    with pytest.raises(ValueError, match="test-002.npz: not the file predictions.json names"):
        root.module.main(["fields"])
    assert not (root.predictions / "S2-fine-500-fields.csv").exists()
    assert not any(root.here.glob(".predict-*"))


def test_the_field_errors_refuse_cfd_values_at_other_points_than_s2_s(
    root: Root, monkeypatch: pytest.MonkeyPatch
):
    root.module.main(["predictions"])
    root.commit_predictions()
    tests = [row for row in root.judged if row["set"] == "test"]

    def manifest_rows(names: list[str]) -> list[dict[str, str]]:
        return tests

    def cfd(row: dict[str, str], box: s2.Box) -> tuple[s2.Points, np.ndarray, np.ndarray]:
        case = root.cases.FIELDS.case_of(row)
        wide = s2.points(root.cases.grid_of(row), case.alpha_deg, case.reynolds, s2.BOXES["wide"])
        return wide, np.ones((wide.n_cells, 4)), np.ones((wide.n_faces, 3))

    monkeypatch.setattr(root.module, "manifest_rows", manifest_rows)
    monkeypatch.setattr(root.module, "cfd", cfd)
    with pytest.raises(ValueError, match="test-001: its kept prediction is not at the case's box"):
        root.module.main(["fields"])
    assert not (root.predictions / "S2-fine-500-fields.csv").exists()


def test_the_predictions_record_the_commit_they_started_from(
    root: Root, monkeypatch: pytest.MonkeyPatch
):
    started = git(root.repo, "rev-parse", "HEAD")
    real = root.module.predicted
    seen: list[str] = []

    def predicted(ensemble: Any, row: dict[str, str]) -> Any:
        if not seen:  # a commit pushed while the first case is predicted
            (root.repo / "README.md").write_text("later\n")
            git(root.repo, *IDENTITY, "commit", "-q", "--no-verify", "-am", "later")
            git(root.repo, "update-ref", "refs/remotes/origin/main", "HEAD")
        seen.append(row["name"])
        return real(ensemble, row)

    monkeypatch.setattr(root.module, "predicted", predicted)
    root.module.main(["predictions"])
    assert git(root.repo, "rev-parse", "HEAD") != started
    written = json.loads((root.predictions / "predictions.json").read_text())
    assert written["code"] == {"commit": started, "modified": False}


class Guards:
    """A stand-in for S2's guards: each case's score given, the members' thresholds 0.1 and 0.9."""

    def __init__(self, scores: dict[float, float]) -> None:
        self.scores = scores

    def score(self, latents: np.ndarray) -> float:
        if not np.isfinite(latents).all():
            raise ValueError("a latent is not finite")  # as the guards' neighbour search does
        return self.scores[float(latents[0, 0])]

    def thresholds(self) -> np.ndarray:
        return np.array([0.1, 0.9])

    def flags(self, score: float) -> bool:
        return score > float(np.mean(self.thresholds()))


def test_s2_s_rows_are_the_members_mean_spread_and_the_guards_score_and_flag():
    module = script()
    members = [np.array([[1.0, 0.01], [3.0, 0.03]]), np.array([[2.0, 0.02], [2.0, 0.04]])]
    latents = [np.full((2, 4), 1.0), np.full((2, 4), 2.0)]
    # Scores between the members' smallest threshold and their mean: not flagged; above: flagged.
    found = module.s2_rows(list(zip(members, latents, strict=True)), Guards({1.0: 0.3, 2.0: 0.6}))
    assert found.mean.tolist() == [[2.0, 0.02], [2.0, 0.03]]
    assert found.sigma[:, 0] == pytest.approx([np.sqrt(2.0), 0.0])
    assert found.score.tolist() == [0.3, 0.6] and found.flag.tolist() == [False, True]


def test_s0_and_s1_predict_on_fit_py_s_8_threads_with_deterministic_algorithms():
    module = script()
    before = (torch.get_num_threads(), torch.are_deterministic_algorithms_enabled())
    try:
        # From another setting (reading S2's members turns the deterministic algorithms on).
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(False)
        with module.as_fitted():
            assert torch.get_num_threads() == 8 and torch.are_deterministic_algorithms_enabled()
        assert (torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()) == (2, False)
    finally:
        torch.set_num_threads(before[0])
        torch.use_deterministic_algorithms(before[1])


def test_what_is_not_finite_is_written_and_named_and_a_kept_field_stops_the_field_errors(
    root: Root, monkeypatch: pytest.MonkeyPatch
):
    real = root.module.predicted

    def predicted(ensemble: Any, row: dict[str, str]) -> Any:
        found = real(ensemble, row)
        if row["name"] == "thick-001":
            found.coefficients[2] = np.nan  # a member whose prediction is not finite
        if row["name"] == "test-002":
            found.made[1].cells[0, 0] = np.nan  # a member's field in the box, not finite
        return found

    monkeypatch.setattr(root.module, "predicted", predicted)
    root.module.main(["predictions"])
    rows = {row["name"]: row for row in read_csv(root.predictions / "S2-fine-500.csv")}
    assert rows["thick-001"]["Cl"] == "nan" and rows["test-001"]["Cl"] != "nan"
    assert rows["test-002"]["Cl"] != "nan"  # its Cl and Cd come from the faces alone
    written = json.loads((root.predictions / "predictions.json").read_text())
    assert written["not_finite"] == {"S2-fine-500": ["thick-001"]}
    assert written["kept"]["not_finite"] == ["test-002"]
    # Its field errors cannot be worked out: refused before any manifest row or solution is read.
    root.commit_predictions()
    monkeypatch.setattr(root.module, "cfd", untouched)
    monkeypatch.setattr(root.module, "manifest_rows", untouched)
    with pytest.raises(SystemExit, match="S2's kept fields are not finite for test-002"):
        root.module.main(["fields"])
    assert not (root.predictions / "S2-fine-500-fields.csv").exists()


def test_a_committed_prediction_not_the_one_recorded_stops_the_field_errors_before_any_solution(
    root: Root, monkeypatch: pytest.MonkeyPatch
):
    root.module.main(["predictions"])
    path = root.predictions / "S1-fine-012.csv"
    path.write_bytes(path.read_bytes() + b"\n")  # edited after the run, then committed
    root.commit_predictions()
    monkeypatch.setattr(root.module, "cfd", untouched)
    monkeypatch.setattr(root.module, "manifest_rows", untouched)
    match = "predictions/S1-fine-012.csv is not the file the record names"
    with pytest.raises(SystemExit, match=match):
        root.module.main(["fields"])


@pytest.mark.parametrize("stopped", ["in the scalar fits", "in S2's"])
def test_a_run_stopped_after_its_judged_predictions_began_is_kept_and_not_run_again(
    root: Root, monkeypatch: pytest.MonkeyPatch, stopped: str
):
    real = root.module.predicted

    def write_scalar(*args: Any) -> None:
        raise KeyboardInterrupt  # stopped once the first fit has predicted the judged cases

    def predicted(ensemble: Any, row: dict[str, str]) -> Any:
        if row["set"] == "thick":
            raise KeyboardInterrupt  # stopped part-way through S2's judged cases
        return real(ensemble, row)

    if stopped == "in the scalar fits":
        monkeypatch.setattr(root.module, "write_scalar", write_scalar)
    else:
        monkeypatch.setattr(root.module, "predicted", predicted)
    with pytest.raises(KeyboardInterrupt):
        root.module.main(["predictions"])
    (left,) = root.here.glob(".predict-*")
    assert (left / root.module.STARTED).exists()
    assert not root.predictions.exists() and not root.predicted.exists()
    calls: list[str] = []

    def by_set(*args: Any) -> Any:
        calls.append("a judged set predicted")
        raise AssertionError("a judged set predicted again")

    monkeypatch.setattr(root.module, "by_set", by_set)
    with pytest.raises(SystemExit, match="stopped after its judged predictions began"):
        root.module.main(["predictions"])
    assert calls == [] and not root.predictions.exists()


def test_each_member_predicts_each_case_once(root: Root, monkeypatch: pytest.MonkeyPatch):
    real = s2train.predict
    calls: list[int] = []

    def predict(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(s2train, "predict", predict)
    root.module.main(["predictions"])
    # The validation cases' check, then the judged cases: five members each.
    assert len(calls) == 5 * (len(root.validation) + len(root.judged))


def test_a_case_whose_latents_are_not_finite_has_no_score_and_no_flag():
    module = script()
    members = [np.array([[1.0, 0.01], [3.0, 0.03]]), np.array([[2.0, 0.02], [2.0, 0.04]])]
    # One member's latent of the second case not finite: the guards refuse it, as their
    # neighbour search does.
    latents = [np.full((2, 4), 1.0), np.array([[2.0] * 4, [np.nan] * 4])]
    found = module.s2_rows(list(zip(members, latents, strict=True)), Guards({1.0: 0.3, 2.0: 0.6}))
    assert found.score[0] == 0.3 and np.isnan(found.score[1])
    assert found.flag.tolist() == [False, False]


def test_the_predictions_refuse_data_fits_or_code_changed_since_the_freeze(
    root: Root, monkeypatch: pytest.MonkeyPatch
):
    def committed(path: str, text: str) -> str:
        (root.repo / path).parent.mkdir(parents=True, exist_ok=True)
        (root.repo / path).write_text(text)
        git(root.repo, "add", path)
        git(root.repo, *IDENTITY, "commit", "-q", "--no-verify", "-m", path)
        git(root.repo, "update-ref", "refs/remotes/origin/main", "HEAD")
        return git(root.repo, "rev-parse", "HEAD")

    # A study script the freeze holds, changed and committed after it.
    monkeypatch.setattr(root.module, "FREEZE", committed("studies/made_up.py", "x = 1\n"))
    committed("studies/made_up.py", "x = 2\n")
    with pytest.raises(SystemExit, match="studies/made_up.py has changed since its commit"):
        root.module.main(["predictions"])
    # The data, committed after it.
    monkeypatch.setattr(root.module, "FREEZE", committed("studies/made_up.py", "x = 1\n"))
    committed("studies/dataset/design.csv", "name,set\n")
    with pytest.raises(SystemExit, match="studies/dataset/design.csv has changed since its commit"):
        root.module.main(["predictions"])
    # The Python version uv runs, committed after it.
    monkeypatch.setattr(root.module, "FREEZE", committed("studies/dataset/design.csv", "x\n"))
    committed(".python-version", "3.13\n")
    with pytest.raises(SystemExit, match=r"\.python-version has changed since its commit"):
        root.module.main(["predictions"])
    assert root.nothing_written()
    monkeypatch.setattr(root.module, "FREEZE", "0" * 40)
    with pytest.raises(SystemExit, match="is not in HEAD"):
        root.module.main(["predictions"])


def test_the_figure_draws_its_case_as_cp_from_the_files_the_records_name(
    root: Root, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    pytest.importorskip("matplotlib")
    figure = figure_script()
    drawn: list[Any] = []
    monkeypatch.setattr(figure, "predict", root.module)
    monkeypatch.setattr(figure, "HERE", root.here)

    def draw(shown: Any, path: Path) -> None:
        drawn.append(shown)

    monkeypatch.setattr(figure, "draw", draw)
    monkeypatch.setattr(figure, "OUT", tmp_path / "s2-fields.png")
    root.module.main(["predictions"])
    root.commit_predictions()
    with pytest.raises(SystemExit, match="no field errors yet"):
        figure.main()
    # The CFD's p in the box 1.5 and 1.2 times S2's: its error 1/3 on test-001, 1/6 on test-002.
    factors = {"test-001": 1.5, "test-002": 1.2}

    def cfd(row: dict[str, str], box: s2.Box) -> tuple[s2.Points, np.ndarray, np.ndarray]:
        made_up = (1.25, 0.8, factors[row["name"]], 2.0, 0.5, 1.1, 1.0)
        return made_up_cfd(root, made_up)(row, box)

    monkeypatch.setattr(root.module, "cfd", cfd)
    tests = {row["name"]: row for row in root.judged if row["set"] == "test"}

    def manifest_rows(names: list[str]) -> list[dict[str, str]]:
        return [tests[name] for name in names]

    monkeypatch.setattr(root.module, "manifest_rows", manifest_rows)
    root.module.main(["fields"])

    figure.main()  # the lower of the two middle cases of two: the smaller error, test-002's
    (shown,) = drawn
    assert shown.title.startswith("test-002 (")
    with np.load(root.predicted / "test-002.npz") as kept:
        assert np.array_equal(shown.s2, 2.0 * kept["cells"][:, 2])
        assert np.array_equal(shown.cfd, 2.0 * (kept["cells"][:, 2] * 1.2))
        assert np.array_equal(shown.s2_faces, 2.0 * kept["faces"][:, 0])
        assert np.array_equal(shown.cfd_faces, 2.0 * (kept["faces"][:, 0] * 0.5))
        assert np.array_equal(shown.members, 2.0 * kept["faces_members"][:, :, 0])

    # CFD values at other points than the kept prediction's are refused.
    def elsewhere(row: dict[str, str], box: s2.Box) -> tuple[s2.Points, np.ndarray, np.ndarray]:
        return cfd(row, s2.BOXES["wide"])

    monkeypatch.setattr(root.module, "cfd", elsewhere)
    with pytest.raises(ValueError, match="test-002: its kept prediction is not at the case's box"):
        figure.main()

    # Field errors that are not the ones fields.json names, or from other predictions, or not
    # the test cases in order, are refused.
    errors, made = root.predictions / "S2-fine-500-fields.csv", root.predictions / "fields.json"
    original, record = errors.read_bytes(), made.read_bytes()
    errors.write_bytes(original.splitlines(keepends=True)[0] + original.splitlines(True)[2])
    with pytest.raises(ValueError, match="not the file fields.json names"):
        figure.main()
    lines = original.splitlines(keepends=True)
    errors.write_bytes(lines[0] + lines[2] + lines[1])
    reordered = json.loads(record) | {"sha256": digest(errors)}
    made.write_text(json.dumps(reordered))
    with pytest.raises(ValueError, match="its rows are not the test cases in order"):
        figure.main()
    errors.write_bytes(original)
    made.write_text(json.dumps(json.loads(record) | {"predictions": "0" * 64}))
    with pytest.raises(ValueError, match="not made from this predictions.json"):
        figure.main()
    # And a kept prediction changed since the predictions were made.
    made.write_bytes(record)
    kept_file = root.predicted / "test-002.npz"
    kept_file.write_bytes(kept_file.read_bytes() + b"\0")
    with pytest.raises(ValueError, match="test-002.npz: not the file predictions.json names"):
        figure.main()
    assert len(drawn) == 1


def test_the_machine_is_read_before_any_judged_case_is_predicted(
    root: Root, monkeypatch: pytest.MonkeyPatch
):
    def environment(device: Any) -> dict[str, Any]:
        raise RuntimeError("no driver version")  # as reading the GPU's driver could

    monkeypatch.setattr(root.module, "environment", environment)
    with pytest.raises(RuntimeError, match="no driver version"):
        root.module.main(["predictions"])
    assert root.nothing_written()  # stopped before the first judged case: nothing kept


def test_a_run_stopped_as_it_puts_its_folders_in_place_is_finished_by_hand_not_run_again(
    root: Root, monkeypatch: pytest.MonkeyPatch
):
    real = os.replace

    def replace(source: Any, target: Any) -> None:
        if Path(target) == root.predictions:
            raise KeyboardInterrupt  # stopped between the two moves
        real(source, target)

    monkeypatch.setattr(os, "replace", replace)
    with pytest.raises(KeyboardInterrupt):
        root.module.main(["predictions"])
    monkeypatch.setattr(os, "replace", real)
    # The kept fields, moved first, are in place; the predictions and their record, last, not.
    (left,) = root.here.glob(".predict-*")
    assert root.predicted.exists() and not root.predictions.exists()
    match = r"that finished \(it wrote its predictions.json\) but was stopped before"
    with pytest.raises(SystemExit, match=match):
        root.module.main(["predictions"])
    # Finished by hand as the message says, and nothing predicted again.
    (left / "predictions").rename(root.predictions)
    shutil.rmtree(left)
    with pytest.raises(SystemExit, match="already there: the judged sets are predicted once"):
        root.module.main(["predictions"])
    record = json.loads((root.predictions / "predictions.json").read_text())
    assert all(digest(root.predictions / name) == sha for name, sha in record["files"].items())


def test_a_fields_run_stopped_as_it_puts_its_files_in_place_says_how_to_finish_it(
    root: Root, monkeypatch: pytest.MonkeyPatch
):
    root.module.main(["predictions"])
    root.commit_predictions()
    monkeypatch.setattr(root.module, "cfd", made_up_cfd(root, (1.25, 0.8, 1.0, 2.0, 0.5, 1.1, 1.0)))
    tests = [row for row in root.judged if row["set"] == "test"]

    def manifest_rows(names: list[str]) -> list[dict[str, str]]:
        return tests

    monkeypatch.setattr(root.module, "manifest_rows", manifest_rows)
    real = os.replace

    def replace(source: Any, target: Any) -> None:
        if Path(target) == root.predictions / "fields.json":
            raise KeyboardInterrupt  # stopped between the two moves
        real(source, target)

    monkeypatch.setattr(os, "replace", replace)
    with pytest.raises(KeyboardInterrupt):
        root.module.main(["fields"])
    monkeypatch.setattr(os, "replace", real)
    (left,) = root.here.glob(".predict-*")
    with pytest.raises(SystemExit, match="left by a `fields` run stopped as it put its files"):
        root.module.main(["fields"])
    (left / "fields.json").rename(root.predictions / "fields.json")
    left.rmdir()
    with pytest.raises(SystemExit, match="already there: they are worked out once"):
        root.module.main(["fields"])


def test_a_file_in_predictions_the_record_does_not_name_stops_the_field_errors(
    root: Root, monkeypatch: pytest.MonkeyPatch
):
    root.module.main(["predictions"])
    (root.predictions / "S3-fine-500.csv").write_text("name\n")  # not the run's
    root.commit_predictions()
    monkeypatch.setattr(root.module, "cfd", untouched)
    monkeypatch.setattr(root.module, "manifest_rows", untouched)
    with pytest.raises(SystemExit, match="predictions/S3-fine-500.csv is not the run's"):
        root.module.main(["fields"])


def test_a_record_whose_kept_files_are_not_the_test_cases_stops_the_field_errors(
    root: Root, monkeypatch: pytest.MonkeyPatch
):
    root.module.main(["predictions"])
    path = root.predictions / "predictions.json"
    record = json.loads(path.read_text())
    del record["kept"]["files"]["test-002.npz"]
    path.write_text(json.dumps(record, indent=2) + "\n")
    root.commit_predictions()
    monkeypatch.setattr(root.module, "cfd", untouched)
    monkeypatch.setattr(root.module, "manifest_rows", untouched)
    with pytest.raises(ValueError, match="its kept files are not the test cases'"):
        root.module.main(["fields"])


CACHED = STUDY / "build" / "fields" / "train-001.npz"
LEVEL = STUDY.parent / "dataset" / "build" / "train-001"


@pytest.mark.skipif(
    not (CACHED.exists() and LEVEL.exists()), reason="the dataset's solutions are not here"
)
def test_a_case_s_cfd_values_at_s2_s_points_are_those_the_training_cache_holds():
    # A training case, read as the field errors read a test case's level, against session 1's
    # cache of it, which S2 was trained on.
    module = script()
    train, _ = module.fit.read()
    box = s2.BOXES["airfrans"]
    found, cells, faces = module.cfd(train[0], box)
    with np.load(CACHED) as cached:
        expected_cells, expected_faces = s2.targets(dict(cached), found)
    assert np.array_equal(cells, expected_cells) and np.array_equal(faces, expected_faces)


def test_the_figure_shows_the_median_test_case_by_s2_s_error_in_p_in_the_box():
    pytest.importorskip("matplotlib")
    figure = figure_script()

    def rows(*errors: float) -> list[dict[str, str]]:
        return [{"name": f"test-{k:03d}", "box_p": repr(e)} for k, e in enumerate(errors, 1)]

    # Ordered by the error, ties in the rows' order: the middle one of an odd count, the lower of
    # the two middle ones of an even count.
    assert figure.chosen(rows(0.5, 0.1, 0.3)) == 2
    assert figure.chosen(rows(0.3, 0.1, 0.2, 0.2)) == 2
    assert figure.chosen(rows(0.2, 0.2, 0.2, 0.2)) == 1
    assert figure.chosen(rows(0.7)) == 0
    with pytest.raises(ValueError, match="no test case"):
        figure.chosen([])


def figure_script() -> ModuleType:
    if str(STUDY) not in sys.path:
        sys.path.insert(0, str(STUDY))
    spec = importlib.util.spec_from_file_location("surrogates_figure", STUDY / "figure.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def made_up_shown(figure: ModuleType, low: float = 0.0, span: float = 1.0) -> Any:
    """A made-up ellipse of a section and points around it outside it, with the CFD's Cp in the box
    from about ``low`` to ``low + span``."""
    angle = np.linspace(0.0, 2.0 * np.pi, 120, endpoint=False)
    faces = np.column_stack([0.5 + 0.5 * np.cos(angle), 0.06 * np.sin(angle)])
    grid = np.stack(np.meshgrid(np.linspace(-0.4, 1.4, 90), np.linspace(-0.5, 0.5, 60)), axis=-1)
    cells = grid.reshape(-1, 2)
    cells = cells[((cells[:, 0] - 0.5) / 0.5) ** 2 + (cells[:, 1] / 0.06) ** 2 > 1.0]
    cfd = low + span * (1.0 - np.exp(-((cells[:, 0] - 0.2) ** 2 + cells[:, 1] ** 2) * 8.0))
    cp = -np.sin(angle)
    return figure.Shown(
        title="made up",
        cells=cells,
        cfd=cfd,
        s2=cfd * 1.02,
        faces=faces,
        cfd_faces=cp,
        s2_faces=cp * 0.98,
        members=np.stack([cp * (0.96 + 0.01 * m) for m in range(5)]),
    )


def test_the_figure_draws_the_cfd_s2_their_difference_and_cp_along_the_section(tmp_path: Path):
    pytest.importorskip("matplotlib")
    figure = figure_script()
    out = tmp_path / "figure.png"
    figure.draw(made_up_shown(figure), out)
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


@pytest.mark.parametrize(
    ("low", "span"),
    [
        # Bounds like a real case's (test-109's Cp in the box ran from about -2.24 to 0.87), so
        # that the contour levels between them have long decimals.
        (-2.2417, 3.113),
        # A narrow range, whose round ticks still carry long labels (GPT's 9 December review).
        (-0.55193, 0.0002),
    ],
)
def test_the_figure_s_colour_bars_carry_a_few_tick_labels_within_their_levels_not_overlapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, low: float, span: float
):
    pytest.importorskip("matplotlib")
    from matplotlib.colorbar import Colorbar
    from matplotlib.figure import Figure

    figure = figure_script()
    drawn: list[Any] = []
    monkeypatch.setattr(figure.plt, "close", drawn.append)  # the figure kept, to be read
    # Each colour bar made, and each save and each change of a bar's ticks, in order.
    made: list[Any] = []
    events: list[tuple[str, Any]] = []
    make = cast(Callable[..., Any], Figure.colorbar)
    save = cast(Callable[..., Any], Figure.savefig)
    tick = cast(Callable[..., Any], Colorbar.set_ticks)

    def colorbar(fig: Any, *args: Any, **kwargs: Any) -> Any:
        made.append(make(fig, *args, **kwargs))
        return made[-1]

    def savefig(fig: Any, target: Any, *args: Any, **kwargs: Any) -> None:
        save(fig, target, *args, **kwargs)
        events.append(("save", target))

    def set_ticks(bar: Any, *args: Any, **kwargs: Any) -> None:
        tick(bar, *args, **kwargs)
        events.append(("ticks", bar))

    monkeypatch.setattr(Figure, "colorbar", colorbar)
    monkeypatch.setattr(Figure, "savefig", savefig)
    monkeypatch.setattr(Colorbar, "set_ticks", set_ticks)
    path = tmp_path / "figure.png"
    figure.draw(made_up_shown(figure, low=low, span=span), path)
    (fig,) = drawn
    # The file is the figure's last save, at its size and resolution, and no bar's ticks changed
    # after it: what is measured below is what the file shows.
    kind, last = events[-1]
    assert kind == "save" and path.read_bytes() == last.getvalue()
    assert int.from_bytes(path.read_bytes()[16:20]) == 13 * figure.DPI  # the PNG's width
    assert int.from_bytes(path.read_bytes()[20:24]) == 7 * figure.DPI  # and height
    assert fig.dpi == figure.DPI
    renderer = fig.canvas.get_renderer()
    assert len(made) == 3
    for bar in made:
        # Matplotlib stretches a bar to take in a tick beyond its levels, so the levels decide.
        levels = bar.mappable.levels
        ticks = list(bar.get_ticks())
        assert all(levels[0] <= at <= levels[-1] for at in ticks), (ticks, levels[0], levels[-1])
        assert sorted(bar.ax.get_xlim()) == pytest.approx([levels[0], levels[-1]])
        texts = bar.ax.get_xticklabels()
        labels = [text for text in texts if text.get_visible() and text.get_text()]
        spans = sorted((box.x0, box.x1) for box in (t.get_window_extent(renderer) for t in labels))
        assert 2 <= len(spans) <= 7, [text.get_text() for text in labels]
        assert all(right < left for (_, right), (left, _) in pairwise(spans)), spans
