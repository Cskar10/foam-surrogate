"""``studies/surrogates/candidates.py`` on the made-up root of ``test_predict_study``: the
fine-trained S0's, S1's and S2's predictions of question 4's candidates, the candidates made up
as ``test_judge_study`` makes them, with one more at a design whose grid the dataset's generator
refuses (S2 cannot predict it), and read back by the frozen ``judge.py``."""

# torch annotates some of its own functions only in part.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import csv
import importlib.util
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

pytest.importorskip("sklearn")
torch = pytest.importorskip("torch")
pytest.importorskip("physicsnemo")

from foam_surrogate import guard, s2, s2train, scalar, search  # noqa: E402
from test_judge_study import script as judge_script  # noqa: E402
from test_predict_study import STUDY, Root, Template, digest, number, read_csv  # noqa: E402
from test_predict_study import template as template  # noqa: E402  (the made-up root, once)
from test_rerun_study import ORDER, made_up_search  # noqa: E402
from test_rerun_study import script as rerun_script  # noqa: E402
from test_s2gate_study import BOX, IDENTITY, PRECISION, SCALING, TINY, by_members, git  # noqa: E402

FILES = [f"{s}-fine-500-candidates.csv" for s in ("S0", "S1", "S2")]


def command_script() -> ModuleType:
    """``candidates.py``, loaded by path as ``test_predict_study`` loads ``predict.py`` (whose
    loader has put the study's folder on ``sys.path``): it imports ``predict`` by name, which each
    test points at its made-up root's copy."""
    spec = importlib.util.spec_from_file_location("surrogates_candidates", STUDY / "candidates.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Candidates(Root):
    """The made-up root with the made-up candidates committed and pushed, and beside it the
    made-up repository of the numbers they were made up in."""

    def __init__(self, template: Template, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        super().__init__(template, tmp_path, monkeypatch)
        self.command = command_script()
        monkeypatch.setattr(self.command, "predict", self.module)  # the made-up root's predict.py
        self.tmp = tmp_path
        self.numbers = tmp_path / "numbers"
        made_up_search(self.numbers)
        shutil.copytree(self.numbers / "studies" / "surrogates" / "search", self.here / "search")
        # The candidates as search.py writes them from the runs' records, the inputs scaled as
        # this root's training set is: as candidates.py checks them.
        found = self.here / "search"
        records = {path.stem: json.loads(path.read_text()) for path in found.glob("S*.json")}
        search.write_candidates(found, records, scalar.Scaling.of(scalar.inputs(self.train)))
        git(self.repo, "add", "studies/surrogates/search")
        git(self.repo, *IDENTITY, "commit", "-q", "--no-verify", "-m", "the candidates")
        git(self.repo, "update-ref", "refs/remotes/origin/main", "HEAD")
        self.candidates = read_csv(self.here / "search" / "candidates.csv")
        self.kept = self.here / "build" / "s2" / "candidates"

    def designs(self) -> list[dict[str, str]]:
        """Each candidate as a row of the design table: what S2 is given."""
        return [
            {"name": c["name"], "set": "candidate", "seed": c["seed"], "family": "4-digit"}
            | {key: c[key] for key in ("m", "p", "t", "alpha_deg", "reynolds")}
            for c in self.candidates
        ]


@pytest.fixture
def made_up(template: Template, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Candidates:
    return Candidates(template, tmp_path, monkeypatch)


class Calls:
    """What S2 and the scalar fits are asked to predict, by name, in order. The run is stopped
    where S2 is given the candidate ``fail``, or, with ``fail_batch``, where the scalar fits are
    given the candidates."""

    def __init__(
        self,
        made_up: Candidates,
        monkeypatch: pytest.MonkeyPatch,
        fail: str = "",
        fail_batch: bool = False,
    ):
        self.s2: list[str] = []
        self.scalar: list[list[str]] = []
        module = made_up.module
        predicted: Callable[..., Any] = module.predicted
        predict_scalar: Callable[..., Any] = module.predict_scalar

        def s2_predicted(ensemble: Any, row: Any) -> Any:
            self.s2.append(row["name"])
            if row["name"] == fail:
                raise RuntimeError("the run was stopped")
            return predicted(ensemble, row)

        def scalar_predicted(found: Any, given: Any, rows: Any) -> Any:
            self.scalar.append([row["name"] for row in rows])
            if fail_batch and self.scalar[-1] == ORDER:
                raise RuntimeError("the run was stopped")
            return predict_scalar(found, given, rows)

        monkeypatch.setattr(module, "predicted", s2_predicted)
        monkeypatch.setattr(module, "predict_scalar", scalar_predicted)


def test_each_fine_trained_surrogate_predicts_every_candidate_once_in_their_order(
    made_up: Candidates, monkeypatch: pytest.MonkeyPatch
):
    calls = Calls(made_up, monkeypatch)
    made_up.command.main([])
    # The validation cases first, then each candidate once: S0's and S1's in one batch each, S2's
    # one at a time, all but the one whose grid is refused.
    validation = [row["name"] for row in made_up.validation]
    assert calls.scalar == [validation, validation, ORDER, ORDER]
    assert calls.s2 == validation + [name for name in ORDER if name != "S0-plain-2"]
    assert [row["name"] for row in made_up.candidates] == ORDER
    assert {p.name for p in made_up.predictions.iterdir()} == {*FILES, "candidates.json"}
    assert not any(made_up.here.glob(".candidates-*"))

    # S0 and S1: the fine-trained fit, every candidate in one batch, as fit.py predicts a set.
    fit, train = made_up.fit, made_up.train
    raw = scalar.inputs(train)
    scale = scalar.Scaling.of(raw)
    x, y = scale(raw), fit.labels(train, "fine")
    s0 = json.loads((made_up.here / "fits" / "s0-fine-012.json").read_text())
    s1 = fit.S1.load(made_up.here / "fits" / "s1-fine-012.pt")
    with made_up.module.as_fitted():
        x_new = scale(scalar.inputs(made_up.candidates))
        mean, _ = fit.predict_s0(s0, x, y, x_new)
        s1_mean = s1.members(x_new).mean(axis=0)
    for surrogate, table in (("S0", mean), ("S1", s1_mean)):
        rows = read_csv(made_up.predictions / f"{surrogate}-fine-500-candidates.csv")
        assert list(rows[0]) == ["name", "Cl", "Cd"]
        expected = [
            {"name": name, "Cl": number(table[k, 0]), "Cd": number(table[k, 1])}
            for k, name in enumerate(ORDER)
        ]
        assert rows == expected

    # S2: the members' mean, each member predicting the candidate from its own file at its fine
    # grid, as it predicts a case; both empty where the grid is refused.
    designs = made_up.designs()
    built = [row for row in designs if row["name"] != "S0-plain-2"]
    found = dict(
        zip(
            [row["name"] for row in built],
            by_members(built, made_up.members, made_up.cases),
            strict=True,
        )
    )
    rows = read_csv(made_up.predictions / "S2-fine-500-candidates.csv")
    assert [row["name"] for row in rows] == ORDER
    for row in rows:
        if row["name"] == "S0-plain-2":
            assert (row["Cl"], row["Cd"]) == ("", "")
            continue
        members, _ = found[row["name"]]
        assert (row["Cl"], row["Cd"]) == tuple(number(v) for v in members.mean(axis=0))

    # S2's surface fields at each candidate it predicted, kept outside git for the figure: the
    # members' mean at the faces and each member's.
    nets = [s2train.load(made_up.members / f"member-{m}" / s2train.MEMBER, TINY) for m in range(5)]
    assert sorted(p.name for p in made_up.kept.iterdir()) == sorted(
        f"{r['name']}.npz" for r in built
    )
    for row in built:
        case = made_up.cases.FIELDS.case_of(row)
        grid = made_up.cases.grid_of(row)
        points = s2.points(grid, case.alpha_deg, case.reynolds, s2.BOXES[BOX])
        given = s2train.given(points, SCALING)
        made = [s2train.predict(n, given, points.n_cells, SCALING, PRECISION) for n in nets]
        with np.load(made_up.kept / f"{row['name']}.npz") as kept:
            assert sorted(kept.files) == ["faces", "faces_members"]
            assert np.array_equal(kept["faces"], np.mean([m.faces for m in made], axis=0))
            assert np.array_equal(kept["faces_members"], np.stack([m.faces for m in made]))

    # The record: the commit, the candidates by their file's SHA-256, each fit, every file
    # written and kept by its SHA-256, and the candidate S2 could not predict, with why.
    written = json.loads((made_up.predictions / "candidates.json").read_text())
    assert written["code"] == {"commit": git(made_up.repo, "rev-parse", "HEAD"), "modified": False}
    assert written["candidates"] == {
        "file": "studies/surrogates/search/candidates.csv",
        "sha256": digest(made_up.here / "search" / "candidates.csv"),
        "names": ORDER,
    }
    # As rerun.py reads them before it solves anything: the record names these candidates and the
    # three files, each the file it names, each candidate's Cl and Cd in their order, and the
    # solver is unchanged since the commit they were made from.
    rerun = rerun_script()
    assert rerun.unpredicted(made_up.repo, written, ORDER) == []
    assert guard.since(made_up.repo, written["code"], rerun.SOLVER) == []
    fits = {
        (e["surrogate"], e["labels"], e["cases"]): e
        for e in json.loads((made_up.here / "fits.json").read_text())["fits"]
    }
    assert written["fits"] == [
        {
            "surrogate": s,
            "labels": "fine",
            "cases": 12,
            "file": f"studies/surrogates/{fits[(s, 'fine', 12)]['file']}",
            "sha256": fits[(s, "fine", 12)]["sha256"],
        }
        for s in ("S0", "S1")
    ] + [
        {
            "surrogate": "S2",
            "labels": "fine",
            "cases": 500,
            "file": "studies/surrogates/fits-S2.json",
            "sha256": digest(made_up.here / "fits-S2.json"),
        }
    ]
    assert written["files"] == {name: digest(made_up.predictions / name) for name in FILES}
    assert written["kept"]["files"] == {p.name: digest(p) for p in sorted(made_up.kept.iterdir())}
    assert written["not_finite"] == {}
    assert list(written["not_predicted"]) == ["S2"]
    assert list(written["not_predicted"]["S2"]) == ["S0-plain-2"]
    assert "the grid folds" in written["not_predicted"]["S2"]["S0-plain-2"]
    assert written["environment"]["device"] == "cpu"

    # Read back by the frozen judge.py, as the numbers read them: each candidate's predictions
    # beside it, S2's none for the candidate it could not predict.
    target = made_up.numbers / "studies" / "surrogates" / "predictions"
    for name in FILES:
        shutil.copy(made_up.predictions / name, target / name)
    numbers = judge_script().numbers(made_up.numbers)
    judged = {c["name"]: c for c in numbers["question4"]["candidates"]}
    assert list(judged) == ORDER
    for surrogate in ("S0", "S1", "S2"):
        with (target / f"{surrogate}-fine-500-candidates.csv").open() as f:
            for row in csv.DictReader(f):
                given: Any = judged[row["name"]]["predictions"][surrogate]
                if row["name"] == "S0-plain-2" and surrogate == "S2":
                    assert given is None
                    continue
                cl, cd = float(row["Cl"]), float(row["Cd"])
                assert given == {"Cl": cl, "Cd": cd, "L/D": cl / cd}
    assert "S2-fine-500-candidates" not in numbers["missing"]


def nothing_written(made_up: Candidates) -> bool:
    outputs = [made_up.predictions / name for name in [*FILES, "candidates.json"]]
    return not (
        any(path.exists() for path in outputs)
        or made_up.kept.exists()
        or any(made_up.here.glob(".candidates-*"))
    )


def test_the_candidates_are_predicted_only_from_a_pushed_commit_that_holds_them(
    made_up: Candidates,
):
    (made_up.repo / "README.md").write_text("changed\n")
    refused = "The candidates' predictions are made only from a pushed commit, with nothing of"
    with pytest.raises(SystemExit, match=f"{refused} .*README.md differs from the commit"):
        made_up.command.main([])
    git(made_up.repo, *IDENTITY, "commit", "-q", "--no-verify", "-am", "local")
    with pytest.raises(SystemExit, match="HEAD is not pushed"):
        made_up.command.main([])
    # The candidates there, but not committed: nothing says they are the ones pushed.
    git(made_up.repo, "rm", "-q", "--cached", "studies/surrogates/search/candidates.csv")
    git(made_up.repo, *IDENTITY, "commit", "-q", "--no-verify", "-m", "untracked")
    git(made_up.repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    with pytest.raises(SystemExit, match="search/candidates.csv is not committed"):
        made_up.command.main([])
    assert nothing_written(made_up)


def test_the_candidates_are_predicted_once(made_up: Candidates):
    made_up.command.main([])
    taken = made_up.tmp / "taken"
    taken.mkdir()
    outputs = [made_up.predictions / name for name in [*FILES, "candidates.json"]]
    for path in [*outputs, made_up.kept]:
        shutil.move(path, taken / path.name)
    # Any one of its outputs there stops a second run before it predicts anything.
    for path in [*outputs, made_up.kept]:
        shutil.move(taken / path.name, path)
        with pytest.raises(SystemExit, match="already there: the candidates are predicted once"):
            made_up.command.main([])
        shutil.move(path, taken / path.name)
    assert nothing_written(made_up)


def test_a_run_is_refused_while_another_holds_the_study_folder(made_up: Candidates):
    # As predict.py's commands hold it: one run at a time, of either script.
    held = pytest.raises(RuntimeError, match="another process is writing here")
    with search.exclusive(made_up.here), held:
        made_up.command.main([])
    assert nothing_written(made_up)


def test_a_staging_folder_left_by_a_stopped_run_says_what_to_do_with_it(made_up: Candidates):
    left = made_up.here / ".candidates-left"
    left.mkdir()
    with pytest.raises(
        SystemExit, match=r"\.candidates-left, left by a run stopped before .* run again"
    ):
        made_up.command.main([])
    # A run stopped after its candidates' predictions began: none is predicted again.
    (left / "candidates-started").write_text("made up\n")
    began = r"left by a `candidates.py` run stopped after its candidates' predictions began"
    with pytest.raises(SystemExit, match=f"{began} .* predicted once"):
        made_up.command.main([])
    # A run that wrote its record and was stopped as it put its files in place is finished by
    # hand: its files are moved into place, the record last.
    (left / "candidates.json").write_text("{}\n")
    with pytest.raises(
        SystemExit, match=r"left by a `candidates.py` run that finished .* then its"
    ):
        made_up.command.main([])
    assert (left / "candidates.json").read_text() == "{}\n"
    assert not made_up.kept.exists() and not made_up.predictions.exists()


@pytest.mark.parametrize("where", ["in the scalar fits", "in S2's"])
def test_a_run_stopped_once_the_candidates_predictions_began_keeps_its_staging_folder(
    made_up: Candidates, monkeypatch: pytest.MonkeyPatch, where: str
):
    # Stopped as the scalar fits predict the candidates, or as S2 predicts its second one: the
    # staging folder is kept, marked, and no run predicts the candidates again.
    scalar_fits = where == "in the scalar fits"
    calls = Calls(
        made_up, monkeypatch, fail="" if scalar_fits else "S0-plain-1", fail_batch=scalar_fits
    )
    with pytest.raises(RuntimeError, match="the run was stopped"):
        made_up.command.main([])
    (left,) = made_up.here.glob(".candidates-*")
    assert (left / "candidates-started").exists()
    assert not any((made_up.predictions / name).exists() for name in [*FILES, "candidates.json"])
    assert not made_up.kept.exists()
    asked = (list(calls.scalar), list(calls.s2))
    with pytest.raises(SystemExit, match=r"predictions began .* the candidates are predicted once"):
        made_up.command.main([])
    assert (calls.scalar, calls.s2) == asked  # nothing predicted again


def test_a_marked_folder_left_once_the_record_is_in_place_says_the_run_finished(
    made_up: Candidates,
):
    # Stopped after it put its record in place, before it removed its staging folder's marker.
    made_up.command.main([])
    left = made_up.here / ".candidates-left"
    left.mkdir()
    (left / "candidates-started").write_text("made up\n")
    with pytest.raises(SystemExit, match=r"left by a `candidates.py` run that finished"):
        made_up.command.main([])


def test_a_run_record_written_for_another_run_is_refused_before_any_prediction(
    made_up: Candidates,
):
    # S0-plain-1's record copied over S0-plain-2's: search.py writes no such file, and judge.py
    # refuses it, so it is refused before the one prediction of the candidates is spent.
    found = made_up.here / "search"
    (found / "S0-plain-2.json").write_text((found / "S0-plain-1.json").read_text())
    git(made_up.repo, *IDENTITY, "commit", "-q", "--no-verify", "-am", "a record copied")
    git(made_up.repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    with pytest.raises(SystemExit, match="search/S0-plain-2.json: written for another run"):
        made_up.command.main([])
    assert nothing_written(made_up)


def last_bit(text: str) -> str:
    """A number as a file holds it, moved by one unit in its last place."""
    return number(np.nextafter(float(text), np.inf))


def test_candidates_not_as_search_py_writes_them_are_refused(made_up: Candidates):
    read = made_up.command.read_candidates
    data = (made_up.here / "search" / "candidates.csv").read_text()
    assert [row["name"] for row in read(data.encode())] == ORDER
    header, first, *_ = data.splitlines(keepends=True)
    with pytest.raises(ValueError, match="not the columns search.py writes"):
        read(data.replace(",solve\n", ",solves\n", 1).encode())
    with pytest.raises(ValueError, match="a candidate named twice"):
        read((header + first + first).encode())
    with pytest.raises(SystemExit, match="holds no candidate: there is nothing to predict"):
        read(header.encode())


def test_candidates_that_are_not_the_runs_are_refused(made_up: Candidates):
    # One candidate's f moved in its last place, committed and pushed: not what the runs' records
    # give (judge.py refuses it too), so nothing is predicted.
    path = made_up.here / "search" / "candidates.csv"
    rows = read_csv(path)
    rows[0]["f"] = last_bit(rows[0]["f"])
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    git(made_up.repo, *IDENTITY, "commit", "-q", "--no-verify", "-am", "a candidate changed")
    git(made_up.repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    with pytest.raises(SystemExit, match="not the runs' candidates as search.py writes them"):
        made_up.command.main([])
    assert nothing_written(made_up)


def test_the_candidates_are_checked_with_the_inputs_scaled_by_every_training_case(
    made_up: Candidates, monkeypatch: pytest.MonkeyPatch
):
    # As judge.py scales them (its training rows: fit.read()'s, the manifest's set "train"): a
    # candidate takes an earlier one's solve within 0.001 of it in every scaled input.
    scales: list[scalar.Scaling] = []
    candidate_rows = search.candidate_rows

    def spied(records: Any, scale: scalar.Scaling) -> list[dict[str, str]]:
        scales.append(scale)
        return candidate_rows(records, scale)

    monkeypatch.setattr(search, "candidate_rows", spied)
    made_up.command.main([])
    (scale,) = scales
    train = scalar.inputs(made_up.train)
    assert np.array_equal(scale.low, train.min(axis=0))
    assert np.array_equal(scale.high, train.max(axis=0))


@pytest.mark.parametrize(
    ("file", "column"), [("validation.csv", "S0_Cl"), ("validation-S2.csv", "Cl_member_2")]
)
def test_no_candidate_is_predicted_unless_the_validation_cases_come_out_as_frozen(
    made_up: Candidates, monkeypatch: pytest.MonkeyPatch, file: str, column: str
):
    calls = Calls(made_up, monkeypatch)
    path = made_up.here / file
    rows = read_csv(path)
    rows[1][column] = last_bit(rows[1][column])
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    shown = "validation predictions differ from the frozen ones, so no candidate is predicted"
    with pytest.raises(SystemExit, match=shown):
        made_up.command.main([])
    assert nothing_written(made_up)
    asked = {name for names in calls.scalar for name in names} | set(calls.s2)
    assert asked == {row["name"] for row in made_up.validation}  # no candidate
