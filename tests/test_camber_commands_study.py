"""The camber study's two commands on a made-up root (``studies/camber/fit_thin.py`` and
``predict_design.py``): S0-thin fitted once and its gate set, then both models' predictions of the
design, made once, in a throwaway repository that holds a made-up rule, the real design, and a
committed S0 fitted as ``fit.py`` fits it, on the first 12 training and 3 validation cases (the
validation cases' labels made up beside S0-thin's own predictions, so that one of three fails the
tolerance in lift and one in drag). No case of a judged set, nor of the design, is solved."""

# scikit-learn ships no type information.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

from __future__ import annotations

import contextlib
import csv
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Generator
from pathlib import Path
from types import ModuleType
from typing import Any, NamedTuple

import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("scipy")

from threadpoolctl import threadpool_limits  # noqa: E402

from foam_surrogate import scalar, thin_airfoil  # noqa: E402
from foam_surrogate.geometry import Naca5  # noqa: E402
from foam_surrogate.search import exclusive  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
STUDY = ROOT / "studies" / "camber"
#: The made-up root's training and validation cases: the first of each set.
TRAIN, VALIDATION = 12, 3
#: The made-up rule: a README whose rule is these words, above the heading that ends it.
README = "# A made-up rule\n\nThe rule.\n\n## Files\n\nNone.\n"
IDENTITY = (
    "-c",
    "user.name=test",
    "-c",
    "user.email=test@example.com",
    "-c",
    "commit.gpgsign=false",
)
OUTPUTS = ("fits", "validation.csv", "gate.json", "fits.json")


def load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True)
    return done.stdout.strip()


def commit(repo: Path, message: str, push: bool = True) -> None:
    git(repo, "add", "-A")
    git(repo, *IDENTITY, "commit", "-q", "--no-verify", "-m", message)
    if push:
        git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")


def write_json(path: Path, content: Any) -> None:
    path.write_text(json.dumps(content, indent=2) + "\n")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open() as f:
        return list(csv.DictReader(f))


class Template(NamedTuple):
    base: Path
    train: list[dict[str, str]]
    validation: list[dict[str, str]]


@pytest.fixture(scope="module")
def template(tmp_path_factory: pytest.TempPathFactory) -> Template:
    """The made-up root, made once: a pushed repository holding the made-up rule, the real design,
    and the committed S0 (its fit, record, validation predictions and gate) on the made-up cases."""
    base = tmp_path_factory.mktemp("made-up")
    module = load("camber_fit_thin_template", STUDY / "fit_thin.py")
    fit = module.surrogates_fit()
    train, validation = fit.read()  # bounded: no row after the validation cases is parsed
    train = train[:TRAIN]
    validation = [dict(row) for row in validation[:VALIDATION]]
    fine = fit.labels(train, "fine")

    # The validation labels, beside S0-thin's own predictions: lift off by 0.002, 0.03 (fails) and
    # 0.004; drag by 1%, 0.5% and 10% (fails).
    x, scale = module.scaled(train)
    with threadpool_limits(limits=fit.THREADS):  # as the commands fit and predict
        record, _, _ = fit.fit_s0(x, fine)
        mean, _ = fit.predict_s0(record, x, fine, scale(thin_airfoil.inputs(validation)))
    for k, row in enumerate(validation):
        row["Cl_fine"] = repr(float(mean[k, 0]) + (0.002, -0.03, 0.004)[k])
        row["Cd_fine"] = repr(float(mean[k, 1]) * (1.0 + (0.01, -0.005, 0.1)[k]))
        row["Cm_fine"] = repr(float(mean[k, 2]) + 0.001)
        row["flagged"] = ("False", "True", "False")[k]

    repo = base / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    # The committed S0, as fit.py fits it, on the made-up cases.
    surrogates = repo / "studies" / "surrogates"
    (surrogates / "fits").mkdir(parents=True)
    raw = scalar.inputs(train)
    committed_scale = scalar.Scaling.of(raw)
    x0 = committed_scale(raw)
    x0_validation = committed_scale(scalar.inputs(validation))
    with threadpool_limits(limits=fit.THREADS):  # as fit.py fitted the real one, and predicted
        s0, _, _ = fit.fit_s0(x0, fine)
        mean0, sigma0 = fit.predict_s0(s0, x0, fine, x0_validation)
    s0_file = surrogates / "fits" / f"s0-fine-{TRAIN:03d}.json"
    write_json(s0_file, s0)
    entry = {"surrogate": "S0", "labels": "fine", "cases": TRAIN, "file": "fits/s0-fine-012.json"}
    write_json(surrogates / "fits.json", {"fits": [entry | {"sha256": fit.sha256(s0_file)}]})
    d0 = scalar.distance(x0_validation, x0)
    with (surrogates / "validation.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        columns = [f"S0_{q}{part}" for q in scalar.QUANTITIES for part in ("", "_sigma")]
        writer.writerow(["name", "flagged", "d", *columns])
        for k, row in enumerate(validation):
            values = [fit.number(t[k, c]) for c in range(3) for t in (mean0, sigma0)]
            writer.writerow([row["name"], row["flagged"], fit.number(d0[k]), *values])
    made_up = {"gate": {"sigma_95": 0.001, "d_95": 0.3}}
    write_json(surrogates / "gate.json", {"S0": {"Cl": made_up, "Cd": made_up}})
    camber = repo / "studies" / "camber"
    camber.mkdir()
    (camber / "README.md").write_text(README)
    shutil.copy(STUDY / "design.csv", camber / "design.csv")
    commit(repo, "the made-up root")
    return Template(base, train, validation)


class Root:
    """A copy of the made-up root, with the commands pointed at it."""

    def __init__(self, template: Template, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        shutil.copytree(template.base, tmp_path / "made-up", symlinks=True)
        self.repo = tmp_path / "made-up" / "repo"
        self.here = self.repo / "studies" / "camber"
        self.surrogates = self.repo / "studies" / "surrogates"
        self.train, self.validation = template.train, template.validation
        self.predict = load("camber_predict_design", STUDY / "predict_design.py")
        self.fit_thin = self.predict.fit_thin()
        self.fit = self.fit_thin.surrogates_fit()
        self.design = self.fit_thin.design()

        def read() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
            return self.train, self.validation

        monkeypatch.setattr(self.fit, "read", read)
        for module in (self.fit_thin, self.predict):
            for name, value in (("REPO", self.repo), ("HERE", self.here)):
                monkeypatch.setattr(module, name, value)
        monkeypatch.setattr(self.predict, "SURROGATES", self.surrogates)
        monkeypatch.setattr(self.predict, "CASES", TRAIN)
        monkeypatch.setattr(self.design, "RULE", self.design.rule(README.encode()))

    def written(self) -> list[str]:
        kept = ("README.md", "design.csv")
        return sorted(p.name for p in self.here.iterdir() if p.name not in kept)


@pytest.fixture
def root(template: Template, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Root:
    return Root(template, tmp_path, monkeypatch)


def expected_fit(root: Root) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, Any]:
    """S0's recipe on S0-thin's inputs, worked out here from the made-up cases: its file's content,
    its validation means and spreads, each validation case's distance, and the scaling."""
    fit = root.fit
    raw = thin_airfoil.inputs(root.train)
    scale = scalar.Scaling.of(raw)
    x, fine = scale(raw), fit.labels(root.train, "fine")
    with threadpool_limits(limits=fit.THREADS):  # as the command runs
        record, _, _ = fit.fit_s0(x, fine)
        xv = scale(thin_airfoil.inputs(root.validation))
        mean, sigma = fit.predict_s0(record, x, fine, xv)
    return record, mean, sigma, scalar.distance(xv, x), scale


def test_s0_thin_is_s0_s_recipe_on_the_thin_inputs_with_its_gate_from_its_validation_predictions(
    root: Root,
):
    root.fit_thin.main([])
    record, mean, sigma, distance, scale = expected_fit(root)
    fit = root.fit
    path = root.here / "fits" / "s0-thin-fine-012.json"
    assert json.loads(path.read_text()) == record
    rows = read_csv(root.here / "validation.csv")
    assert [row["name"] for row in rows] == [row["name"] for row in root.validation]
    for k, row in enumerate(rows):
        assert row["flagged"] == root.validation[k]["flagged"]
        assert row["d"] == fit.number(distance[k])
        for c, q in enumerate(scalar.QUANTITIES):
            assert row[f"S0-thin_{q}"] == fit.number(mean[k, c])
            assert row[f"S0-thin_{q}_sigma"] == fit.number(sigma[k, c])
    validation_fine = fit.labels(root.validation, "fine")
    unflagged = np.array([row["flagged"] == "False" for row in root.validation])
    gates = json.loads((root.here / "gate.json").read_text())
    assert gates == {
        "S0-thin": {
            q: fit.gate_record(
                mean[:, c], sigma[:, c], validation_fine[:, c], distance, q, unflagged
            )
            for c, q in enumerate(("Cl", "Cd"))
        }
    }
    assert [gates["S0-thin"][q]["all"]["failing"] for q in ("Cl", "Cd")] == [1, 1]
    fits = json.loads((root.here / "fits.json").read_text())
    assert fits["code"] == {"commit": git(root.repo, "rev-parse", "HEAD"), "modified": False}
    assert fits["model"] == "S0-thin"
    assert fits["inputs"] == {
        "order": list(thin_airfoil.INPUTS),
        "low": [float(v) for v in scale.low],
        "high": [float(v) for v in scale.high],
    }
    assert fits["fit"]["file"] == "fits/s0-thin-fine-012.json"
    assert fits["fit"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert fits["s0"]["constructor"] == fit.S0_CONSTRUCTOR
    assert fits["outputs"] == {
        name: hashlib.sha256((root.here / name).read_bytes()).hexdigest()
        for name in ("validation.csv", "gate.json")
    }
    assert root.written() == sorted(OUTPUTS)


Change = Callable[[Root], None]


def not_pushed(root: Root) -> None:
    (root.repo / "notes.txt").write_text("a commit not pushed\n")
    commit(root.repo, "not pushed", push=False)


def a_tracked_file_modified(root: Root) -> None:
    (root.here / "README.md").write_text(README + "More.\n")


def code_left_out_of_git(root: Root) -> None:
    (root.repo / "studies" / "extra.py").write_text("x = 1\n")


def another_design(root: Root) -> None:
    text = (root.here / "design.csv").read_text()
    (root.here / "design.csv").write_text(text.replace("210xx-001,210xx,7", "210xx-001,210xx,8"))
    commit(root.repo, "another design")


def another_rule(root: Root) -> None:
    (root.here / "README.md").write_text(README.replace("The rule.", "Another rule."))
    commit(root.repo, "another rule")


def the_rule_left_out_of_git(root: Root) -> None:
    git(root.repo, "rm", "-q", "--cached", "studies/camber/README.md")
    git(root.repo, *IDENTITY, "commit", "-q", "--no-verify", "-m", "the rule left out")
    git(root.repo, "update-ref", "refs/remotes/origin/main", "HEAD")


REFUSALS: list[tuple[Change, str]] = [
    (not_pushed, "not pushed"),
    (a_tracked_file_modified, "differs from the commit"),
    (code_left_out_of_git, "is not committed"),
    (another_design, "not the draw from seed 7"),
    (another_rule, "rule is not the one committed"),
    (the_rule_left_out_of_git, "README.md is not committed"),
]


@pytest.mark.parametrize(("change", "refusal"), REFUSALS)
def test_s0_thin_is_fitted_only_from_a_pushed_commit_that_holds_the_rule_and_the_design(
    root: Root, change: Change, refusal: str
):
    change(root)
    with pytest.raises(SystemExit, match=refusal):
        root.fit_thin.main([])
    assert root.written() == []


def test_s0_thin_is_fitted_once_and_any_one_of_its_outputs_stops_a_second_fit(root: Root):
    root.fit_thin.main([])
    saved = root.repo.parent / "saved"
    saved.mkdir()
    for name in OUTPUTS:
        shutil.move(root.here / name, saved / name)
    for name in OUTPUTS:
        shutil.move(saved / name, root.here / name)
        refusal = (
            "S0-thin's fit is in place, and it is not fitted again"
            if name == "fits.json"
            else re.escape(f"holds {name} without fits.json: a fit counts only once its record is")
        )
        with pytest.raises(SystemExit, match=refusal):
            root.fit_thin.main([])
        shutil.move(root.here / name, saved / name)


def test_a_fit_stopped_before_it_removed_its_staging_folder_stands(
    root: Root, monkeypatch: pytest.MonkeyPatch
):
    rmdir = Path.rmdir

    def stopped(self: Path) -> None:
        if self.name.startswith(".fit-thin-"):
            raise KeyboardInterrupt
        rmdir(self)

    monkeypatch.setattr(Path, "rmdir", stopped)
    with pytest.raises(KeyboardInterrupt):
        root.fit_thin.main([])
    monkeypatch.setattr(Path, "rmdir", rmdir)
    [left] = [p for p in root.here.iterdir() if p.name.startswith(".fit-thin-")]
    assert list(left.iterdir()) == [] and root.written() == sorted([left.name, *OUTPUTS])
    expected = (
        "(its fits.json is there) and was stopped before it removed the folder: the fit stands;"
        f" remove {left.name}, and do not fit S0-thin again"
    )
    with pytest.raises(SystemExit, match=re.escape(expected)):
        root.fit_thin.main([])
    left.rmdir()
    with pytest.raises(SystemExit, match="S0-thin's fit is in place, and it is not fitted again"):
        root.fit_thin.main([])
    root.predict.main([])  # from the fit that stands
    assert root.written() == sorted([*OUTPUTS, *PREDICTIONS])


def test_a_staging_folder_left_by_a_stopped_run_stops_the_next(root: Root):
    (root.here / ".fit-thin-left").mkdir()
    with pytest.raises(SystemExit, match="left by a run that was stopped"):
        root.fit_thin.main([])
    assert root.written() == [".fit-thin-left"]


def test_a_run_that_fails_writes_nothing(root: Root, monkeypatch: pytest.MonkeyPatch):
    def fail(*args: Any) -> Any:
        raise RuntimeError("made up")

    monkeypatch.setattr(root.fit, "gate_record", fail)
    with pytest.raises(RuntimeError, match="made up"):
        root.fit_thin.main([])
    assert root.written() == []


@pytest.mark.parametrize("which", ["mean", "spread"])
def test_s0_thin_read_back_from_its_file_must_predict_as_the_fit_did(
    root: Root, monkeypatch: pytest.MonkeyPatch, which: str
):
    predict = root.fit.predict_s0

    def off(*args: Any) -> tuple[np.ndarray, np.ndarray]:
        mean, sigma = predict(*args)
        if which == "mean":
            return mean * (1.0 + 1e-8), sigma
        return mean, sigma * (1.0 + 1e-8)

    monkeypatch.setattr(root.fit, "predict_s0", off)
    with pytest.raises(RuntimeError, match="read back from its file"):
        root.fit_thin.main([])
    assert root.written() == []


# The predictions of the design (predict_design.py).

#: The design's cases, and what the predictions write.
DESIGN_CASES = 32
PREDICTIONS = ("predictions.csv", "predictions.json")
LINES = ("210", "220", "240", "250")


def columns(model: str) -> list[str]:
    """A model's columns in predictions.csv: each quantity and its spread, then d."""
    values = [f"{model}_{q}{part}" for q in scalar.QUANTITIES for part in ("", "_sigma")]
    return [*values, f"{model}_d"]


def table_of(mean: np.ndarray, sigma: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """Predictions laid out as a model's columns: each quantity and its spread, then d."""
    parts = [t[:, c] for c in range(len(scalar.QUANTITIES)) for t in (mean, sigma)]
    return np.column_stack([*parts, distance])


def dense_peak(line: str) -> tuple[float, float]:
    """A line's peak, its height and position: the highest of 200,001 stations, refined by the
    parabola through it and its neighbours."""
    x = np.linspace(0.0, 1.0, 200_001)
    height, _ = Naca5(0.12, line=line).camber(x)
    k = int(np.argmax(height))
    below, at, above = (float(v) for v in height[k - 1 : k + 2])
    step = float(x[1] - x[0])
    shift = 0.5 * step * (below - above) / (below - 2.0 * at + above)
    position = float(x[k]) + shift
    [peak], _ = Naca5(0.12, line=line).camber(np.array([position]))
    return float(peak), position


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def staging(root: Root) -> list[Path]:
    return sorted(root.here.glob(".predict-design-*"))


def test_both_models_predict_the_design_once_each_after_their_validation_predictions_match(
    root: Root, monkeypatch: pytest.MonkeyPatch
):
    root.fit_thin.main([])
    fit, predict = root.fit, root.fit.predict_s0
    calls: list[int] = []

    def counted(*args: Any) -> tuple[np.ndarray, np.ndarray]:
        calls.append(len(args[3]))
        if len(args[3]) == DESIGN_CASES:  # the design: only once the mark is on the disk
            assert [(path / root.predict.STARTED).exists() for path in staging(root)] == [True]
        return predict(*args)

    monkeypatch.setattr(fit, "predict_s0", counted)
    root.predict.main([])
    assert calls == [VALIDATION, VALIDATION, DESIGN_CASES, DESIGN_CASES]
    assert root.written() == sorted([*OUTPUTS, *PREDICTIONS])

    design = read_csv(root.here / "design.csv")
    found = read_csv(root.here / "predictions.csv")
    assert list(found[0]) == ["name", *columns("S0"), *columns("S0-thin")]
    assert [row["name"] for row in found] == [row["name"] for row in design]
    fine = fit.labels(root.train, "fine")

    # S0 as committed, from its file, each line given its own peak, found here by a search.
    s0 = json.loads((root.surrogates / "fits" / "s0-fine-012.json").read_text())
    raw = scalar.inputs(root.train)
    scale = scalar.Scaling.of(raw)
    peaks = {line: dense_peak(line) for line in LINES}
    own = [
        row | dict(zip(("m", "p"), map(repr, peaks[row["family"][:3]]), strict=True))
        for row in design
    ]
    x_new = scale(scalar.inputs(own))
    mean, sigma = predict(s0, scale(raw), fine, x_new)
    expected = table_of(mean, sigma, scalar.distance(x_new, scale(raw)))
    written = np.array([[float(row[c]) for c in columns("S0")] for row in found])
    np.testing.assert_allclose(written, expected, rtol=1e-6, atol=0.0)
    # The test can tell: given the 230's peak, as scalar.inputs gives it, S0 predicts otherwise.
    x_230 = scale(scalar.inputs(design))
    mean_230, sigma_230 = predict(s0, scale(raw), fine, x_230)
    leaked = table_of(mean_230, sigma_230, scalar.distance(x_230, scale(raw)))
    assert not np.allclose(leaked, expected, rtol=1e-3, atol=0.0)

    # S0-thin, from its file, on its own inputs: to the bit as written.
    thin = json.loads((root.here / "fits" / "s0-thin-fine-012.json").read_text())
    raw = thin_airfoil.inputs(root.train)
    scale = scalar.Scaling.of(raw)
    x_new = scale(thin_airfoil.inputs(design))
    with threadpool_limits(limits=fit.THREADS):  # as the command predicts
        mean, sigma = predict(thin, scale(raw), fine, x_new)
    expected = table_of(mean, sigma, scalar.distance(x_new, scale(raw)))
    for k, row in enumerate(found):
        assert [row[c] for c in columns("S0-thin")] == [fit.number(v) for v in expected[k]]

    record = json.loads((root.here / "predictions.json").read_text())
    assert record["code"] == {"commit": git(root.repo, "rev-parse", "HEAD"), "modified": False}
    assert record["rule"] == {
        "file": "studies/camber/README.md",
        "sha256": hashlib.sha256(README.split("\n## Files\n")[0].encode()).hexdigest(),
    }
    assert record["design"] == {
        "file": "studies/camber/design.csv",
        "sha256": sha(root.here / "design.csv"),
        "names": [row["name"] for row in design],
    }

    def named(path: Path) -> dict[str, str]:
        return {"file": path.relative_to(root.repo).as_posix(), "sha256": sha(path)}

    assert record["models"] == {
        "S0": {
            "fit": named(root.surrogates / "fits" / "s0-fine-012.json"),
            "record": named(root.surrogates / "fits.json"),
            "validation": named(root.surrogates / "validation.csv"),
            "gate": named(root.surrogates / "gate.json"),
        },
        "S0-thin": {
            "fit": named(root.here / "fits" / "s0-thin-fine-012.json"),
            "record": named(root.here / "fits.json"),
            "validation": named(root.here / "validation.csv"),
            "gate": named(root.here / "gate.json"),
        },
    }
    assert record["files"] == {"predictions.csv": sha(root.here / "predictions.csv")}
    assert record["not_finite"] == {}


def nudge(path: Path, column: str, k: int = 1) -> None:
    """The ``k``th row's ``column`` in a CSV file, moved to the next float up."""
    rows = read_csv(path)
    rows[k][column] = repr(float(np.nextafter(float(rows[k][column]), np.inf)))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def before_fit_and_commit(change: Callable[[Root], None]) -> Callable[[Root], None]:
    """A change to a committed file, committed and pushed before S0-thin is fitted."""

    def changed(root: Root) -> None:
        change(root)
        commit(root.repo, "changed")
        root.fit_thin.main([])

    return changed


def after_fit(change: Callable[[Root], None]) -> Callable[[Root], None]:
    """A change to what the fit wrote, after S0-thin is fitted."""

    def changed(root: Root) -> None:
        root.fit_thin.main([])
        change(root)

    return changed


def rewrite_json(path: Path, change: Callable[[dict[str, Any]], None]) -> None:
    content = json.loads(path.read_text())
    change(content)
    write_json(path, content)


def as_recorded(root: Root, name: str) -> None:
    """S0-thin's record made to name its file ``name`` as that file now is."""
    digest = sha(root.here / name)
    rewrite_json(root.here / "fits.json", lambda c: c["outputs"].__setitem__(name, digest))


def thin_validation_nudged(column: str, k: int) -> Change:
    def change(root: Root) -> None:
        nudge(root.here / "validation.csv", column, k)
        as_recorded(root, "validation.csv")

    return after_fit(change)


def thin_gate_rewritten(change: Callable[[dict[str, Any]], None], recorded: bool) -> Change:
    def rewrite(root: Root) -> None:
        rewrite_json(root.here / "gate.json", change)
        if recorded:
            as_recorded(root, "gate.json")

    return after_fit(rewrite)


def without_d95_on_drag(content: dict[str, Any]) -> None:
    del content["S0-thin"]["Cd"]["gate"]["d_95"]


def with_a_spread_not_finite(content: dict[str, Any]) -> None:
    content["S0-thin"]["Cl"]["gate"]["sigma_95"] = float("nan")


def with_a_spread_below_zero(content: dict[str, Any]) -> None:
    content["S0-thin"]["Cl"]["gate"]["sigma_95"] = -0.001


def with_a_whole_number(content: dict[str, Any]) -> None:
    content["S0-thin"]["Cd"]["gate"]["d_95"] = 1


UNLIKE: list[tuple[str, Change, str]] = [
    (
        "an S0 validation prediction",
        before_fit_and_commit(lambda root: nudge(root.surrogates / "validation.csv", "S0_Cl")),
        "1 validation predictions differ",
    ),
    (
        "an S0 validation spread",
        before_fit_and_commit(
            lambda root: nudge(root.surrogates / "validation.csv", "S0_Cd_sigma")
        ),
        "1 validation predictions differ",
    ),
    (
        "an S0 validation distance",
        before_fit_and_commit(lambda root: nudge(root.surrogates / "validation.csv", "d", 2)),
        "1 validation predictions differ",
    ),
    (
        "an S0-thin validation prediction",
        thin_validation_nudged("S0-thin_Cm", 0),
        "1 validation predictions differ",
    ),
    (
        "an S0-thin validation distance",
        thin_validation_nudged("d", 1),
        "1 validation predictions differ",
    ),
    (
        "S0-thin's validation file, not its record's",
        after_fit(lambda root: nudge(root.here / "validation.csv", "S0-thin_Cl")),
        "validation.csv: not the file S0-thin's record names",
    ),
    (
        "S0-thin's gate file, not its record's",
        thin_gate_rewritten(without_d95_on_drag, recorded=False),
        "gate.json: not the file S0-thin's record names",
    ),
    (
        "S0-thin's gate without a threshold",
        thin_gate_rewritten(without_d95_on_drag, recorded=True),
        "no gate of S0-thin",
    ),
    (
        "S0-thin's gate not finite",
        thin_gate_rewritten(with_a_spread_not_finite, recorded=True),
        "S0-thin's gate is not four finite thresholds",
    ),
    (
        "S0-thin's gate below zero",
        thin_gate_rewritten(with_a_spread_below_zero, recorded=True),
        "S0-thin's gate is not four finite thresholds",
    ),
    (
        "S0-thin's gate not a float",
        thin_gate_rewritten(with_a_whole_number, recorded=True),
        "S0-thin's gate is not four finite thresholds",
    ),
    (
        "S0's gate without its thresholds",
        before_fit_and_commit(
            lambda root: write_json(root.surrogates / "gate.json", {"S0": {"Cl": {"gate": None}}})
        ),
        "no gate of S0",
    ),
    (
        "S0's fit file",
        before_fit_and_commit(
            lambda root: rewrite_json(
                root.surrogates / "fits" / "s0-fine-012.json", lambda c: c.update(extra=1)
            )
        ),
        "s0-fine-012.json: not the file its record names",
    ),
    (
        "S0-thin's fit file",
        after_fit(
            lambda root: rewrite_json(
                root.here / "fits" / "s0-thin-fine-012.json", lambda c: c.update(extra=1)
            )
        ),
        "s0-thin-fine-012.json: not the file its record names",
    ),
    (
        "S0-thin's scaling",
        after_fit(
            lambda root: rewrite_json(
                root.here / "fits.json", lambda c: c["inputs"]["low"].__setitem__(0, -8.0)
            )
        ),
        "S0-thin's scaling is not its training cases' extremes",
    ),
]


@pytest.mark.parametrize(("what", "change", "refusal"), UNLIKE, ids=[u[0] for u in UNLIKE])
def test_no_case_of_the_design_is_predicted_unless_each_model_is_its_recorded_self(
    root: Root, monkeypatch: pytest.MonkeyPatch, what: str, change: Change, refusal: str
):
    change(root)
    predict, calls = root.fit.predict_s0, []

    def counted(*args: Any) -> tuple[np.ndarray, np.ndarray]:
        calls.append(len(args[3]))
        return predict(*args)

    monkeypatch.setattr(root.fit, "predict_s0", counted)
    with pytest.raises(SystemExit, match=refusal):
        root.predict.main([])
    assert DESIGN_CASES not in calls
    assert root.written() == sorted(OUTPUTS)


def not_fitted(root: Root) -> None:
    pass


def fitted_from_another_commit(root: Root) -> None:
    root.fit_thin.main([])
    (root.repo / "notes.txt").write_text("another commit\n")
    commit(root.repo, "another commit")


def fitted_then_not_pushed(root: Root) -> None:
    root.fit_thin.main([])
    (root.repo / "notes.txt").write_text("a commit not pushed\n")
    commit(root.repo, "not pushed", push=False)


def fitted_then_another_rule(root: Root) -> None:
    root.fit_thin.main([])
    another_rule(root)


STARTS: list[tuple[Change, str]] = [
    (not_fitted, "S0-thin is not fitted"),
    (fitted_from_another_commit, "fitted from another commit"),
    (fitted_then_not_pushed, "not pushed"),
    (fitted_then_another_rule, "rule is not the one committed"),
]


@pytest.mark.parametrize(("change", "refusal"), STARTS)
def test_the_design_is_predicted_only_from_the_pushed_commit_s0_thin_was_fitted_from(
    root: Root, change: Change, refusal: str
):
    change(root)
    with pytest.raises(SystemExit, match=refusal):
        root.predict.main([])
    assert not set(PREDICTIONS) & set(root.written()) and staging(root) == []


def test_the_design_is_predicted_once_and_either_output_stops_a_second_run(root: Root):
    root.fit_thin.main([])
    root.predict.main([])
    saved = root.repo.parent / "saved"
    saved.mkdir()
    for name in PREDICTIONS:
        shutil.move(root.here / name, saved / name)
    for name in PREDICTIONS:
        shutil.move(saved / name, root.here / name)
        with pytest.raises(SystemExit, match="the design is predicted once"):
            root.predict.main([])
        shutil.move(root.here / name, saved / name)


MARK = "design-predictions-started"
TABLE = "name\n210xx-001\n"
RECORD = json.dumps({"files": {"predictions.csv": hashlib.sha256(TABLE.encode()).hexdigest()}})
NAMES = "predictions.json names"
#: Where a table is not its record's: the staging folder may hold the only copy of it.
KEEP = (
    "keep .predict-design-left; the design is not predicted again, and what is done now is a"
    " change after the rule (README.md)"
)
#: (what the staging folder holds, what is beside the commands, what the refusal says)
LEFT: list[tuple[dict[str, str], dict[str, str], str]] = [
    ({}, {}, "stopped before the design's predictions began: remove it"),
    ({MARK: "x"}, {}, "no run predicts it again"),
    ({MARK: "x", "predictions.csv": TABLE}, {}, "no run predicts it again"),
    (
        {MARK: "x", "predictions.csv": TABLE, "predictions.json": RECORD},
        {},
        "move its predictions.csv and then its predictions.json beside this file, then remove",
    ),
    (
        {MARK: "x", "predictions.json": RECORD},
        {"predictions.csv": TABLE},
        "move its predictions.json beside this file, then remove",
    ),
    (
        {MARK: "x", "predictions.json": RECORD},
        {"predictions.csv": "another table\n"},
        re.escape(f"is not the file its predictions.json names: {KEEP}"),
    ),
    (
        {MARK: "x", "predictions.json": RECORD},
        {},
        re.escape(f"is not the file its {NAMES}: {KEEP}"),
    ),
    (
        {MARK: "x", "predictions.csv": "another table\n", "predictions.json": RECORD},
        {},
        re.escape(f"is not the file its predictions.json names: {KEEP}"),
    ),
    (
        {MARK: "x"},
        {"predictions.csv": TABLE, "predictions.json": RECORD},
        re.escape(
            "put its predictions in place and was stopped before it removed the folder"
            " (predictions.csv is the file predictions.json names)"
        ),
    ),
    (
        {MARK: "x"},
        {"predictions.csv": "another table\n", "predictions.json": RECORD},
        re.escape(f"predictions.csv is not beside this file as that record names it: {KEEP}"),
    ),
    (
        {MARK: "x", "predictions.csv": TABLE},
        {"predictions.json": RECORD},
        re.escape(f"predictions.csv is not beside this file as that record names it: {KEEP}"),
    ),
    (
        {MARK: "x"},
        {"predictions.json": RECORD},
        re.escape(f"predictions.csv is not beside this file as that record names it: {KEEP}"),
    ),
]


@pytest.mark.parametrize(("left_files", "placed", "refusal"), LEFT)
def test_a_staging_folder_left_by_a_stopped_run_stops_the_next_and_says_what_to_do(
    root: Root, left_files: dict[str, str], placed: dict[str, str], refusal: str
):
    root.fit_thin.main([])
    left = root.here / ".predict-design-left"
    left.mkdir()
    for folder, files in ((left, left_files), (root.here, placed)):
        for name, text in files.items():
            (folder / name).write_text(text)
    with pytest.raises(SystemExit, match=refusal):
        root.predict.main([])
    assert staging(root) == [left]
    assert {p.name: p.read_text() for p in left.iterdir()} == left_files
    assert {
        n: (root.here / n).read_text() for n in PREDICTIONS if (root.here / n).exists()
    } == placed


def test_a_run_stopped_between_its_two_moves_says_to_move_the_record_alone(
    root: Root, monkeypatch: pytest.MonkeyPatch
):
    root.fit_thin.main([])
    replace = os.replace

    def stopped(source: Any, target: Any) -> None:
        if Path(target) == root.here / "predictions.json":
            raise KeyboardInterrupt
        replace(source, target)

    monkeypatch.setattr(os, "replace", stopped)
    with pytest.raises(KeyboardInterrupt):
        root.predict.main([])
    monkeypatch.setattr(os, "replace", replace)
    [left] = staging(root)
    with pytest.raises(SystemExit, match="move its predictions.json beside this file, then remove"):
        root.predict.main([])
    shutil.move(left / "predictions.json", root.here / "predictions.json")
    shutil.rmtree(left)
    record = json.loads((root.here / "predictions.json").read_text())
    assert record["files"]["predictions.csv"] == sha(root.here / "predictions.csv")
    with pytest.raises(SystemExit, match="the design is predicted once"):
        root.predict.main([])


def test_a_run_stopped_before_it_removed_its_marker_says_its_predictions_are_in_place(
    root: Root, monkeypatch: pytest.MonkeyPatch
):
    root.fit_thin.main([])
    unlink = Path.unlink

    def stopped(self: Path, missing_ok: bool = False) -> None:
        if self.name == root.predict.STARTED:
            raise KeyboardInterrupt
        unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", stopped)
    with pytest.raises(KeyboardInterrupt):
        root.predict.main([])
    monkeypatch.setattr(Path, "unlink", unlink)
    [left] = staging(root)
    assert [p.name for p in left.iterdir()] == [root.predict.STARTED]
    expected = "(predictions.csv is the file predictions.json names): remove .predict-design-"
    with pytest.raises(SystemExit, match=re.escape(expected)):
        root.predict.main([])


def test_a_run_stopped_after_the_design_s_predictions_began_is_kept_and_none_runs_again(
    root: Root, monkeypatch: pytest.MonkeyPatch
):
    root.fit_thin.main([])
    predict = root.fit.predict_s0

    def stopped(*args: Any) -> tuple[np.ndarray, np.ndarray]:
        if len(args[3]) == DESIGN_CASES:
            raise KeyboardInterrupt
        return predict(*args)

    monkeypatch.setattr(root.fit, "predict_s0", stopped)
    with pytest.raises(KeyboardInterrupt):
        root.predict.main([])
    [left] = staging(root)
    assert [p.name for p in left.iterdir()] == [root.predict.STARTED]
    monkeypatch.setattr(root.fit, "predict_s0", predict)
    with pytest.raises(SystemExit, match="no run predicts it again"):
        root.predict.main([])
    assert not set(PREDICTIONS) & set(root.written())


def test_a_run_stopped_before_the_design_s_predictions_leaves_nothing_and_runs_again(
    root: Root, monkeypatch: pytest.MonkeyPatch
):
    root.fit_thin.main([])
    predict = root.fit.predict_s0

    def stopped(*args: Any) -> tuple[np.ndarray, np.ndarray]:
        raise KeyboardInterrupt

    monkeypatch.setattr(root.fit, "predict_s0", stopped)
    with pytest.raises(KeyboardInterrupt):
        root.predict.main([])
    assert staging(root) == [] and root.written() == sorted(OUTPUTS)
    monkeypatch.setattr(root.fit, "predict_s0", predict)
    root.predict.main([])
    assert root.written() == sorted([*OUTPUTS, *PREDICTIONS])


def test_the_record_is_put_in_place_last(root: Root, monkeypatch: pytest.MonkeyPatch):
    root.fit_thin.main([])
    moved: list[str] = []
    replace = os.replace

    def recorded(source: Any, target: Any) -> None:
        moved.append(Path(target).name)
        replace(source, target)

    monkeypatch.setattr(os, "replace", recorded)
    root.predict.main([])
    placed = [name for name in moved if Path(root.here / name).parent == root.here]
    assert moved[-2:] == list(PREDICTIONS)
    assert placed[-1] == "predictions.json"


def test_a_prediction_that_is_not_finite_is_named_in_the_record(
    root: Root, monkeypatch: pytest.MonkeyPatch
):
    root.fit_thin.main([])
    predict, design_calls = root.fit.predict_s0, []

    def one_not_finite(*args: Any) -> tuple[np.ndarray, np.ndarray]:
        mean, sigma = predict(*args)
        if len(args[3]) == DESIGN_CASES:
            design_calls.append(1)
            if len(design_calls) == 2:  # S0-thin's: one spread of the fourth case
                sigma = sigma.copy()
                sigma[3, 1] = np.nan
        return mean, sigma

    monkeypatch.setattr(root.fit, "predict_s0", one_not_finite)
    root.predict.main([])
    record = json.loads((root.here / "predictions.json").read_text())
    fourth = read_csv(root.here / "design.csv")[3]["name"]
    assert record["not_finite"] == {"S0-thin": [fourth]}
    assert read_csv(root.here / "predictions.csv")[3]["S0-thin_Cd_sigma"] == "nan"


def test_the_committed_s0_is_the_fine_fit_on_all_500_training_cases():
    """On the repository's own files, not a made-up root (whose S0 is fitted on 12 cases)."""
    module = load("camber_predict_design_cases", STUDY / "predict_design.py")
    with (ROOT / "studies" / "dataset" / "design.csv").open() as f:  # the design holds no label
        train = [row for row in csv.DictReader(f) if row["set"] == "train"]
    record = json.loads((ROOT / "studies" / "surrogates" / "fits.json").read_text())
    entry = module.committed_s0(record)
    assert module.CASES == len(train) == 500
    assert (entry["surrogate"], entry["labels"], entry["cases"]) == ("S0", "fine", 500)
    assert entry["file"] == "fits/s0-fine-500.json"
    with pytest.raises(SystemExit, match="names no single S0 fit on 500 cases"):
        module.committed_s0({"fits": [entry, entry]})


def test_the_design_and_the_rule_are_checked_again_on_the_bytes_the_run_uses(
    root: Root, monkeypatch: pytest.MonkeyPatch
):
    root.fit_thin.main([])
    code = root.fit_thin.ready()
    monkeypatch.setattr(root.fit_thin, "ready", lambda: code)  # as if changed after the checks
    text = (root.here / "design.csv").read_text()
    (root.here / "design.csv").write_text(text.replace("210xx-001,210xx,7", "210xx-001,210xx,8"))
    with pytest.raises(SystemExit, match="design.csv is not the draw from seed 7"):
        root.predict.main([])
    (root.here / "design.csv").write_text(text)
    (root.here / "README.md").write_text(README.replace("The rule.", "Another rule."))
    with pytest.raises(SystemExit, match="README.md's rule is not the one committed"):
        root.predict.main([])
    assert staging(root) == [] and not set(PREDICTIONS) & set(root.written())


def test_a_missing_gate_stops_the_run_before_any_case_of_the_design(root: Root):
    root.fit_thin.main([])
    (root.here / "gate.json").unlink()
    with pytest.raises(FileNotFoundError, match="gate.json"):
        root.predict.main([])
    assert staging(root) == [] and not set(PREDICTIONS) & set(root.written())


def test_both_commands_hold_the_blas_to_its_threads(root: Root, monkeypatch: pytest.MonkeyPatch):
    from threadpoolctl import threadpool_info

    seen: list[set[int]] = []
    fit_s0, predict_s0 = root.fit.fit_s0, root.fit.predict_s0

    def threads() -> set[int]:
        return {int(lib["num_threads"]) for lib in threadpool_info() if lib["user_api"] == "blas"}

    def fitting(*args: Any) -> Any:
        seen.append(threads())
        return fit_s0(*args)

    def predicting(*args: Any) -> Any:
        seen.append(threads())
        return predict_s0(*args)

    monkeypatch.setattr(root.fit, "fit_s0", fitting)
    monkeypatch.setattr(root.fit, "predict_s0", predicting)
    with threadpool_limits(limits=1):  # a count the commands must change, and then put back
        root.fit_thin.main([])
        root.predict.main([])
        after = threads()
    assert seen == [{root.fit.THREADS}] * 6  # the fit and its read-back; 2 validation, 2 design
    assert after == {1}


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc/self/fd")
def test_each_step_is_on_the_disk_before_the_next(root: Root, monkeypatch: pytest.MonkeyPatch):
    root.fit_thin.main([])
    events: list[tuple[str, str]] = []
    fsync, replace, unlink, predict = os.fsync, os.replace, Path.unlink, root.fit.predict_s0
    rmdir = Path.rmdir

    def synced(descriptor: int) -> None:
        events.append(("fsync", os.readlink(f"/proc/self/fd/{descriptor}")))
        fsync(descriptor)

    def replaced(source: Any, target: Any) -> None:
        events.append(("replace", str(Path(target).resolve())))
        replace(source, target)

    def unlinked(self: Path, missing_ok: bool = False) -> None:
        events.append(("unlink", str(self.resolve())))
        unlink(self, missing_ok=missing_ok)

    def predicted(*args: Any) -> tuple[np.ndarray, np.ndarray]:
        events.append(("predict", str(len(args[3]))))
        return predict(*args)

    def removed(self: Path) -> None:
        events.append(("rmdir", str(self.resolve())))
        rmdir(self)

    monkeypatch.setattr(Path, "rmdir", removed)
    monkeypatch.setattr(os, "fsync", synced)
    monkeypatch.setattr(os, "replace", replaced)
    monkeypatch.setattr(Path, "unlink", unlinked)
    monkeypatch.setattr(root.fit, "predict_s0", predicted)
    root.predict.main([])
    here = root.here.resolve()
    [marker] = [Path(t) for kind, t in events if kind == "replace" and t.endswith(MARK)]
    folder = marker.parent

    def at(kind: str, path: Path | str) -> int:
        return events.index((kind, str(path)))

    first = events.index(("predict", str(DESIGN_CASES)))
    assert at("fsync", f"{marker}.part") < at("replace", marker) < at("fsync", folder) < first
    assert ("fsync", str(here)) in events[at("replace", marker) : first]
    table, record = (folder / f"{name}.part" for name in PREDICTIONS)
    assert first < at("fsync", table) < at("fsync", record)
    moved = at("replace", here / "predictions.json")
    assert at("replace", here / "predictions.csv") < moved
    assert ("fsync", str(here)) in events[moved : at("unlink", marker)]
    assert at("unlink", marker) < at("rmdir", folder) < len(events) - 1
    assert ("fsync", str(here)) in events[at("rmdir", folder) :]


def test_the_committed_s0_s_gate_holds_its_four_thresholds():
    """On the repository's own gate, not a made-up root's."""
    module = load("camber_predict_design_gate", STUDY / "predict_design.py")
    path = ROOT / "studies" / "surrogates" / "gate.json"
    module.checked_gate(module.Read("studies/surrogates/gate.json", path.read_bytes()), "S0")


def test_both_commands_check_their_start_within_the_folder_s_hold(
    root: Root, monkeypatch: pytest.MonkeyPatch
):
    events: list[str] = []
    ready = root.fit_thin.ready

    @contextlib.contextmanager
    def held(folder: Path) -> Generator[None]:
        events.append(f"hold {folder.relative_to(root.repo).as_posix()}")
        with exclusive(folder):
            yield
        events.append("release")

    def checked() -> dict[str, Any]:
        events.append("ready")
        return ready()

    for module in (root.fit_thin, root.predict):
        monkeypatch.setattr(module, "exclusive", held)
    monkeypatch.setattr(root.fit_thin, "ready", checked)
    root.fit_thin.main([])
    root.predict.main([])
    assert events == ["hold studies/camber", "ready", "release"] * 2


#: What the process opens while a test counts it: the audit hook ``opened`` adds to the last list.
OPENED: list[list[Path]] = []


def opened(event: str, args: tuple[Any, ...]) -> None:
    if event == "open" and OPENED and (isinstance(args[0], str) or hasattr(args[0], "__fspath__")):
        OPENED[-1].append(Path(os.fsdecode(args[0])).resolve())


@pytest.fixture(scope="module")
def counting() -> list[list[Path]]:
    sys.addaudithook(opened)  # a hook stays for the process; this one does nothing but count
    return OPENED


def test_the_prediction_run_reads_each_file_it_depends_on_once(
    root: Root, monkeypatch: pytest.MonkeyPatch, counting: list[list[Path]]
):
    """Checked, parsed and named in the record from the same bytes (the start's own checks of the
    design and the rule read them apart, before the run)."""
    root.fit_thin.main([])
    code = root.fit_thin.ready()
    monkeypatch.setattr(root.fit_thin, "ready", lambda: code)
    counting.append([])
    try:
        root.predict.main([])
    finally:
        found = counting.pop()
    names = ("fits.json", "validation.csv", "gate.json")
    files = [root.here / name for name in ("design.csv", "README.md", *names)]
    files += [root.surrogates / name for name in names]
    files += [
        root.here / "fits" / "s0-thin-fine-012.json",
        root.surrogates / "fits" / "s0-fine-012.json",
    ]
    read = {path.relative_to(root.repo).as_posix(): found.count(path.resolve()) for path in files}
    assert read == dict.fromkeys(read, 1)


def test_a_failure_reading_the_environment_comes_before_any_case_of_the_design(
    root: Root, monkeypatch: pytest.MonkeyPatch
):
    root.fit_thin.main([])
    calls: list[int] = []
    predict = root.fit.predict_s0

    def counted(*args: Any) -> tuple[np.ndarray, np.ndarray]:
        calls.append(len(args[3]))
        return predict(*args)

    def unknown() -> str:
        raise RuntimeError("no CPU model")

    monkeypatch.setattr(root.fit, "predict_s0", counted)
    monkeypatch.setattr(root.predict, "cpu_model", unknown)
    with pytest.raises(RuntimeError, match="no CPU model"):
        root.predict.main([])
    assert calls == [VALIDATION, VALIDATION]
    assert staging(root) == [] and not set(PREDICTIONS) & set(root.written())
