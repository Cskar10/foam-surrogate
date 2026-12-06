"""The search script (``studies/surrogates/search.py``): its S0, rebuilt from its committed file,
predicts each validation case, one at a time, as the fit predicted them in one batch
(``validation.csv``); its S2, a made-up one of five tiny members here, predicts a design from the
grid the dataset's generator builds for it, as it predicts a case; and it searches only with
prereg.md's SciPy, after the freeze, from its pushed commit. It needs the [ml] extra, which CI
does not install, so CI skips it."""

# torch annotates its own functions only in part.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import csv
import dataclasses
import hashlib
import importlib.util
import json
import math
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("sklearn")
torch = pytest.importorskip("torch")
pytest.importorskip("physicsnemo")
threadpool_limits = pytest.importorskip("threadpoolctl").threadpool_limits

from foam_surrogate import polymesh, s2, s2ensemble, s2train, scalar, search  # noqa: E402
from foam_surrogate.cgrid import LEVELS  # noqa: E402
from foam_surrogate.scalar import Gate  # noqa: E402

STUDY = Path(__file__).resolve().parent.parent / "studies" / "surrogates"
TINY = {"n_layers": 2, "n_hidden": 16, "n_head": 2, "slice_num": 4, "mlp_ratio": 2}


def script() -> ModuleType:
    if str(STUDY) not in sys.path:
        sys.path.insert(0, str(STUDY))  # search.py imports fit.py beside it
    spec = importlib.util.spec_from_file_location("surrogates_search", STUDY / "search.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def made_up_s2(folder: Path) -> Path:
    """A made-up S2 in ``folder``: five tiny members, each with its own initial weights, under
    ``members/``, and the record that names them as ``fits-S2.json`` does (each member's file and
    SHA-256, the recipe's box and precision, their size, a scaling), which it returns."""
    entries: list[dict[str, object]] = []
    for m in range(s2.MEMBERS):
        torch.manual_seed(m)
        path = folder / "members" / f"member-{m}" / s2train.MEMBER
        path.parent.mkdir(parents=True)
        torch.save({"size": TINY, "state": s2train.transolver(TINY).state_dict()}, path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        entries.append({"member": m, "file": f"member-{m}/{s2train.MEMBER}", "sha256": digest})
    spread = s2.Scalings(
        inputs=s2.Standard(
            np.array([0.6, 0.0, 0.2, 0.98, 0.07, 6.5, 0.0, 0.0, 0.003]),
            np.array([1.4, 0.8, 0.4, 0.03, 0.08, 0.14, 0.05, 0.05, 0.05]),
        ),
        cells=s2.Standard(np.array([0.9, 0.02, 0.05, 1e-4]), np.array([0.3, 0.1, 0.4, 2e-4])),
        faces=s2.Standard(np.array([-0.2, 0.003, 0.0]), np.array([0.6, 0.003, 0.001])),
    )
    recipe = {"box": "airfrans", "cells": 300, "epochs": 2, "lr": 0.001, "precision": "bf16"}
    record = {"members": entries, "recipe": recipe, "size": TINY, "scaling": spread.to_json()}
    path = folder / "fits-S2.json"
    path.write_text(json.dumps(record))
    return path


def s2fit_script() -> ModuleType:
    """S2's training script, for its cases' path: a case's grid from its manifest row."""
    spec = importlib.util.spec_from_file_location("surrogates_s2fit", STUDY / "s2fit.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_s0_rebuilt_for_the_search_predicts_the_validation_cases_as_its_fit_did():
    module = script()
    # On the fit's threads, as the search runs: how a product is split among threads moves its
    # last bits (prereg.md, 1 December 2026).
    with threadpool_limits(limits=module.fit.THREADS):
        s0 = module.S0Search()
        _, validation = module.fit.read()
        raw = scalar.inputs(validation)
        with (STUDY / "validation.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert [row["name"] for row in rows] == [row["name"] for row in validation]
        for k, row in enumerate(rows):
            found = s0.at(raw[k])
            # One case at a time moves S0's values in the last bits too.
            assert found.cl == pytest.approx(float(row["S0_Cl"]), abs=1e-9)
            assert found.cd == pytest.approx(float(row["S0_Cd"]), abs=1e-9)
            assert found.cl_sigma == pytest.approx(float(row["S0_Cl_sigma"]), rel=1e-5)
            assert found.cd_sigma == pytest.approx(float(row["S0_Cd_sigma"]), rel=1e-5)
            assert found.distance == pytest.approx(float(row["d"]), rel=1e-12)


def test_s0_in_the_search_is_given_the_design_at_the_search_s_reynolds_number(
    monkeypatch: pytest.MonkeyPatch,
):
    module = script()
    s0 = module.S0Search()
    given: list[np.ndarray] = []

    def at(inputs: np.ndarray) -> search.Prediction:
        given.append(inputs)
        return search.Prediction(0.5, 0.01, 0.0, 0.0, 0.0)

    monkeypatch.setattr(s0, "at", at)
    s0(np.array([0.02, 0.4, 0.15, 3.0]))
    assert [list(found) for found in given] == [[0.02, 0.4, 0.15, 3.0, 6.477121254719663]]


def test_s2_predicts_a_design_from_its_grid_as_it_predicts_a_case_of_its_section_and_angle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    module, cases = script(), s2fit_script()
    # S2's grid is the fine level's, which the cases' path builds too; a coarser one here, for
    # time.
    assert module.MULTIPLIER == cases.MULTIPLIER == LEVELS["fine"]
    monkeypatch.setattr(module, "MULTIPLIER", 1)
    monkeypatch.setattr(cases, "MULTIPLIER", 1)
    fits = made_up_s2(tmp_path)
    record = json.loads(fits.read_text())
    device = torch.device("cpu")
    s2_search = module.S2Search(fits, tmp_path / "members", device)
    # On the very device it is given (a device made anew is another object), and on none by
    # default: there is none.
    assert s2_search.s2.device is device
    load: Any = s2ensemble.load
    for missing in (
        lambda: module.S2Search(fits, tmp_path / "members"),
        lambda: load(tmp_path / "members", record),
    ):
        with pytest.raises(TypeError, match="device"):
            missing()
    train, _ = module.fit.read()
    raw = scalar.inputs(train)
    low, high = raw.min(axis=0), raw.max(axis=0)
    built: list[object] = []
    build = polymesh.build

    def counted(grid: Any) -> Any:
        built.append(grid)
        return build(grid)

    for design in ((0.04, 0.4, 0.15, 5.0), (0.0, 0.3, 0.12, -2.5)):
        with monkeypatch.context() as patched:
            patched.setattr(polymesh, "build", counted)
            found = s2_search(np.array(design))
        assert len(built) == 1  # its mesh built once, as for a case
        built.clear()
        # The same design as a case: its manifest row at the search's Reynolds number, its grid
        # built and its points given to each member as when the members were validated.
        m, p, t, alpha = design
        row = {"name": "made-up", "set": "validation", "seed": "2", "family": "4-digit"}
        row |= {"m": str(m), "p": str(p), "t": str(t), "alpha_deg": str(alpha)}
        row |= {"reynolds": "3000000.0"}
        points = s2.points(cases.grid_of(row), alpha, 3.0e6, s2.BOXES["airfrans"])
        scaling = s2.Scalings.from_json(record["scaling"])
        values: list[tuple[float, float]] = []
        for entry in record["members"]:
            net = s2train.load(tmp_path / "members" / entry["file"], TINY)
            x = s2train.given(points, scaling)
            faces = s2train.predict(net, x, points.n_cells, scaling, "bf16").faces
            values.append(s2train.lift_drag(points.area, alpha, faces))
        assert len(set(values)) == s2.MEMBERS  # five members that differ
        cl, cd = np.array(values).T
        assert (found.cl, found.cd) == (cl.mean(), cd.mean())
        assert (found.cl_sigma, found.cd_sigma) == (np.std(cl, ddof=1), np.std(cd, ddof=1))
        # The design's distance d to the training set, question 3's: the mean distance from its
        # five inputs to the five nearest training cases', each input scaled to [0, 1] by its
        # training range.
        x = (np.array([m, p, t, alpha, math.log10(3.0e6)]) - low) / (high - low)
        nearest = np.sort(np.linalg.norm((raw - low) / (high - low) - x, axis=1))[:5]
        assert found.distance == pytest.approx(float(nearest.mean()), rel=1e-12)


def test_s2_s_members_are_read_onto_the_device_named_and_an_ensemble_of_nets_elsewhere_refused(
    tmp_path: Path,
):
    record = json.loads(made_up_s2(tmp_path).read_text())
    # PyTorch's meta device holds no values: a device other than the CPU, without a GPU.
    meta = torch.device("meta")
    found = s2ensemble.load(tmp_path / "members", record, meta)
    assert found.device is meta
    assert {p.device for net in found.nets for p in net.parameters()} == {meta}
    # Its members on another device than it names are refused: S2 would predict there, and its
    # runs record the device it names.
    on_cpu = s2ensemble.load(tmp_path / "members", record, torch.device("cpu"))
    with pytest.raises(ValueError, match="member 0's parameters are on cpu, not meta"):
        dataclasses.replace(on_cpu, device=meta)
    with pytest.raises(ValueError, match="member 1's parameters are on cpu, not meta"):
        dataclasses.replace(found, nets=(found.nets[0], *on_cpu.nets[1:]))


def test_a_member_whose_lift_or_drag_is_not_finite_gives_s2_neither_and_the_design_f_inf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    module = script()
    monkeypatch.setattr(module, "MULTIPLIER", 1)
    s2_search = module.S2Search(made_up_s2(tmp_path), tmp_path / "members", torch.device("cpu"))
    design = np.array([0.04, 0.4, 0.15, 5.0])
    unspoilt = s2_search(design)
    assert math.isfinite(unspoilt.cl) and math.isfinite(unspoilt.cd)
    predict, lift_drag = s2train.predict, s2train.lift_drag

    def spoiling(value: float) -> Callable[..., s2train.Prediction]:
        """S2's members' predictions, the third member's with one face's pressure ``value``."""
        members: list[object] = []

        def spoilt(*args: Any, **kwargs: Any) -> s2train.Prediction:
            found = predict(*args, **kwargs)
            members.append(found)
            if len(members) != 3:
                return found
            faces = found.faces.copy()
            faces[7, 0] = value
            return dataclasses.replace(found, faces=faces)

        return spoilt

    def overflowing(given: tuple[float, float]) -> Callable[..., tuple[float, float]]:
        """S2's members' Cl and Cd from their faces, the second member's ``given``."""
        members: list[object] = []

        def integrated(*args: Any) -> tuple[float, float]:
            members.append(args)
            return given if len(members) == 2 else lift_drag(*args)

        return integrated

    # As a validation case's (s2fit.py): a member whose prediction at the faces is not finite,
    # or whose Cl or Cd from them is not, gives no Cl or Cd, and S2's mean has none.
    for name, spoilt in (
        ("predict", spoiling(math.nan)),
        ("predict", spoiling(math.inf)),
        ("lift_drag", overflowing((math.inf, 0.01))),
        ("lift_drag", overflowing((0.5, math.nan))),
    ):
        with monkeypatch.context() as patched:
            patched.setattr(s2train, name, spoilt)
            found = s2_search(design)
        assert math.isnan(found.cl) and math.isnan(found.cd)
        assert search.objective(found) == math.inf  # its drag not finite: f is +inf


def test_s2_reads_each_member_from_the_bytes_whose_sha256_it_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    module = script()
    monkeypatch.setattr(module, "MULTIPLIER", 1)
    fits = made_up_s2(tmp_path)
    design = np.array([0.04, 0.4, 0.15, 5.0])
    expected = module.S2Search(fits, tmp_path / "members", torch.device("cpu"))(design)
    # Each member's file replaced as soon as its bytes are read: a second read would find another.
    read = Path.read_bytes

    def replaced(path: Path) -> bytes:
        found = read(path)
        if path.name == s2train.MEMBER:
            path.write_bytes(b"another file")
        return found

    monkeypatch.setattr(Path, "read_bytes", replaced)
    assert module.S2Search(fits, tmp_path / "members", torch.device("cpu"))(design) == expected


def test_s2_reads_only_the_members_its_record_names(tmp_path: Path):
    module = script()
    fits = made_up_s2(tmp_path)
    path = tmp_path / "members" / "member-2" / s2train.MEMBER
    path.write_bytes(path.read_bytes() + b"\0")
    with pytest.raises(ValueError, match="member-2/member.pt: not the file its record names"):
        module.S2Search(fits, tmp_path / "members", torch.device("cpu"))
    record = json.loads(fits.read_text())
    fits.write_text(json.dumps(record | {"members": record["members"][:4]}))
    with pytest.raises(ValueError, match="members 0 to 4"):
        module.S2Search(fits, tmp_path / "members", torch.device("cpu"))


def test_a_design_whose_grid_cannot_be_built_is_not_predicted_and_its_f_is_infinite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    module = script()
    monkeypatch.setattr(module, "MULTIPLIER", 1)
    s2_search = module.S2Search(made_up_s2(tmp_path), tmp_path / "members", torch.device("cpu"))
    design = np.array([0.04, 0.4, 0.15, 5.0])
    real = module.generate

    def folding(*args: object, **kwargs: object) -> object:
        raise ValueError("the grid folds: 3 cells are inverted or not convex")

    monkeypatch.setattr(module, "generate", folding)
    with pytest.raises(search.Unbuildable, match="grid folds"):
        s2_search(design)
    monkeypatch.setattr(module, "generate", real)
    monkeypatch.setattr(module.polymesh, "build", folding)
    with pytest.raises(search.Unbuildable, match="grid folds"):
        s2_search(design)
    # Once its grid is built, a design is predicted: a refusal after that is no grid's.
    monkeypatch.undo()
    monkeypatch.setattr(module, "MULTIPLIER", 1)

    def no_box(*args: object, **kwargs: object) -> object:
        raise ValueError("no cell centre in the box")

    monkeypatch.setattr(module.s2, "points", no_box)
    with pytest.raises(ValueError, match="no cell centre") as raised:
        s2_search(design)
    assert not isinstance(raised.value, search.Unbuildable)
    # Nor is an error of the generator's other than its refusal of the grid.
    monkeypatch.undo()
    monkeypatch.setattr(module, "MULTIPLIER", 1)

    def broken(*args: object, **kwargs: object) -> object:
        raise RuntimeError("not the grid's refusal")

    monkeypatch.setattr(module, "generate", broken)
    with pytest.raises(RuntimeError, match="not the grid's refusal"):
        s2_search(design)
    # And an error of the points' other than a refusal is theirs, whether the mesh builds or not.
    monkeypatch.undo()
    monkeypatch.setattr(module, "MULTIPLIER", 1)
    monkeypatch.setattr(module.s2, "points", broken)
    monkeypatch.setattr(module.polymesh, "build", folding)
    with pytest.raises(RuntimeError, match="not the grid's refusal"):
        s2_search(design)


def test_s2_s_runs_record_the_device_they_are_given_with_none_by_default():
    module = script()
    assert module.environment("S2", torch.device("cpu"))["device"] == "cpu"
    with pytest.raises(ValueError, match="S2's runs record the device its members are on"):
        module.environment("S2", None)
    assert "device" not in module.environment("S0", None)


def test_the_searches_run_only_with_the_scipy_prereg_names():
    module = script()
    module.same_scipy("1.18.1")
    module.same_scipy("1.18.0rc2")
    for other in ("1.17.1", "1.1.8", "1.180.0", "2.18.0"):
        with pytest.raises(SystemExit, match="SciPy 1.18"):
            module.same_scipy(other)


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def repository(path: Path, module: ModuleType, leave_out: str = "") -> Path:
    """A made-up repository whose one commit holds the freeze's files but ``leave_out``, pushed."""
    path.mkdir()
    git(path, "init", "-q", "-b", "main")
    for name in module.FROZEN:
        if name != leave_out:
            (path / name).parent.mkdir(parents=True, exist_ok=True)
            (path / name).write_text(f"{name}\n")
    git(path, "add", "-A")
    identity = ("-c", "user.name=test", "-c", "user.email=test@example.com")
    git(path, *identity, "-c", "commit.gpgsign=false", "commit", "-q", "--no-verify", "-m", "x")
    git(path, "update-ref", "refs/remotes/origin/main", "HEAD")
    return path


def test_the_freeze_holds_the_searches_code_s2_s_adapter_and_each_searched_fit_and_gate():
    assert script().FROZEN == (
        "src/foam_surrogate/guard.py",
        "src/foam_surrogate/judge.py",
        "src/foam_surrogate/s2ensemble.py",
        "src/foam_surrogate/search.py",
        "studies/surrogates/judge.py",
        "studies/surrogates/search.py",
        "studies/surrogates/fits.json",
        "studies/surrogates/fits/s0-fine-500.json",
        "studies/surrogates/gate.json",
        "studies/surrogates/fits-S2.json",
        "studies/surrogates/gate-S2.json",
    )


def test_each_surrogate_s_gate_is_its_own_from_its_gate_file():
    module = script()
    for surrogate, name in (("S0", "gate.json"), ("S2", "gate-S2.json")):
        path = STUDY / name
        if not path.exists():
            continue  # S2's gate comes with its fit
        written = json.loads(path.read_text())[surrogate]
        found = module.gates(surrogate)
        assert list(found) == ["Cl", "Cd"]
        for quantity, gate in found.items():
            thresholds = written[quantity]["gate"]
            if thresholds is None:
                assert gate is None  # no gate on that quantity
            else:
                assert gate == Gate(sigma=thresholds["sigma_95"], distance=thresholds["d_95"])


def test_a_gate_file_s_thresholds_are_read_as_the_numbers_read_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    module = script()
    here = tmp_path / "studies" / "surrogates"
    here.mkdir(parents=True)
    monkeypatch.setattr(module, "REPO", tmp_path)
    lift: dict[str, object] = {"gate": {"sigma_95": 0.003, "d_95": 0}}
    (here / "gate-S2.json").write_text(json.dumps({"S2": {"Cl": lift, "Cd": {"gate": None}}}))
    assert module.gates("S2") == {"Cl": Gate(0.003, 0.0), "Cd": None}
    for thresholds in ({"sigma_95": -0.1, "d_95": 0.0}, {"sigma_95": 0.003, "d_95": math.nan}):
        drag = {"gate": thresholds}
        (here / "gate-S2.json").write_text(json.dumps({"S2": {"Cl": lift, "Cd": drag}}))
        with pytest.raises(ValueError, match="gate-S2.json: (sigma|d)_95 is .*, not a finite"):
            module.gates("S2")


IDENTITY = (
    "-c",
    "user.name=test",
    "-c",
    "user.email=test@example.com",
    "-c",
    "commit.gpgsign=false",
)


def commit(repo: Path, message: str) -> None:
    git(repo, "add", "-A")
    git(repo, *IDENTITY, "commit", "-q", "--no-verify", "-m", message)


def test_the_searches_start_only_from_the_freeze_s_pushed_commit_with_no_file_modified(
    tmp_path: Path,
):
    module = script()
    frozen = repository(tmp_path / "frozen", module)
    assert module.unfrozen(frozen) == []
    version = module.code_version(frozen)
    assert version["modified"] is False and len(version["commit"]) == 40
    # Before S2's fit, which the freeze waits for, is committed.
    early = repository(tmp_path / "early", module, leave_out="studies/surrogates/fits-S2.json")
    assert module.unfrozen(early) == ["studies/surrogates/fits-S2.json is not committed"]
    # With a tracked file modified.
    gate = frozen / "studies" / "surrogates" / "gate.json"
    held = gate.read_text()
    gate.write_text("another gate\n")
    assert module.unfrozen(frozen) == ["studies/surrogates/gate.json differs from the commit"]
    assert module.code_version(frozen)["modified"] is True
    gate.write_text(held)
    # With a file of the code that is not committed; the runs' own records are not code.
    (frozen / "src" / "foam_surrogate" / "new.py").write_text("NEW = 1\n")
    assert module.unfrozen(frozen) == ["src/foam_surrogate/new.py is not committed"]
    assert module.code_version(frozen)["modified"] is True
    (frozen / "src" / "foam_surrogate" / "new.py").unlink()
    (frozen / "studies" / "surrogates" / "search").mkdir()
    (frozen / "studies" / "surrogates" / "search" / "S0-plain-0.json").write_text("{}\n")
    assert module.unfrozen(frozen) == []
    # From a commit after the freeze's, not pushed.
    (frozen / "later.md").write_text("later\n")
    commit(frozen, "y")
    assert module.unfrozen(frozen) == ["HEAD is not pushed: not in origin/main"]


def test_the_searches_refuse_to_start_before_the_freeze_or_with_another_scipy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    module = script()

    def started(*args: object, **kwargs: object) -> None:
        raise AssertionError("a search started")

    for owner, name in ((module, "S0Search"), (module, "S2Search"), (module.search, "write_run")):
        monkeypatch.setattr(owner, name, started)
    monkeypatch.setattr(module.search, "write_candidates", started)
    monkeypatch.setattr(module, "OUT", tmp_path / "search")
    early = repository(tmp_path / "early", module, leave_out="studies/surrogates/gate-S2.json")
    monkeypatch.setattr(module, "REPO", early)
    with pytest.raises(SystemExit, match="gate-S2.json is not committed"):
        module.main()
    # With no GPU, before S0's searches too.
    monkeypatch.setattr(module, "REPO", repository(tmp_path / "frozen", module))
    monkeypatch.setattr(module.torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit, match="S2 is searched on the GPU, and there is none"):
        module.main()
    monkeypatch.setattr(module, "scipy", SimpleNamespace(__version__="1.17.1"))
    with pytest.raises(SystemExit, match="SciPy 1.18"):
        module.main()
    assert not (tmp_path / "search").exists()


LOW, HIGH = np.array([b[0] for b in search.BOUNDS]), np.array([b[1] for b in search.BOUNDS])


class MadeUp:
    """A made-up surrogate: its lift over drag peaks at ``best`` (in the box scaled to the unit
    square), and its spreads and distance grow away from ``safe``, so that a gate flags the designs
    far from it and the gated search ends elsewhere than the plain one."""

    def __init__(self, best: tuple[float, ...], safe: tuple[float, ...]) -> None:
        self.best, self.safe = np.array(best), np.array(safe)
        self.calls = 0

    def __call__(self, design: np.ndarray) -> search.Prediction:
        self.calls += 1
        u = (np.asarray(design) - LOW) / (HIGH - LOW)
        far = float(np.linalg.norm(u - self.safe))
        cl = 1.0 - float(((u - self.best) ** 2).sum())
        cd = 0.01 + 0.002 * far**2
        return search.Prediction(cl, cd, 0.01 * far, 0.0002 * far, far)


GATES = {
    "gate.json": {
        "S0": {
            "Cl": {"gate": {"sigma_95": 0.004, "d_95": 0.7}},
            "Cd": {"gate": {"sigma_95": 0.00005, "d_95": 0.55}},
        },
        "S1": {
            "Cl": {"gate": {"sigma_95": 0.002, "d_95": 0.3}},
            "Cd": {"gate": {"sigma_95": 0.00002, "d_95": 0.3}},
        },
    },
    "gate-S2.json": {
        "S2": {"Cl": {"gate": {"sigma_95": 0.003, "d_95": 0.0}}, "Cd": {"gate": None}},
    },
}


def test_the_searches_run_each_surrogate_plain_and_gated_with_each_seed_and_write_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    module = script()
    repo = repository(tmp_path / "repo", module)
    here = repo / "studies" / "surrogates"
    for name, gates in GATES.items():
        (here / name).write_text(json.dumps(gates))
    (here / "fit.py").write_text("# the fits' own code, which the search reads\n")
    commit(repo, "the gates")
    git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    made_up = {"S0": MadeUp((0.9, 0.5, 0.1, 0.7), (0.3, 0.5, 0.5, 0.4))}
    made_up["S2"] = MadeUp((0.8, 0.2, 0.3, 0.8), (0.5, 0.4, 0.5, 0.5))
    built: dict[str, tuple[object, ...]] = {}

    def s0() -> MadeUp:
        built["S0"] = ()
        return made_up["S0"]

    def s2_search(*args: object) -> MadeUp:
        built["S2"] = args
        return made_up["S2"]

    scales: list[scalar.Scaling] = []
    write = module.search.write_candidates

    def write_candidates(
        folder: Path, given: dict[str, dict[str, Any]], scale: scalar.Scaling
    ) -> list[dict[str, str]]:
        scales.append(scale)
        return write(folder, given, scale)

    device = torch.device("cpu")  # the GPU's stand-in

    def gpu() -> Any:
        return device

    environments: list[tuple[str, object]] = []
    environment = module.environment

    def recorded(surrogate: str, given: Any) -> dict[str, Any]:
        environments.append((surrogate, given))
        return environment(surrogate, given)

    monkeypatch.setattr(module, "environment", recorded)
    monkeypatch.setattr(module, "S0Search", s0)
    monkeypatch.setattr(module, "S2Search", s2_search)
    monkeypatch.setattr(module, "gpu", gpu)
    monkeypatch.setattr(module, "REPO", repo)
    monkeypatch.setattr(module.search, "write_candidates", write_candidates)
    out = tmp_path / "search"
    monkeypatch.setattr(module, "OUT", out)
    module.main()
    # S2 is read from its fit's record and its members, onto the GPU: the very device found.
    assert built == {"S0": (), "S2": (here / "fits-S2.json", module.MEMBERS, device)}
    assert built["S2"][2] is device
    # And S2's runs record that device: the very one (S0's, none).
    assert [surrogate for surrogate, _ in environments] == ["S0", "S2"]
    assert environments[0][1] is None and environments[1][1] is device
    names = [f"{s}-{kind}" for s in ("S0", "S2") for kind in ("plain", "gated")]
    records: dict[str, dict[str, Any]] = {}
    for name in names:
        for seed in search.SEEDS:
            path = out / f"{name}-{seed}.json"
            records[path.stem] = json.loads(path.read_text())
    code = module.code_version(repo)
    for name, record in records.items():
        surrogate, kind, seed = name.split("-")
        file = {"S0": "fits/s0-fine-500.json", "S2": "fits-S2.json"}[surrogate]
        digest = hashlib.sha256((here / file).read_bytes()).hexdigest()
        assert record["fit"] == {"file": f"studies/surrogates/{file}", "sha256": digest}
        assert record["code"] == code and (record["name"], record["seed"]) == (name, int(seed))
        machine = {"python", "numpy", "scipy", "cpu"}
        if surrogate == "S0":
            machine |= {"scikit-learn", "threads"}
        else:
            machine |= {"torch", "physicsnemo", "device", "gpu", "cuda", "driver"}
            assert record["environment"]["device"] == device.type
        assert set(record["environment"]) == machine
        written = GATES["gate-S2.json" if surrogate == "S2" else "gate.json"][surrogate]
        gates = {
            q: None if g["gate"] is None else Gate(g["gate"]["sigma_95"], g["gate"]["d_95"])
            for q, g in written.items()
        }
        chosen = gates if kind == "gated" else None
        assert record["gate"] == search.gate_record(chosen)
        # The run its surrogate, seed and gate give.
        run = search.run(made_up[surrogate], int(seed), chosen)
        assert run.result is not None
        assert record["candidate"] == search.call_record(run.result.candidate)
        assert record["result"]["evaluations"] == run.result.evaluations
    # Each search's candidates differ: by surrogate, by gate, by seed.
    designs = {name: tuple(r["candidate"]["design"].values()) for name, r in records.items()}
    assert len(set(designs.values())) == len(designs)
    # The candidates, their solves taken on the five inputs scaled as for training.
    train, _ = module.fit.read()
    raw = scalar.inputs(train)
    (scale,) = scales
    assert np.array_equal(scale.low, raw.min(axis=0))
    assert np.array_equal(scale.high, raw.max(axis=0))
    with (out / "candidates.csv").open() as f:
        assert list(csv.DictReader(f)) == search.candidate_rows(records, scale)
    # Started again after a commit of the records alone: each run is kept as it was written,
    # with the code it was made with, and no surrogate is called.
    calls = {s: found.calls for s, found in made_up.items()}
    shutil.copytree(out, here / "search")
    commit(repo, "the candidates")
    git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    module.main()
    assert {s: found.calls for s, found in made_up.items()} == calls
    assert all(json.loads((out / f"{n}.json").read_text()) == r for n, r in records.items())
    # After a commit that changes what the searches read, a run written before is not this
    # code's: a script beside this one, not a file of the freeze.
    (here / "fit.py").write_text("# changed\n")
    commit(repo, "a change")
    git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    with pytest.raises(
        ValueError, match="S0-plain-0.json: not this code's: studies/surrogates/fit.py has changed"
    ):
        module.main()


def test_a_surrogate_with_no_gate_on_lift_or_drag_has_no_gated_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    module = script()
    repo = repository(tmp_path / "repo", module)
    here = repo / "studies" / "surrogates"
    gates = GATES | {"gate-S2.json": {"S2": {"Cl": {"gate": None}, "Cd": {"gate": None}}}}
    for name, written in gates.items():
        (here / name).write_text(json.dumps(written))
    commit(repo, "the gates")
    git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")

    def s0() -> MadeUp:
        return MadeUp((0.9, 0.5, 0.1, 0.7), (0.3,) * 4)

    def s2_search(*args: object) -> MadeUp:
        return MadeUp((0.8, 0.2, 0.3, 0.8), (0.5,) * 4)

    monkeypatch.setattr(module, "S0Search", s0)
    monkeypatch.setattr(module, "S2Search", s2_search)
    monkeypatch.setattr(module, "gpu", lambda: torch.device("cpu"))
    monkeypatch.setattr(module, "REPO", repo)
    out = tmp_path / "search"
    monkeypatch.setattr(module, "OUT", out)
    # A record left in the folder by a gated search that is not run: no candidate of it.
    out.mkdir()
    design = {"m": 0.05, "p": 0.4, "t": 0.15, "alpha_deg": 5.0}
    prediction = {"cl": 1.2, "cd": 0.01, "cl_sigma": 0.0, "cd_sigma": 0.0, "distance": 0.1}
    candidate = {"design": design, "prediction": prediction, "flagged": False, "f": -120.0}
    left = {"name": "S2-gated-0", "seed": 0, "candidate": candidate}
    (out / "S2-gated-0.json").write_text(json.dumps(left))
    module.main()
    written = sorted(p.stem for p in out.glob("*.json"))
    assert written == sorted(
        [f"S0-{kind}-{seed}" for kind in ("plain", "gated") for seed in (0, 1, 2)]
        + [f"S2-plain-{seed}" for seed in (0, 1, 2)]
        + ["S2-gated-0"]
    )
    assert "S2 has no gate on lift or drag: no gated search" in capsys.readouterr().out
    with (out / "candidates.csv").open() as f:
        names = [row["name"] for row in csv.DictReader(f)]
    assert names == [
        *(f"S0-{kind}-{seed}" for kind in ("plain", "gated") for seed in (0, 1, 2)),
        *(f"S2-plain-{seed}" for seed in (0, 1, 2)),
    ]


def test_the_searches_build_each_surrogate_and_read_each_gate_before_any_run_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # S2's gate or members refused stop the searches before S0's runs are written: both files
    # are ones the runs read, so S0's runs would not be this code's once either is put right.
    module = script()
    repo = repository(tmp_path / "repo", module)
    here = repo / "studies" / "surrogates"
    wrong = {"S2": {"Cl": {"gate": {"sigma_95": -0.1, "d_95": 0.0}}, "Cd": {"gate": None}}}
    for name, written in (GATES | {"gate-S2.json": wrong}).items():
        (here / name).write_text(json.dumps(written))
    commit(repo, "the gates")
    git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")

    def s0() -> MadeUp:
        return MadeUp((0.9, 0.5, 0.1, 0.7), (0.3,) * 4)

    def s2_search(*args: object) -> MadeUp:
        return MadeUp((0.8, 0.2, 0.3, 0.8), (0.5,) * 4)

    def refused(*args: object) -> MadeUp:
        raise ValueError("member-2/member.pt: not the file its record names (its SHA-256)")

    monkeypatch.setattr(module, "S0Search", s0)
    monkeypatch.setattr(module, "S2Search", s2_search)
    monkeypatch.setattr(module, "gpu", lambda: torch.device("cpu"))
    monkeypatch.setattr(module, "REPO", repo)
    out = tmp_path / "search"
    monkeypatch.setattr(module, "OUT", out)
    with pytest.raises(ValueError, match="gate-S2.json: sigma_95 is -0.1"):
        module.main()
    assert not out.exists()
    (here / "gate-S2.json").write_text(json.dumps(GATES["gate-S2.json"]))
    commit(repo, "S2's gate")
    git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    monkeypatch.setattr(module, "S2Search", refused)
    with pytest.raises(ValueError, match="member-2/member.pt: not the file its record names"):
        module.main()
    assert not out.exists()
