"""The search script (``studies/surrogates/search.py``): its S0, rebuilt from its committed file,
predicts each validation case, one at a time, as the fit predicted them in one batch
(``validation.csv``), and it searches only with prereg.md's SciPy, after the freeze, from its
pushed commit. It needs the [ml] extra, which CI does not install, so CI skips it."""

from __future__ import annotations

import csv
import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

pytest.importorskip("sklearn")
pytest.importorskip("torch")

from foam_surrogate import scalar  # noqa: E402

STUDY = Path(__file__).resolve().parent.parent / "studies" / "surrogates"


def script() -> ModuleType:
    if str(STUDY) not in sys.path:
        sys.path.insert(0, str(STUDY))  # search.py imports fit.py beside it
    spec = importlib.util.spec_from_file_location("surrogates_search", STUDY / "search.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_s0_rebuilt_for_the_search_predicts_the_validation_cases_as_its_fit_did():
    module = script()
    s0 = module.S0Search()
    _, validation = module.fit.read()
    raw = scalar.inputs(validation)
    with (STUDY / "validation.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [row["name"] for row in rows] == [row["name"] for row in validation]
    for k, row in enumerate(rows):
        found = s0.at(raw[k])
        # One case at a time moves S0's values in the last bits (prereg.md, 1 December 2026).
        assert found.cl == pytest.approx(float(row["S0_Cl"]), abs=1e-9)
        assert found.cd == pytest.approx(float(row["S0_Cd"]), abs=1e-9)
        assert found.cl_sigma == pytest.approx(float(row["S0_Cl_sigma"]), rel=1e-5)
        assert found.cd_sigma == pytest.approx(float(row["S0_Cd_sigma"]), rel=1e-5)
        assert found.distance == pytest.approx(float(row["d"]), rel=1e-12)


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


def test_the_searches_start_only_from_the_freeze_s_pushed_commit_with_no_file_modified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    module = script()
    frozen = repository(tmp_path / "frozen", module)
    assert module.unfrozen(frozen) == []
    version = module.code_version(frozen)
    assert version["modified"] is False and len(version["commit"]) == 40
    # Each run's record names the commit.
    monkeypatch.setattr(module, "REPO", frozen)
    assert module.about(module.fit.FITS / "s0-fine-500.json")["code"] == version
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
    # From a commit after the freeze's, not pushed.
    (frozen / "later.md").write_text("later\n")
    git(frozen, "add", "later.md")
    identity = ("-c", "user.name=test", "-c", "user.email=test@example.com")
    git(frozen, *identity, "-c", "commit.gpgsign=false", "commit", "-q", "--no-verify", "-m", "y")
    assert module.unfrozen(frozen) == ["HEAD is not pushed: not in origin/main"]


def test_the_searches_refuse_to_start_before_the_freeze_or_with_another_scipy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    module = script()

    def started(*args: object, **kwargs: object) -> None:
        raise AssertionError("a search started")

    for owner, name in ((module, "S0Search"), (module.search, "write_run")):
        monkeypatch.setattr(owner, name, started)
    monkeypatch.setattr(module.search, "write_candidates", started)
    monkeypatch.setattr(module, "OUT", tmp_path / "search")
    early = repository(tmp_path / "early", module, leave_out="studies/surrogates/gate-S2.json")
    monkeypatch.setattr(module, "REPO", early)
    with pytest.raises(SystemExit, match="gate-S2.json is not committed"):
        module.main()
    monkeypatch.setattr(module, "scipy", SimpleNamespace(__version__="1.17.1"))
    with pytest.raises(SystemExit, match="SciPy 1.18"):
        module.main()
    assert not (tmp_path / "search").exists()
