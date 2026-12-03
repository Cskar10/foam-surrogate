"""S2's recipe search (``studies/surrogates/s2fit.py``) end to end on a made-up dataset of three
training and two validation cases, with a tiny Transolver on the CPU. Needs the [ml] extra, which
CI does not install, so these skip there."""

# torch annotates its own functions only in part.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

from __future__ import annotations

import dataclasses
import fcntl
import importlib.util
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("physicsnemo")

from foam_surrogate import polymesh, s2, s2train, solution  # noqa: E402
from foam_surrogate.cgrid import generate  # noqa: E402

STUDY = Path(__file__).resolve().parent.parent / "studies" / "surrogates"
TINY = {"n_layers": 2, "n_hidden": 16, "n_head": 2, "slice_num": 4, "mlp_ratio": 2}
#: Two candidates, the second of which scores lower (checked below), so a rule that takes the
#: first listed is caught.
CANDIDATES = {
    "a": s2.Recipe(box="airfrans", cells=300, epochs=2, lr=0.003, precision="tf32"),
    "b": s2.Recipe(box="airfrans", cells=300, epochs=2, lr=0.01, precision="tf32"),
}
COLUMNS = ("name", "set", "seed", "family", "m", "p", "t", "alpha_deg", "reynolds")
DESIGNS = (
    ("train-001", "train", "1", "4-digit", "0.02", "0.4", "0.12", "2.0", "3000000.0"),
    ("train-002", "train", "1", "4-digit", "0.04", "0.3", "0.18", "-1.5", "5000000.0"),
    ("train-003", "train", "1", "4-digit", "0.0", "0.4", "0.15", "6.0", "2000000.0"),
    ("validation-001", "validation", "2", "4-digit", "0.03", "0.5", "0.11", "4.0", "4000000.0"),
    ("validation-002", "validation", "2", "4-digit", "0.01", "0.2", "0.13", "1.0", "2500000.0"),
)
CODE = {"commit": "1" * 40, "modified": False}


def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("surrogates_s2fit", STUDY / "s2fit.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    setattr(module, "SIZE", TINY)  # noqa: B010
    setattr(module, "MULTIPLIER", 1)  # noqa: B010  (a 96 by 26 grid, not the fine level's)
    setattr(module, "SETS", (("train", 3), ("validation", 2)))  # noqa: B010
    return module


def made_up(module: ModuleType, cache: Path) -> list[dict[str, str]]:
    """The made-up cases' manifest rows, and their cached fields: smooth in the cell centres, the
    wall's pressure the wall cells', and Cl and Cd integrated from the wall's fields."""
    cache.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    for index, design in enumerate(DESIGNS):
        row = dict(zip(COLUMNS, design, strict=True))
        case = module.FIELDS.case_of(row)
        grid = generate(module.FIELDS.dataset().section(case), module.FIELDS.dataset().FAMILY, 1)
        section = solution.section(polymesh.build(grid))
        centres = solution.cell_centres(grid)
        x, y = centres[:, 0], centres[:, 1]
        velocity = np.column_stack([1.0 - 0.1 * np.exp(-(x**2 + y**2)), 0.05 * y * (1 + index)])
        pressure = 0.2 * index - 0.5 * np.exp(-((x - 0.3) ** 2 + 4 * y**2)) * np.sign(y + 1e-9)
        nut = 1e-5 * (1.0 + np.exp(-(y**2)))
        wall_pressure = pressure[section.owner]
        wall_shear = np.column_stack(
            [-2e-3 * (1 + 0.1 * index) * np.ones(len(section.area)), 1e-4 * section.centre[:, 1]]
        )
        cl, cd = solution.coefficients(section.area, wall_pressure, wall_shear, case.alpha_deg)
        row |= {"Cl_fine": repr(cl), "Cd_fine": repr(cd)}
        np.savez(
            cache / f"{case.name}.npz",
            name=np.array(case.name),
            set=np.array(case.set),
            time=np.array(3000.0),
            alpha_deg=np.array(case.alpha_deg),
            reynolds=np.array(case.reynolds),
            centres=centres,
            velocity=velocity,
            pressure=pressure,
            nut=nut,
            wall_area=section.area,
            wall_centre=section.centre,
            wall_pressure=wall_pressure,
            wall_shear=wall_shear,
            Cl=np.array(cl),
            Cd=np.array(cd),
        )
        rows.append(row)
    return rows


def settings(rows: list[dict[str, str]], tmp_path: Path, **changes: Any) -> dict[str, Any]:
    """The search's arguments for the made-up cases, on the CPU."""
    return {
        "rows": rows,
        "candidates": CANDIDATES,
        "cache": tmp_path / "cache",
        "workers": 1,
        "device": torch.device("cpu"),
        "code": CODE,
        **changes,
    }


def without_cost(choice: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in choice.items() if key != "cost"}


def strict(path: Path) -> Any:
    """A file's JSON, refused if it holds NaN or Infinity."""

    def refuse(name: str) -> None:
        raise AssertionError(f"{path} holds {name}")

    return json.loads(path.read_text(), parse_constant=refuse)


def rewrite(path: Path, **changes: Any) -> None:
    """A cache file written again with some of its arrays changed."""
    with np.load(path) as cached:
        arrays = dict(cached)
    np.savez(path, **{**arrays, **changes})


def test_each_candidate_s_member_0_is_trained_scored_on_validation_and_the_rule_picks(
    tmp_path: Path,
):
    module = script()
    rows = made_up(module, tmp_path / "cache")
    choice = module.search(
        tmp_path / "out",
        rows=rows,
        candidates=CANDIDATES,
        cache=tmp_path / "cache",
        workers=1,
        device=torch.device("cpu"),
        code=CODE,
    )
    records = {
        n: json.loads((tmp_path / "out" / n / "record.json").read_text()) for n in CANDIDATES
    }
    train = [r for r in rows if r["set"] == "train"]
    validation = [r for r in rows if r["set"] == "validation"]
    # The scaling, from the training cases' points alone.
    found = {}
    for row in rows:
        case = module.FIELDS.case_of(row)
        grid = generate(module.FIELDS.dataset().section(case), module.FIELDS.dataset().FAMILY, 1)
        points = s2.points(grid, case.alpha_deg, case.reynolds, s2.BOXES["airfrans"])
        with np.load(tmp_path / "cache" / f"{case.name}.npz") as cached:
            cells, faces = s2.targets(cached, points)
        found[case.name] = (case, points, cells, faces)
    inputs = s2.Standard.of(s2.inputs(found[r["name"]][1]) for r in train)
    scaling = s2.Scalings.from_json(records["a"]["scaling"])
    assert scaling.inputs.mean == pytest.approx(inputs.mean, rel=1e-12, abs=1e-15)
    assert scaling.inputs.std == pytest.approx(inputs.std, rel=1e-12)
    cells = s2.Standard.of(found[r["name"]][2].astype(np.float32) for r in train)
    assert scaling.cells.mean == pytest.approx(cells.mean, rel=1e-12, abs=1e-15)
    # Each validation case's Cl and Cd: the member given all of the case's points at once, from
    # its grid and set-up alone, its faces' pressure and shear integrated.
    std = np.array([[float(r["Cl_fine"]), float(r["Cd_fine"])] for r in train]).std(axis=0)
    scores = {}
    for name, record in records.items():
        assert record["member"] == 0 and record["code"] == CODE and record["finite"]
        assert record["environment"]["device"] == "cpu" and record["environment"]["gpu"] is None
        assert len(record["history"]) == 2
        net = s2train.load(tmp_path / "out" / name / s2train.MEMBER, TINY)
        predicted, actual = [], []
        for v, row in zip(record["validation"], validation, strict=True):
            case, points, _, _ = found[row["name"]]
            x = s2train.given(points, scaling)
            faces = s2train.predict(
                net, x, points.n_cells, scaling, CANDIDATES[name].precision
            ).faces
            cl, cd = solution.coefficients(points.area, faces[:, 0], faces[:, 1:], case.alpha_deg)
            assert (v["name"], v["Cl_fine"], v["Cd_fine"]) == (
                row["name"],
                float(row["Cl_fine"]),
                float(row["Cd_fine"]),
            )
            assert (v["Cl"], v["Cd"]) == (cl, cd)
            predicted.append([v["Cl"], v["Cd"]])
            actual.append([v["Cl_fine"], v["Cd_fine"]])
        scores[name] = s2.score(np.array(predicted), np.array(actual), std)
        assert record["score"] == pytest.approx(scores[name], rel=1e-12)
    assert choice["chosen"] == min(scores, key=scores.__getitem__) == "b"
    assert choice["scores"] == {n: records[n]["score"] for n in CANDIDATES}
    assert choice["recipe"] == CANDIDATES[choice["chosen"]]._replace(epochs=s2.EPOCHS)._asdict()
    assert strict(tmp_path / "out" / "choice.json") == choice
    # The choice names the run: its commit, the cache it read and the machine.
    assert choice["code"] == CODE and choice["environment"] == records["a"]["environment"]
    assert choice["cache"] == records["a"]["cache"] == records["b"]["cache"]
    assert len(choice["cache"]) == 64


def test_with_equal_scores_the_candidate_listed_first_is_chosen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    module = script()
    rows = made_up(module, tmp_path / "cache")

    def equal(validation: Any, std: Any) -> float:
        return 1.0

    monkeypatch.setattr(module, "scored", equal)
    assert module.search(tmp_path / "out", **settings(rows, tmp_path))["chosen"] == "a"
    # Searched again once the first candidate's record is gone, it is still the one chosen.
    (tmp_path / "out" / "a" / "record.json").unlink()
    assert module.search(tmp_path / "out", **settings(rows, tmp_path))["chosen"] == "a"


def test_a_candidate_whose_loss_or_prediction_is_not_finite_is_left_out_and_the_rest_go_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    module = script()
    rows = made_up(module, tmp_path / "cache")
    # "x" draws no cells, so its cells' mean squared error is the mean of nothing: not finite.
    # "y" trains, but its faces' prediction is made not finite.
    candidates = {
        "x": CANDIDATES["a"]._replace(cells=0),
        "y": CANDIDATES["a"],
        "z": CANDIDATES["b"],
    }
    loaded: list[str] = []
    load, predict = s2train.load, s2train.predict

    def loading(path: Path, *args: Any, **kwargs: Any) -> Any:
        loaded.append(path.parent.name)
        return load(path, *args, **kwargs)

    def predicting(*args: Any, **kwargs: Any) -> Any:
        found = predict(*args, **kwargs)
        if loaded[-1] == "y":
            return dataclasses.replace(found, faces=found.faces * np.nan)
        return found

    monkeypatch.setattr(s2train, "load", loading)
    monkeypatch.setattr(s2train, "predict", predicting)
    choice = module.search(tmp_path / "out", **settings(rows, tmp_path, candidates=candidates))
    assert choice["chosen"] == "z"
    assert choice["scores"]["x"] is None and choice["scores"]["y"] is None
    x = strict(tmp_path / "out" / "x" / "record.json")
    assert x["finite"] is False and x["score"] is None and x["validation"] == []
    assert x["history"][-1]["loss"] == "nan"
    y = strict(tmp_path / "out" / "y" / "record.json")
    assert y["finite"] is True and y["score"] is None
    assert [(v["Cl"], v["Cd"]) for v in y["validation"]] == [(None, None)] * 2
    # Run again, they are read back as they were.
    again = module.search(tmp_path / "out", **settings(rows, tmp_path, candidates=candidates))
    assert without_cost(again) == without_cost(choice)


def test_a_search_run_again_reads_its_candidates_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    module = script()
    rows = made_up(module, tmp_path / "cache")
    kwargs = settings(rows, tmp_path)
    first = module.search(tmp_path / "out", **kwargs)

    def tripwire(*args: Any, **kw: Any) -> None:
        raise AssertionError("a searched candidate was trained again")

    monkeypatch.setattr(s2train, "transolver", tripwire)
    written = (tmp_path / "out" / "choice.json").read_bytes()
    # Read back, the search trains nothing and keeps no cost: the same choice, to the byte.
    assert module.search(tmp_path / "out", **kwargs) == first
    assert (tmp_path / "out" / "choice.json").read_bytes() == written
    assert len(list((tmp_path / "out" / "attempts").iterdir())) == 1
    # Another commit's records are not this run's, nor is the search another set of candidates.
    with pytest.raises(SystemExit, match="another run"):
        module.search(
            tmp_path / "out", **{**kwargs, "code": {"commit": "2" * 40, "modified": False}}
        )
    with pytest.raises(SystemExit, match="another run"):
        module.search(tmp_path / "out", **{**kwargs, "candidates": {"a": CANDIDATES["a"]}})


def test_a_candidate_s_folder_from_another_run_is_refused(tmp_path: Path):
    module = script()
    rows = made_up(module, tmp_path / "cache")
    kwargs = settings(rows, tmp_path)
    other = {**kwargs, "code": {"commit": "2" * 40, "modified": False}}
    module.search(tmp_path / "other-done", **other)
    assert module.search(tmp_path / "other-started", stop_after=1, **other) is None
    for source in ("other-done", "other-started"):
        out = tmp_path / source.replace("other", "this")
        assert module.search(out, stop_after=1, **kwargs) is None
        shutil.rmtree(out / "a")
        shutil.copytree(tmp_path / source / "a", out / "a")
        with pytest.raises(SystemExit, match="another run"):
            module.search(out, **kwargs)
    # Another run's checkpoint beside this run's start is refused before anything is trained.
    out = tmp_path / "this-mixed"
    assert module.search(out, stop_after=1, **kwargs) is None
    shutil.copy(tmp_path / "other-started" / "a" / "checkpoint.pt", out / "a" / "checkpoint.pt")
    with pytest.raises(SystemExit, match="another"):
        module.search(out, **kwargs)
    assert [p.name for p in (out / "attempts").iterdir()] == ["001.json"]


def test_every_box_is_built_and_checked_before_any_candidate_is_trained(tmp_path: Path):
    module = script()
    rows = made_up(module, tmp_path / "cache")
    # A cell centre in the wide box, outside AirfRANS's, that is not the grid's.
    path = tmp_path / "cache" / "train-002.npz"
    with np.load(path) as cached:
        centres = cached["centres"].copy()
    wide, airfrans = s2.BOXES["wide"].holds(centres), s2.BOXES["airfrans"].holds(centres)
    k = int(np.flatnonzero(wide & ~airfrans)[0])
    centres[k] = np.nextafter(centres[k], np.inf)
    assert s2.BOXES["wide"].holds(centres[k : k + 1])[0]
    rewrite(path, centres=centres)
    candidates = {"a": CANDIDATES["a"], "w": CANDIDATES["a"]._replace(box="wide")}
    with pytest.raises(ValueError, match="train-002"):
        module.search(tmp_path / "out", **settings(rows, tmp_path, candidates=candidates))
    assert not (tmp_path / "out" / "a").exists() and not (tmp_path / "out" / "attempts").exists()


def test_the_cpu_time_is_the_process_s_with_its_ended_workers(monkeypatch: pytest.MonkeyPatch):
    module = script()
    monkeypatch.setattr(module.os, "times", lambda: os.times_result((1.0, 2.0, 4.0, 8.0, 99.0)))
    assert module.cpu_seconds() == 15.0


def test_a_worker_whose_search_has_ended_already_ends_at_once():
    module = script()
    worker = multiprocessing.get_context("fork").Process(target=module._end_with, args=(-1,))
    worker.start()
    worker.join(30)
    assert worker.exitcode == 1  # its parent is not process -1: that search has ended


def test_the_workers_end_with_the_search_so_its_locks_are_not_kept(tmp_path: Path):
    lock, ready = tmp_path / "held.lock", tmp_path / "ready"
    code = f"""
import fcntl, importlib.util, time
spec = importlib.util.spec_from_file_location("s2fit", {str(STUDY / "s2fit.py")!r})
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
handle = open({str(lock)!r}, "w")
fcntl.flock(handle, fcntl.LOCK_EX)

def wait(name):
    open(name, "w").close()
    time.sleep(60)

module.pooled(wait, [f"{str(ready)}-{{k}}" for k in range(8)], 2)
"""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    search = subprocess.Popen([sys.executable, "-c", code], env=env)
    try:
        deadline = time.monotonic() + 120
        # Both workers are up (one chunk of four tasks each), holding the lock with the search.
        while not (Path(f"{ready}-0").exists() and Path(f"{ready}-4").exists()):
            assert search.poll() is None and time.monotonic() < deadline
            time.sleep(0.05)
        search.kill()
        search.wait()
        deadline = time.monotonic() + 10
        with lock.open("a") as handle:
            while True:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    assert time.monotonic() < deadline, "the search's workers kept its lock"
                    time.sleep(0.1)
    finally:
        search.kill()


@pytest.mark.parametrize(
    "change", ["score", "history", "member", "member's run", "member's weights"]
)
def test_a_record_is_read_back_only_with_its_own_member_history_and_score(
    tmp_path: Path, change: str
):
    module = script()
    rows = made_up(module, tmp_path / "cache")
    kwargs = settings(rows, tmp_path)
    module.search(tmp_path / "out", **kwargs)
    folder = tmp_path / "out" / "a"
    record = json.loads((folder / "record.json").read_text())
    if change == "score":
        record["score"] = record["score"] / 2
    elif change == "history":
        record["history"][0]["loss"] = record["history"][0]["loss"] * 2
    elif change == "member":
        (folder / s2train.MEMBER).unlink()
    else:
        saved = torch.load(folder / s2train.MEMBER, weights_only=False)
        if change == "member's run":
            saved["run"]["code"] = {"commit": "2" * 40, "modified": False}
        else:  # the same run's member, but other weights
            saved["state"] = {key: value + 1 for key, value in saved["state"].items()}
        torch.save(saved, folder / s2train.MEMBER)
    (folder / "record.json").write_text(json.dumps(record))
    with pytest.raises(SystemExit, match="member|score|history"):
        module.search(tmp_path / "out", **kwargs)


def test_a_checkpoint_or_member_without_its_start_record_is_refused(tmp_path: Path):
    module = script()
    rows = made_up(module, tmp_path / "cache")
    kwargs = settings(rows, tmp_path)
    assert module.search(tmp_path / "out", stop_after=1, **kwargs) is None
    (tmp_path / "out" / "a" / "started.json").unlink()
    with pytest.raises(SystemExit, match="started.json"):
        module.search(tmp_path / "out", **kwargs)


def test_a_search_stopped_part_way_resumes_and_ends_as_one_run_straight_through(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    module = script()
    rows = made_up(module, tmp_path / "cache")
    kwargs = settings(rows, tmp_path)
    straight = module.search(tmp_path / "straight", **kwargs)
    assert module.search(tmp_path / "resumed", stop_after=1, **kwargs) is None
    assert (tmp_path / "resumed" / "a" / "checkpoint.pt").exists()
    assert not (tmp_path / "resumed" / "a" / "record.json").exists()
    # Another commit may not resume it.
    with pytest.raises(SystemExit, match="another run"):
        module.search(
            tmp_path / "resumed", **{**kwargs, "code": {"commit": "2" * 40, "modified": False}}
        )
    # Nor another machine.
    environment = module.environment

    def elsewhere(device: Any) -> dict[str, Any]:
        return {**environment(device), "torch": "0"}

    monkeypatch.setattr(module, "environment", elsewhere)
    with pytest.raises(SystemExit, match="another run"):
        module.search(tmp_path / "resumed", **kwargs)
    monkeypatch.setattr(module, "environment", environment)
    resumed = module.search(tmp_path / "resumed", **kwargs)
    assert without_cost(resumed) == without_cost(straight)
    for name in CANDIDATES:
        a = torch.load(tmp_path / "straight" / name / s2train.MEMBER, weights_only=False)["state"]
        b = torch.load(tmp_path / "resumed" / name / s2train.MEMBER, weights_only=False)["state"]
        assert all(torch.equal(a[k], b[k]) for k in a)
    # Each invocation's cost is kept, and the choice sums them; a candidate's training time is
    # its epochs', over both.
    attempts = [strict(p) for p in sorted((tmp_path / "resumed" / "attempts").iterdir())]
    assert len(attempts) == 2 and all(a["ended"] for a in attempts)
    assert all(a["cpu_seconds"] > 0 and a["wall_seconds"] > 0 for a in attempts)
    assert all(a["gpu_seconds"] == 0.0 for a in attempts)  # on the CPU
    cost = resumed["cost"]
    assert cost["attempts"] == 2
    assert cost["cpu_seconds"] == pytest.approx(sum(a["cpu_seconds"] for a in attempts))
    assert cost["wall_seconds"] == pytest.approx(sum(a["wall_seconds"] for a in attempts))
    record = strict(tmp_path / "resumed" / "a" / "record.json")
    assert record["seconds"]["training"] == sum(e["seconds"] for e in record["history"])
    assert len(record["history"]) == 2


def test_an_invocation_notes_its_cost_after_every_epoch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    module = script()
    rows = made_up(module, tmp_path / "cache")
    train = s2train.train
    noted: list[dict[str, Any]] = []

    def noting(*args: Any, log: Any, **kwargs: Any) -> Any:
        def logged(epoch: dict[str, float]) -> None:
            log(epoch)
            [path] = (tmp_path / "out" / "attempts").glob("*.json")
            noted.append(strict(path))

        return train(*args, log=logged, **kwargs)

    monkeypatch.setattr(s2train, "train", noting)
    module.search(tmp_path / "out", **settings(rows, tmp_path))
    # Two candidates of two epochs: four notes, each later than the last, none ended.
    assert len(noted) == 4 and not any(n["ended"] for n in noted)
    walls = [n["wall_seconds"] for n in noted]
    assert all(a < b for a, b in zip(walls, walls[1:], strict=False))


def test_the_cache_may_not_change_under_a_search_nor_between_its_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    module = script()
    rows = made_up(module, tmp_path / "cache")
    kwargs = settings(rows, tmp_path)
    # The search holds the cache's lock, shared: no cache run can swap one in.
    scalings = module.scalings

    def probe(train: Any) -> Any:
        with (tmp_path / "cache.lock").open("a") as handle, pytest.raises(BlockingIOError):
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return scalings(train)

    monkeypatch.setattr(module, "scalings", probe)
    assert module.search(tmp_path / "held", stop_after=1, **kwargs) is None
    monkeypatch.setattr(module, "scalings", scalings)
    # A file that changes after the search took its digest is refused.
    digests = module.cache_digests

    def changing(*args: Any, **kw: Any) -> Any:
        found = digests(*args, **kw)
        rewrite(tmp_path / "cache" / "train-002.npz", time=np.array(6000.0))
        return found

    monkeypatch.setattr(module, "cache_digests", changing)
    with pytest.raises(ValueError, match="train-002.npz has changed"):
        module.search(tmp_path / "out", **kwargs)
    monkeypatch.setattr(module, "cache_digests", digests)
    # A search stopped part-way does not resume on another cache: train-002's file has changed.
    with pytest.raises(SystemExit, match="another run"):
        module.search(tmp_path / "held", **kwargs)


@pytest.mark.parametrize("change", ["name", "Cl"])
def test_a_cached_case_that_is_not_its_row_s_is_refused(tmp_path: Path, change: str):
    module = script()
    rows = made_up(module, tmp_path / "cache")
    path = tmp_path / "cache" / "train-002.npz"
    with np.load(path) as cached:
        arrays = dict(cached)
    if change == "name":
        arrays["name"] = np.array("train-003")
    else:
        arrays["Cl"] = np.array(np.nextafter(float(arrays["Cl"]), 1.0))
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="train-002"):
        module.search(tmp_path / "out", **settings(rows, tmp_path))


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def test_the_search_starts_only_from_a_pushed_commit_with_nothing_modified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    module = script()
    remote, repo = tmp_path / "remote.git", tmp_path / "repo"
    git(tmp_path, "init", "--bare", "-b", "main", str(remote))
    git(tmp_path, "init", "-b", "main", str(repo))
    for key, value in (("user.name", "t"), ("user.email", "t@t"), ("commit.gpgsign", "false")):
        git(repo, "config", key, value)
    (repo / "a.txt").write_text("a\n")
    git(repo, "add", "a.txt")
    git(repo, "commit", "-m", "a")
    git(repo, "remote", "add", "origin", str(remote))
    git(repo, "push", "-u", "origin", "main")
    assert module.unready(repo) == []
    (repo / "a.txt").write_text("b\n")
    assert module.unready(repo) == ["a.txt differs from the commit"]
    git(repo, "commit", "-am", "b")
    assert module.unready(repo) == ["HEAD is not pushed: not in origin/main"]
    git(repo, "push")
    # A file of the code left out of the commit; a note elsewhere is not the code.
    (repo / "src").mkdir()
    (repo / "src" / "b.py").write_text("")
    (repo / "notes.txt").write_text("")
    assert module.unready(repo) == ["src/b.py is not committed"]
    assert module.code_version(repo)["modified"] is True
    (repo / "src" / "b.py").unlink()
    assert module.unready(repo) == [] and module.code_version(repo)["modified"] is False
    # The search refuses its own folder from a commit that is not pushed, whoever calls it, and
    # off the GPU.
    rows = made_up(module, tmp_path / "cache")
    monkeypatch.setattr(module, "REPO", repo)
    monkeypatch.setattr(module, "OUT", tmp_path / "official")
    with pytest.raises(SystemExit, match="GPU"):
        module.search(module.OUT, **settings(rows, tmp_path))
    (repo / "a.txt").write_text("c\n")
    with pytest.raises(SystemExit, match="a.txt differs"):
        module.search(module.OUT, **settings(rows, tmp_path))
    with pytest.raises(SystemExit, match="a.txt differs"):
        module.main(["search"])
    assert not module.OUT.exists()
    # Any other search writes outside the repository.
    with pytest.raises(SystemExit, match="outside"):
        module.search(repo / "elsewhere", **settings(rows, tmp_path))
    assert not (repo / "elsewhere").exists()


def test_a_smoke_run_s_options_go_with_smoke_alone_and_it_writes_outside_the_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    module = script()

    def tripwire(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the search ran")

    monkeypatch.setattr(module, "search", tripwire)
    for option in (
        ["--train", "8"],
        ["--validation", "2"],
        ["--epochs", "1"],
        ["--candidates", "base"],
    ):
        with pytest.raises(SystemExit, match="with --smoke"):
            module.main(["search", *option])
    for inside in (module.REPO / "smoke", module.CACHE, module.OUT / "smoke"):
        with pytest.raises(SystemExit, match="outside"):
            module.main(["search", "--smoke", str(inside)])
