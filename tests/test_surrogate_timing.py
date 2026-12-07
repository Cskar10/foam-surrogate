"""The timing of each fine-trained surrogate's predictions (``studies/surrogates/timing.py``), on
made-up surrogates with clocks that only their predictions move: each validation case is predicted
alone, in order, after one untimed prediction of the first; the seconds per prediction are their
mean; on the CPU the process runs on one core with one thread; and ``timing.json`` holds what the
numbers script reads. Needs the [ml] extra, which CI does not install, so CI skips it."""

# torch annotates its own functions only in part.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import contextlib
import csv
import hashlib
import importlib.util
import json
import math
import os
import sys
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

pytest.importorskip("sklearn")
torch = pytest.importorskip("torch")
pytest.importorskip("physicsnemo")
threadpoolctl = pytest.importorskip("threadpoolctl")

STUDY = Path(__file__).resolve().parent.parent / "studies" / "surrogates"


def script(name: str = "timing") -> ModuleType:
    if str(STUDY) not in sys.path:
        sys.path.insert(0, str(STUDY))  # the scripts import fit.py and search.py beside them
    spec = importlib.util.spec_from_file_location(f"surrogates_{name}", STUDY / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ROWS = [{"name": f"validation-{k:03d}"} for k in range(1, 6)]
#: The seconds each made-up case takes to predict, skewed so that the mean is not the median;
#: and the untimed first prediction's, far longer.
SECONDS = {
    "validation-001": 1.0,
    "validation-002": 2.0,
    "validation-003": 2.5,
    "validation-004": 3.0,
    "validation-005": 11.5,
}
FIRST = 1000.0


class Clock:
    """A clock that only the made-up predictions move."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def made_up(clock: Clock, given: list[dict[str, Any]]) -> Any:
    """A made-up surrogate's prediction of a case: it moves ``clock`` by the case's seconds, or
    by ``FIRST`` the first time, and notes the case and the cores and threads it ran with."""

    def predict(row: Mapping[str, str]) -> None:
        clock.now += FIRST if not given else SECONDS[row["name"]]
        given.append({"name": row["name"], **threads()})

    return predict


def threads() -> dict[str, int]:
    """This process's CPU cores and threads as a prediction finds them: its affinity, the most
    cores any of its threads may run on, PyTorch's threads and each BLAS library's."""
    blas = {pool["internal_api"]: pool["num_threads"] for pool in threadpoolctl.threadpool_info()}
    every = max(len(os.sched_getaffinity(int(tid))) for tid in os.listdir("/proc/self/task"))
    found = {"cores": len(os.sched_getaffinity(0)), "every thread's cores": every}
    return found | {"torch": torch.get_num_threads(), **blas}


def test_each_case_is_timed_alone_in_order_after_an_untimed_first_prediction():
    module = script()
    assert module.CPU_CLOCK is time.process_time  # the process's CPU time
    clock = Clock()
    given: list[dict[str, Any]] = []
    found = module.timed(made_up(clock, given), ROWS, clock)
    given_names = [call["name"] for call in given]
    assert given_names == ["validation-001", *(row["name"] for row in ROWS)]
    assert found["seconds"] == [SECONDS[row["name"]] for row in ROWS]
    assert found["seconds_per_prediction"] == 4.0  # the mean; the median is 2.5


def test_each_surrogate_is_timed_on_one_cpu_core_with_one_thread_and_on_the_gpu_and_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    module, judge = script(), script("judge")
    # The fits it builds the surrogates from, made up in a made-up repository.
    repo = tmp_path / "repo"
    fitted: dict[str, bytes] = {}
    for surrogate, name in module.FITS.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        fitted[name] = f"{surrogate}'s fit\n".encode()
        (repo / name).write_bytes(fitted[name])
    monkeypatch.setattr(module, "REPO", repo)
    versions: list[tuple[object, ...]] = []

    def code_version(*args: object) -> dict[str, Any]:
        versions.append(args)
        return {"commit": "f" * 40, "modified": False}

    monkeypatch.setattr(module.guard, "code_version", code_version)
    # Two threads of each and every core to start from, so that one of each is the code's; and
    # a thread started before, as a library's pool is, that may run on every core.
    held = torch.get_num_threads()
    torch.set_num_threads(2)
    limits = threadpoolctl.threadpool_limits(limits=2)
    done = threading.Event()
    other = threading.Thread(target=done.wait)
    other.start()
    before = threads()
    assert before["cores"] > 1 and before["every thread's cores"] == before["cores"]
    assert set(before.values()) - {before["cores"]} == {2}
    seen: dict[tuple[str, str], list[dict[str, Any]]] = {}
    clocks = {"cpu": Clock(), "gpu": Clock()}

    order: list[str] = []
    made: dict[str, dict[str, int]] = {}

    def predictors(where: str, device: Any) -> dict[str, Any]:
        order.append(where)
        made[where] = threads()  # as each surrogate is built
        surrogates = ("S0", "S1", "S2") if where == "cpu" else ("S1", "S2")
        return {s: made_up(clocks[where], seen.setdefault((s, where), [])) for s in surrogates}

    monkeypatch.setattr(module, "predictors", predictors)
    monkeypatch.setattr(module, "gpu", lambda: torch.device("cpu"))
    monkeypatch.setattr(module, "CPU_CLOCK", clocks["cpu"])

    def gpu_clock(device: object) -> Clock:
        return clocks["gpu"]

    def read() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
        return [], ROWS

    monkeypatch.setattr(module, "gpu_clock", gpu_clock)
    monkeypatch.setattr(module.fit, "read", read)
    monkeypatch.setattr(module, "OUT", tmp_path / "timing.json")
    asked: list[tuple[object, ...]] = []

    def unready(*args: object) -> list[str]:
        asked.append(args)
        return []

    monkeypatch.setattr(module.guard, "unready", unready)
    first = min(os.sched_getaffinity(0))
    try:
        module.main()
        after = threads()
    finally:
        limits.restore_original_limits()
        torch.set_num_threads(held)
        done.set()
        other.join()
    names = ["validation-001", *(row["name"] for row in ROWS)]
    one = dict.fromkeys(before, 1)
    # On the CPU, every thread on one core, from before each surrogate is built.
    assert made["cpu"] == one and made["gpu"] == before
    for (surrogate, where), calls in seen.items():
        assert [call["name"] for call in calls] == names, (surrogate, where)
        if where == "cpu":
            assert all({k: v for k, v in call.items() if k != "name"} == one for call in calls)
    assert sorted(seen) == [
        ("S0", "cpu"),
        ("S1", "cpu"),
        ("S1", "gpu"),
        ("S2", "cpu"),
        ("S2", "gpu"),
    ]
    assert after == before  # given back
    assert order == ["cpu", "gpu"]  # the CPU first, before anything starts on the GPU
    written = json.loads((tmp_path / "timing.json").read_text())
    assert written["cases"] == [row["name"] for row in ROWS]
    for surrogate in ("S0", "S1", "S2"):
        found = written[surrogate]
        assert judge.amount(found, "cpu_seconds_per_prediction", "timing.json") == 4.0
        assert found["cpu_seconds"] == [SECONDS[row["name"]] for row in ROWS]
        if surrogate in judge.GPU:
            assert judge.amount(found, "gpu_seconds_per_prediction", "timing.json") == 4.0
        else:
            assert "gpu_seconds_per_prediction" not in found
    assert math.isfinite(written["S2"]["gpu_seconds_per_prediction"])
    # From a commit that is pushed, with nothing of the code modified, which it names; and on the
    # core it names.
    assert asked == versions == [(repo, module.search.SOURCES)]
    assert written["code"] == {"commit": "f" * 40, "modified": False}
    assert written["environment"]["cpu_core"] == first
    # And each fit it times, by its file and that file's SHA-256 (S2's names its members').
    assert written["fits"] == {
        surrogate: {"file": name, "sha256": hashlib.sha256(fitted[name]).hexdigest()}
        for surrogate, name in module.FITS.items()
    }
    assert module.FITS == {
        "S0": "studies/surrogates/fits/s0-fine-500.json",
        "S1": "studies/surrogates/fits/s1-fine-500.pt",
        "S2": "studies/surrogates/fits-S2.json",
    }


def test_the_timing_starts_only_from_a_pushed_commit_with_nothing_of_its_code_modified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    module = script()
    asked: list[tuple[object, ...]] = []

    def unready(*args: object) -> list[str]:
        asked.append(args)
        return ["src/foam_surrogate/x.py differs from the commit", "HEAD is not pushed"]

    def started(*args: object) -> None:
        raise AssertionError("the timing started")

    monkeypatch.setattr(module.guard, "unready", unready)
    monkeypatch.setattr(module, "gpu", started)
    monkeypatch.setattr(module, "predictors", started)
    monkeypatch.setattr(module, "OUT", tmp_path / "timing.json")
    with pytest.raises(SystemExit, match="x.py differs from the commit; HEAD is not pushed"):
        module.main()
    assert asked == [(module.REPO, module.search.SOURCES)]
    assert not (tmp_path / "timing.json").exists()


def cores_of_every_thread() -> dict[int, set[int]]:
    """The cores each thread of this process may run on, of those still running."""
    found: dict[int, set[int]] = {}
    for name in os.listdir("/proc/self/task"):
        with contextlib.suppress(ProcessLookupError):
            found[int(name)] = os.sched_getaffinity(int(name))
    return found


def test_one_core_gives_each_thread_its_own_cores_back_and_one_started_inside_the_caller_s():
    module = script()
    cores = os.sched_getaffinity(0)
    assert len(cores) > 2
    narrow = set(sorted(cores)[1:3])  # a thread held before to two cores, not the first
    ready, done = threading.Event(), threading.Event()
    ids: dict[str, int] = {}

    def held_narrow() -> None:
        ids["narrow"] = threading.get_native_id()
        os.sched_setaffinity(0, narrow)
        ready.set()
        done.wait()

    def started_inside() -> None:
        ids["inside"] = threading.get_native_id()
        done.wait()

    before = threading.Thread(target=held_narrow)
    before.start()
    ready.wait()
    inside = threading.Thread(target=started_inside)
    try:
        with module.one_core() as core:
            assert core == min(cores)
            assert all(found == {core} for found in cores_of_every_thread().values())
            inside.start()
            while "inside" not in ids:
                time.sleep(0.001)
            assert os.sched_getaffinity(ids["inside"]) == {core}  # held there too
        assert os.sched_getaffinity(0) == cores
        assert os.sched_getaffinity(ids["narrow"]) == narrow  # its own cores back
        assert os.sched_getaffinity(ids["inside"]) == cores  # the caller's
    finally:
        done.set()
        before.join()
        if inside.ident is not None:
            inside.join()


def test_each_surrogate_is_built_on_the_device_it_is_timed_on(monkeypatch: pytest.MonkeyPatch):
    module = script()
    built: list[tuple[str, tuple[object, ...]]] = []

    def recorder(surrogate: str) -> Any:
        def build(*args: object) -> str:
            built.append((surrogate, args))
            return surrogate

        return build

    for surrogate in ("S0", "S1", "S2"):
        monkeypatch.setattr(module, surrogate, recorder(surrogate))
    gpu = torch.device("cuda", 0)  # a name only: nothing is put on it
    assert module.predictors("cpu", gpu) == {"S0": "S0", "S1": "S1", "S2": "S2"}
    assert [(s, [str(a) for a in args]) for s, args in built] == [
        ("S0", []),
        ("S1", ["cpu"]),
        ("S2", ["cpu"]),
    ]
    built.clear()
    assert module.predictors("gpu", gpu) == {"S1": "S1", "S2": "S2"}
    assert [s for s, _ in built] == ["S1", "S2"]
    assert all(len(args) == 1 and args[0] is gpu for _, args in built)


def test_a_prediction_on_the_gpu_is_timed_with_the_gpu_waited_for(monkeypatch: pytest.MonkeyPatch):
    module = script()
    waited: list[object] = []
    monkeypatch.setattr(module.torch.cuda, "synchronize", waited.append)
    device = torch.device("cuda", 0)
    clock = module.gpu_clock(device)
    before = time.perf_counter()
    assert before <= clock() <= time.perf_counter()
    assert waited == [device]


def test_s2_is_timed_from_a_case_s_design_and_set_up(monkeypatch: pytest.MonkeyPatch):
    module = script()
    given: list[tuple[list[float], float]] = []

    class Found:
        def __init__(self, fits: Path, members: Path, device: object) -> None:
            search = module.search
            assert (fits, members) == (search.REPO / search.FITS["S2"], search.MEMBERS)
            self.device = device

        def at(self, design: Any, reynolds: float) -> None:
            given.append(([float(v) for v in design], reynolds))

    monkeypatch.setattr(module.search, "S2Search", Found)
    row = {"name": "validation-009", "m": "0.031", "p": "0.42", "t": "0.137"}
    row |= {"alpha_deg": "6.25", "reynolds": "4321000.0"}
    device = torch.device("cpu")
    s2 = module.S2(device)
    assert s2.s2.device is device  # on the very device it is given
    s2(row)
    assert given == [([0.031, 0.42, 0.137, 6.25], 4321000.0)]


def test_the_timed_s1_is_built_on_the_very_device_it_is_given():
    module = script()
    # PyTorch's meta device holds no values: a device other than the CPU, without a GPU.
    meta = torch.device("meta")
    s1 = module.S1(meta)
    assert s1.device is meta
    assert {p.device for net in s1.nets for p in net.parameters()} == {meta}


def test_the_timed_s0_and_s1_predict_a_validation_case_as_their_fits_did():
    module = script()
    _, validation = module.fit.read()
    with (STUDY / "validation.csv").open() as f:
        written = {row["name"]: row for row in csv.DictReader(f)}
    # On the fit's threads: how a product is split among threads moves its last bits.
    limits = threadpoolctl.threadpool_limits(limits=module.fit.THREADS)
    s0, s1 = module.S0(), module.S1(torch.device("cpu"))
    for row in validation[:3]:
        found = written[row["name"]]
        for (mean, spread), quantity in zip(s0(row), ("Cl", "Cd", "Cm"), strict=True):
            # One case at a time moves S0's values in the last bits (prereg.md, 1 December).
            assert float(mean[0]) == pytest.approx(float(found[f"S0_{quantity}"]), abs=1e-9)
            assert float(spread[0]) == pytest.approx(float(found[f"S0_{quantity}_sigma"]), rel=1e-5)
        mean, spread = s1(row)
        for k, quantity in enumerate(("Cl", "Cd", "Cm")):
            assert float(mean[0, k]) == pytest.approx(float(found[f"S1_{quantity}"]), abs=1e-6)
            assert float(spread[0, k]) == pytest.approx(
                float(found[f"S1_{quantity}_sigma"]), rel=1e-3, abs=1e-9
            )
    limits.restore_original_limits()


@pytest.mark.parametrize("replaced", ["S0", "S1", "S2"])
def test_a_fit_s_file_changed_while_it_is_timed_stops_the_timing_before_it_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replaced: str
):
    module = script()
    repo = tmp_path / "repo"
    for surrogate, name in module.FITS.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(f"{surrogate}'s fit\n")
    monkeypatch.setattr(module, "REPO", repo)
    clocks = {"cpu": Clock(), "gpu": Clock()}

    def unready(*args: object) -> list[str]:
        return []

    def code_version(*args: object) -> dict[str, Any]:
        return {"commit": "f" * 40, "modified": False}

    def predictors(where: str, device: Any) -> dict[str, Any]:
        if where == "gpu":  # a fit replaced between the CPU's timing and the GPU's
            (repo / module.FITS[replaced]).write_text("another fit\n")
        surrogates = ("S0", "S1", "S2") if where == "cpu" else ("S1", "S2")
        return {s: made_up(clocks[where], []) for s in surrogates}

    def gpu() -> Any:
        return torch.device("cpu")

    def gpu_clock(device: object) -> Clock:
        return clocks["gpu"]

    def read() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
        return [], ROWS

    monkeypatch.setattr(module.guard, "unready", unready)
    monkeypatch.setattr(module.guard, "code_version", code_version)
    monkeypatch.setattr(module, "predictors", predictors)
    monkeypatch.setattr(module, "gpu", gpu)
    monkeypatch.setattr(module, "CPU_CLOCK", clocks["cpu"])
    monkeypatch.setattr(module, "gpu_clock", gpu_clock)
    monkeypatch.setattr(module.fit, "read", read)
    monkeypatch.setattr(module, "OUT", tmp_path / "timing.json")
    changed = f"{replaced}'s fit {module.FITS[replaced]} changed while it was timed"
    with pytest.raises(SystemExit, match=changed):
        module.main()
    assert not (tmp_path / "timing.json").exists()
