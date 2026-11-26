"""The runner's queue: chains of levels run several at a time, so that a stopped run can go on.

The container engine is a stand-in (``fake_engine.py``) that plays podman's part: it runs a
job's script as a fake solver and keeps its containers as files.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Generator, Iterable
from contextlib import contextmanager
from pathlib import Path

import pytest

from foam_surrogate import case, polymesh, runner
from foam_surrogate.cgrid import GridFamily, generate
from foam_surrogate.geometry import Naca4

SMALL = GridFamily(unit_surface=6, unit_wake=4, unit_normal=6, reference=10)
MULTIPLIERS = {"coarse": 5, "medium": 7}


class Engine:
    """The fake engine's command and what it was asked to do."""

    def __init__(self, folder: Path) -> None:
        self.state = folder / "state"
        self.state.mkdir()
        self.command = folder / "fake-podman"
        fake = Path(__file__).resolve().parent / "fake_engine.py"
        self.command.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{fake}" "$@"\n')
        self.command.chmod(0o755)

    @property
    def path(self) -> str:
        return str(self.command)

    def calls(self) -> list[str]:
        log = self.state / "calls.log"
        return log.read_text().splitlines() if log.exists() else []

    def runs(self) -> list[str]:
        return [call.split()[1] for call in self.calls() if call.startswith("run ")]

    def plant(self, name: str, root: Path, process: subprocess.Popen[bytes]) -> Path:
        """A container of ``root`` played by ``process``, as a driver killed outright leaves."""
        containers = self.state / "containers"
        containers.mkdir(exist_ok=True)
        record = {"label": f"{runner.LABEL}={root}", "pid": process.pid}
        (containers / name).write_text(json.dumps(record))
        return containers / name


@pytest.fixture
def engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Engine:
    fake = Engine(tmp_path)
    monkeypatch.setenv("FAKE_ENGINE_STATE", str(fake.state))
    return fake


def wait_for(path: Path, seconds: float = 10.0) -> None:
    deadline = time.monotonic() + seconds
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.05)


@contextmanager
def stand_in_for_sigterm() -> Generator[list[int]]:
    """A SIGTERM handler that records the signal, in place of the default (terminate) while the
    test runs: it must not be reached when the queue takes the signal itself."""
    caught: list[int] = []
    original = signal.signal(signal.SIGTERM, lambda signum, frame: caught.append(signum))
    try:
        yield caught
    finally:
        signal.signal(signal.SIGTERM, original)


def chains(names: Iterable[str]) -> list[list[runner.Job]]:
    """Coarse then medium for each case, the medium level starting from the coarse one."""
    return [
        [runner.Job(f"{name}/coarse"), runner.Job(f"{name}/medium", start_from=f"{name}/coarse")]
        for name in names
    ]


def preparer(root: Path, markers: dict[str, str] | None = None):
    """Writes a small case for a job, with a FAIL or HANG marker where ``markers`` says."""

    def prepare(job: runner.Job) -> None:
        folder = root / job.case
        level = job.case.split("/")[1]
        grid = generate(Naca4(0.02, 0.4, 0.12), SMALL, MULTIPLIERS[level])
        polymesh.write(polymesh.build(grid), folder)
        case.write(folder, case.Flow(3.0e6, 2.0, iterations=20))
        if markers and job.case in markers:
            (folder / markers[job.case]).touch()

    return prepare


def test_a_queue_runs_each_case_s_levels_in_order_in_labelled_containers(
    tmp_path: Path, engine: Engine
):
    root = tmp_path / "build"
    records = runner.run_queue(
        root, chains(["a", "b"]), preparer(root), workers=2, engine=engine.path
    )
    assert sorted(r["case"] for r in records) == ["a/coarse", "a/medium", "b/coarse", "b/medium"]
    assert all(r["returncode"] == 0 and r["iterations"] == 20 for r in records)
    for name in ("a", "b"):
        assert engine.runs().index(f"{name}/coarse") < engine.runs().index(f"{name}/medium")
        assert (root / name / "medium" / "0.orig").is_dir()  # started from the coarse level
        written = json.loads((root / name / "medium" / "run.json").read_text())
        assert written["returncode"] == 0
    label = f"{runner.LABEL}={root.resolve()}"
    assert all(call.split()[2] == label for call in engine.calls() if call.startswith("run "))


def test_a_queue_started_again_skips_finished_levels_and_redoes_the_others_from_scratch(
    tmp_path: Path, engine: Engine
):
    root = tmp_path / "build"
    command = engine.path
    runner.run_queue(root, chains("abcd"), preparer(root), workers=4, engine=command)
    # a: stopped while its medium level ran, so it left no record; b: its medium container was
    # killed, which the record shows as the engine's return code; c: the driver was killed as
    # it wrote the record; d: finished.
    (root / "a/medium/run.json").unlink()
    (root / "a/medium/leftover").write_text("from the stopped run")
    killed = json.loads((root / "b/medium/run.json").read_text()) | {"returncode": 137}
    (root / "b/medium/run.json").write_text(json.dumps(killed))
    (root / "c/medium/run.json").write_text('{"case": "c/med')
    before = len(engine.runs())

    records = runner.run_queue(root, chains("abcd"), preparer(root), workers=4, engine=command)
    assert sorted(engine.runs()[before:]) == ["a/medium", "b/medium", "c/medium"]
    assert not (root / "a/medium/leftover").exists()
    assert sorted(r["case"] for r in records) == sorted(
        f"{name}/{level}" for name in "abcd" for level in ("coarse", "medium")
    )
    assert all(r["returncode"] == 0 for r in records)


def test_a_failed_level_ends_its_case_and_stays_failed_when_the_queue_starts_again(
    tmp_path: Path, engine: Engine
):
    root = tmp_path / "build"
    command = engine.path
    prepare = preparer(root, {"a/coarse": "FAIL"})
    records = runner.run_queue(root, chains("ab"), prepare, workers=2, engine=command)
    assert {r["case"]: r["returncode"] for r in records} == {
        "a/coarse": 13,
        "b/coarse": 0,
        "b/medium": 0,
    }
    before = len(engine.runs())
    again = runner.run_queue(root, chains("ab"), prepare, workers=2, engine=command)
    assert engine.runs()[before:] == []  # a failure is a result, not an interruption
    assert {r["case"]: r["returncode"] for r in again} == {
        r["case"]: r["returncode"] for r in records
    }


def test_containers_left_by_an_earlier_run_of_the_same_root_are_removed_first(
    tmp_path: Path, engine: Engine
):
    # A driver killed outright leaves its containers behind, some still solving (week 1 found
    # 24 after stopping a batch). Each fake container here is a process of its own.
    root = tmp_path / "build"
    stale = subprocess.Popen(["sleep", "60"])
    other = subprocess.Popen(["sleep", "60"])
    mine = engine.plant("stale", root.resolve(), stale)
    theirs = engine.plant("other", tmp_path / "elsewhere", other)
    try:
        runner.run_queue(root, chains("a"), preparer(root), workers=1, engine=engine.path)
        assert stale.wait(timeout=5) == -9
        assert not mine.exists()
        assert other.poll() is None and theirs.exists()
        assert engine.calls().index("rm stale") < engine.calls().index(
            next(call for call in engine.calls() if call.startswith("run "))
        )
    finally:
        for process in (stale, other):
            process.kill()
            process.wait()


def test_a_case_whose_set_up_fails_ends_alone_and_is_logged(
    tmp_path: Path, engine: Engine, caplog: pytest.LogCaptureFixture
):
    root = tmp_path / "build"
    write = preparer(root)

    def prepare(job: runner.Job) -> None:
        if job.case == "a/coarse":
            raise ValueError("the grid folds")
        write(job)

    records = runner.run_queue(root, chains("ab"), prepare, workers=2, engine=engine.path)
    assert sorted(r["case"] for r in records) == ["b/coarse", "b/medium"]
    assert "a/coarse" in caplog.text and "the grid folds" in caplog.text


def test_a_second_queue_on_the_same_root_refuses_to_start_and_leaves_the_first_alone(
    tmp_path: Path, engine: Engine
):
    root = tmp_path / "build"
    first: list[list[runner.Record]] = []
    prepare = preparer(root, {"a/coarse": "HANG"})
    thread = threading.Thread(
        target=lambda: first.append(
            runner.run_queue(root, chains("a"), prepare, workers=1, engine=engine.path)
        )
    )
    thread.start()
    try:
        wait_for(engine.state / "hanging")
        with pytest.raises(RuntimeError, match="another queue"):
            runner.run_queue(root, chains("b"), preparer(root), workers=1, engine=engine.path)
        assert len(runner.containers(root.resolve(), engine.path)) == 1  # still solving
        assert engine.runs() == ["a/coarse"]
        assert not any(call.startswith("rm ") for call in engine.calls())
    finally:
        runner.kill_containers(root.resolve(), engine.path)
        thread.join(timeout=10)
    assert [r["case"] for r in first[0]] == ["a/coarse"]
    # Once the first has returned, a queue starts on the root again.
    runner.run_queue(root, chains("b"), preparer(root), workers=1, engine=engine.path)
    assert engine.runs()[-2:] == ["b/coarse", "b/medium"]


def test_a_stop_signal_during_a_level_s_set_up_starts_no_solver(tmp_path: Path, engine: Engine):
    root = tmp_path / "build"
    write = preparer(root)

    def prepare(job: runner.Job) -> None:
        write(job)
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(0.5)  # the main thread takes the signal meanwhile

    with stand_in_for_sigterm() as caught:
        records = runner.run_queue(root, chains("a"), prepare, workers=1, engine=engine.path)
    assert caught == []
    assert engine.runs() == [] and records == []
    assert not (root / "a/coarse/run.json").exists()  # so a later queue sets it up again


def test_a_stop_signal_still_stops_the_queue_when_the_engine_fails_to_answer_once(
    tmp_path: Path, engine: Engine
):
    # Were the failure to escape, the queue would wait for its unkilled solvers to finish: hours.
    root = tmp_path / "build"

    def stop_once_solving() -> None:
        wait_for(engine.state / "hanging")
        (engine.state / "ps-fails").touch()
        os.kill(os.getpid(), signal.SIGTERM)

    with stand_in_for_sigterm() as caught:
        threading.Thread(target=stop_once_solving, daemon=True).start()
        clock = time.monotonic()
        prepare = preparer(root, {"a/coarse": "HANG"})
        records = runner.run_queue(root, chains("a"), prepare, workers=1, engine=engine.path)
        elapsed = time.monotonic() - clock
    assert caught == []
    assert elapsed < 15.0  # the stand-in solver would run 30 s
    assert [r["case"] for r in records] == ["a/coarse"]
    assert records[0]["returncode"] not in runner.FINAL
    assert runner.containers(root.resolve(), engine.path) == []


def test_a_stop_signal_kills_the_running_containers_and_starts_nothing_new(
    tmp_path: Path, engine: Engine
):
    root = tmp_path / "build"
    command = engine.path
    caught: list[int] = []

    def guard(signum: int, frame: object) -> None:  # stands in for the default: terminate
        caught.append(signum)

    def stop_once_solving() -> None:
        deadline = time.monotonic() + 10.0
        while not (engine.state / "hanging").exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        os.kill(os.getpid(), signal.SIGTERM)

    original = signal.signal(signal.SIGTERM, guard)
    try:
        threading.Thread(target=stop_once_solving, daemon=True).start()
        prepare = preparer(root, {"a/coarse": "HANG"})
        records = runner.run_queue(root, chains("ab"), prepare, workers=1, engine=command)
        assert caught == []  # the queue took the signal
        assert signal.getsignal(signal.SIGTERM) is guard  # and gave it back
    finally:
        signal.signal(signal.SIGTERM, original)
    assert engine.runs() == ["a/coarse"]  # b waited for a free slot and never started
    assert [r["case"] for r in records] == ["a/coarse"]
    assert records[0]["returncode"] not in runner.FINAL  # so a later queue runs it again
    assert runner.containers(root.resolve(), command) == []


def test_a_queue_tells_its_caller_whether_a_stop_signal_came(tmp_path: Path, engine: Engine):
    # A caller with more to run after the queue (the dataset driver's run-ons) must know that
    # the queue was stopped rather than finished, or it would start the next part after a stop.
    finished = threading.Event()
    runner.run_queue(
        tmp_path / "one", chains("a"), preparer(tmp_path / "one"), 1, engine.path, stop=finished
    )
    assert not finished.is_set()

    root = tmp_path / "two"
    stopped = threading.Event()

    def stop_once_solving() -> None:
        wait_for(engine.state / "hanging")
        os.kill(os.getpid(), signal.SIGTERM)

    with stand_in_for_sigterm() as caught:
        threading.Thread(target=stop_once_solving, daemon=True).start()
        prepare = preparer(root, {"b/coarse": "HANG"})
        runner.run_queue(root, chains("b"), prepare, 1, engine.path, stop=stopped)
    assert caught == [] and stopped.is_set()
