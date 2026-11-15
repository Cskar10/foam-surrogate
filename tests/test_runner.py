"""The container runner: the script of a job and the record of a run, resumed or not."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from foam_surrogate import runner


def record(**changes: object) -> runner.Record:
    base: runner.Record = {
        "case": "alpha00/coarse",
        "start_from": None,
        "solver": "simpleFoam",
        "returncode": 0,
        "started_unix": 100.0,
        "wall_seconds": 303.7,
        "solver_seconds": 302.97,
        "iterations": 4000,
        "last_time": "4000",
        "converged": False,
        "image": runner.IMAGE,
        "cpu": "somewhere",
        "cpu_count": 24,
    }
    return base | changes


def test_a_resumed_job_keeps_the_first_log_and_skips_the_mesh_check():
    job = runner.Job("alpha00/coarse", resume=True)
    assert runner.log_name(job) == "log.simpleFoam"
    assert runner.log_name(job, "4000") == "log.simpleFoam.from4000"
    text = runner.script(job, runner.log_name(job, "4000"))
    assert "checkMesh" not in text
    assert "simpleFoam > log.simpleFoam.from4000 2>&1" in text
    assert "checkMesh" in runner.script(runner.Job("alpha00/coarse"))
    with pytest.raises(ValueError, match="own latest time"):
        runner.Job("alpha00/medium", start_from="alpha00/coarse", resume=True)


def test_a_mesh_with_inverted_cells_stops_the_job_before_the_solver():
    lines = runner.script(runner.Job("case")).splitlines()
    check = lines.index("checkMesh > log.checkMesh 2>&1")
    guard = lines[check + 1]
    # checkMesh's words for negative cell volumes and for wrongly oriented face pyramids.
    assert "'Zero or negative cell volume'" in guard and "'incorrectly oriented'" in guard
    assert guard.endswith("then exit 12; fi")
    assert lines[check + 2].startswith("simpleFoam ")


@pytest.mark.parametrize(
    "ending, code",
    [
        ("exit 0", 0),
        ("exit 1", 13),
        ("kill -FPE $$", 13),
        ("kill -KILL $$", 137),
        ("kill -TERM $$", 143),
    ],
    ids=["solved", "fatal-error", "floating-point-exception", "killed", "terminated"],
)
def test_a_solver_killed_from_outside_is_not_recorded_as_a_failed_solver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ending: str, code: int
):
    # The job's own script, run by bash with a stand-in solver: a solver that fails (an error, a
    # floating-point exception) ends the job with 13; one killed with SIGKILL (the out-of-memory
    # killer) keeps 137, the code of a container the queue killed, and one sent SIGTERM (a
    # shutdown stops every process of a container so) keeps 143: the level is done again.
    if Path(runner.BASHRC).exists():
        pytest.skip("OpenFOAM's own solver would come first on the PATH")
    stand_in = tmp_path / "bin" / "simpleFoam"
    stand_in.parent.mkdir()
    stand_in.write_text(f"#!/bin/sh\n{ending}\n")
    stand_in.chmod(0o755)
    monkeypatch.setenv("PATH", f"{stand_in.parent}:{os.environ['PATH']}")
    text = runner.script(runner.Job("case", resume=True), "log.simpleFoam")
    done = subprocess.run(["bash", "-c", text], cwd=tmp_path, capture_output=True, check=False)
    assert done.returncode == code
    assert (code in runner.FINAL) == (code not in (137, 143))


def test_record_of_a_resumed_run_holds_totals_and_segments():
    first = record()
    second = record(
        started_unix=900.0, wall_seconds=1100.2, solver_seconds=1098.5, iterations=20000,
        last_time="24000", cpu="elsewhere",
    )  # fmt: skip
    joined = runner.joined(first, second, "4000")
    assert joined["iterations"] == 24000 and joined["last_time"] == "24000"
    assert joined["solver_seconds"] == pytest.approx(1401.47)
    assert joined["wall_seconds"] == pytest.approx(1403.9)
    assert joined["started_unix"] == 100.0 and joined["cpu"] == "elsewhere"
    assert [s["from_time"] for s in joined["segments"]] == ["0", "4000"]
    assert [s["iterations"] for s in joined["segments"]] == [4000, 20000]
    # A second resume adds a third segment and keeps the first two as they were.
    third = record(started_unix=5000.0, wall_seconds=10.0, solver_seconds=None, iterations=100,
                   last_time="24100")  # fmt: skip
    again = runner.joined(joined, third, "24000")
    assert again["segments"][:2] == joined["segments"]
    assert again["iterations"] == 24100 and again["solver_seconds"] is None


def test_only_a_finished_run_with_the_same_solver_and_image_is_resumed(tmp_path: Path):
    job = runner.Job("case", resume=True)
    case = tmp_path / "case"
    for time in ("0", "3000", "constant"):
        (case / time).mkdir(parents=True)
    (case / "run.json").write_text(json.dumps(record()))
    assert runner.resumable(case, job) == ("3000", record())
    (case / "12000").mkdir()  # the latest time is the largest number, not the last name
    assert runner.resumable(case, job)[0] == "12000"

    (case / "run.json").write_text(json.dumps(record(returncode=13)))
    with pytest.raises(ValueError, match="no finished run"):
        runner.resumable(case, job)
    (case / "run.json").write_text(json.dumps(record(image="another image")))
    with pytest.raises(ValueError, match="another solver or image"):
        runner.resumable(case, job)
    (case / "run.json").write_text(json.dumps(record()))
    with pytest.raises(ValueError, match="another solver or image"):
        runner.resumable(case, runner.Job("case", solver="rhoSimpleFoam", resume=True))

    fresh = tmp_path / "fresh"
    (fresh / "0").mkdir(parents=True)
    (fresh / "run.json").write_text(json.dumps(record()))
    with pytest.raises(ValueError, match="no finished run"):
        runner.resumable(fresh, runner.Job("fresh", resume=True))


def test_a_run_record_names_the_cpu_and_no_host():
    assert runner.cpu_model()
    studies = Path(__file__).resolve().parent.parent / "studies"
    committed = [p for p in sorted(studies.glob("**/run.json")) if "build" not in p.parts]
    assert committed
    for path in committed:
        record: runner.Record = json.loads(path.read_text())
        assert "host" not in record, path
        assert record["cpu"], path
