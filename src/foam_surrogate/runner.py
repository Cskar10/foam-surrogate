"""Run OpenFOAM cases in the pinned container, one serial solver per case, several at a time.

Every case of a study lives under one root folder, which is mounted in the container. A case
may start from another case's converged fields (a coarser level of the same family, see
``foam_surrogate.fields``); that only shortens the iteration, the converged answer does not
depend on it. Each run leaves the solver logs and a ``run.json`` with the timings beside the
case. A finished case can be run on from its own latest time (``Job.resume``); its ``run.json``
then holds the totals and one entry per segment. ``collect`` copies the part of a solved case that
a study commits.

Return codes besides the container's own: 12, the mesh has inverted cells or wrongly oriented
faces and the solver was not started; 13, the solver failed.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from foam_surrogate import fields

#: What ``run`` records about one job, as written to ``run.json``.
Record = dict[str, Any]

#: OpenFOAM v2512, pinned by digest (the image foam-verify's studies use).
IMAGE = (
    "docker.io/opencfd/openfoam-default"
    "@sha256:33fb575aa9980d2bc42fd58c75ae698c489293ba30c991380fe3f899c622f319"
)
BASHRC = "/usr/lib/openfoam/openfoam2512/etc/bashrc"

_EXECUTION = re.compile(r"^ExecutionTime = ([0-9.eE+-]+) s", re.MULTILINE)
_ITERATION = re.compile(r"^Time = (\S+)", re.MULTILINE)


#: What ``run.json`` records about each segment of a run that was resumed.
_SEGMENT = (
    "returncode",
    "started_unix",
    "wall_seconds",
    "solver_seconds",
    "iterations",
    "last_time",
    "converged",
)


@dataclass(frozen=True)
class Job:
    """One case, by its folder name under the root, and the case it starts from, if any.

    ``resume`` runs a finished case on from its own latest time, once its ``controlDict`` has a
    later end time: the mesh is not checked again, and the solver log gets the time it starts
    from as a suffix, so the earlier log is kept.
    """

    case: str
    start_from: str | None = None
    solver: str = "simpleFoam"
    resume: bool = False

    def __post_init__(self) -> None:
        if self.resume and self.start_from is not None:
            raise ValueError("a resumed case starts from its own latest time")


def execution_times(log: str) -> list[float]:
    """OpenFOAM's ExecutionTime after each iteration of a solver log: the solver's CPU seconds."""
    return [float(seconds) for seconds in _EXECUTION.findall(log)]


def log_name(job: Job, resumed_from: str | None = None) -> str:
    """The solver log of a job: ``log.<solver>``, or ``log.<solver>.from<time>`` when resumed."""
    return f"log.{job.solver}" + ("" if resumed_from is None else f".from{resumed_from}")


def script(job: Job, log: str | None = None) -> str:
    """The bash script that checks the mesh of one case and solves it in the container."""
    lines = [f"source {BASHRC}", "set -uo pipefail", f"cd /work/{job.case}"]
    if not job.resume:
        # The aspect-ratio check fails by design; keep going. Inverted cells or wrongly
        # oriented faces would stop the solver at its first iteration: stop here instead.
        lines.append("checkMesh > log.checkMesh 2>&1")
        lines.append(
            "if grep -q -e 'Zero or negative cell volume' -e 'incorrectly oriented' "
            "log.checkMesh; then exit 12; fi"
        )
    lines.append(f"{job.solver} > {log or log_name(job)} 2>&1 || exit 13")
    return "\n".join(lines) + "\n"


def command(root: Path, job: Job, engine: str = "podman", log: str | None = None) -> list[str]:
    """The container command for one job. ``:z`` relabels the mount on SELinux hosts."""
    return [
        engine,
        "run",
        "--rm",
        "-v",
        f"{root}:/work:z",
        "-w",
        "/work",
        "--entrypoint",
        "/bin/bash",
        IMAGE,
        "-c",
        script(job, log),
    ]


def joined(earlier: Record, latest: Record, resumed_from: str) -> Record:
    """The record of a resumed run: totals over its segments, and the segments themselves."""
    first = {"from_time": "0", **{key: earlier[key] for key in _SEGMENT}}
    segments: list[Record] = [*earlier.get("segments", [first])]
    segments.append({"from_time": resumed_from, **{key: latest[key] for key in _SEGMENT}})
    seconds = [segment["solver_seconds"] for segment in segments]
    return {
        **latest,
        "start_from": earlier["start_from"],
        "started_unix": earlier["started_unix"],
        "wall_seconds": round(sum(segment["wall_seconds"] for segment in segments), 1),
        "solver_seconds": None if None in seconds else round(sum(seconds), 2),
        "iterations": sum(segment["iterations"] for segment in segments),
        "segments": segments,
    }


def resumable(case: Path, job: Job) -> tuple[str, Record]:
    """The time a resumed job starts from, and the record of the run so far."""
    resumed_from = fields.latest_time(case).name
    earlier: Record = json.loads((case / "run.json").read_text())
    if resumed_from == "0" or earlier["returncode"] != 0:
        raise ValueError(f"{case} has no finished run to resume")
    if earlier["image"] != IMAGE or earlier["solver"] != job.solver:
        raise ValueError(f"{case} was run with another solver or image")
    return resumed_from, earlier


def cpu_model() -> str:
    """The processor's model name, which a run's record carries instead of a host name."""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def run(root: str | Path, job: Job, engine: str = "podman") -> Record:
    """Run one job to completion and write ``run.json`` in its case folder."""
    root = Path(root).resolve()
    case = root / job.case
    resumed: tuple[str, Record] | None = None
    if job.resume:
        resumed = resumable(case, job)
    elif job.start_from is not None:
        fields.initialise(root / job.start_from, case)
    log = case / log_name(job, None if resumed is None else resumed[0])
    started = time.time()
    clock = time.monotonic()
    done = subprocess.run(
        command(root, job, engine, log.name), capture_output=True, text=True, check=False
    )
    wall = time.monotonic() - clock

    text = log.read_text(errors="replace") if log.exists() else ""
    execution = execution_times(text)
    iterations = _ITERATION.findall(text)
    record: Record = {
        "case": job.case,
        "start_from": job.start_from,
        "solver": job.solver,
        "returncode": done.returncode,
        "started_unix": round(started, 1),
        "wall_seconds": round(wall, 1),
        "solver_seconds": execution[-1] if execution else None,
        "iterations": len(iterations),
        "last_time": iterations[-1] if iterations else None,
        "converged": "SIMPLE solution converged" in text,
        "image": IMAGE,
        "cpu": cpu_model(),
        "cpu_count": os.cpu_count(),
    }
    if resumed is not None:
        record = joined(resumed[1], record, resumed[0])
    (case / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    if done.returncode != 0:
        (case / "log.container").write_text(done.stdout + done.stderr)
    return record


def run_chains(
    root: str | Path, chains: Sequence[Sequence[Job]], workers: int, engine: str = "podman"
) -> list[Record]:
    """Run chains of jobs: the jobs of a chain in order, ``workers`` chains at a time.

    A chain stops at its first failed job, because the later ones start from it.
    """

    def one(chain: Sequence[Job]) -> list[Record]:
        records: list[Record] = []
        for job in chain:
            records.append(run(root, job, engine))
            if records[-1]["returncode"] != 0:
                break
        return records

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        return [record for records in pool.map(one, chains) for record in records]


def _owner_header(src: Path, dst: Path) -> None:
    """The header of the owner file, which carries the cell count foam-verify reads."""
    with src.open() as f:
        head: list[str] = []
        for line in f:
            head.append(line)
            if line.startswith("// * *"):
                break
    note = "\n// The list is omitted: generate.py setup rebuilds the mesh.\n"
    dst.write_text("".join(head) + note)


def _thin(path: Path, every: int = 10) -> None:
    """Keep the header, every ``every``-th iteration and the last one of a history file."""
    lines = path.read_text().splitlines(keepends=True)
    data = [k for k, line in enumerate(lines) if not line.startswith("#")]
    keep = {k for k in data if int(lines[k].split()[0]) % every == 0} | set(data[-1:])
    path.write_text("".join(line for k, line in enumerate(lines) if k in keep or k not in data))


def collect(src: Path, dst: Path) -> None:
    """Copy what is committed of one solved case: its set-up, histories, logs and run record.

    The force coefficients are kept at every iteration. The solver's residuals are kept at
    every tenth iteration, and the long solver logs at their first 80 and last 120 lines.
    """
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    shutil.copytree(src / "system", dst / "system")
    initial = src / "0.orig" if (src / "0.orig").exists() else src / "0"
    shutil.copytree(initial, dst / "0")
    (dst / "constant" / "polyMesh").mkdir(parents=True)
    for name in ("transportProperties", "thermophysicalProperties", "turbulenceProperties"):
        if (src / "constant" / name).exists():
            shutil.copy2(src / "constant" / name, dst / "constant" / name)
    shutil.copy2(src / "constant/polyMesh/boundary", dst / "constant/polyMesh/boundary")
    _owner_header(src / "constant/polyMesh/owner", dst / "constant/polyMesh/owner")
    shutil.copytree(src / "postProcessing", dst / "postProcessing")
    for residuals in dst.glob("postProcessing/residuals/*/solverInfo.dat"):
        _thin(residuals)
    for name in ("run.json", "grid.json"):
        shutil.copy2(src / name, dst / name)
    for log in sorted(src.glob("log.*")):
        text = log.read_text(errors="replace").splitlines(keepends=True)
        if len(text) > 400:  # keep the header and the end of the long solver log
            text = text[:80] + ["...\n"] + text[-120:]
        (dst / log.name).write_text("".join(text))
