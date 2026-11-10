"""Run OpenFOAM cases in the pinned container, one serial solver per case, several at a time.

Every case of a study lives under one root folder, which is mounted in the container. A case
may start from another case's converged fields (a coarser level of the same family, see
``foam_surrogate.fields``); that only shortens the iteration, the converged answer does not
depend on it. Each run leaves the solver logs and a ``run.json`` with the timings beside the
case.
"""

from __future__ import annotations

import json
import os
import platform
import re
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


@dataclass(frozen=True)
class Job:
    """One case, by its folder name under the root, and the case it starts from, if any."""

    case: str
    start_from: str | None = None
    solver: str = "simpleFoam"


def script(job: Job) -> str:
    """The bash script that checks the mesh of one case and solves it in the container."""
    lines = [
        f"source {BASHRC}",
        "set -uo pipefail",
        f"cd /work/{job.case}",
        "checkMesh > log.checkMesh 2>&1",  # the aspect-ratio check fails by design; keep going
        f"{job.solver} > log.{job.solver} 2>&1 || exit 13",
    ]
    return "\n".join(lines) + "\n"


def command(root: Path, job: Job, engine: str = "podman") -> list[str]:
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
        script(job),
    ]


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
    if job.start_from is not None:
        fields.initialise(root / job.start_from, case)
    started = time.time()
    clock = time.monotonic()
    done = subprocess.run(command(root, job, engine), capture_output=True, text=True, check=False)
    wall = time.monotonic() - clock

    log = case / f"log.{job.solver}"
    text = log.read_text(errors="replace") if log.exists() else ""
    execution = _EXECUTION.findall(text)
    iterations = _ITERATION.findall(text)
    record: Record = {
        "case": job.case,
        "start_from": job.start_from,
        "solver": job.solver,
        "returncode": done.returncode,
        "started_unix": round(started, 1),
        "wall_seconds": round(wall, 1),
        "solver_seconds": float(execution[-1]) if execution else None,
        "iterations": len(iterations),
        "last_time": iterations[-1] if iterations else None,
        "converged": "SIMPLE solution converged" in text,
        "image": IMAGE,
        "cpu": cpu_model(),
        "cpu_count": os.cpu_count(),
    }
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
