"""Run OpenFOAM cases in the pinned container, one serial solver per case, several at a time.

Every case of a study lives under one root folder, which is mounted in the container. A case
may start from another case's converged fields (a coarser level of the same family, see
``foam_surrogate.fields``); that only shortens the iteration, the converged answer does not
depend on it. Each run leaves the solver logs and a ``run.json`` with the timings beside the
case. A finished case can be run on from its own latest time (``Job.resume``); its ``run.json``
then holds the totals and one entry per segment. ``collect`` copies the part of a solved case that
a study commits.

``run_chains`` runs a study's chains of levels several at a time. ``run_queue`` does the same for
a run of days: it writes each case just before it runs, skips what an earlier queue finished,
redoes what it left part-way, and stops cleanly on SIGTERM. Every container carries a label
naming its root, so that the containers of a queue can be found and killed.

Return codes besides the container's own: 12 (``MESH_REFUSED``), the mesh has inverted cells or
wrongly oriented faces and the solver was not started; 13 (``SOLVER_FAILED``), the solver failed.
A job killed with SIGKILL gives 137 (``KILLED``), whether the queue killed its container or the
out-of-memory killer its solver, and one whose solver was sent SIGTERM gives 143
(``TERMINATED``), as a shutdown stops every process of a container: neither is a result, and the
job is done again.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import platform
import re
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import Any

from foam_surrogate import fields

#: What ``run`` records about one job, as written to ``run.json``.
Record = dict[str, Any]

log = logging.getLogger(__name__)

#: OpenFOAM v2512, pinned by digest (the image foam-verify's studies use).
IMAGE = (
    "docker.io/opencfd/openfoam-default"
    "@sha256:33fb575aa9980d2bc42fd58c75ae698c489293ba30c991380fe3f899c622f319"
)
BASHRC = "/usr/lib/openfoam/openfoam2512/etc/bashrc"

#: Every container carries this label, valued with the root folder of its cases, so that the
#: containers of one root can be found again (``run_queue``).
LABEL = "foam-surrogate.root"
#: Return codes of a job besides the solver's own: the mesh has inverted cells or wrongly
#: oriented faces and the solver was not started; the solver failed; the job was killed (SIGKILL,
#: from the queue or the out-of-memory killer: the container's code, or the solver's own); the
#: solver was sent SIGTERM (a shutdown sends it to every process of a container; bash, the
#: container's first process, ignores it and goes on to report the solver's code).
MESH_REFUSED = 12
SOLVER_FAILED = 13
KILLED = 137
TERMINATED = 143
#: The codes that end a job for good: a result, even a failed one. Any other code (a killed job,
#: an engine that could not start a container) leaves the job to be done again.
FINAL = (0, MESH_REFUSED, SOLVER_FAILED)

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
            f"log.checkMesh; then exit {MESH_REFUSED}; fi"
        )
    # A solver killed with SIGKILL (the out-of-memory killer) or sent SIGTERM (a shutdown) did
    # not fail: keep its code.
    lines.append(
        f"{job.solver} > {log or log_name(job)} 2>&1 || "
        f"{{ s=$?; case $s in {KILLED}|{TERMINATED}) exit $s;; esac; exit {SOLVER_FAILED}; }}"
    )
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
        "--label",
        f"{LABEL}={root}",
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


def containers(root: Path, engine: str = "podman") -> list[str]:
    """The engine's containers of ``root``, running or not."""
    listing = [engine, "ps", "-a", "-q", "--filter", f"label={LABEL}={root}"]
    return subprocess.run(listing, capture_output=True, text=True, check=True).stdout.split()


def kill_containers(root: Path, engine: str = "podman") -> None:
    """Kill the running containers of ``root`` (SIGKILL: bash, as the container's first
    process, ignores SIGTERM). An engine that cannot be asked is logged, not raised: the queue
    asks again a second later."""
    try:
        found = containers(root, engine)
        if found:
            subprocess.run([engine, "kill", *found], capture_output=True, check=False)
    except (OSError, subprocess.SubprocessError) as error:
        log.warning("could not kill the containers of %s: %s", root, error)


def remove_containers(root: Path, engine: str = "podman") -> int:
    """Kill and remove the containers of ``root``; how many there were."""
    found = containers(root, engine)
    if found:
        subprocess.run([engine, "rm", "-f", "-t", "0", *found], capture_output=True, check=False)
    return len(found)


def final_record(case: Path) -> Record | None:
    """The record of a case's run if the run ended for good (``FINAL``), else None.

    A record that cannot be read (its writer killed part-way) counts as no record.
    """
    try:
        record: Record = json.loads((case / "run.json").read_text())
        return record if record["returncode"] in FINAL else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def run_queue(
    root: str | Path,
    chains: Sequence[Sequence[Job]],
    prepare: Callable[[Job], None],
    workers: int,
    engine: str = "podman",
    stop: threading.Event | None = None,
) -> list[Record]:
    """Run chains of jobs as ``run_chains`` does, so that a queue that was stopped can be
    started again and go on where it was.

    - One queue at a time on a root: a second one raises RuntimeError before it touches
      anything. Then any container left by an earlier queue of the root (one killed outright
      leaves them solving) is killed and removed.
    - A job whose case holds the record of a run that ended for good (``FINAL``) is not run
      again: its record stands, so a failed one still ends its chain. Any other job's case
      folder is deleted and written again by ``prepare(job)`` just before the job runs, so a
      level stopped part-way starts over.
    - A job whose set-up or run raises ends its chain alone; the error is logged.
    - SIGTERM or SIGINT (when called from the main thread): no new job starts, a level whose
      set-up was under way is left unrun, and within about a second the running containers are
      killed, which leaves their jobs to be done again; the queue then returns the records so
      far. The handlers in place before are restored on return. ``stop``, if given, is the event
      the signal sets, so the caller can tell a stopped queue from a finished one.

    Each job that ends is logged, with how many of the queue's jobs have ended; a job that ends
    without a result (``FINAL``) is logged as a warning.
    """
    root = Path(root).resolve()
    with _sole_queue(root):
        return _queue(root, chains, prepare, workers, engine, stop or threading.Event())


@contextmanager
def _sole_queue(root: Path) -> Generator[None]:
    """Hold ``root`` for one queue. The lock goes with the process, so a queue killed outright
    leaves none behind."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".queue.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"another queue is running on {root}") from None
        yield


def _queue(
    root: Path,
    chains: Sequence[Sequence[Job]],
    prepare: Callable[[Job], None],
    workers: int,
    engine: str,
    stop: threading.Event,
) -> list[Record]:
    """The body of ``run_queue``, on a root it holds."""
    removed = remove_containers(root, engine)
    if removed:
        log.warning("removed %d containers left by an earlier run of %s", removed, root)
    signals: list[int] = []
    total = sum(len(chain) for chain in chains)
    done = [0]
    lock = threading.Lock()

    def one_more_done() -> int:
        with lock:
            done[0] += 1
            return done[0]

    def one(chain: Sequence[Job]) -> list[Record]:
        records: list[Record] = []
        for job in chain:
            if stop.is_set():
                break
            record = final_record(root / job.case)
            if record is not None:
                one_more_done()  # by an earlier queue
            else:
                try:
                    if (root / job.case).exists():
                        shutil.rmtree(root / job.case)
                    prepare(job)
                    if stop.is_set():  # the signal came during the set-up
                        break
                    record = run(root, job, engine)
                except Exception:
                    log.exception("%s: failed outside the solver; its case stops here", job.case)
                    break
                code = record["returncode"]
                if code in FINAL:
                    so_far = one_more_done()
                    log.info(
                        "%s: return code %d, %d iterations, %s s (%d of the queue's %d done)",
                        job.case,
                        code,
                        record["iterations"],
                        record["solver_seconds"],
                        so_far,
                        total,
                    )
                else:
                    log.warning(
                        "%s: return code %d, no result; left for the next queue", job.case, code
                    )
            records.append(record)
            if record["returncode"] != 0:
                break
        return records

    def on_signal(signum: int, frame: FrameType | None) -> None:
        # Only the flag: the loop below kills the containers, where a failure can be retried.
        signals.append(signum)
        stop.set()

    previous: dict[int, Any] = {}
    if threading.current_thread() is threading.main_thread():
        for signum in (signal.SIGTERM, signal.SIGINT):
            previous[signum] = signal.signal(signum, on_signal)
    try:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = [pool.submit(one, chain) for chain in chains]
            pending = set(futures)
            announced = False
            try:
                while pending:
                    _, pending = wait(pending, timeout=1.0)
                    if stop.is_set():  # again each second: a container may have been starting
                        if not announced:
                            log.warning(
                                "signal %d: no new jobs; killing the containers", signals[0]
                            )
                            announced = True
                        kill_containers(root, engine)
            except BaseException:
                # Leaving the pool waits for its jobs: kill their containers first.
                stop.set()
                kill_containers(root, engine)
                raise
            return [record for future in futures for record in future.result()]
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
        if stop.is_set():
            try:
                remove_containers(root, engine)
            except (OSError, subprocess.SubprocessError) as error:
                log.warning("could not remove the containers of %s: %s", root, error)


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
