"""S2's recipe search (prereg.md, "The surrogates"): each candidate recipe's member 0 trained on the
500 training cases and scored on the 50 validation cases, and the recipe its rule picks.

    uv run --extra ml python studies/surrogates/s2fit.py search     # build/s2/search/
    uv run --extra ml python studies/surrogates/s2fit.py search --smoke DIR --train 8 \\
        --validation 4 --epochs 2 --candidates base                 # a few cases, elsewhere

S2's inputs come from each case's fine grid, rebuilt in memory from its manifest row, and its
set-up alone (``s2.points`` and ``s2.inputs``); its targets from the cache of the solved fields
that ``fields.py cache`` writes, refused unless its cells and faces are the grid's. Only the
training and validation rows that head the manifest are parsed. Inputs and outputs are scaled by
the training cases' means and standard deviations.

The candidates (``s2.CANDIDATES``, in their order) and the rule (``s2.pick`` of ``s2.score``) are
fixed in the code before the search runs. Each candidate's member 0 trains for
``s2.SEARCH_EPOCHS`` epochs (``s2train.train``); its Cl and Cd on each validation case are
integrated from its prediction at the section's faces, given every point of the case at once. A
candidate whose loss over an epoch, or whose Cl or Cd on a validation case, is not finite is left
out, and the others go on. The chosen recipe then trains S2's five members for ``s2.EPOCHS``
epochs.

The official search (``OUT``) runs only on the GPU, from a commit that is pushed, with no tracked
file modified and no file of the code (``SOURCES``) left out of it. A search is one run: its
commit, its machine and libraries, the cache it reads (each file's SHA-256, checked as the file is
read, with the cache's lock held shared throughout so that no cache run swaps in another), its
cases and its candidates, all in ``run.json``. Each candidate's start and record name all of them
but the candidates; each checkpoint and member, its recipe, number, size and training cases, and
the run's commit, machine and cache. Every candidate's files, and every box the candidates left to
train need, are checked before any is trained. Stopped part-way, a search resumes only as the same
run; a candidate already searched is read back only if its member is the one its record names.
Each invocation that trains keeps its CPU time (its own and its workers'), wall time and GPU time
(its wall time, on the GPU) in ``attempts/``, noted after every epoch, and the choice sums them.
"""

# torch annotates some of its own functions only in part.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import argparse
import contextlib
import ctypes
import datetime
import fcntl
import hashlib
import importlib.util
import io
import json
import math
import multiprocessing
import os
import platform
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import ModuleType
from typing import Any, NamedTuple, cast

import numpy as np

from foam_surrogate import manifest, s2, s2train
from foam_surrogate.cgrid import LEVELS, CGrid, generate
from foam_surrogate.runner import cpu_model

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
DATASET = HERE.parent / "dataset"
CACHE = HERE / "build" / "fields"
OUT = HERE / "build" / "s2" / "search"
SETS = manifest.SETS
MULTIPLIER = LEVELS["fine"]
SIZE = s2train.SIZE
CANDIDATES = s2.CANDIDATES
#: The code the search runs, as paths in the repository: a file under them that git neither
#: tracks nor ignores keeps the official search from starting.
SOURCES = ("src", "studies", "pyproject.toml", "uv.lock")
#: Processes that build the cases' points from their grids and take the cache's SHA-256s.
WORKERS = 8
RUN = "run.json"
ATTEMPTS = "attempts"
RECORD = "record.json"
STARTED = "started.json"
CHOICE = "choice.json"
RULE = (
    "the lowest mean of the validation RMSEs of standardised Cl and Cd; a candidate whose loss "
    "or score is not finite left out; a tie to the one listed first"
)


def fields() -> ModuleType:
    """S2's data script, for its manifest rows' cases and the dataset's grid family."""
    spec = importlib.util.spec_from_file_location("surrogates_fields", HERE / "fields.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {HERE / 'fields.py'}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


FIELDS = fields()


def grid_of(row: Mapping[str, str]) -> CGrid:
    """A case's fine grid, rebuilt in memory from its manifest row as the dataset built it."""
    case = FIELDS.case_of(row)
    return generate(FIELDS.dataset().section(case), FIELDS.dataset().FAMILY, MULTIPLIER)


class Prepared(NamedTuple):
    """A case ready for S2, unscaled: its inputs (``s2.inputs``: each point's position and
    features, float32), its section's area vectors, its cells' and faces' targets (float32), and
    its Cl and Cd of record. (A dataclass would not survive the importlib loading the tests use.)"""

    name: str
    alpha_deg: float
    x: np.ndarray[Any, np.dtype[np.float32]]
    area: s2.Array
    cells: np.ndarray[Any, np.dtype[np.float32]]
    faces: np.ndarray[Any, np.dtype[np.float32]]
    labels: tuple[float, float]


def digest(path: Path) -> str:
    """A file's SHA-256."""
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            sha.update(block)
    return sha.hexdigest()


def _end_with(parent: int) -> None:
    """A worker's start: it is killed when the search ends, as it inherits the search's locks and
    must not keep them; and it ends at once if the search has ended already."""
    libc = ctypes.CDLL(None, use_errno=True)
    death_signal = ctypes.c_int(1)  # PR_SET_PDEATHSIG
    unused = ctypes.c_ulong(0)
    libc.prctl(death_signal, ctypes.c_ulong(signal.SIGKILL), unused, unused, unused)
    if os.getppid() != parent:
        os._exit(1)


def pooled(function: Callable[[Any], Any], tasks: Sequence[Any], workers: int) -> list[Any]:
    """``function`` of each task, in order, by ``workers`` forked processes (or by this one), which
    end with this one."""
    if workers <= 1:
        return [function(task) for task in tasks]
    context = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(
        workers, mp_context=context, initializer=_end_with, initargs=(os.getpid(),)
    ) as pool:
        return list(pool.map(function, tasks, chunksize=4))


def cache_digests(cache: Path, names: Sequence[str], workers: int = 1) -> dict[str, str]:
    """The SHA-256 of each case's file in the cache, by case."""
    found = pooled(digest, [cache / f"{name}.npz" for name in names], workers)
    return dict(zip(names, found, strict=True))


def cache_identity(digests: Mapping[str, str]) -> str:
    """The cache a search reads, as one SHA-256: of each case's name and its file's SHA-256."""
    lines = "".join(f"{name} {value}\n" for name, value in digests.items())
    return hashlib.sha256(lines.encode()).hexdigest()


def prepare(task: tuple[dict[str, str], str, Path, str]) -> Prepared:
    """One case's points from its grid and set-up, and its targets from the cache, whose file must
    be the one whose SHA-256 the search took, of the row's case, with the row's Cl and Cd."""
    row, box, cache, expected = task
    case = FIELDS.case_of(row)
    found = s2.points(grid_of(row), case.alpha_deg, case.reynolds, s2.BOXES[box])
    labels = (float(row["Cl_fine"]), float(row["Cd_fine"]))
    path = cache / f"{case.name}.npz"
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"{path} has changed since the search took its SHA-256")
    with np.load(io.BytesIO(data)) as cached:
        named = (str(cached["name"]), str(cached["set"]))
        if named != (case.name, case.set):
            raise ValueError(f"{path} holds {named}, not {case.name}")
        if (float(cached["Cl"]), float(cached["Cd"])) != labels:
            raise ValueError(f"{path}: its Cl and Cd are not the manifest's")
        try:
            cells, faces = s2.targets(cached, found)
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from None
    return Prepared(
        name=case.name,
        alpha_deg=case.alpha_deg,
        x=s2.inputs(found),
        area=found.area,
        cells=cells.astype(np.float32),
        faces=faces.astype(np.float32),
        labels=labels,
    )


def prepared(
    rows: Sequence[dict[str, str]],
    box: str,
    cache: Path,
    digests: Mapping[str, str],
    workers: int,
) -> list[Prepared]:
    """The cases of ``rows``, in order, built by ``workers`` processes."""
    tasks = [(row, box, cache, digests[row["name"]]) for row in rows]
    return cast(list[Prepared], pooled(prepare, tasks, workers))


def scalings(train: Sequence[Prepared]) -> s2.Scalings:
    """The scalings, from the training cases' points alone."""
    return s2.Scalings(
        inputs=s2.Standard.of(p.x for p in train),
        cells=s2.Standard.of(p.cells for p in train),
        faces=s2.Standard.of(p.faces for p in train),
    )


def samples(cases: Sequence[Prepared], scaling: s2.Scalings, device: Any) -> list[s2train.Sample]:
    """The cases scaled, as the members take them, on ``device``: the inputs by
    ``Scalings.given``, the one path for training, validation and every later prediction."""
    return [
        s2train.Sample(
            name=p.name,
            x=s2train.to_tensor(scaling.given(p.x), device),
            cells=s2train.to_tensor(scaling.cells(p.cells.astype(np.float64)), device),
            faces=s2train.to_tensor(scaling.faces(p.faces.astype(np.float64)), device),
        )
        for p in cases
    ]


def validated(
    path: Path,
    cases: Sequence[Prepared],
    sampled: Sequence[s2train.Sample],
    scaling: s2.Scalings,
    precision: str,
    device: Any,
) -> list[dict[str, Any]]:
    """A member's Cl and Cd on each validation case, integrated from its prediction at the
    section's faces, given all of the case's points at once, beside the case's own; None where
    its prediction at the faces, or its Cl or Cd, is not finite."""
    net = s2train.load(path, SIZE, device)
    out: list[dict[str, Any]] = []
    for case, sample in zip(cases, sampled, strict=True):
        found = s2train.predict(net, sample.x, len(case.cells), scaling, precision)
        cl: float | None = None
        cd: float | None = None
        if np.isfinite(found.faces).all():
            cl, cd = s2train.lift_drag(case.area, case.alpha_deg, found.faces)
            if not (math.isfinite(cl) and math.isfinite(cd)):
                cl = cd = None
        out.append(
            {
                "name": case.name,
                "Cl": cl,
                "Cd": cd,
                "Cl_fine": case.labels[0],
                "Cd_fine": case.labels[1],
            }
        )
    return out


def spread(train: Sequence[Mapping[str, str]]) -> s2.Array:
    """The training cases' standard deviations (ddof = 0) of Cl and of Cd, the score's units."""
    labels = [[float(row["Cl_fine"]), float(row["Cd_fine"])] for row in train]
    return np.array(labels, dtype=np.float64).std(axis=0)


def scored(validation: Sequence[Mapping[str, Any]], std: s2.Array) -> float | None:
    """The candidate's score (``s2.score``), or None where it has no validation case or a value is
    not finite."""
    predicted = np.array([[v["Cl"], v["Cd"]] for v in validation], dtype=np.float64)
    actual = np.array([[v["Cl_fine"], v["Cd_fine"]] for v in validation], dtype=np.float64)
    if not validation or not np.isfinite(predicted).all():
        return None
    value = s2.score(predicted, actual, std)
    return value if math.isfinite(value) else None


def safe(value: object) -> object:
    """``value`` with each float that is not finite written as its name ("nan", "inf" or "-inf"),
    as strict JSON has no such numbers."""
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if isinstance(value, dict):
        return {key: safe(item) for key, item in cast(dict[str, object], value).items()}
    if isinstance(value, list | tuple):
        return [safe(item) for item in cast(Sequence[object], value)]
    return value


# ---------------------------------------------------------------------------------------------
# Where the search runs from


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()


def changed(repo: Path) -> list[str]:
    """The tracked files that differ from HEAD, in the index or in the working tree."""
    names = git(repo, "diff", "--name-only", "HEAD").splitlines()
    names += git(repo, "diff", "--name-only", "--cached", "HEAD").splitlines()
    return sorted(set(names))


def untracked(repo: Path) -> list[str]:
    """The files of the code (``SOURCES``) that git neither tracks nor ignores."""
    return git(repo, "ls-files", "--others", "--exclude-standard", "--", *SOURCES).splitlines()


def unready(repo: Path) -> list[str]:
    """What keeps the official search from starting: a tracked file that differs from HEAD, a
    file of the code that is not committed, and a HEAD that is not pushed (not in origin/main)."""
    found = [f"{name} differs from the commit" for name in changed(repo)]
    found += [f"{name} is not committed" for name in untracked(repo)]
    ancestor = ["git", "merge-base", "--is-ancestor", "HEAD", "origin/main"]
    if subprocess.run(ancestor, cwd=repo, capture_output=True).returncode != 0:
        found.append("HEAD is not pushed: not in origin/main")
    return found


def code_version(repo: Path) -> dict[str, Any]:
    """The commit the search runs from, and whether the code differs from it."""
    modified = bool(changed(repo) or untracked(repo))
    return {"commit": git(repo, "rev-parse", "HEAD"), "modified": modified}


def environment(device: Any) -> dict[str, Any]:
    """The machine and the libraries a search runs on; it resumes only on the same."""
    import physicsnemo
    import torch

    cuda = device.type == "cuda"
    return {
        "device": device.type,
        "gpu": torch.cuda.get_device_name(device) if cuda else None,
        "cpu": cpu_model(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if cuda else None,
        "physicsnemo": physicsnemo.__version__,
    }


@contextlib.contextmanager
def locked(folder: Path) -> Generator[None]:
    """One search at a time in ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"{folder}: another search holds it") from None
        yield


@contextlib.contextmanager
def reading(cache: Path) -> Generator[None]:
    """The cache's lock (``fields.py``'s), held shared while a search reads the cache: a cache run
    takes it alone, so none swaps in another cache under a search."""
    with cache.with_name(cache.name + ".lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"{cache}: a cache run is writing it") from None
        yield


def _write(path: Path, data: Mapping[str, Any]) -> None:
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    os.replace(part, path)


# ---------------------------------------------------------------------------------------------
# The cost


def cpu_seconds() -> float:
    """This process's CPU time so far, with that of its workers that have ended."""
    times = os.times()
    return times.user + times.system + times.children_user + times.children_system


def clock() -> tuple[float, float, str]:
    """Now: the CPU seconds so far, the wall clock's seconds, and the date and time."""
    when = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    return cpu_seconds(), time.perf_counter(), when


@contextlib.contextmanager
def attempt(out: Path, gpu: bool, began: tuple[float, float, str]) -> Generator[Callable[[], None]]:
    """This invocation's cost, in ``attempts/<n>.json``: its CPU time and wall time since
    ``began`` (``clock()`` as it started), and its GPU time, its wall time if it runs on the GPU.
    Noted as it starts, after every epoch (the function it yields) and as it ends, so that one that
    is killed keeps its cost to its last epoch; ``ended`` is true only once it ends without an
    error."""
    folder = out / ATTEMPTS
    folder.mkdir(exist_ok=True)
    path = folder / f"{len(list(folder.glob('*.json'))) + 1:03d}.json"

    def write(ended: bool) -> None:
        wall = time.perf_counter() - began[1]
        _write(
            path,
            {
                "began": began[2],
                "cpu_seconds": cpu_seconds() - began[0],
                "wall_seconds": wall,
                "gpu_seconds": wall if gpu else 0.0,
                "ended": ended,
            },
        )

    write(False)
    try:
        yield lambda: write(False)
    except BaseException:
        write(False)
        raise
    write(True)


def _unnoted() -> None:
    """An invocation that trains nothing keeps no cost."""


def cost(out: Path) -> dict[str, Any]:
    """The search's cost over every invocation: how many, and their CPU, wall and GPU seconds,
    summed."""
    found = [json.loads(path.read_text()) for path in sorted((out / ATTEMPTS).glob("*.json"))]
    total: dict[str, Any] = {"attempts": len(found)}
    for key in ("cpu_seconds", "wall_seconds", "gpu_seconds"):
        total[key] = sum(float(entry[key]) for entry in found)
    return total


# ---------------------------------------------------------------------------------------------
# The search


def checked(
    folder: Path, record: Mapping[str, Any], about: Mapping[str, Any], std: s2.Array
) -> float | None:
    """A searched candidate's score, read back from its record once its member is there, is the
    one the record names (its SHA-256) and is this run's (``s2train.finished``), its history is
    the record's, and the record's score follows from its validation."""
    member = folder / s2train.MEMBER
    if not member.exists():
        raise SystemExit(f"{folder / RECORD}: its member is gone")
    if digest(member) != record.get("member_sha256"):
        raise SystemExit(f"{member}: not the member its record names")
    try:
        trained = s2train.finished(folder, about)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    if trained is None or record.get("history") != safe(trained.history):
        raise SystemExit(f"{folder / RECORD}: its history is not its member's")
    if record.get("finite") != trained.finite:
        raise SystemExit(f"{folder / RECORD}: its history is not its member's")
    expected = scored(record["validation"], std) if trained.finite else None
    if record.get("score") != expected or (not trained.finite and record["validation"]):
        raise SystemExit(f"{folder / RECORD}: its score does not follow from its validation")
    return expected


def search(
    out: Path,
    *,
    rows: Sequence[dict[str, str]] | None = None,
    candidates: Mapping[str, s2.Recipe] | None = None,
    cache: Path = CACHE,
    workers: int = WORKERS,
    device: Any = None,
    stop_after: int | None = None,
    code: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Train and score each candidate in turn, in ``out``; then pick. Returns the choice, or None
    when ``stop_after`` stopped a member part-way.

    ``out`` is ``OUT``, the official search, which runs only on the GPU, from a pushed commit
    with nothing of the code modified or left out (``unready``), as the repository's code; or a
    folder outside the repository."""
    import torch

    began = clock()
    official = out.resolve() == OUT.resolve()
    if official:
        problems = unready(REPO)
        if problems:
            raise SystemExit("the search runs from a pushed commit: " + "; ".join(problems))
        code = code_version(REPO)
    elif out.resolve().is_relative_to(REPO.resolve()):
        raise SystemExit(f"{out}: a search other than {OUT} writes outside {REPO}")
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if official and device.type != "cuda":
        raise SystemExit("the search runs on the GPU, and there is none")
    candidates = dict(CANDIDATES if candidates is None else candidates)
    every = rows is None
    rows = list(manifest.rows(DATASET, SETS) if rows is None else rows)
    names = [row["name"] for row in rows]
    train_rows = [row for row in rows if row["set"] == "train"]
    validation_rows = [row for row in rows if row["set"] == "validation"]
    with locked(out), reading(cache):
        if every:
            s2.cache_files(cache, names)  # exactly these cases, no others
        digests = cache_digests(cache, names, workers)
        run = {
            "code": dict(code_version(REPO) if code is None else code),
            "environment": environment(device),
            "cache": cache_identity(digests),
        }
        train_names = [row["name"] for row in train_rows]
        identity = {
            **run,
            "cases": {
                "train": train_names,
                "validation": [row["name"] for row in validation_rows],
            },
            "size": dict(SIZE),
        }
        whole = {**identity, "candidates": {n: r._asdict() for n, r in candidates.items()}}
        if (out / RUN).exists():
            if json.loads((out / RUN).read_text()) != whole:
                raise SystemExit(
                    f"{out / RUN}: another run's search (its commit, machine, cache, cases, size "
                    "or candidates differ)"
                )
        else:
            _write(out / RUN, whole)
        std = spread(train_rows)
        starts = {
            name: {"candidate": name, "recipe": recipe._asdict(), "member": 0, **identity}
            for name, recipe in candidates.items()
        }
        # Every candidate's files, and every box the candidates left to train need, are checked
        # before any is trained.
        scores: dict[str, float | None] = {}
        todo: list[str] = []
        for name, recipe in candidates.items():
            folder, started = out / name, starts[name]
            about = s2train.identity(recipe, 0, train_names, SIZE, run)
            if (folder / RECORD).exists():
                record = json.loads((folder / RECORD).read_text())
                if {key: record.get(key) for key in started} != started:
                    raise SystemExit(f"{folder / RECORD}: another run's record")
                scores[name] = checked(folder, record, about, std)
                print(f"{name}: searched already, score {scores[name]}", flush=True)
                continue
            if (folder / STARTED).exists():
                if json.loads((folder / STARTED).read_text()) != started:
                    raise SystemExit(f"{folder / STARTED}: another run started here")
                try:
                    s2train.verify(folder, about)
                except ValueError as error:
                    raise SystemExit(str(error)) from None
            elif any((folder / f).exists() for f in (s2train.CHECKPOINT, s2train.MEMBER)):
                raise SystemExit(f"{folder}: a checkpoint or member without its {STARTED}")
            todo.append(name)
        boxes: dict[str, tuple[list[Prepared], list[Prepared], s2.Scalings]] = {}
        for name in todo:
            box = candidates[name].box
            if box not in boxes:
                begin = time.perf_counter()
                train_cases = prepared(train_rows, box, cache, digests, workers)
                validation_cases = prepared(validation_rows, box, cache, digests, workers)
                boxes[box] = (train_cases, validation_cases, scalings(train_cases))
                took = time.perf_counter() - begin
                print(f"{box} box: cases ready in {took:.0f} s", flush=True)
        stopped = False
        gpu = device.type == "cuda"
        costed = attempt(out, gpu, began) if todo else contextlib.nullcontext(_unnoted)
        with costed as note:
            current: str | None = None
            train_samples: list[s2train.Sample] = []
            validation_samples: list[s2train.Sample] = []
            for name in todo:
                recipe, folder = candidates[name], out / name
                folder.mkdir(exist_ok=True)
                if not (folder / STARTED).exists():
                    _write(folder / STARTED, starts[name])
                train_cases, validation_cases, scaling = boxes[recipe.box]
                if current != recipe.box:
                    train_samples = validation_samples = []  # the last box's off the device first
                    train_samples = samples(train_cases, scaling, device)
                    validation_samples = samples(validation_cases, scaling, device)
                    current = recipe.box

                def log(
                    epoch: Mapping[str, float], name: str = name, folder: Path = folder
                ) -> None:
                    line = json.dumps(safe({"candidate": name, **epoch}))
                    print(line, flush=True)
                    with (folder / "log.txt").open("a") as handle:
                        handle.write(line + "\n")
                    note()

                trained = s2train.train(
                    recipe,
                    0,
                    train_samples,
                    folder,
                    size=SIZE,
                    device=device,
                    stop_after=stop_after,
                    log=log,
                    run=run,
                )
                if trained is None:
                    print(f"{name}: stopped after epoch {stop_after}", flush=True)
                    stopped = True
                    break
                begin = time.perf_counter()
                validation: list[dict[str, Any]] = []
                score: float | None = None
                if trained.finite:
                    validation = validated(
                        trained.path,
                        validation_cases,
                        validation_samples,
                        scaling,
                        recipe.precision,
                        device,
                    )
                    score = scored(validation, std)
                record = {
                    **starts[name],
                    "scaling": scaling.to_json(),
                    "history": safe(trained.history),
                    "finite": trained.finite,
                    "validation": validation,
                    "score": score,
                    "member_sha256": digest(trained.path),
                    "seconds": {
                        "training": sum(epoch["seconds"] for epoch in trained.history),
                        "validation": time.perf_counter() - begin,
                    },
                }
                _write(folder / RECORD, record)
                scores[name] = score
                print(f"{name}: score {score}", flush=True)
        if stopped:
            return None
        ordered = {name: scores[name] for name in candidates}
        chosen = s2.pick(ordered)
        choice = {
            "rule": RULE,
            "scores": ordered,
            "chosen": chosen,
            "recipe": candidates[chosen]._replace(epochs=s2.EPOCHS)._asdict(),
            **run,
            "cost": cost(out),
        }
        _write(out / CHOICE, choice)
        return choice


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("command", choices=("search",))
    parser.add_argument("--smoke", type=Path, help="a folder outside the repository: a few cases")
    parser.add_argument("--train", type=int, help="with --smoke: training cases (8)")
    parser.add_argument("--validation", type=int, help="with --smoke: validation cases (4)")
    parser.add_argument("--epochs", type=int, help="with --smoke: epochs a candidate (2)")
    parser.add_argument(
        "--candidates", nargs="+", choices=list(CANDIDATES), help="with --smoke: these only"
    )
    args = parser.parse_args(argv)
    smoke_only = (args.train, args.validation, args.epochs, args.candidates)
    if args.smoke is None:
        if any(value is not None for value in smoke_only):
            raise SystemExit("--train, --validation, --epochs and --candidates go with --smoke")
        choice = search(OUT)
    else:
        if args.smoke.resolve().is_relative_to(REPO.resolve()):
            raise SystemExit(f"a smoke run writes outside the repository, {REPO}")
        rows = manifest.rows(DATASET, SETS)
        train = [row for row in rows if row["set"] == "train"]
        validation = [row for row in rows if row["set"] == "validation"]
        chosen = train[: args.train or 8] + validation[: args.validation or 4]
        epochs = args.epochs or 2
        smoke = {n: CANDIDATES[n]._replace(epochs=epochs) for n in args.candidates or CANDIDATES}
        choice = search(args.smoke, rows=chosen, candidates=smoke)
    if choice is not None:
        print(json.dumps(choice, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
