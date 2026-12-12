"""Each surrogate's predictions of the judged sets, made once after the freeze, and S2's field
errors on the test cases (prereg.md, "The freeze", and its entry of 8 December).

``predictions``, on the GPU: every fit predicts every judged case, the test, thick, high-alpha
and 230xx sets' in the manifest's order, from ``design.csv``'s rows: no label of a judged case is
read.

- S0 and S1, each fit ``fits.json`` names (the fine, coarse and medium grids' values of the 500
  training cases, and the fine values of the learning curve's prefixes), as ``fit.py`` predicted
  the validation set: each judged set in one batch, on the CPU, PyTorch and the BLAS on 8 threads
  with PyTorch's deterministic algorithms; S0 rebuilt from its file and the cases it was fitted
  to (``fit.predict_s0``), S1 read from its file; each file's bytes refused unless their SHA-256
  is the one ``fits.json`` names.
- S2, from the members and guards ``fits-S2.json`` names (``s2ensemble``), one case at a time on
  the GPU as ``s2gate.py`` predicted the validation cases: each member's Cl and Cd, their mean, σ
  their standard deviation (ddof = 1), and the OODGuard's score and flag. Each case is predicted
  once: for a test case, the members' mean at every point S2 is evaluated on (its box cells and
  its section's faces) and each member's at the faces are kept outside git, in
  ``build/s2/predicted/``, for its field errors and the figure, each file named in the record by
  its SHA-256.

Before any judged case, the same code predicts the 50 validation cases, and the run stops,
writing nothing, unless they are the frozen ones to the bit: the fine-trained S0's and S1's means
and spreads, ``validation.csv``'s, and S2's members' Cl and Cd, means, spreads, scores and flags,
``validation-S2.csv``'s. The other fits have no frozen validation predictions: they, like the
data, gates and code, are the freeze's because no file of them has changed since it.

It writes ``predictions/`` beside this file: one file per fit, named surrogate-labels-cases
(``S0-fine-500.csv``, ``S1-coarse-500.csv``, ``S0-fine-064.csv``, ``S2-fine-500.csv``), with the
columns ``judge.py`` reads, and ``predictions.json``: the commit, the environment, each fit's
file and SHA-256, each file written and kept, any prediction or kept field that is not finite,
and the time.

``fields``, on the CPU, only once ``predictions/`` is committed and pushed: S2's field errors on
the test cases (``S2-fine-500-fields.csv``, a row for each in the manifest's order): for each of
u, v, p and nu_t at the box cells and p and the wall shear stress's x and y at the faces, the L2
norm of S - phi1 over the points over that of phi1 (``judge.relative_l2``), S the members' mean
kept by ``predictions`` and phi1 the case's fine level of record (``fields.load``, which checks it
against the manifest), at the same points; and ``fields.json``, its record. It refuses, before
it reads any solution, where a kept field is not finite.

Each command runs only from a commit that is pushed, with no tracked file modified and no file of
the code left out of git, and with nothing the freeze fixed changed since it (``FREEZE``,
``FROZEN``); one at a time, and once: it will not start where any of its outputs, or a staging
folder left by a stopped run, is there. It writes into a staging folder beside this file and moves
its files into place once every check has passed, its record last. A ``predictions`` run stopped
after its first judged prediction keeps its staging folder, so that no judged case is predicted
again; ``left_over`` says what to do with what a stopped run left.

Usage:
    uv run --extra ml python studies/surrogates/predict.py predictions   # nothing else on the GPU
    uv run --extra ml python studies/surrogates/predict.py fields
"""

# torch annotates some of its own functions only in part.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
import platform
import shutil
import tempfile
import time
from collections.abc import Generator, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple, cast

import fit  # the fits' own code, beside this file: the cases, S0's posterior and S1's members
import judge  # the numbers' script, beside this file: its sets, files and columns
import numpy as np
import physicsnemo
import s2fit  # S2's training script, beside this file: a case's grid, as it was trained on
import scipy
import search  # the searches' script, beside this file: the GPU, and the code's files
import torch
from threadpoolctl import threadpool_limits

from foam_surrogate import guard, s2, s2ensemble, s2train, scalar, solution
from foam_surrogate.judge import relative_l2
from foam_surrogate.runner import cpu_model
from foam_surrogate.search import exclusive

Array = s2.Array

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
DATASET = HERE.parent / "dataset"
PREDICTIONS = HERE / "predictions"
#: S2's fields at the test cases' points, kept outside git: about 6 MB a case.
PREDICTED = HERE / "build" / "s2" / "predicted"
MEMBERS = search.MEMBERS
RECORD = "predictions.json"
FIELDS_FILE = "S2-fine-500-fields.csv"
FIELDS_RECORD = "fields.json"
STAGING = ".predict-"
#: The scalar fits, as ``fit.py`` made them: each grid's values of all 500 training cases, the
#: fine-trained fits first, then the fine values of the learning curve's prefixes.
PLAN = (("fine", 500), ("coarse", 500), ("medium", 500), ("fine", 64), ("fine", 128), ("fine", 256))
#: The predictions' outputs, each as its fit's name.
S2_NAME = "S2-fine-500"
#: The freeze (prereg.md, "The freeze"), pushed on 8 December: the judged predictions are made
#: from its data, fits, gates and code, unchanged.
FREEZE = "aa6fa117d69985f6be356bf028f28548a31513d5"
#: What the freeze fixed that the commands read, as git pathspecs; every study script the freeze
#: holds is checked with them (``unfrozen``).
FROZEN = (
    "src",
    ".python-version",
    "pyproject.toml",
    "uv.lock",
    "studies/dataset/design.csv",
    "studies/dataset/manifest.csv",
    "studies/surrogates/fits",
    "studies/surrogates/fits.json",
    "studies/surrogates/fits-S2.json",
    "studies/surrogates/guards-S2.pt",
    "studies/surrogates/gate.json",
    "studies/surrogates/gate-S2.json",
    "studies/surrogates/validation.csv",
    "studies/surrogates/validation-S2.csv",
)
#: Left in the staging folder just before the first judged case is predicted: a run stopped after
#: that keeps its folder, so that no judged case is predicted again.
STARTED = "judged-predictions-started"


def gpu() -> torch.device:
    return search.gpu()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def synced(folder: Path) -> None:
    """A folder's entries on the disk."""
    descriptor = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def durable(path: Path, data: bytes) -> None:
    """``data`` written to ``path`` whole or not at all (through a temporary name), on the disk
    with its name before this returns."""
    part = path.with_name(f"{path.name}.part")
    with part.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(part, path)
    synced(path.parent)


def write_record(path: Path, content: Any) -> None:
    """A record as ``fit.write_json`` writes one, through ``durable``."""
    durable(path, (json.dumps(content, indent=2) + "\n").encode())


def number(value: float) -> str:
    return fit.number(value)


def judged() -> list[dict[str, str]]:
    """The judged cases' rows of ``design.csv``, which holds no label, in its order: after the 500
    training and 50 validation rows (``fit.head``, each name and set checked), the test, thick,
    high-alpha and 230xx sets, each whole and in that order."""
    path = DATASET / "design.csv"
    head = len(fit.head(path))
    with path.open() as f:
        rows = list(csv.DictReader(f))[head:]
    kinds = [row["set"] for row in rows]
    unknown = not set(kinds) <= set(judge.JUDGED)
    if not rows or unknown or kinds != sorted(kinds, key=judge.JUDGED.index):
        raise ValueError(f"design.csv: after its first {head} rows, not the judged sets in order")
    names = [row["name"] for row in rows]
    if len(set(names)) != len(names):
        raise ValueError("design.csv: a judged case named twice")
    return rows


class Fit(NamedTuple):
    """A scalar fit as ``fits.json`` names it: its surrogate, labels and number of training
    cases, its file (beside this script) and that file's bytes, checked against its SHA-256."""

    surrogate: str
    labels: str
    cases: int
    file: str
    sha256: str
    data: bytes

    @property
    def name(self) -> str:
        return f"{self.surrogate}-{self.labels}-{self.cases:03d}"


def scalar_fits(record: Mapping[str, Any]) -> list[Fit]:
    """S0's and S1's fits from ``fits.json``'s record, in ``PLAN``'s order, S0's first: each
    file's bytes read once and refused unless their SHA-256 is the record's."""
    named = {(e["surrogate"], e["labels"], int(e["cases"])): e for e in record["fits"]}
    wanted = [(s, labels, cases) for s in judge.SCALAR for labels, cases in PLAN]
    if sorted(named) != sorted(wanted):
        raise ValueError(f"fits.json names fits {sorted(named)}, not {sorted(wanted)}")
    out: list[Fit] = []
    for key in wanted:
        entry = named[key]
        data = (HERE / entry["file"]).read_bytes()
        if sha256(data) != entry["sha256"]:
            raise ValueError(f"{entry['file']}: not the file fits.json names (its SHA-256)")
        out.append(Fit(*key, file=entry["file"], sha256=entry["sha256"], data=data))
    return out


@contextlib.contextmanager
def as_fitted() -> Generator[None]:
    """PyTorch as ``fit.py`` ran S0 and S1: 8 threads and its deterministic algorithms (the BLAS
    is held to 8 threads for the whole run, as there). S2 is predicted outside it, as
    ``s2gate.py`` predicted it."""
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(fit.THREADS)
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(deterministic)


class Scalar(NamedTuple):
    """A scalar fit's predictions of some cases: Cl, Cd and Cm, their spreads, and for S1 each
    member's (members, cases, quantities)."""

    mean: Array
    sigma: Array
    members: Array | None


class Training(NamedTuple):
    """What the scalar fits need besides their files: the training cases' inputs, scaled as for
    all 500, and their values on each grid."""

    x: Array
    labels: dict[str, Array]
    scale: scalar.Scaling


def training(train: list[dict[str, str]]) -> Training:
    raw = scalar.inputs(train)
    scale = scalar.Scaling.of(raw)
    labels = {level: fit.labels(train, level) for level in ("fine", "coarse", "medium")}
    return Training(scale(raw), labels, scale)


def predict_scalar(found: Fit, given: Training, rows: list[dict[str, str]]) -> Scalar:
    """A scalar fit's predictions of ``rows``, one batch (call it once per set)."""
    x = given.scale(scalar.inputs(rows))
    if found.surrogate == "S0":
        record = json.loads(found.data)
        y = given.labels[found.labels][: found.cases]
        mean, sigma = fit.predict_s0(record, given.x[: found.cases], y, x)
        return Scalar(mean, sigma, None)
    s1 = fit.S1.load(cast(Path, io.BytesIO(found.data)))  # torch.load takes the bytes too
    members = s1.members(x)
    mean, sigma = scalar.ensemble(members)
    return Scalar(mean, sigma, members)


def by_set(found: Fit, given: Training, rows: list[dict[str, str]]) -> Scalar:
    """A scalar fit's predictions of the judged ``rows``: each set in one batch, in order."""
    parts: list[Scalar] = []
    for kind in judge.JUDGED:
        taken = [row for row in rows if row["set"] == kind]
        if taken:
            parts.append(predict_scalar(found, given, taken))
    members = None
    if parts[0].members is not None:
        members = np.concatenate([cast(Array, p.members) for p in parts], axis=1)
    return Scalar(
        np.concatenate([p.mean for p in parts]), np.concatenate([p.sigma for p in parts]), members
    )


class Made:
    """The members' predictions of a case, made once, as ``Ensemble.outputs`` takes them."""

    def __init__(self, made: list[s2train.Prediction]) -> None:
        self.made = made

    def predictions(self, found: s2.Points) -> list[s2train.Prediction]:
        return self.made


class S2Case(NamedTuple):
    """S2's one prediction of a case: each member's Cl and Cd (members, 2) and latent, its
    points, and each member's prediction at them."""

    coefficients: Array
    latents: Array
    found: s2.Points
    made: list[s2train.Prediction]


def predicted(ensemble: s2ensemble.Ensemble, row: Mapping[str, str]) -> S2Case:
    """S2's prediction of a case from its row, as ``s2gate.predicted`` makes it (the case's fine
    grid rebuilt in memory, its points from that grid and its set-up alone, each member's Cl and
    Cd integrated at the faces by ``Ensemble.outputs``), the members predicting once."""
    case = s2fit.FIELDS.case_of(row)
    found = s2.points(s2fit.grid_of(row), case.alpha_deg, case.reynolds, ensemble.box)
    made = ensemble.predictions(found)
    outputs = s2ensemble.Ensemble.outputs
    coefficients, latents = outputs(cast(Any, Made(made)), found, case.alpha_deg)
    return S2Case(coefficients, latents, found, made)


class S2Rows(NamedTuple):
    """S2's predictions of some cases: each member's Cl and Cd (cases, members, 2), the mean and
    σ (cases, 2), and the OODGuard's score and flag."""

    members: Array
    mean: Array
    sigma: Array
    score: Array
    flag: Array


def s2_rows(found: Sequence[tuple[Array, Array]], guards: s2ensemble.Guards) -> S2Rows:
    """S2's predictions of some cases from each one's members' Cl and Cd and latents, in order,
    as ``s2gate.py`` worked them out for the validation cases. A case whose latents are not all
    finite has no score (NaN: the guards' neighbour search refuses them), and no flag."""
    members = np.array([coefficients for coefficients, _ in found])
    mean, sigma = scalar.ensemble(members.transpose(1, 0, 2))
    scores = np.array(
        [guards.score(latents) if np.isfinite(latents).all() else np.nan for _, latents in found]
    )
    flags = np.array([guards.flags(float(score)) for score in scores])
    return S2Rows(members, mean, sigma, scores, flags)


def unfinished(
    rows: Sequence[Mapping[str, str]], mean: Array, sigma: Array, score: Array | None = None
) -> list[str]:
    """The cases whose prediction, spread or score is not finite (``judge.py`` stops on one)."""
    bad = ~(np.isfinite(mean).all(axis=1) & np.isfinite(sigma).all(axis=1))
    if score is not None:
        bad |= ~np.isfinite(score)
    return [row["name"] for row, flagged in zip(rows, bad, strict=True) if flagged]


def kept(case: S2Case) -> dict[str, Any]:
    """What is kept of a test case's prediction: its box cells (``s2.Points.cells``), the members'
    mean at the cells (cells, 4: u, v, p, nu_t) and at the faces (faces, 3: p and the wall shear
    stress's x and y), and each member's at the faces (members, faces, 3)."""
    faces = np.stack([m.faces for m in case.made])
    return {
        "cells_index": case.found.cells,
        "cells": np.mean(np.stack([m.cells for m in case.made]), axis=0),
        "faces": np.mean(faces, axis=0),
        "faces_members": faces,
    }


# ---------------------------------------------------------------------------------------------
# The frozen validation predictions, reproduced


def differences(expected: Mapping[str, str], found: Mapping[str, str], where: str) -> list[str]:
    return [
        f"{where} {key}: {found[key]}, not {expected[key]}"
        for key in found
        if expected[key] != found[key]
    ]


def scalar_cells(prefix: str, value: Scalar, k: int) -> dict[str, str]:
    return {
        f"{prefix}_{quantity}{part}": number(table[k, q])
        for q, quantity in enumerate(scalar.QUANTITIES)
        for part, table in (("", value.mean), ("_sigma", value.sigma))
    }


def s2_cells(value: S2Rows, k: int) -> dict[str, str]:
    cells = {
        f"{quantity}{part}": number(table[k, q])
        for q, quantity in enumerate(judge.QUANTITIES)
        for part, table in (("", value.mean), ("_sigma", value.sigma))
    }
    cells |= {
        f"{quantity}_member_{m}": number(value.members[k, m, q])
        for q, quantity in enumerate(judge.QUANTITIES)
        for m in range(s2.MEMBERS)
    }
    return cells | {"ood_score": number(value.score[k]), "ood_flag": str(bool(value.flag[k]))}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open() as f:
        return list(csv.DictReader(f))


def unlike_validation(
    fits: Sequence[Fit],
    given: Training,
    validation: list[dict[str, str]],
    ensemble: s2ensemble.Ensemble,
    guards: s2ensemble.Guards,
) -> list[str]:
    """Where this code's predictions of the validation cases differ from the frozen ones: the
    fine-trained S0's and S1's (``validation.csv``) and S2's (``validation-S2.csv``), compared as
    the files hold them. Nothing, if every one is the same to the bit."""
    problems: list[str] = []
    names = [row["name"] for row in validation]
    frozen = read_rows(HERE / "validation.csv")
    s2_frozen = read_rows(HERE / "validation-S2.csv")
    for rows, file in ((frozen, "validation.csv"), (s2_frozen, "validation-S2.csv")):
        if [row["name"] for row in rows] != names:
            problems.append(f"{file}: its rows are not the validation cases in order")
    if problems:
        return problems
    with as_fitted():
        for found in fits:
            if (found.labels, found.cases) == PLAN[0]:  # the fine-trained fits on all 500
                value = predict_scalar(found, given, validation)
                for k, row in enumerate(frozen):
                    where = f"validation.csv {row['name']}"
                    problems += differences(row, scalar_cells(found.surrogate, value, k), where)
    value = s2_rows([predicted(ensemble, row)[:2] for row in validation], guards)
    for k, row in enumerate(s2_frozen):
        problems += differences(row, s2_cells(value, k), f"validation-S2.csv {row['name']}")
    return problems


# ---------------------------------------------------------------------------------------------
# The predictions


def write_scalar(path: Path, surrogate: str, rows: list[dict[str, str]], value: Scalar) -> None:
    columns = judge.predicted_columns(surrogate)
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["name", *columns])
        for k, row in enumerate(rows):
            cells = {
                f"{quantity}{part}": number(table[k, q])
                for q, quantity in enumerate(scalar.QUANTITIES)
                for part, table in (("", value.mean), ("_sigma", value.sigma))
            }
            if value.members is not None:
                cells |= {
                    f"{quantity}_member_{m}": number(value.members[m, k, q])
                    for q, quantity in enumerate(judge.QUANTITIES)
                    for m in range(scalar.MEMBERS)
                }
            writer.writerow([row["name"], *(cells[column] for column in columns)])


def write_s2(path: Path, rows: list[dict[str, str]], value: S2Rows) -> None:
    columns = judge.predicted_columns("S2")
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["name", *columns])
        for k, row in enumerate(rows):
            cells = s2_cells(value, k)
            writer.writerow([row["name"], *(cells[column] for column in columns)])


def environment(device: torch.device) -> dict[str, Any]:
    return {
        "device": device.type,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "driver": s2train.driver(device),
        "cpu": cpu_model(),
        "host": platform.node(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "physicsnemo": physicsnemo.__version__,
        "threads": fit.THREADS,
    }


def predictions(out: Path, device: torch.device, code: dict[str, Any]) -> None:
    """Check, predict and write everything into ``out``, a staging folder: ``predictions/`` and
    ``predicted/``; ``code`` is the commit it started from."""
    cpu, wall = time.process_time(), time.perf_counter()
    train, validation = fit.read()
    rows = judged()
    fits_record = (HERE / "fits.json").read_bytes()
    fits = scalar_fits(json.loads(fits_record))
    given = training(train)
    s2_record = (HERE / "fits-S2.json").read_bytes()
    record = json.loads(s2_record)
    ensemble = s2ensemble.load(MEMBERS, record, device)
    guards = s2ensemble.Guards.load(REPO / record["guards"]["file"], record["guards"]["sha256"])
    machine = environment(device)  # read now: a failure here comes before any judged case

    problems = unlike_validation(fits, given, validation, ensemble, guards)
    if problems:
        shown = "; ".join(problems[:5])
        raise SystemExit(
            f"{len(problems)} validation predictions differ from the frozen ones, so no judged"
            f" case is predicted: {shown}"
        )
    print("the 50 validation cases' predictions are the frozen ones, to the bit", flush=True)

    # From here on, judged cases are predicted: a run stopped now keeps its staging folder.
    stamp = time.strftime("%Y-%m-%d %H:%M:%S %z")
    durable(out / STARTED, f"{code['commit']} {stamp}\n".encode())
    synced(out.parent)
    folder = out / "predictions"
    folder.mkdir()
    bad: dict[str, list[str]] = {}
    with as_fitted():
        for found in fits:
            value = by_set(found, given, rows)
            write_scalar(folder / f"{found.name}.csv", found.surrogate, rows, value)
            bad[found.name] = unfinished(rows, value.mean, value.sigma)
            print(f"{found.name}: {len(rows)} judged cases", flush=True)

    kept_folder = out / "predicted"
    kept_folder.mkdir()
    outputs: list[tuple[Array, Array]] = []
    kept_bad: list[str] = []
    started = time.perf_counter()
    for k, row in enumerate(rows):
        case = predicted(ensemble, row)
        if row["set"] == "test":
            saved = kept(case)
            np.savez(kept_folder / f"{row['name']}.npz", **saved)
            if not all(
                np.isfinite(saved[key]).all() for key in ("cells", "faces", "faces_members")
            ):
                kept_bad.append(row["name"])
        outputs.append((case.coefficients, case.latents))  # its fields let go
        if (k + 1) % 20 == 0:
            print(f"S2: {k + 1} of {len(rows)}, {time.perf_counter() - started:.0f} s", flush=True)
    value = s2_rows(outputs, guards)
    write_s2(folder / f"{S2_NAME}.csv", rows, value)
    bad[S2_NAME] = unfinished(rows, value.mean, value.sigma, value.score)
    bad = {name: cases for name, cases in bad.items() if cases}
    for name, cases in bad.items():
        print(f"{name}: not finite for {', '.join(cases)}; judge.py will stop on it", flush=True)
    if kept_bad:
        print(f"S2's kept fields: not finite for {', '.join(kept_bad)}", flush=True)

    written = sorted(path.name for path in folder.iterdir())
    files = {name: sha256((folder / name).read_bytes()) for name in written}
    kept_files = {path.name: sha256(path.read_bytes()) for path in sorted(kept_folder.iterdir())}
    sets = {kind: [row["name"] for row in rows if row["set"] == kind] for kind in judge.JUDGED}
    write_record(
        folder / RECORD,
        {
            "code": code,
            "freeze": FREEZE,
            "cases": sets,
            "fits": [
                {
                    "surrogate": f.surrogate,
                    "labels": f.labels,
                    "cases": f.cases,
                    "file": f"studies/surrogates/{f.file}",
                    "sha256": f.sha256,
                }
                for f in fits
            ]
            + [
                {
                    "surrogate": "S2",
                    "labels": "fine",
                    "cases": 500,
                    "file": "studies/surrogates/fits-S2.json",
                    "sha256": sha256(s2_record),
                },
            ],
            "fits_json": sha256(fits_record),
            "validation": (
                "Before any judged case, this code predicted the 50 validation cases, to the bit as"
                " frozen: the fine-trained S0's and S1's means and spreads (validation.csv), and"
                " S2's members' Cl and Cd, means, spreads, scores and flags (validation-S2.csv)."
                " The other fits have no frozen validation predictions."
            ),
            "files": files,
            "not_finite": bad,
            "kept": {
                "folder": PREDICTED.relative_to(REPO).as_posix(),
                "what": "each test case's S2 prediction: kept()'s arrays, as numpy's savez",
                "files": kept_files,
                "not_finite": kept_bad,
            },
            "environment": machine,
            "run": {
                "cpu_seconds": round(time.process_time() - cpu, 1),
                "wall_seconds": round(time.perf_counter() - wall, 1),
            },
        },
    )


# ---------------------------------------------------------------------------------------------
# S2's field errors


def field_errors(predicted: Mapping[str, Array], cells: Array, faces: Array) -> list[float]:
    """A test case's field errors, in ``judge.FIELDS``' order: u, v, p and nu_t at the box cells,
    then p and the wall shear stress's x and y at the faces, each the L2 norm of S - phi1 over
    the points over that of phi1, S the members' mean (``kept``)."""
    s_cells, s_faces = np.asarray(predicted["cells"]), np.asarray(predicted["faces"])
    if s_cells.shape != cells.shape or s_faces.shape != faces.shape:
        raise ValueError(
            f"S2's fields are {s_cells.shape} and {s_faces.shape}, the CFD's"
            f" {cells.shape} and {faces.shape}"
        )
    out = [relative_l2(s_cells[:, j], cells[:, j]) for j in range(cells.shape[1])]
    return out + [relative_l2(s_faces[:, j], faces[:, j]) for j in range(faces.shape[1])]


def cfd(row: dict[str, str], box: s2.Box) -> tuple[s2.Points, Array, Array]:
    """A test case's points, and its fine level of record's values there (``s2.targets``): its
    level checked against its manifest row (``fields.load``) and read as the cache reads one."""
    level = s2fit.FIELDS.load(DATASET, row)
    case, read = level.case, level.solution
    found = s2.points(level.grid, case.alpha_deg, case.reynolds, box)
    arrays = {
        "centres": solution.cell_centres(level.grid),
        "velocity": read.velocity,
        "pressure": read.pressure,
        "nut": read.nut,
        "wall_area": level.section.area,
        "wall_centre": level.section.centre,
        "wall_pressure": read.wall_pressure,
        "wall_shear": read.wall_shear,
    }
    cells, faces = s2.targets(arrays, found)
    return found, cells, faces


def load_kept(path: Path, digest: str) -> dict[str, Array]:
    """A kept prediction, refused unless its bytes' SHA-256 is ``digest``; read from them."""
    data = path.read_bytes()
    if sha256(data) != digest:
        raise ValueError(f"{path.name}: not the file predictions.json names (its SHA-256)")
    with np.load(io.BytesIO(data)) as found:
        return {key: np.asarray(found[key]) for key in found.files}


def committed(record: Mapping[str, Any]) -> list[str]:
    """Why the predictions are not committed as ``predictions`` wrote them: a file the record
    names that git does not track, or whose bytes are not the ones it names (their SHA-256), or
    one tracked in ``predictions/`` that the record does not name (``guard.unready`` covers a
    tracked file that differs from HEAD and a HEAD not pushed)."""
    folder = PREDICTIONS.relative_to(REPO).as_posix()
    tracked = {Path(name).name for name in guard.git(REPO, "ls-files", folder).splitlines()}
    named = {*record["files"], RECORD}
    found = [f"predictions/{name} is not committed" for name in sorted(named - tracked)]
    found += [f"predictions/{name} is not the run's" for name in sorted(tracked - named)]
    for name, digest in sorted(record["files"].items()):
        if name in tracked and sha256((PREDICTIONS / name).read_bytes()) != digest:
            found.append(f"predictions/{name} is not the file the record names (its SHA-256)")
    return found


def manifest_rows(names: Sequence[str]) -> list[dict[str, str]]:
    """The manifest's rows of the cases ``names``, in order; refused unless they are there."""
    with (DATASET / "manifest.csv").open() as f:
        rows = {row["name"]: row for row in csv.DictReader(f)}
    absent = [name for name in names if name not in rows]
    if absent:
        raise ValueError(f"manifest.csv: no row for {', '.join(absent)}")
    return [rows[name] for name in names]


def fields(out: Path, code: dict[str, Any], record: Mapping[str, Any], digest: str) -> None:
    """S2's field errors on the test cases into ``out``, a staging folder, from ``record``
    (``predictions.json``'s, ``digest`` the SHA-256 of its bytes). Every kept prediction is
    checked against the record before any test case's manifest row or solution is read."""
    cpu, wall = time.process_time(), time.perf_counter()
    s2_record = json.loads((HERE / "fits-S2.json").read_bytes())
    box = s2.BOXES[s2_record["recipe"]["box"]]
    names = list(record["cases"]["test"])
    kept_files = record["kept"]["files"]
    if sorted(kept_files) != sorted(f"{name}.npz" for name in names):
        raise ValueError("predictions.json: its kept files are not the test cases'")
    unlike = [
        f"{name}.npz"
        for name in names
        if sha256((PREDICTED / f"{name}.npz").read_bytes()) != kept_files[f"{name}.npz"]
    ]
    if unlike:
        raise ValueError(f"{', '.join(unlike)}: not the file predictions.json names (its SHA-256)")
    errors: list[list[float]] = []
    for k, row in enumerate(manifest_rows(names)):
        name = row["name"]
        found, cells, faces = cfd(row, box)
        saved = load_kept(PREDICTED / f"{name}.npz", kept_files[f"{name}.npz"])
        if not np.array_equal(saved["cells_index"], found.cells):
            raise ValueError(f"{name}: its kept prediction is not at the case's box cells")
        errors.append(field_errors(saved, cells, faces))
        if (k + 1) % 10 == 0:
            print(f"fields: {k + 1} of {len(names)}", flush=True)
    with (out / FIELDS_FILE).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["name", *judge.FIELDS])
        for name, row_errors in zip(names, errors, strict=True):
            writer.writerow([name, *(number(value) for value in row_errors)])
    write_record(
        out / FIELDS_RECORD,
        {
            "code": code,
            "predictions": digest,
            "file": FIELDS_FILE,
            "sha256": sha256((out / FIELDS_FILE).read_bytes()),
            "run": {
                "cpu_seconds": round(time.process_time() - cpu, 1),
                "wall_seconds": round(time.perf_counter() - wall, 1),
            },
        },
    )


# ---------------------------------------------------------------------------------------------
# Starting


def unfrozen() -> list[str]:
    """Why the data, fits, gates or code the commands read are not the freeze's: the freeze is not
    in HEAD, or a file of ``FROZEN``, or a study script the freeze holds, changed since it."""
    frozen = {"commit": FREEZE, "modified": False}
    found = guard.since(REPO, frozen, FROZEN)
    if found:
        return found
    listed = guard.git(REPO, "ls-tree", "-r", "--name-only", FREEZE, "--", "studies")
    scripts = [name for name in listed.splitlines() if name.endswith(".py")]
    return guard.since(REPO, frozen, scripts) if scripts else []


def ready(
    what: str = "The judged predictions and S2's field errors are worked out",
) -> dict[str, Any]:
    """The commit a command starts from, refused unless it is pushed with nothing of the code
    modified, and its data, fits, gates and code are the freeze's; taken as it starts. ``what``
    is what the command makes, as its refusal names it (``candidates.py`` starts from it too)."""
    problems = guard.unready(REPO, search.SOURCES)
    if problems:
        raise SystemExit(
            f"{what} only from a pushed commit, with nothing of the code modified: "
            + "; ".join(problems)
        )
    problems = unfrozen()
    if problems:
        raise SystemExit(
            f"{what} only from the freeze's data, fits and code ({FREEZE[:7]}), unchanged: "
            + "; ".join(problems)
        )
    return guard.code_version(REPO, search.SOURCES)


def left_over() -> None:
    """A staging folder left by a stopped run stops both commands, saying what to do with it."""
    left = sorted(HERE.glob(f"{STAGING}*"))
    began = [path for path in left if (path / STARTED).exists()]
    if began:
        names = ", ".join(path.name for path in began)
        written = [path / "predictions" / RECORD for path in began] + [PREDICTIONS / RECORD]
        if any(path.exists() for path in written):  # the record is written last, and whole
            raise SystemExit(
                f"{HERE} holds {names}, left by a `predictions` run that finished (it wrote its"
                " predictions.json) but was stopped before it had put everything in place: move"
                " whichever of its predicted/ and predictions/ is still in it to"
                f" {PREDICTED} and {PREDICTIONS}, in that order, then remove it. No judged case"
                " is predicted again."
            )
        raise SystemExit(
            f"{HERE} holds {names}, left by a `predictions` run stopped after its judged"
            " predictions began and before it finished: the judged sets are predicted once, so"
            " no run predicts them again, and what is done now is a change after training"
            " (prereg.md)"
        )
    halfway = [
        path.name
        for path in left
        if (path / FIELDS_RECORD).exists()
        and not (path / FIELDS_FILE).exists()
        and (PREDICTIONS / FIELDS_FILE).exists()
    ]
    if halfway:
        raise SystemExit(
            f"{HERE} holds {', '.join(halfway)}, left by a `fields` run stopped as it put its"
            f" files in place: move its {FIELDS_RECORD} to {PREDICTIONS}, then remove it"
        )
    if left:
        raise SystemExit(
            f"{HERE} holds {', '.join(path.name for path in left)}, left by a run stopped before"
            " it predicted a judged case or put its field errors in place: remove it, and run"
            " again"
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("command", choices=("predictions", "fields"))
    args = parser.parse_args(argv)
    code = ready()
    with exclusive(HERE):  # one run at a time
        left_over()
        if args.command == "predictions":
            present = [p.name for p in (PREDICTIONS, PREDICTED) if p.exists()]
            if present:
                raise SystemExit(
                    f"{', '.join(present)} already there: the judged sets are predicted once"
                )
            device = gpu()
            staging = Path(tempfile.mkdtemp(prefix=STAGING, dir=HERE))
            try:
                predictions(staging, device, code)
            except BaseException:
                if (staging / STARTED).exists():  # judged cases predicted: kept, not run again
                    print(f"stopped: {staging} is kept (see its {STARTED})", flush=True)
                else:
                    shutil.rmtree(staging, ignore_errors=True)
                raise
            PREDICTED.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staging / "predicted", PREDICTED)
            os.replace(staging / "predictions", PREDICTIONS)
            (staging / STARTED).unlink()
            staging.rmdir()
            print(f"wrote {PREDICTIONS} and {PREDICTED}", flush=True)
            return
        if not (PREDICTIONS / RECORD).exists():
            raise SystemExit("no predictions yet: run `predictions` first, and commit them")
        present = [n for n in (FIELDS_FILE, FIELDS_RECORD) if (PREDICTIONS / n).exists()]
        if present:
            raise SystemExit(f"{', '.join(present)} already there: they are worked out once")
        data = (PREDICTIONS / RECORD).read_bytes()
        record = json.loads(data)
        problems = committed(record)
        if problems:
            raise SystemExit(
                "S2's field errors read the test cases' solutions only once the predictions are"
                " committed and pushed: " + "; ".join(problems)
            )
        if record["kept"]["not_finite"]:
            raise SystemExit(
                f"S2's kept fields are not finite for {', '.join(record['kept']['not_finite'])}"
                " (predictions.json), so their field errors cannot be worked out: no solution is"
                " read, and this is reported in prereg.md before anything else is done"
            )
        staging = Path(tempfile.mkdtemp(prefix=STAGING, dir=HERE))
        try:
            fields(staging, code, record, sha256(data))
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        os.replace(staging / FIELDS_FILE, PREDICTIONS / FIELDS_FILE)
        os.replace(staging / FIELDS_RECORD, PREDICTIONS / FIELDS_RECORD)
        staging.rmdir()
        print(f"wrote {FIELDS_FILE} and {FIELDS_RECORD} in {PREDICTIONS}", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=fit.THREADS):
        main()
