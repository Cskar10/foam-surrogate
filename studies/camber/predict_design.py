"""Both models' predictions of the camber study's design, made once (README.md, "The work, in
order"): S0 as committed and S0-thin, after S0-thin is fitted and before any case is solved.

- S0, from the fine-trained fit on all 500 training cases that ``studies/surrogates/fits.json``
  names (its file refused unless its SHA-256 is the record's), rebuilt from its file and the
  training cases as ``fit.predict_s0`` rebuilds it, on m, p, t, the angle of attack and log10 Re
  scaled as for training, each 5-digit line given its own peak (``thin_airfoil.peak_inputs``).
- S0-thin, from the fit this study's ``fits.json`` names (``fit_thin.py``), on its own inputs.

Each predicts the 32 cases in one batch, in the design's order, on the CPU with the BLAS on 8
threads, as ``fit.py`` predicted the validation set: Cl, Cd and Cm with their spreads, and each
case's distance d to the training cases on the model's own inputs.

Before any case of the design is predicted, the run reads once each file it depends on, and stops,
writing nothing, unless every one is as it must be: the design is the draw from its seed and the
README's rule is the committed one (``design.unchanged``, on the bytes it then uses); each fit's
file, and S0-thin's validation predictions and gate, are those its record names (their SHA-256);
each gate holds a threshold of sigma and of d on lift and on drag; and the same code predicts the
50 validation cases with each model as recorded, to the bit: S0's in
``studies/surrogates/validation.csv``, S0-thin's in this study's ``validation.csv``, d included.

It writes, beside this file, ``predictions.csv`` (each case's name, then each model's Cl, Cd and
Cm with their spreads, and its d) and ``predictions.json``: the commit, the rule and the design by
their SHA-256, each model's fit, record, validation predictions and gate by theirs, any case whose
prediction is not finite, the environment and the time.

It starts only as ``fit_thin.py`` starts (from a commit that is pushed, with nothing of the code
modified, that holds the rule and the design unchanged), and only where S0-thin's fit is there,
made from that same commit; one run at a time, and once: it will not start where either of its
outputs, or a staging folder a stopped run left, is there. It writes into a staging folder beside
this file, each step on the disk before the next: a marker (``STARTED``), with the folder's own
name, before the first case of the design is predicted; the predictions, then the record; the
moves into place, before the marker is removed. A run stopped once its marker is written keeps its
staging folder, and no run predicts the design again.

Usage: uv run --extra ml python studies/camber/predict_design.py
"""

# scikit-learn ships no type information.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
import platform
import shutil
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any, NamedTuple

import numpy as np
import scipy
import sklearn
from threadpoolctl import threadpool_limits

from foam_surrogate import scalar, thin_airfoil
from foam_surrogate.runner import cpu_model
from foam_surrogate.search import exclusive

#: This script's folder, where the scripts it loads lie, and the folder it reads and writes in.
CODE = Path(__file__).resolve().parent
HERE = CODE
REPO = HERE.parent.parent
SURROGATES = HERE.parent / "surrogates"
Array = thin_airfoil.Array
#: The committed S0 these predictions take: the fine values of all 500 training cases.
CASES = 500
OUTPUTS = ("predictions.csv", "predictions.json")
STAGING = ".predict-design-"
#: Written into the staging folder, on the disk, once every check has passed and before the first
#: case of the design is predicted.
STARTED = "design-predictions-started"


@cache
def fit_thin() -> ModuleType:
    """This study's ``fit_thin.py``: S0's code, S0-thin's inputs and the start's checks."""
    spec = importlib.util.spec_from_file_location("camber_fit_thin", CODE / "fit_thin.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {CODE / 'fit_thin.py'}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


class Read(NamedTuple):
    """A file as a run read it, once: its path in the repository and its bytes."""

    file: str
    data: bytes

    @classmethod
    def of(cls, path: Path) -> Read:
        return cls(path.relative_to(REPO).as_posix(), path.read_bytes())

    def named(self) -> dict[str, str]:
        return {"file": self.file, "sha256": sha256(self.data)}

    def rows(self) -> list[dict[str, str]]:
        return list(csv.DictReader(io.StringIO(self.data.decode())))


class Model(NamedTuple):
    """A model as it predicts: its name, its fit's content, the training cases' inputs scaled and
    their fine values, its scaling, its inputs of any rows, and the files it was read from (its
    fit, its record, its validation predictions and its gate), each as read."""

    name: str
    fitted: dict[str, Any]
    x: Array
    labels: Array
    scale: scalar.Scaling
    inputs: Callable[[Sequence[Mapping[str, str]]], Array]
    files: dict[str, Read]


def fit_bytes(folder: Path, entry: Mapping[str, Any]) -> Read:
    """The fit a record's ``entry`` names, beside it, refused unless its SHA-256 is the entry's."""
    found = Read.of(folder / entry["file"])
    if sha256(found.data) != entry["sha256"]:
        raise SystemExit(f"{entry['file']}: not the file its record names (its SHA-256)")
    return found


def committed_s0(record: Mapping[str, Any]) -> Mapping[str, Any]:
    """The entry of ``studies/surrogates/fits.json``'s record that names the committed S0: the
    fine-trained fit on all ``CASES`` training cases, refused unless there is exactly one."""
    entries = [
        e
        for e in record["fits"]
        if (e["surrogate"], e["labels"], int(e["cases"])) == ("S0", "fine", CASES)
    ]
    if len(entries) != 1:
        raise SystemExit(f"studies/surrogates/fits.json names no single S0 fit on {CASES} cases")
    return entries[0]


def checked_gate(read: Read, model: str) -> None:
    """A gate file refused unless it holds the model's threshold of sigma and of d on lift and on
    drag, each a finite number not below zero: the gate whose flags the README reports."""
    try:
        gates = json.loads(read.data)[model]
        values = [gates[q]["gate"][key] for q in ("Cl", "Cd") for key in ("sigma_95", "d_95")]
    except (KeyError, TypeError, ValueError) as error:
        raise SystemExit(f"{read.file}: no gate of {model} on lift and drag ({error!r})") from None
    if not all(isinstance(v, float) and math.isfinite(v) and v >= 0.0 for v in values):
        raise SystemExit(f"{read.file}: {model}'s gate is not four finite thresholds: {values}")


def models(train: list[dict[str, str]], fit_record: Read) -> list[Model]:
    """S0 as committed, then S0-thin (``fit_record`` is its record as the run checked it), each
    from its fit's file, checked against its record, with its validation predictions and gate."""
    fit = fit_thin().surrogates_fit()
    labels = fit.labels(train, "fine")
    committed = Read.of(SURROGATES / "fits.json")
    s0 = fit_bytes(SURROGATES, committed_s0(json.loads(committed.data)))
    raw = scalar.inputs(train)
    scale = scalar.Scaling.of(raw)
    files = {
        "fit": s0,
        "record": committed,
        "validation": Read.of(SURROGATES / "validation.csv"),
        "gate": Read.of(SURROGATES / "gate.json"),
    }
    out = [
        Model("S0", json.loads(s0.data), scale(raw), labels, scale, thin_airfoil.peak_inputs, files)
    ]

    record = json.loads(fit_record.data)
    thin = fit_bytes(HERE, record["fit"])
    x, scale = fit_thin().scaled(train)
    extremes = {"low": [float(v) for v in scale.low], "high": [float(v) for v in scale.high]}
    if {key: record["inputs"][key] for key in extremes} != extremes:
        raise SystemExit("fits.json: S0-thin's scaling is not its training cases' extremes")
    files = {"fit": thin, "record": fit_record}
    for key, name in (("validation", "validation.csv"), ("gate", "gate.json")):
        files[key] = Read.of(HERE / name)
        if sha256(files[key].data) != record["outputs"][name]:
            raise SystemExit(f"{name}: not the file S0-thin's record names (its SHA-256)")
    out.append(
        Model("S0-thin", json.loads(thin.data), x, labels, scale, thin_airfoil.inputs, files)
    )
    for model in out:
        checked_gate(model.files["gate"], model.name)
    return out


class Predicted(NamedTuple):
    mean: Array
    sigma: Array
    distance: Array


def finite(value: Predicted, k: int) -> bool:
    """Whether every value of the ``k``th row's predictions is finite."""
    return bool(
        np.isfinite(value.mean[k]).all()
        and np.isfinite(value.sigma[k]).all()
        and np.isfinite(value.distance[k])
    )


def predict(model: Model, rows: Sequence[Mapping[str, str]]) -> Predicted:
    """A model's predictions of ``rows``, one batch: Cl, Cd and Cm, their spreads, and each row's
    distance d to the training cases on the model's inputs."""
    x = model.scale(model.inputs(rows))
    mean, sigma = fit_thin().surrogates_fit().predict_s0(model.fitted, model.x, model.labels, x)
    return Predicted(mean, sigma, scalar.distance(x, model.x))


def cells(model: str, value: Predicted, k: int) -> dict[str, str]:
    """A row's predictions as written, under the model's column names."""
    number = fit_thin().surrogates_fit().number
    found = {
        f"{model}_{q}{part}": number(table[k, c])
        for c, q in enumerate(scalar.QUANTITIES)
        for part, table in (("", value.mean), ("_sigma", value.sigma))
    }
    return found | {f"{model}_d": number(value.distance[k])}


def unlike_validation(found: Sequence[Model], validation: list[dict[str, str]]) -> list[str]:
    """Where this code's predictions of the validation cases differ from each model's recorded
    ones (its validation file, as read), compared as the files hold them, d included. Nothing, if
    every one is the same to the bit."""
    problems: list[str] = []
    names = [row["name"] for row in validation]
    for model in found:
        recorded = model.files["validation"].rows()
        if [row["name"] for row in recorded] != names:
            problems.append(f"{model.name}'s validation.csv: not the validation cases in order")
            continue
        value = predict(model, validation)
        for k, row in enumerate(recorded):
            for column, text in cells(model.name, value, k).items():
                held = row["d"] if column == f"{model.name}_d" else row[column]
                if held != text:
                    problems.append(f"{model.name} {row['name']} {column}: {text}, not {held}")
    return problems


def table(rows: list[dict[str, str]], values: Mapping[str, Predicted]) -> bytes:
    """``predictions.csv``: each case's name, then each model's columns."""
    lines = [
        {"name": row["name"]}
        | {
            key: text
            for name, value in values.items()
            for key, text in cells(name, value, k).items()
        }
        for k, row in enumerate(rows)
    ]
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(lines[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(lines)
    return out.getvalue().encode()


def predictions(out: Path, code: dict[str, Any], fit_record: Read) -> None:
    """Check, predict and write the predictions into ``out``, a staging folder; ``code`` is the
    commit the run started from, and ``fit_record`` S0-thin's record as the run checked it."""
    cpu, wall = time.process_time(), time.perf_counter()
    fit = fit_thin().surrogates_fit()
    rule = fit_thin().design()
    train, validation = fit.read()
    design = Read.of(HERE / "design.csv")
    readme = Read.of(HERE / "README.md")
    problems = rule.unchanged(design.data, readme.data)
    if problems:
        raise SystemExit("; ".join(problems))
    rows = design.rows()
    found = models(train, fit_record)
    problems = unlike_validation(found, validation)
    if problems:
        raise SystemExit(
            f"{len(problems)} validation predictions differ from the recorded ones, so no case of"
            f" the design is predicted: {'; '.join(problems[:5])}"
        )
    print("the validation cases' predictions are the recorded ones, to the bit", flush=True)
    environment = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "threads": fit.THREADS,
        "cpu": cpu_model(),
    }  # read now: a failure here comes before any case of the design

    # From here on, the design is predicted: a run stopped now keeps its staging folder.
    durable(out / STARTED, f"{code['commit']} {time.strftime('%Y-%m-%d %H:%M:%S %z')}\n".encode())
    synced(out.parent)
    values = {model.name: predict(model, rows) for model in found}
    written = table(rows, values)
    durable(out / OUTPUTS[0], written)
    not_finite = {
        name: [row["name"] for k, row in enumerate(rows) if not finite(value, k)]
        for name, value in values.items()
    }
    record = {
        "code": code,
        "rule": {"file": readme.file, "sha256": rule.rule(readme.data)},
        "design": design.named() | {"names": [row["name"] for row in rows]},
        "models": {
            model.name: {key: read.named() for key, read in model.files.items()} for model in found
        },
        "validation": (
            "Before any case of the design, this code predicted the validation cases with each"
            " model, to the bit as recorded in that model's validation file, d included."
        ),
        "files": {OUTPUTS[0]: sha256(written)},
        "not_finite": {name: cases for name, cases in not_finite.items() if cases},
        "environment": environment,
        "run": {
            "cpu_seconds": round(time.process_time() - cpu, 1),
            "wall_seconds": round(time.perf_counter() - wall, 1),
        },
    }
    durable(out / OUTPUTS[1], (json.dumps(record, indent=2) + "\n").encode())


def publish(staging: Path) -> None:
    """Move a finished run's files into place, its record last, on the disk before the marker is
    removed; then remove the staging folder."""
    for name in OUTPUTS:
        os.replace(staging / name, HERE / name)
    synced(HERE)
    (staging / STARTED).unlink()
    staging.rmdir()
    synced(HERE)


def named_by(record: Path, table: Path) -> bool:
    """Whether ``table`` is there and is the ``predictions.csv`` that the ``record`` names."""
    files = json.loads(record.read_bytes())["files"]
    return table.exists() and files[OUTPUTS[0]] == sha256(table.read_bytes())


def left_over() -> None:
    """A staging folder a stopped run left stops the next run, saying what to do with it."""
    left = sorted(HERE.glob(f"{STAGING}*"))
    for path in left:
        names = {entry.name for entry in path.iterdir()}
        keep = (
            f"keep {path.name}; the design is not predicted again, and what is done now is a"
            " change after the rule (README.md)"
        )  # where a table is not its record's: the folder may hold the only copy of it
        if (HERE / OUTPUTS[1]).exists():  # the record is moved into place last
            if not named_by(HERE / OUTPUTS[1], HERE / OUTPUTS[0]):
                raise SystemExit(
                    f"{HERE} holds {path.name}, left by a run that put its {OUTPUTS[1]} in place,"
                    f" and {OUTPUTS[0]} is not beside this file as that record names it: {keep}"
                )
            raise SystemExit(
                f"{HERE} holds {path.name}, left by a run that put its predictions in place and"
                f" was stopped before it removed the folder ({OUTPUTS[0]} is the file"
                f" {OUTPUTS[1]} names): remove {path.name}. The design is not predicted again."
            )
        if OUTPUTS[1] in names:  # the record is written whole, after the predictions
            table = path / OUTPUTS[0] if OUTPUTS[0] in names else HERE / OUTPUTS[0]
            if not named_by(path / OUTPUTS[1], table):
                raise SystemExit(
                    f"{HERE} holds {path.name}, left by a run that finished, and its {OUTPUTS[0]},"
                    f" in {path.name} or beside this file, is not the file its {OUTPUTS[1]} names:"
                    f" {keep}"
                )
            remaining = " and then its ".join(name for name in OUTPUTS if name in names)
            raise SystemExit(
                f"{HERE} holds {path.name}, left by a run that finished (it wrote its"
                f" {OUTPUTS[1]}) and was stopped before it had put everything in place: move its"
                f" {remaining} beside this file, then remove it. The design is not predicted"
                " again."
            )
        if STARTED in names:
            raise SystemExit(
                f"{HERE} holds {path.name}, left by a run stopped once it had written its"
                f" {STARTED} (its checks passed, just before it predicted the design) and before it"
                " finished: the design is predicted once, so no run predicts it again, and what is"
                " done now is a change after the rule (README.md)"
            )
    if left:
        raise SystemExit(
            f"{HERE} holds {', '.join(path.name for path in left)}, left by a run stopped before"
            " the design's predictions began: remove it, and run again"
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.parse_args(argv)
    with threadpool_limits(limits=fit_thin().surrogates_fit().THREADS), exclusive(HERE):
        code = fit_thin().ready()  # within the hold: no other run of the study's commands
        left_over()
        present = [name for name in OUTPUTS if (HERE / name).exists()]
        if present:
            raise SystemExit(f"{', '.join(present)} already there: the design is predicted once")
        if not (HERE / "fits.json").exists():
            raise SystemExit("S0-thin is not fitted: run fit_thin.py first, from this commit")
        fit_record = Read.of(HERE / "fits.json")
        if json.loads(fit_record.data)["code"] != code:
            raise SystemExit("fits.json: S0-thin was fitted from another commit than this one")
        staging = Path(tempfile.mkdtemp(prefix=STAGING, dir=HERE))
        try:
            predictions(staging, code, fit_record)
        except BaseException:
            if (staging / STARTED).exists():  # the design predicted: kept, not predicted again
                print(f"stopped: {staging} is kept (see its {STARTED})", flush=True)
            else:
                shutil.rmtree(staging, ignore_errors=True)
            raise
        publish(staging)
    print(f"wrote {', '.join(OUTPUTS)} in {HERE}", flush=True)


if __name__ == "__main__":
    main()
