"""Each fine-trained surrogate's predictions of question 4's candidates, made once: after the
searches, and before any candidate is solved, so that every prediction predates every solve
(prereg.md, "Question 4", and its entry of 12 December).

S0, S1 and S2, each trained on the fine values of the 500 training cases, predict every candidate
of ``search/candidates.csv``, in its order, as each predicted the judged sets (``predict.py``):

- S0 and S1, from the fine-trained fits ``fits.json`` names, every candidate in one batch on the
  CPU, as ``fit.py`` predicted the validation set (PyTorch and the BLAS on 8 threads, with
  PyTorch's deterministic algorithms); each fit's file refused unless its SHA-256 is the one
  ``fits.json`` names.
- S2, from the members and guards ``fits-S2.json`` names, one candidate at a time on the GPU, as
  it predicts a judged case: on the candidate's fine grid, built in memory by the dataset's
  generator at its design, the search's Reynolds number and its α. A candidate whose grid the
  generator refuses (``cgrid.generate``, then ``polymesh.build``) is one S2 cannot predict: its
  Cl and Cd are both empty, and the record says why; no other error is taken for that. The
  members' mean at the candidate's faces, and each member's, are kept outside git, in
  ``build/s2/candidates/``, for question 4's figure, each file named in the record by its SHA-256.

Before any candidate, the same code predicts the 50 validation cases, and the run stops, writing
nothing, unless they are the frozen ones to the bit (``predict.unlike_validation``).

It writes ``S0-fine-500-candidates.csv`` and S1's and S2's alike into ``predictions/`` beside
this file (each candidate's name, Cl and Cd, as ``judge.py`` reads them), and
``candidates.json``: the commit, ``candidates.csv`` by its SHA-256 and its names, each fit, each
file written and kept by its SHA-256, any prediction or kept field that is not finite
(``judge.py`` stops on such a prediction), each candidate S2 could not predict and why, the
environment and the time.

It starts only as ``predict.py``'s commands start (``predict.ready``: from a commit that is
pushed, with no tracked file modified and no file of the code left out of git, and the freeze's
data, fits and code unchanged since it), and only where ``search/candidates.csv`` is committed
and is the runs' candidates as ``search.py`` writes them from their records, as ``judge.py``
holds it to be; one run at a time, of it or of ``predict.py`` (both hold this folder), and once:
it will not start where any of its outputs, or a staging folder a stopped run of it left, is
there. It writes into a staging folder beside this file and moves its files into place once every
check has passed, its record last. A run stopped once the candidates' predictions have begun
keeps its staging folder, marked (``STARTED``), and no run predicts them again.

Usage:
    uv run --extra ml python studies/surrogates/candidates.py   # nothing else on the GPU
"""

# torch annotates some of its own functions only in part.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import shutil
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import fit  # the fits' own code, beside this file: the cases, and the threads S0 and S1 ran on
import judge  # the numbers' script, beside this file: the fine-trained surrogates and columns
import numpy as np
import predict  # the judged predictions' script, beside this file: the fits, S2 and the guards
import s2fit  # S2's training script, beside this file: a candidate's grid, as S2 was trained on
import torch
from threadpoolctl import threadpool_limits

from foam_surrogate import guard, polymesh, s2, s2ensemble, scalar, search
from foam_surrogate.search import CANDIDATES as CANDIDATE_COLUMNS
from foam_surrogate.search import exclusive

Array = s2.Array

#: Question 4's candidates as ``search.py`` writes them, beside this file; the record of the
#: fine-trained surrogates' predictions of them, beside those in ``predictions/``; S2's
#: prediction at each candidate's faces, kept outside git for the figure; and the start of the
#: name of a run's staging folder, beside this file.
CANDIDATES = Path("search") / "candidates.csv"
CANDIDATES_RECORD = "candidates.json"
KEPT_CANDIDATES = Path("build") / "s2" / "candidates"
STAGING = ".candidates-"
#: Written into the staging folder, on the disk, once the validation cases have come out as
#: frozen and before the first candidate is predicted: a run stopped after it keeps its folder,
#: and no run predicts the candidates again.
STARTED = "candidates-started"


def candidate_file(surrogate: str) -> str:
    """A fine-trained surrogate's predictions of the candidates, as ``judge.py`` names the file."""
    return f"{surrogate}-fine-500-candidates.csv"


def read_candidates(data: bytes) -> list[dict[str, str]]:
    """Question 4's candidates from the bytes of ``candidates.csv``, in the order they are solved:
    refused unless it has the columns ``search.py`` writes and names each candidate once; with no
    candidate, there is nothing to predict."""
    reader = csv.DictReader(io.StringIO(data.decode()))
    rows = list(reader)
    if tuple(reader.fieldnames or ()) != CANDIDATE_COLUMNS:
        raise ValueError("search/candidates.csv: not the columns search.py writes")
    names = [row["name"] for row in rows]
    if len(set(names)) != len(names):
        raise ValueError("search/candidates.csv: a candidate named twice")
    if not rows:
        raise SystemExit("search/candidates.csv holds no candidate: there is nothing to predict")
    return rows


def runs_candidates(train: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    """The candidates as ``search.py`` writes them from the runs' records beside them
    (``search.candidate_rows``), with the inputs scaled as for training: what ``judge.py`` holds
    ``candidates.csv`` to. A record written for another run than its file's is refused, as
    ``judge.py`` refuses it."""
    folder = predict.HERE / CANDIDATES.parent
    records: dict[str, Any] = {}
    for surrogate, kind in search.SEARCHES:
        for seed in search.SEEDS:
            path = folder / f"{surrogate}-{kind}-{seed}.json"
            if not path.exists():
                continue
            record = json.loads(path.read_text())
            if (record.get("name"), record.get("seed")) != (path.stem, seed):
                raise SystemExit(
                    f"search/{path.name}: written for another run, so none is predicted"
                )
            records[path.stem] = record
    return search.candidate_rows(records, scalar.Scaling.of(scalar.inputs(train)))


def design_row(candidate: Mapping[str, str]) -> dict[str, str]:
    """A candidate as a row of the design table, as S2 and the re-run take it: a 4-digit section
    at its design and the search's Reynolds number, under its own name, with its run's seed."""
    return {
        "name": candidate["name"],
        "set": "candidate",
        "seed": candidate["seed"],
        "family": "4-digit",
        **{key: candidate[key] for key in ("m", "p", "t", "alpha_deg", "reynolds")},
    }


def refused(row: Mapping[str, str]) -> str | None:
    """Why the dataset's generator cannot build the fine grid S2 is given for ``row``
    (``cgrid.generate``, then ``polymesh.build``), or None. S2 cannot predict such a design, as in
    the search (prereg.md, 6 December 2026); no other error is taken for that."""
    try:
        polymesh.build(s2fit.grid_of(row))
    except ValueError as error:
        return str(error)
    return None


def write_candidates(
    path: Path, rows: Sequence[Mapping[str, str]], values: Sequence[Array | None]
) -> None:
    """A surrogate's predictions of the candidates as ``judge.py`` reads them: each one's name, Cl
    and Cd, both empty for a candidate it could not predict (None)."""
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["name", *judge.QUANTITIES])
        for row, value in zip(rows, values, strict=True):
            cells = ["" for _ in judge.QUANTITIES] if value is None else map(predict.number, value)
            writer.writerow([row["name"], *cells])


def not_finite(rows: Sequence[Mapping[str, str]], values: Sequence[Array | None]) -> list[str]:
    """The candidates whose predicted Cl or Cd is not finite (``judge.py`` stops on one)."""
    return [
        row["name"]
        for row, value in zip(rows, values, strict=True)
        if value is not None and not np.isfinite(value).all()
    ]


def candidate_predictions(out: Path, device: torch.device, code: dict[str, Any]) -> None:
    """Check, predict and write the candidates' predictions into ``out``, a staging folder: each
    fine-trained surrogate's file, S2's kept fields in ``kept/`` and the record; ``code`` is the
    commit it started from."""
    cpu, wall = time.process_time(), time.perf_counter()
    data = (predict.HERE / CANDIDATES).read_bytes()
    rows = read_candidates(data)
    train, validation = fit.read()
    if rows != runs_candidates(train):
        raise SystemExit(
            "search/candidates.csv: not the runs' candidates as search.py writes them from their"
            " records (search/*.json), so none is predicted"
        )
    fits_record = (predict.HERE / "fits.json").read_bytes()
    plan = predict.PLAN[0]
    fits = [f for f in predict.scalar_fits(json.loads(fits_record)) if (f.labels, f.cases) == plan]
    given = predict.training(train)
    s2_record = (predict.HERE / "fits-S2.json").read_bytes()
    record = json.loads(s2_record)
    ensemble = s2ensemble.load(predict.MEMBERS, record, device)
    guards = s2ensemble.Guards.load(
        predict.REPO / record["guards"]["file"], record["guards"]["sha256"]
    )
    machine = predict.environment(device)  # read now: a failure here comes before any candidate

    problems = predict.unlike_validation(fits, given, validation, ensemble, guards)
    if problems:
        shown = "; ".join(problems[:5])
        raise SystemExit(
            f"{len(problems)} validation predictions differ from the frozen ones, so no"
            f" candidate is predicted: {shown}"
        )
    print("the 50 validation cases' predictions are the frozen ones, to the bit", flush=True)

    # From here on, candidates are predicted: a run stopped now keeps its staging folder.
    stamp = time.strftime("%Y-%m-%d %H:%M:%S %z")
    predict.durable(out / STARTED, f"{code['commit']} {stamp}\n".encode())
    predict.synced(out.parent)
    bad: dict[str, list[str]] = {}
    with predict.as_fitted():
        for found in fits:  # S0's fit, then S1's: every candidate in one batch
            means = list(
                predict.predict_scalar(found, given, rows).mean[:, : len(judge.QUANTITIES)]
            )
            name = candidate_file(found.surrogate)
            write_candidates(out / name, rows, means)
            bad[name] = not_finite(rows, means)
            print(f"{found.surrogate}: {len(rows)} candidates", flush=True)

    kept_folder = out / "kept"
    kept_folder.mkdir()
    s2_means: list[Array | None] = []
    not_predicted: dict[str, str] = {}
    kept_bad: list[str] = []
    for row in map(design_row, rows):  # S2, one at a time
        why = refused(row)
        if why is not None:
            not_predicted[row["name"]] = why
            s2_means.append(None)
            continue
        case = predict.predicted(ensemble, row)
        saved = {key: value for key, value in predict.kept(case).items() if key.startswith("faces")}
        np.savez(kept_folder / f"{row['name']}.npz", **saved)
        if not all(np.isfinite(value).all() for value in saved.values()):
            kept_bad.append(row["name"])
        s2_means.append(scalar.ensemble(case.coefficients)[0])
    name = candidate_file("S2")
    write_candidates(out / name, rows, s2_means)
    bad[name] = not_finite(rows, s2_means)
    print(f"S2: {len(rows) - len(not_predicted)} of {len(rows)} candidates", flush=True)
    bad = {name: cases for name, cases in bad.items() if cases}
    for name, cases in bad.items():
        print(f"{name}: not finite for {', '.join(cases)}; judge.py will stop on it", flush=True)
    for name, why in not_predicted.items():
        print(f"S2 cannot predict {name}: {why}", flush=True)

    written = sorted(candidate_file(s) for s in judge.FINE_TRAINED)
    predict.write_record(
        out / CANDIDATES_RECORD,
        {
            "code": code,
            "freeze": predict.FREEZE,
            "candidates": {
                "file": (predict.HERE / CANDIDATES).relative_to(predict.REPO).as_posix(),
                "sha256": predict.sha256(data),
                "names": [row["name"] for row in rows],
            },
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
                    "sha256": predict.sha256(s2_record),
                },
            ],
            "fits_json": predict.sha256(fits_record),
            "validation": (
                "Before any candidate, this code predicted the 50 validation cases, to the bit as"
                " frozen: the fine-trained S0's and S1's means and spreads (validation.csv), and"
                " S2's members' Cl and Cd, means, spreads, scores and flags (validation-S2.csv)."
            ),
            "files": {name: predict.sha256((out / name).read_bytes()) for name in written},
            "not_finite": bad,
            "not_predicted": {"S2": not_predicted} if not_predicted else {},
            "kept": {
                "folder": (predict.HERE / KEPT_CANDIDATES).relative_to(predict.REPO).as_posix(),
                "what": "S2's prediction at each candidate's faces: kept()'s faces and"
                " faces_members, as numpy's savez",
                "files": {
                    p.name: predict.sha256(p.read_bytes()) for p in sorted(kept_folder.iterdir())
                },
                "not_finite": kept_bad,
            },
            "environment": machine,
            "run": {
                "cpu_seconds": round(time.process_time() - cpu, 1),
                "wall_seconds": round(time.perf_counter() - wall, 1),
            },
        },
    )


def put_candidates(staging: Path) -> None:
    """Move what ``candidate_predictions`` wrote into place: S2's kept fields, each surrogate's
    file, then the record; then remove the staging folder."""
    kept_folder = predict.HERE / KEPT_CANDIDATES
    kept_folder.parent.mkdir(parents=True, exist_ok=True)
    os.replace(staging / "kept", kept_folder)
    predict.PREDICTIONS.mkdir(exist_ok=True)
    for name in sorted(candidate_file(s) for s in judge.FINE_TRAINED):
        os.replace(staging / name, predict.PREDICTIONS / name)
    os.replace(staging / CANDIDATES_RECORD, predict.PREDICTIONS / CANDIDATES_RECORD)
    (staging / STARTED).unlink()
    staging.rmdir()


def left_over() -> None:
    """A staging folder a stopped run left stops the next run, saying what to do with it."""
    here = predict.HERE
    left = sorted(here.glob(f"{STAGING}*"))
    began = [path for path in left if (path / STARTED).exists()]
    written = [path / CANDIDATES_RECORD for path in left] + [
        predict.PREDICTIONS / CANDIDATES_RECORD
    ]
    finished = [path.name for path in left if (path / CANDIDATES_RECORD).exists()]
    if finished or (began and any(path.exists() for path in written)):
        names = ", ".join(finished or [path.name for path in began])
        raise SystemExit(
            f"{here} holds {names}, left by a `candidates.py` run that finished (it wrote its"
            f" {CANDIDATES_RECORD}) but was stopped before it had put everything in place: move"
            f" whichever of its kept/ and *-candidates.csv is still in it to"
            f" {here / KEPT_CANDIDATES} and {predict.PREDICTIONS}, then its {CANDIDATES_RECORD},"
            " then remove it"
        )
    if began:
        raise SystemExit(
            f"{here} holds {', '.join(path.name for path in began)}, left by a `candidates.py` run"
            " stopped after its candidates' predictions began and before it finished: the"
            " candidates are predicted once, so no run predicts them again, and what is done now"
            " is a change after training (prereg.md)"
        )
    if left:
        raise SystemExit(
            f"{here} holds {', '.join(path.name for path in left)}, left by a run stopped before"
            " its candidates' predictions began: remove it, and run again"
        )


def predict_candidates(code: dict[str, Any]) -> None:
    """The candidates' predictions, from a ready commit, with this folder held: once, from a
    commit that holds the candidates."""
    outputs = [predict.PREDICTIONS / candidate_file(s) for s in judge.FINE_TRAINED]
    outputs += [predict.PREDICTIONS / CANDIDATES_RECORD, predict.HERE / KEPT_CANDIDATES]
    present = [path.name for path in outputs if path.exists()]
    if present:
        raise SystemExit(f"{', '.join(present)} already there: the candidates are predicted once")
    held = (predict.HERE / CANDIDATES).relative_to(predict.REPO).as_posix()
    if not guard.git(predict.REPO, "ls-files", "--", held):
        raise SystemExit(
            "search/candidates.csv is not committed: the candidates are predicted only from a"
            " pushed commit that holds them"
        )
    device = predict.gpu()
    staging = Path(tempfile.mkdtemp(prefix=STAGING, dir=predict.HERE))
    try:
        candidate_predictions(staging, device, code)
    except BaseException:
        if (staging / STARTED).exists():  # candidates predicted: kept, not predicted again
            print(f"stopped: {staging} is kept (see its {STARTED})", flush=True)
        else:
            shutil.rmtree(staging, ignore_errors=True)
        raise
    put_candidates(staging)
    print(
        "wrote the candidates' predictions in"
        f" {predict.PREDICTIONS} and {predict.HERE / KEPT_CANDIDATES}"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.parse_args(argv)
    code = predict.ready("The candidates' predictions are made")
    with exclusive(predict.HERE):  # one run at a time, of this script or of predict.py
        left_over()
        predict_candidates(code)


if __name__ == "__main__":
    with threadpool_limits(limits=fit.THREADS):
        main()
