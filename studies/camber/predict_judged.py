"""S0-thin's predictions of the dataset's judged cases, made after the camber study's answer.

    uv run --extra ml python studies/camber/predict_judged.py

writes ``judged.csv`` beside this file, once: a row for each case of the dataset's four judged sets
(``SETS``) in the dataset manifest's order, with S0-thin's Cl, Cd and Cm, each with its spread, and
the case's distance d, as ``predict_design.table`` writes ``predictions.csv``'s rows for S0-thin.
The committed S0's predictions of the same cases are ``studies/surrogates/predictions/``'s
``S0-fine-500.csv``.

They are made after the fact. Those sets had been judged before, and S0-thin's inputs were chosen
once the 230 probe had read them, before the study's rule (README.md, "What was known when this was
written"), so these predictions answer no question and enter no rule (prereg.md, "20 December 2026:
S0-thin's predictions of the judged sets, after the fact"). They are made from the files the
design's predictions were made from: both models are built by ``predict_design.models`` and refused
unless every file it read for each (its fit, its record, its validation predictions and its gate)
is the one ``predictions.json`` names. Before any judged case is predicted, both models' validation
predictions must be the recorded ones, to the bit (``predict_design.unlike_validation``); then the
judged cases are predicted in one batch, under the fits' thread count. ``written`` returns the
file's bytes and writes nothing; ``main`` writes them, whole or not at all, and never over a file
that is there.

Needs the ml extra (scikit-learn, and PyTorch, which ``studies/surrogates/fit.py`` imports).
"""

from __future__ import annotations

import importlib.util
import json
import os
import tempfile
from functools import cache
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
#: The file written, beside this one.
OUTPUT = HERE / "judged.csv"
#: The record of the design's predictions: the files each model was read from.
RECORD = HERE / "predictions.json"
#: The committed S0's predictions of the judged cases, and their record.
PREDICTIONS = REPO / "studies" / "surrogates" / "predictions"
#: The dataset's judged sets, whose cases are predicted in the manifest's order.
SETS = ("test", "thick", "high-alpha", "230xx")
MODEL = "S0-thin"


@cache
def predict_design() -> Any:
    """``predict_design.py``: the models as the design was predicted, and how a row is written."""
    path = HERE / "predict_design.py"
    spec = importlib.util.spec_from_file_location("camber_predict_design", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def judged() -> list[dict[str, str]]:
    """The dataset manifest's rows of the judged sets, in its order, refused unless each set has
    the cases ``studies/surrogates/predictions/predictions.json`` names for it, in that order."""
    module = predict_design()
    manifest = module.Read.of(REPO / "studies" / "dataset" / "manifest.csv").rows()
    rows = [row for row in manifest if row["set"] in SETS]
    record = json.loads((PREDICTIONS / "predictions.json").read_text())
    for name in SETS:
        if [row["name"] for row in rows if row["set"] == name] != record["cases"][name]:
            raise SystemExit(f"manifest.csv: its {name} set is not the one predictions.json names")
    return rows


def checked(found: list[Any]) -> None:
    """Refused unless each model was read from the files ``predictions.json`` names for it."""
    named = json.loads(RECORD.read_text())["models"]
    for model in found:
        read = {key: value.named() for key, value in model.files.items()}
        if read != named.get(model.name):
            raise SystemExit(
                f"{model.name}: not read from the files {RECORD.name} names (its fit, record,"
                " validation predictions and gate)"
            )


def written() -> bytes:
    """``judged.csv``'s bytes: S0-thin's predictions of the judged cases, made once both models are
    the design's and their validation predictions the recorded ones, to the bit."""
    module = predict_design()
    fit = module.fit_thin().surrogates_fit()
    train, validation = fit.read()
    found = module.models(train, module.Read.of(HERE / "fits.json"))
    checked(found)
    rows = judged()
    with module.threadpool_limits(limits=fit.THREADS):
        problems = module.unlike_validation(found, validation)
        if problems:
            raise SystemExit(
                f"{len(problems)} validation predictions differ from the recorded ones, so no"
                f" judged case is predicted: {'; '.join(problems[:5])}"
            )
        (model,) = [m for m in found if m.name == MODEL]
        value = module.predict(model, rows)
    not_finite = [row["name"] for k, row in enumerate(rows) if not module.finite(value, k)]
    if not_finite:
        raise SystemExit(f"{MODEL}'s predictions are not finite for {', '.join(not_finite)}")
    return module.table(rows, {MODEL: value})


def publish(data: bytes) -> None:
    """``data`` as ``OUTPUT``, whole or not at all: written to a temporary file of its own beside
    it, then linked into place, which refuses a file that is there (``os.link`` replaces none)."""
    handle, name = tempfile.mkstemp(prefix=f".{OUTPUT.stem}-", suffix=".part", dir=OUTPUT.parent)
    part = Path(name)
    try:
        with os.fdopen(handle, "wb") as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        os.chmod(part, 0o644)
        try:
            os.link(part, OUTPUT)
        except FileExistsError:
            raise SystemExit(
                f"{OUTPUT.name} is there already: the judged cases are predicted once"
            ) from None
    finally:
        part.unlink(missing_ok=True)


def main() -> None:
    if OUTPUT.exists():
        raise SystemExit(f"{OUTPUT.name} is there already: the judged cases are predicted once")
    publish(written())
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
