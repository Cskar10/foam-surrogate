"""S0-thin and its gate (README.md, "The models"): S0's recipe on the thin-airfoil inputs, from
the training and validation cases alone.

S0-thin is S0 (prereg.md, "The surrogates") with two inputs changed: in place of the maximum camber
m and its position p it takes the zero-lift angle in degrees and the quarter-chord moment of the
case's mean line in thin-airfoil theory (``foam_surrogate.thin_airfoil.inputs``), then t, the angle
of attack and log10 Re, each mapped to [0, 1] by its extremes over the 500 training cases and not
clipped. It is fitted by ``fit_s0`` of ``studies/surrogates/fit.py``, unchanged (its kernel,
constructor and settings), to the fine grid's Cl, Cd and Cm of the 500 training cases, on the CPU
with the BLAS on 8 threads, as ``fit.py`` fitted S0; read back from its file, it predicts the 50
validation cases in one batch, and its gate is set from those predictions by the rule that set
S0's (``fit.gate_record``: the 95th percentiles of sigma and of d over the predictions that do not
fail the engineering tolerance), d being the distance on S0-thin's own inputs. Only the training
and validation rows that head the design and the manifest are parsed (``fit.read``).

Writes, beside this file:

- ``fits/s0-thin-fine-500.json``: each quantity's fitted kernel, as ``fit_s0`` gives it.
- ``validation.csv``: S0-thin's validation predictions with their spreads, and each case's flag
  and distance d.
- ``gate.json``: S0-thin's gate on lift and on drag, with how many validation predictions fail
  and how many the gate and each signal alone flag, over all the cases and the unflagged ones.
- ``fits.json``: the record: the commit it started from, the inputs and their scaling, the
  recipe, the fit's file and SHA-256, its CPU and wall time and warnings, the SHA-256 of
  ``validation.csv`` and ``gate.json``, and the environment.

It starts only from a commit that is pushed, with no tracked file modified and no file of the
code left out of git, that holds the rule and the design unchanged (``design.unchanged``); one run
at a time, and not where any of its outputs, or a staging folder a stopped run left, is there. It
writes into a staging folder beside this file and moves its files into place once every check has
passed, the record last. One fit counts: the first whose record is in place, after which S0-thin
is not fitted again. A run that fails or is stopped before its record is in place has fitted
nothing that counts: it sees only the training and validation cases, and is run again from its
commit (README.md, "The work, in order"), which the README's changes report.

Usage: uv run --extra ml python studies/camber/fit_thin.py
"""

# scikit-learn ships no type information.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import platform
import shutil
import tempfile
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import scipy
import sklearn
from threadpoolctl import threadpool_limits

from foam_surrogate import guard, scalar, thin_airfoil
from foam_surrogate.runner import cpu_model
from foam_surrogate.search import exclusive

#: This script's folder, where the scripts it loads lie, and the folder it writes in.
CODE = Path(__file__).resolve().parent
HERE = CODE
REPO = HERE.parent.parent
Array = thin_airfoil.Array
#: The files of the code, and the study's rule and design, as git pathspecs: a run starts only with
#: none of them modified or left out of git (as the surrogates' commands start, with the code).
SOURCES = (
    "src",
    "studies/*.py",
    "studies/camber/README.md",
    "studies/camber/design.csv",
    "pyproject.toml",
    "uv.lock",
)
#: The model's name, as the predictions and the numbers name it.
MODEL = "S0-thin"
#: What a run writes beside this file, in the order it is moved into place: the record last.
FITS = "fits"
OUTPUTS = (FITS, "validation.csv", "gate.json", "fits.json")
STAGING = ".fit-thin-"


@cache
def surrogates_fit() -> ModuleType:
    """``studies/surrogates/fit.py``, S0's own code: its cases, its fit and its prediction."""
    path = CODE.parent / "surrogates" / "fit.py"
    spec = importlib.util.spec_from_file_location("surrogates_fit", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@cache
def design() -> ModuleType:
    """This study's ``design.py``: its design and its rule."""
    spec = importlib.util.spec_from_file_location("camber_design", CODE / "design.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {CODE / 'design.py'}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fit_file(cases: int) -> str:
    """S0-thin's file, beside this file: the fine values of ``cases`` training cases."""
    return f"{FITS}/s0-thin-fine-{cases:03d}.json"


def scaled(train: list[dict[str, str]]) -> tuple[Array, scalar.Scaling]:
    """S0-thin's inputs of the training cases, scaled by their extremes, and that scaling."""
    raw = thin_airfoil.inputs(train)
    scale = scalar.Scaling.of(raw)
    return scale(raw), scale


def run(out: Path, code: dict[str, Any]) -> None:
    """Fit, check and write everything into ``out``, a staging folder; ``code`` is the commit the
    run started from."""
    fit = surrogates_fit()
    train, validation = fit.read()
    x, scale = scaled(train)
    x_validation = scale(thin_airfoil.inputs(validation))
    fine, validation_fine = fit.labels(train, "fine"), fit.labels(validation, "fine")
    scalar.finite(x, x_validation, fine, validation_fine)

    took: dict[str, Any] = {}
    with fit.timed(took):
        record, raised, gps = fit.fit_s0(x, fine)
    (out / FITS).mkdir()
    path = out / fit_file(len(train))
    fit.write_json(path, record)

    # Read back from its file, it predicts the validation cases as the fit in memory did.
    mean, sigma = fit.predict_s0(json.loads(path.read_text()), x, fine, x_validation)
    for column, gp in enumerate(gps):
        found, spread = gp.predict(x_validation, return_std=True)
        if not (
            np.allclose(found, mean[:, column], rtol=1e-9, atol=0.0)
            and np.allclose(spread, sigma[:, column], rtol=1e-9, atol=0.0)
        ):
            raise RuntimeError("S0-thin read back from its file predicts otherwise than the fit")
    distance = scalar.distance(x_validation, x)
    scalar.finite(mean, sigma, distance)
    unflagged = np.array([row["flagged"] == "False" for row in validation])
    gates = {
        quantity: fit.gate_record(
            mean[:, column],
            sigma[:, column],
            validation_fine[:, column],
            distance,
            quantity,
            unflagged,
        )
        for column, quantity in enumerate(scalar.QUANTITIES[:2])
    }
    fit.write_json(out / "gate.json", {MODEL: gates})

    with (out / "validation.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        columns = [f"{MODEL}_{q}{part}" for q in scalar.QUANTITIES for part in ("", "_sigma")]
        writer.writerow(["name", "flagged", "d", *columns])
        for k, row in enumerate(validation):
            values = [
                fit.number(table[k, column])
                for column in range(len(scalar.QUANTITIES))
                for table in (mean, sigma)
            ]
            writer.writerow([row["name"], row["flagged"], fit.number(distance[k]), *values])

    fit.write_json(
        out / "fits.json",
        {
            "code": code,
            "model": MODEL,
            "inputs": {
                "order": list(thin_airfoil.INPUTS),
                "low": [float(v) for v in scale.low],
                "high": [float(v) for v in scale.high],
            },
            "cases": {"train": len(train), "validation": len(validation)},
            "s0": {"constructor": fit.S0_CONSTRUCTOR, "kernel": str(fit.kernel())},
            "fit": {
                "labels": "fine",
                "cases": len(train),
                "file": fit_file(len(train)),
                "sha256": fit.sha256(path),
                **took,
                "warnings": raised,
            },
            "environment": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "scikit-learn": sklearn.__version__,
                "threads": fit.THREADS,
                "cpu": cpu_model(),
            },
            "outputs": {name: fit.sha256(out / name) for name in ("validation.csv", "gate.json")},
        },
    )


def publish(staging: Path) -> None:
    """Move a checked run's files into place, the record last, then remove the staging folder."""
    for name in OUTPUTS:
        os.replace(staging / name, HERE / name)
    staging.rmdir()


def ready() -> dict[str, Any]:
    """The commit a run starts from, refused unless it is pushed, with nothing of the code
    modified, and holds the rule and the design unchanged; taken as it starts."""
    rule = design()
    found = rule.unchanged(rule.contents(HERE / "design.csv"), rule.contents(HERE / "README.md"))
    problems = guard.unready(REPO, SOURCES) + found
    if problems:
        raise SystemExit(
            "S0-thin is fitted only from a pushed commit, with nothing of the code modified, that"
            " holds the rule and the design: " + "; ".join(problems)
        )
    return guard.code_version(REPO, SOURCES)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.parse_args(argv)
    with threadpool_limits(limits=surrogates_fit().THREADS), exclusive(HERE):
        code = ready()  # within the hold: no other run of the study's commands
        left = sorted(path.name for path in HERE.glob(f"{STAGING}*"))
        fitted = (HERE / OUTPUTS[-1]).exists()  # the record is moved into place last
        if left and fitted:
            raise SystemExit(
                f"{HERE} holds {', '.join(left)}, left by a run that put S0-thin's fit in place"
                f" (its {OUTPUTS[-1]} is there) and was stopped before it removed the folder: the"
                f" fit stands; remove {', '.join(left)}, and do not fit S0-thin again"
            )
        if left:
            raise SystemExit(
                f"{HERE} holds {', '.join(left)}, left by a run that was stopped or killed: remove"
                f" them, and any of {', '.join(OUTPUTS)} moved beside them, and run again"
            )
        if fitted:
            raise SystemExit(
                f"{HERE} holds {OUTPUTS[-1]} already: S0-thin's fit is in place, and it is not"
                " fitted again"
            )
        present = [name for name in OUTPUTS if (HERE / name).exists()]
        if present:
            raise SystemExit(
                f"{HERE} holds {', '.join(present)} without {OUTPUTS[-1]}: a fit counts only once"
                " its record is in place; remove them, and run again"
            )
        staging = Path(tempfile.mkdtemp(prefix=STAGING, dir=HERE))
        try:
            run(staging, code)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        publish(staging)
    print(f"wrote {', '.join(OUTPUTS)} in {HERE}", flush=True)


if __name__ == "__main__":
    main()
