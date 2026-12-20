"""The demo page's model, ``demo/model.js``, against S0-thin's committed predictions.

At every case with a committed prediction of S0-thin (the camber study's model,
``studies/camber/``), model.js, given the case's design alone, gives that prediction: the 50
validation cases (``validation.csv``), the dataset's 240 judged cases, predicted after the camber
study's answer (``judged.csv``), and the camber study's 32 (``predictions.csv``). It is built as
the page builds it, from ``demo/data/s0-thin.json``, under Node, which runs ``demo_model.mjs``
beside this file for all the cases at once; the test is skipped where ``node`` is not found. The
designs come from the designs the predictions were made from (``studies/dataset/design.csv`` and
the camber study's ``design.csv``), not from the page's data.
"""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, NamedTuple

import pytest

ROOT = Path(__file__).resolve().parent.parent
CAMBER = ROOT / "studies" / "camber"
DATA = ROOT / "demo" / "data" / "s0-thin.json"
HARNESS = Path(__file__).resolve().with_name("demo_model.mjs")
MODEL = "S0-thin"
QUANTITIES = ("Cl", "Cd", "Cm")
#: The committed files of S0-thin's predictions, each with its column of d.
PREDICTIONS = (
    (CAMBER / "validation.csv", "d"),
    (CAMBER / "judged.csv", f"{MODEL}_d"),
    (CAMBER / "predictions.csv", f"{MODEL}_d"),
)
#: The largest differences allowed from the committed predictions: a distance's; a mean's, by
#: quantity; and a spread's, as a share of the committed one. The committed ones are
#: scikit-learn's, from LAPACK's Cholesky factor of K; model.js factors K by its own loops, and
#: S0-thin's weights reach about 6,000 against predictions near 1, so the two agree only so far.
#: Measured on 21 December 2026 over the 322 cases, model.js against them: d to 3.3e-16; the mean
#: to 1.13e-8 in Cl, 2.8e-11 in Cd and 2.26e-9 in Cm; sigma to 3.1e-7 of itself. The same
#: posterior worked out by hand in numpy, with numpy's own Cholesky factor, agreed to 1.34e-8,
#: 4.8e-11, 1.53e-9 and 3.3e-7. Each tolerance is about six to nine times the agreement found
#: (d's, three hundred), and far inside what the page shows and the gate's margin: the committed
#: case nearest its threshold is 0.16% from it.
DISTANCE = 1e-13
MEAN = {"Cl": 1e-7, "Cd": 2e-10, "Cm": 2e-8}
SIGMA = 2e-6


def rows(path: Path) -> list[dict[str, str]]:
    with path.open() as f:
        return list(csv.DictReader(f))


def design(row: dict[str, str]) -> dict[str, Any]:
    """A design's row as model.js takes it: m and p None for a 5-digit section, which has none."""
    return {
        "family": row["family"],
        "m": float(row["m"]) if row["m"] else None,
        "p": float(row["p"]) if row["p"] else None,
        "t": float(row["t"]),
        "alpha_deg": float(row["alpha_deg"]),
        "reynolds": float(row["reynolds"]),
    }


class Case(NamedTuple):
    """A case with a committed prediction of S0-thin: its name, its design, and that prediction
    (Cl, Cd and Cm, each with its ``_sigma``, and ``d``)."""

    name: str
    design: dict[str, Any]
    committed: dict[str, float]


def cases() -> list[Case]:
    designs = {row["name"]: row for row in rows(ROOT / "studies" / "dataset" / "design.csv")}
    designs |= {row["name"]: row for row in rows(CAMBER / "design.csv")}
    found: list[Case] = []
    for path, distance in PREDICTIONS:
        for row in rows(path):
            committed = {
                f"{q}{part}": float(row[f"{MODEL}_{q}{part}"])
                for q in QUANTITIES
                for part in ("", "_sigma")
            }
            committed["d"] = float(row[distance])
            found.append(Case(row["name"], design(designs[row["name"]]), committed))
    return found


def test_the_cases_are_every_case_with_a_committed_prediction_of_s0_thin():
    found = [case.name for case in cases()]
    assert len(found) == len(set(found)) == 322
    prefixes = [name.rsplit("-", 1)[0] for name in found]
    counts = {prefix: prefixes.count(prefix) for prefix in dict.fromkeys(prefixes)}
    assert counts == {
        "validation": 50,
        "test": 150,
        "thick": 30,
        "high-alpha": 30,
        "230xx": 30,
        "210xx": 8,
        "220xx": 8,
        "240xx": 8,
        "250xx": 8,
    }


@pytest.fixture(scope="module")
def predicted() -> list[tuple[Case, dict[str, Any]]]:
    """Each case with model.js's prediction of its design."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    found = cases()
    done = subprocess.run(
        [node, str(HARNESS), str(DATA)],
        input=json.dumps([case.design for case in found]),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    out: list[dict[str, Any]] = json.loads(done.stdout)
    assert len(out) == len(found)
    return list(zip(found, out, strict=True))


def worst(differences: list[tuple[float, str]]) -> str:
    return ", ".join(f"{name}: {value:.3g}" for value, name in sorted(differences)[-3:])


def test_model_js_gives_each_case_s_committed_distance(
    predicted: list[tuple[Case, dict[str, Any]]],
):
    differences = [(abs(out["d"] - case.committed["d"]), case.name) for case, out in predicted]
    assert max(differences)[0] <= DISTANCE, worst(differences)


@pytest.mark.parametrize("quantity", QUANTITIES)
def test_model_js_gives_each_case_s_committed_mean(
    predicted: list[tuple[Case, dict[str, Any]]], quantity: str
):
    differences = [
        (abs(out[quantity]["mean"] - case.committed[quantity]), case.name)
        for case, out in predicted
    ]
    assert max(differences)[0] <= MEAN[quantity], worst(differences)


@pytest.mark.parametrize("quantity", QUANTITIES)
def test_model_js_gives_each_case_s_committed_spread(
    predicted: list[tuple[Case, dict[str, Any]]], quantity: str
):
    differences = [
        (abs(out[quantity]["sigma"] / case.committed[f"{quantity}_sigma"] - 1.0), case.name)
        for case, out in predicted
    ]
    assert max(differences)[0] <= SIGMA, worst(differences)


def test_model_js_gives_each_case_s_lift_to_drag_from_its_committed_lift_and_drag(
    predicted: list[tuple[Case, dict[str, Any]]],
):
    # L/D moves by at most (|dCl| + |L/D| |dCd|) / |Cd| when Cl and Cd move by dCl and dCd.
    differences: list[tuple[float, str]] = []
    for case, out in predicted:
        cl, cd = case.committed["Cl"], case.committed["Cd"]
        allowed = (MEAN["Cl"] + abs(cl / cd) * MEAN["Cd"]) / abs(cd)
        differences.append((abs(out["liftToDrag"] - cl / cd) / allowed, case.name))
    assert max(differences)[0] <= 1.0, worst(differences)
