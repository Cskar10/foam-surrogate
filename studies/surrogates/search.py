"""Run question 4's searches (prereg.md, "Question 4") on the fine-trained S0: plain and gated,
each once with each seed, 0, 1 and 2, after the freeze.

Each run is ``foam_surrogate.search.run``: SciPy's ``differential_evolution(f, bounds, rng=seed)``
with its other settings the defaults, maximising S0's predicted lift over its predicted drag at
Re = 3 million, one design at a time. S0 is rebuilt from its committed file
(``fits/s0-fine-500.json``) and the training cases, and the gated search takes its gate from
``gate.json``. S2 joins with its own fit in week 4: it is searched only if its Cl and Cd are
judged (prereg, "The surrogates").

Writes into ``search/`` beside this file, through ``foam_surrogate.search``: for each run, each
attempt's log (``S0-plain-0-attempt-1.csv``: every design it tried, with its prediction, whether
its gate flagged it and its f) and the run's record (``S0-plain-0.json``: the optimiser's result,
the candidate, the fit and gate searched, the versions and the attempts); then
``candidates.csv``, every candidate in the order they are solved, each with the candidate whose
solve it takes. A run written before is kept; an attempt that ends without a result is followed
by one more from its seed. It runs only with the SciPy that prereg.md names, and only after the
freeze: from a commit that holds the freeze's files and is pushed, with no tracked file modified,
which each run's record names.

Usage: uv run --extra ml python studies/surrogates/search.py
"""

# scikit-learn ships no type information, which a strict type check reports at every call.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

from __future__ import annotations

import json
import math
import platform
import subprocess
from pathlib import Path
from typing import Any, cast

import fit  # the fits' own code, beside this file
import numpy as np
import scipy
import sklearn
from sklearn.gaussian_process import GaussianProcessRegressor
from threadpoolctl import threadpool_limits

from foam_surrogate import scalar, search
from foam_surrogate.judge import Array
from foam_surrogate.runner import cpu_model
from foam_surrogate.scalar import Gate

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
OUT = HERE / "search"
#: The SciPy whose optimiser prereg.md names for the searches.
SCIPY = "1.18"
#: The files the freeze commits and pushes before any search (prereg, "The freeze"), as HEAD must
#: hold them: the code that works out the numbers and runs the searches, and each fine-trained
#: surrogate's fit and gate, S0's searched fit among them. The freeze waits for S2.
FROZEN = (
    "src/foam_surrogate/judge.py",
    "src/foam_surrogate/search.py",
    "studies/surrogates/judge.py",
    "studies/surrogates/search.py",
    "studies/surrogates/fits.json",
    "studies/surrogates/fits/s0-fine-500.json",
    "studies/surrogates/gate.json",
    "studies/surrogates/fits-S2.json",
    "studies/surrogates/gate-S2.json",
)


class S0Search:
    """The fine-trained S0 as the search calls it: one design at a time, at the search's Reynolds
    number, its posterior rebuilt from its committed kernels and the training cases without
    optimising again (as ``fit.predict_s0`` does), giving lift and drag with their predictive
    spreads, and the design's distance d to the training set."""

    def __init__(self) -> None:
        train, _ = fit.read()
        raw = scalar.inputs(train)
        self.scale = scalar.Scaling.of(raw)
        self.x_train = self.scale(raw)
        y = fit.labels(train, "fine")
        self.path = fit.FITS / "s0-fine-500.json"
        record = json.loads(self.path.read_text())
        self.gps: list[Any] = []
        for column, quantity in enumerate(("Cl", "Cd")):
            fixed = fit.kernel().clone_with_theta(np.array(record[quantity]["theta"]))
            gp: Any = GaussianProcessRegressor(fixed, normalize_y=True, optimizer=cast(Any, None))
            gp.fit(self.x_train, y[:, column])
            self.gps.append(gp)

    def at(self, inputs: Array) -> search.Prediction:
        """S0's prediction at one case's five inputs, in design.csv's units."""
        x = self.scale(inputs.reshape(1, -1))
        (cl,), (cl_sigma,) = self.gps[0].predict(x, return_std=True)
        (cd,), (cd_sigma,) = self.gps[1].predict(x, return_std=True)
        distance = float(scalar.distance(x, self.x_train)[0])
        return search.Prediction(float(cl), float(cd), float(cl_sigma), float(cd_sigma), distance)

    def __call__(self, design: Array) -> search.Prediction:
        return self.at(np.append(design, math.log10(search.REYNOLDS)))


def gates(surrogate: str) -> dict[str, Gate | None]:
    """A surrogate's gate on lift and on drag, from the validation set (None where it has none)."""
    found = json.loads((HERE / "gate.json").read_text())[surrogate]
    out: dict[str, Gate | None] = {}
    for quantity in ("Cl", "Cd"):
        thresholds = found[quantity]["gate"]
        out[quantity] = (
            None
            if thresholds is None
            else Gate(float(thresholds["sigma_95"]), float(thresholds["d_95"]))
        )
    return out


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()


def changed(repo: Path) -> list[str]:
    """The tracked files that differ from HEAD, in the index or in the working tree."""
    names = git(repo, "diff", "--name-only", "HEAD").splitlines()
    names += git(repo, "diff", "--name-only", "--cached", "HEAD").splitlines()
    return sorted(set(names))


def unfrozen(repo: Path) -> list[str]:
    """What keeps the searches from starting (prereg, "The freeze"): each file of the freeze that
    HEAD does not hold, each tracked file that differs from HEAD, and a HEAD not pushed (not in
    origin/main)."""
    held = set(git(repo, "ls-tree", "-r", "--name-only", "HEAD", "--", *FROZEN).splitlines())
    found = [f"{name} is not committed" for name in FROZEN if name not in held]
    found += [f"{name} differs from the commit" for name in changed(repo)]
    ancestor = ["git", "merge-base", "--is-ancestor", "HEAD", "origin/main"]
    if subprocess.run(ancestor, cwd=repo, capture_output=True).returncode != 0:
        found.append("HEAD is not pushed: not in origin/main")
    return found


def code_version(repo: Path) -> dict[str, Any]:
    """The commit the searches run from, and whether a tracked file differs from it."""
    return {"commit": git(repo, "rev-parse", "HEAD"), "modified": bool(changed(repo))}


def about(path: Path) -> dict[str, Any]:
    """What a run's record says of the fit it searched, of the code and of the machine."""
    return {
        "fit": {"file": str(path.relative_to(HERE)), "sha256": fit.sha256(path)},
        "code": code_version(REPO),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
            "threads": fit.THREADS,
            "cpu": cpu_model(),
        },
    }


def same_scipy(version: str) -> None:
    """Refuse to search with another SciPy than prereg.md's."""
    if version.split(".")[:2] != SCIPY.split("."):
        raise SystemExit(f"prereg.md searches with SciPy {SCIPY}, not {version}")


def main() -> None:
    same_scipy(scipy.__version__)
    problems = unfrozen(REPO)
    if problems:
        raise SystemExit(
            "the searches run after the freeze, from its commit: " + "; ".join(problems)
        )
    OUT.mkdir(exist_ok=True)
    s0 = S0Search()
    gate = gates("S0")
    for kind in ("plain", "gated"):
        if kind == "gated" and all(g is None for g in gate.values()):
            print("S0 has no gate on lift or drag: no gated search", flush=True)
            continue
        for seed in search.SEEDS:
            chosen = gate if kind == "gated" else None
            search.write_run(OUT, f"S0-{kind}-{seed}", s0, seed, chosen, about(s0.path))
            print(f"S0 {kind} {seed}: written", flush=True)
    search.write_candidates(OUT, s0.scale)
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=fit.THREADS):
        main()
