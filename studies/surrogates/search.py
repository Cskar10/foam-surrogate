"""Run question 4's searches (prereg.md, "Question 4") on the fine-trained S0 and on S2: plain
and gated, each once with each seed, 0, 1 and 2, after the freeze.

Each run is ``foam_surrogate.search.run``: SciPy's ``differential_evolution(f, bounds, rng=seed)``
with its other settings the defaults, maximising the surrogate's predicted lift over its predicted
drag at Re = 3 million, one design at a time. S0 is rebuilt from its committed file
(``fits/s0-fine-500.json``) and the training cases. S2, whose Cl and Cd are judged (its
integration check passed and its five members stayed finite: prereg.md, 6 December 2026), is read
from its members' files as ``fits-S2.json`` names them, onto the GPU, and predicts each design
from the fine grid the dataset's generator builds for it, as it predicts a case; f = +inf for a
design whose grid cannot be built, and for one whose predicted drag is not finite (a member's Cl
and Cd are not where its prediction at the faces is not). Each gated search takes its surrogate's
gate from its gate file (``gate.json``, ``gate-S2.json``), read as the numbers read it; a surrogate
with no gate on lift or drag has no gated search.

Writes into ``search/`` beside this file, through ``foam_surrogate.search``: for each run, each
attempt's log (``S0-plain-0-attempt-1.csv``: every design it tried, with its prediction, whether
its gate flagged it and its f) and the run's record (``S0-plain-0.json``: the optimiser's result,
the candidate, the fit and gate searched, the versions, the commit and the attempts); then
``candidates.csv``, the candidates of the runs this start wrote or kept, in the order they are
solved, each with the candidate whose solve it takes. A run written before, and each attempt of a
run recorded before, is kept if it is this code's: made from a commit that is an ancestor of HEAD
with none of what the runs read changed since (``READS``, ``guard.since``); an attempt that ends
without a result is followed by one more from its seed. It runs only with the
SciPy that prereg.md names, and only after the freeze: from a commit that holds the freeze's files
and is pushed, with no tracked file modified and no file of the code left out of git. Both
surrogates are built, and both gates read, before any run is written.

Usage: uv run --extra ml python studies/surrogates/search.py
"""

# scikit-learn ships no type information, which a strict type check reports at every call; torch
# annotates its own functions only in part.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

from __future__ import annotations

import json
import math
import platform
from pathlib import Path
from typing import Any, cast

import fields  # S2's data script, beside this file, for the dataset's grid generator
import fit  # the fits' own code, beside this file
import numpy as np
import physicsnemo
import scipy
import sklearn
import torch
from sklearn.gaussian_process import GaussianProcessRegressor
from threadpoolctl import threadpool_limits

from foam_surrogate import guard, polymesh, s2, s2ensemble, s2train, scalar, search
from foam_surrogate.cgrid import LEVELS, CGrid, generate
from foam_surrogate.judge import Array
from foam_surrogate.runner import cpu_model
from foam_surrogate.scalar import Gate

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
OUT = HERE / "search"
#: S2's members, as ``s2fit.py members`` trained them (git-ignored; ``fits-S2.json`` names each).
MEMBERS = HERE / "build" / "s2" / "members"
#: The level of the grid S2 is given: the fine one, as for every case.
MULTIPLIER = LEVELS["fine"]
#: The SciPy whose optimiser prereg.md names for the searches.
SCIPY = "1.18"
#: The surrogates searched, in this order, each with its fit's file and its gate's, in the
#: repository.
SURROGATES = ("S0", "S2")
FITS = {"S0": "studies/surrogates/fits/s0-fine-500.json", "S2": "studies/surrogates/fits-S2.json"}
GATES = {"S0": "studies/surrogates/gate.json", "S2": "studies/surrogates/gate-S2.json"}
#: The files the freeze commits and pushes before any search (prereg, "The freeze"), as HEAD must
#: hold them: the code that works out the numbers and runs the searches, S2's adapter among it,
#: and each fine-trained surrogate's fit and gate, the searched ones among them.
FROZEN = (
    "src/foam_surrogate/guard.py",
    "src/foam_surrogate/judge.py",
    "src/foam_surrogate/s2ensemble.py",
    "src/foam_surrogate/search.py",
    "studies/surrogates/judge.py",
    "studies/surrogates/search.py",
    "studies/surrogates/fits.json",
    "studies/surrogates/fits/s0-fine-500.json",
    "studies/surrogates/gate.json",
    "studies/surrogates/fits-S2.json",
    "studies/surrogates/gate-S2.json",
)
#: The code the searches run, as git pathspecs: a file of it that git neither tracks nor ignores
#: keeps them from starting.
SOURCES = ("src", "studies/*.py", "pyproject.toml", "uv.lock")
#: What the runs read, as git pathspecs: a run recorded by an earlier commit is this code's only
#: if none of these changed since that commit.
READS = (*SOURCES, "studies/dataset/design.csv", "studies/dataset/manifest.csv", *FROZEN)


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


def grid_of(m: float, p: float, t: float) -> CGrid:
    """A design's fine grid, built in memory by the dataset's generator from the design's section
    as for a case (``cgrid.generate``, with the dataset's own sections and grid family);
    ``search.Unbuildable`` if the generator refuses it. Its mesh (``polymesh.build``) is built
    with its points, as a case's is (``S2Search.at``)."""
    dataset = fields.dataset()
    case = dataset.Case(
        name="design",
        set="search",
        seed=0,
        family="4-digit",
        m=m,
        p=p,
        t=t,
        alpha_deg=0.0,
        reynolds=search.REYNOLDS,
    )
    try:
        return generate(dataset.section(case), dataset.FAMILY, MULTIPLIER)
    except ValueError as error:
        raise search.Unbuildable(f"m {m}, p {p}, t {t}: {error}") from None


class S2Search:
    """S2 as the search calls it, one design at a time: the design's fine grid built in memory
    (``grid_of``), and S2's prediction from that grid, the search's Reynolds number and the
    design's angle, as it predicts a case (``s2ensemble``): the five members' mean lift and drag,
    their standard deviations (ddof = 1) as spreads, and the design's distance d to the training
    set. ``search.Unbuildable`` where the grid's mesh cannot be built either. Its members are read
    from ``members`` as ``fits`` names them, onto ``device``: none by default, as S2's judged and
    searched predictions are made on the GPU."""

    def __init__(self, fits: Path, members: Path, device: torch.device) -> None:
        self.path = fits
        self.s2 = s2ensemble.load(members, json.loads(fits.read_text()), device)
        train, _ = fit.read()
        raw = scalar.inputs(train)
        self.scale = scalar.Scaling.of(raw)
        self.x_train = self.scale(raw)

    def at(self, design: Array, reynolds: float) -> search.Prediction:
        """S2's prediction of a design (m, p, t and the angle, in design.csv's units) at
        Reynolds number ``reynolds``."""
        m, p, t, alpha = (float(value) for value in design)
        grid = grid_of(m, p, t)
        try:
            found = s2.points(grid, alpha, reynolds, self.s2.box)  # builds the grid's mesh first
        except ValueError:
            try:  # whether it was the mesh that could not be built, or something after it
                polymesh.build(grid)
            except ValueError as error:
                raise search.Unbuildable(f"m {m}, p {p}, t {t}: {error}") from None
            raise
        mean, spread = scalar.ensemble(self.s2.coefficients(found, alpha))
        x = self.scale(np.array([[m, p, t, alpha, math.log10(reynolds)]]))
        distance = float(scalar.distance(x, self.x_train)[0])
        return search.Prediction(
            float(mean[0]), float(mean[1]), float(spread[0]), float(spread[1]), distance
        )

    def __call__(self, design: Array) -> search.Prediction:
        return self.at(design, search.REYNOLDS)


def gates(surrogate: str) -> dict[str, Gate | None]:
    """A surrogate's gate on lift and on drag, from the validation set (None where it has none),
    from its gate file, read as the numbers read it (``search.gate_of``)."""
    found = json.loads((REPO / GATES[surrogate]).read_text())[surrogate]
    where = Path(GATES[surrogate]).name
    return {quantity: search.gate_of(found[quantity]["gate"], where) for quantity in ("Cl", "Cd")}


def unfrozen(repo: Path) -> list[str]:
    """What keeps the searches from starting (prereg, "The freeze"): each file of the freeze that
    HEAD does not hold, each tracked file that differs from HEAD, each file of the code that is not
    committed, and a HEAD not pushed (not in origin/main)."""
    held = set(guard.git(repo, "ls-tree", "-r", "--name-only", "HEAD", "--", *FROZEN).splitlines())
    found = [f"{name} is not committed" for name in FROZEN if name not in held]
    return found + guard.unready(repo, SOURCES)


def code_version(repo: Path) -> dict[str, Any]:
    """The commit the searches run from, and whether anything of the code differs from it."""
    return guard.code_version(repo, SOURCES)


def gpu() -> torch.device:
    """The GPU, which S2 is searched on."""
    if not torch.cuda.is_available():
        raise SystemExit("S2 is searched on the GPU, and there is none")
    return torch.device("cuda", 0)


def environment(surrogate: str, device: torch.device | None) -> dict[str, Any]:
    """The machine and the libraries a surrogate's runs search with: S0 on the CPU (``device``
    None), S2 on ``device``, the one its members are on (none by default)."""
    found: dict[str, Any] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "cpu": cpu_model(),
    }
    if surrogate == "S0":
        return found | {"scikit-learn": sklearn.__version__, "threads": fit.THREADS}
    if device is None:
        raise ValueError("S2's runs record the device its members are on, and none is given")
    cuda = device.type == "cuda"
    return found | {
        "torch": torch.__version__,
        "physicsnemo": physicsnemo.__version__,
        "device": device.type,
        "gpu": torch.cuda.get_device_name(device) if cuda else None,
        "cuda": torch.version.cuda,
        "driver": s2train.driver(device),
    }


def about(surrogate: str, found: dict[str, Any]) -> dict[str, Any]:
    """What a run's record says of the fit it searched and of the machine (``found``)."""
    path = REPO / FITS[surrogate]
    return {"fit": {"file": FITS[surrogate], "sha256": fit.sha256(path)}, "environment": found}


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
    device = gpu()  # before any search: S2's need it
    # Each surrogate built and each gate read before any run is written: a file of them refused
    # stops the searches before they start (each is one the runs read).
    built: dict[str, tuple[search.Predict, dict[str, Any]]] = {}
    for surrogate in SURROGATES:
        if surrogate == "S0":
            built[surrogate] = (S0Search(), about(surrogate, environment(surrogate, None)))
        else:
            s2_search = S2Search(REPO / FITS[surrogate], MEMBERS, device)
            built[surrogate] = (s2_search, about(surrogate, environment(surrogate, device)))
    gated = {surrogate: gates(surrogate) for surrogate in SURROGATES}
    OUT.mkdir(exist_ok=True)
    code = search.Code(code_version(REPO), lambda found: guard.since(REPO, found, READS))
    records: dict[str, dict[str, Any]] = {}
    for surrogate in SURROGATES:
        searched, written = built[surrogate]
        gate = gated[surrogate]
        for kind in ("plain", "gated"):
            if kind == "gated" and all(g is None for g in gate.values()):
                print(f"{surrogate} has no gate on lift or drag: no gated search", flush=True)
                continue
            for seed in search.SEEDS:
                chosen = gate if kind == "gated" else None
                name = f"{surrogate}-{kind}-{seed}"
                records[name] = search.write_run(OUT, name, searched, seed, chosen, written, code)
                print(f"{surrogate} {kind} {seed}: written", flush=True)
    train, _ = fit.read()
    search.write_candidates(OUT, records, scalar.Scaling.of(scalar.inputs(train)))
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=fit.THREADS):
        main()
