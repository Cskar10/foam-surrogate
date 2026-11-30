"""Fit S0 and S1 as the pre-registration fixes them (``prereg.md``, "The surrogates" and "The
freeze"), from the training and validation cases alone.

S0 is a Gaussian process per quantity (lift, drag and moment); S1 is an ensemble of five MLPs
whose depth, width, learning rate and weight decay the validation set picks from a grid of 24.
Each is fitted to the fine grid's values of the 500 training cases, then again, in the
configuration chosen there, to the coarse and the medium grid's values (question 2) and to the
first 64, 128 and 256 training cases (the learning curve). Only the fine-trained fits on all 500
predict here, and only the validation cases, which give the trust gate its thresholds. No case of
a judged set (test, thick, high-alpha or 230xx) enters a fit or a prediction: ``fit.py`` parses only
the training and validation rows that head the design and the manifest, checking each one's name
and set, and stops there. The judged sets wait for the freeze.
S1 predicts a set in one batch, in the manifest's order: one case at a time changes its
predictions in the last bits (by up to about 2e-7 in lift on the validation set).

Writes, beside this file:

- ``fits/``: each fit's parameters. S0's as JSON: each quantity's kernel hyperparameters, which
  with the committed training cases fix its posterior. S1's as a PyTorch file: the five members'
  weights and the standardisation of the outputs.
- ``fits.json``: each fit's file and SHA-256, its CPU and wall time and any warning it raised; the
  CPU time that made each fine-trained surrogate, for the break-even; the inputs' scaling; the
  settings, the versions and the CPU.
- ``s1-grid.csv``: each configuration's members' final losses and its validation score.
- ``validation.csv``: the fine-trained S0's and S1's validation predictions with their spreads,
  and each case's distance d to the training set.
- ``gate.json``: the trust gate's thresholds for each fine-trained surrogate and quantity, and how
  many validation predictions fail and are flagged, over all the cases and over the unflagged ones.
- ``summary.md``: the choice, the thresholds and the times in words.

Every prediction written comes from the files in ``fits/``, read back, not from the fits in
memory; the two are checked against each other first. A run writes into a staging folder beside
this file and moves its files into place only once every check has passed, so that a run that
fails or is stopped before then leaves the last complete set. The move is six renames, with
``fits.json``, which holds the fits' hashes, last; a run stopped in the middle of them, or killed,
leaves a folder behind, and the next run will not start until it is removed.

Usage: uv run --extra ml python studies/surrogates/fit.py
"""

# scikit-learn ships no type information, and PyTorch annotates some of its own functions only in
# part (manual_seed, Tensor.backward, Optimizer.step), which a strict type check reports at every
# call.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import shutil
import tempfile
import time
import warnings
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import numpy as np
import scipy
import sklearn
import torch
from numpy.typing import NDArray
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from threadpoolctl import threadpool_limits  # scikit-learn's own dependency
from torch import nn

from foam_surrogate import scalar
from foam_surrogate.runner import cpu_model
from foam_surrogate.scalar import Array, Config

HERE = Path(__file__).resolve().parent
DATASET = HERE.parent / "dataset"
FITS = HERE / "fits"
#: The sets read here, with their sizes, in the order that heads both the design and the manifest.
#: The judged sets follow them in both files and wait for the freeze.
SETS = (("train", 500), ("validation", 50))
#: The learning curve's prefixes of the training set, in its Sobol order (all 500: the fit itself).
PREFIXES = (64, 128, 256)
#: The CPU threads of PyTorch and of numpy's and SciPy's BLAS. How a matrix product is split among
#: threads changes its sums in the last bits, so a refit gives the same parameters only with the
#: same count, on the same kind of CPU. The CPU time recorded is the process's, summed over the
#: threads with their waiting included: an upper bound on what a fit needs.
THREADS = 8
#: The files a run writes beside ``fits/``, in the order they are moved into place: ``fits.json``,
#: which holds the fits' hashes, last.
OUTPUTS = ("s1-grid.csv", "validation.csv", "gate.json", "summary.md", "fits.json")
#: S0's constructor, as the prereg gives it; ``kernel()`` builds the kernel.
S0_CONSTRUCTOR = (
    "GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=10, random_state=0)"
)


def head(path: Path) -> list[dict[str, str]]:
    """The training and validation rows that head a dataset CSV, and no row after them: each row's
    name and set are checked before it is taken, and parsing stops at the last validation case, so
    no row of a judged set is parsed."""
    expected = [(f"{kind}-{k:03d}", kind) for kind, count in SETS for k in range(1, count + 1)]
    rows: list[dict[str, str]] = []
    with path.open() as f:
        reader = csv.DictReader(f)
        for name, kind in expected:
            row = next(reader, None)
            if row is None or (row["name"], row["set"]) != (name, kind):
                raise ValueError(f"{path.name}: expected {name}, of the {kind} set, next")
            rows.append(row)
    return rows


def read() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """The training and validation cases: the manifest's rows, in the design's order, which is the
    training set's Sobol order, after a check that each has its design row's inputs."""
    design, rows = head(DATASET / "design.csv"), head(DATASET / "manifest.csv")
    if not np.array_equal(scalar.inputs(rows), scalar.inputs(design)):
        raise ValueError("the manifest's inputs differ from the design's")
    size = dict(SETS)["train"]
    return rows[:size], rows[size:]


def labels(rows: list[dict[str, str]], level: str) -> Array:
    """Lift, drag and moment at a grid level (fine, medium or coarse), one row per case."""
    return np.array([[float(row[f"{q}_{level}"]) for q in scalar.QUANTITIES] for row in rows])


@contextmanager
def timed(into: dict[str, Any]) -> Generator[None]:
    """Record the CPU time of the process (every thread) and the wall time of the block."""
    cpu, wall = time.process_time(), time.perf_counter()
    yield
    into["cpu_seconds"] = round(time.process_time() - cpu, 1)
    into["wall_seconds"] = round(time.perf_counter() - wall, 1)


# ---------------------------------------------------------------------------------------------
# S0: a Gaussian process per quantity


def kernel() -> Any:
    """S0's kernel: a constant times a Matérn 5/2 kernel with one length scale per input, plus
    white noise, each within the prereg's bounds."""
    # One length scale per input. With no annotations of its own, scikit-learn's parameters are
    # typed from their defaults (here a float, below ``optimizer`` a str), which the documented
    # arguments contradict; they go in as Any.
    scales: Any = [1.0] * len(scalar.INPUTS)
    matern = Matern(scales, (1e-2, 1e2), nu=2.5)
    return ConstantKernel(1.0, (1e-3, 1e3)) * matern + WhiteKernel(1e-5, (1e-10, 1e-1))


def fit_s0(x: Array, y: Array) -> tuple[dict[str, Any], list[str], list[Any]]:
    """S0 fitted to each column of y: its file's content (each quantity's fitted kernel and its
    hyperparameters as scikit-learn's log-scaled theta), the warnings the fits raised, and the
    fits themselves."""
    record: dict[str, Any] = {}
    raised: list[str] = []
    gps: list[Any] = []
    for column, quantity in enumerate(scalar.QUANTITIES):
        gp: Any = GaussianProcessRegressor(
            kernel(), normalize_y=True, n_restarts_optimizer=10, random_state=0
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            gp.fit(x, y[:, column])
        raised += [f"{quantity}: {warning.message}" for warning in caught]
        record[quantity] = {
            "kernel": str(gp.kernel_),
            "theta": [float(v) for v in gp.kernel_.theta],
            "log_marginal_likelihood": float(gp.log_marginal_likelihood(gp.kernel_.theta)),
        }
        gps.append(gp)
    return record, raised, gps


def predict_s0(
    record: dict[str, Any], x_train: Array, y_train: Array, x: Array
) -> tuple[Array, Array]:
    """S0's prediction and spread at x from its file and the cases it was fitted to: the posterior
    mean, and the predictive standard deviation with the noise term included."""
    means: list[Array] = []
    spreads: list[Array] = []
    for column, quantity in enumerate(scalar.QUANTITIES):
        fixed = kernel().clone_with_theta(np.array(record[quantity]["theta"]))
        gp: Any = GaussianProcessRegressor(fixed, normalize_y=True, optimizer=cast(Any, None))
        gp.fit(x_train, y_train[:, column])
        mean, spread = gp.predict(x, return_std=True)
        means.append(np.asarray(mean, dtype=float))
        spreads.append(np.asarray(spread, dtype=float))
    return np.column_stack(means), np.column_stack(spreads)


# ---------------------------------------------------------------------------------------------
# S1: an ensemble of five MLPs


def network(config: Config) -> nn.Sequential:
    """An MLP of S1's grid: the five inputs, ``depth`` hidden layers ``width`` wide with SiLU
    activations, and the three outputs, with PyTorch's default initialisation."""
    layers: list[nn.Module] = []
    width = len(scalar.INPUTS)
    for _ in range(config.depth):
        layers += [nn.Linear(width, config.width), nn.SiLU()]
        width = config.width
    layers.append(nn.Linear(width, len(scalar.QUANTITIES)))
    return nn.Sequential(*layers)


def train(
    config: Config, member: int, x: torch.Tensor, y: torch.Tensor
) -> tuple[nn.Sequential, float]:
    """One member, seeded with its number and trained by full-batch Adam on the mean squared error
    of the standardised outputs for ``EPOCHS`` epochs, with no early stopping. Returns it and its
    loss after the last step."""
    torch.manual_seed(member)
    net = network(config)
    optimiser = torch.optim.Adam(net.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    for _ in range(scalar.EPOCHS):
        optimiser.zero_grad()
        nn.functional.mse_loss(net(x), y).backward()
        optimiser.step()
    with torch.no_grad():
        loss = float(nn.functional.mse_loss(net(x), y))
    return net, loss


class S1:
    """An S1 fit: its configuration, its outputs' standardisation (mean and standard deviation
    with ddof = 0 over its training cases) and its members, with their final losses."""

    def __init__(
        self,
        config: Config,
        mean: Array,
        std: Array,
        nets: list[nn.Sequential],
        losses: list[float],
        raised: list[str] | None = None,
    ) -> None:
        self.config, self.mean, self.std, self.nets, self.losses = config, mean, std, nets, losses
        self.raised = raised or []

    @classmethod
    def fit(cls, config: Config, x: Array, y: Array) -> S1:
        """S1 fitted to y, with the warnings its members' training raised."""
        mean, std = y.mean(axis=0), y.std(axis=0)
        inputs = torch.tensor(x, dtype=torch.float32)
        outputs = torch.tensor((y - mean) / std, dtype=torch.float32)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            members = [train(config, m, inputs, outputs) for m in range(scalar.MEMBERS)]
        nets, losses = [net for net, _ in members], [loss for _, loss in members]
        return cls(config, mean, std, nets, losses, [str(w.message) for w in caught])

    def members(self, x: Array) -> Array:
        """Each member's prediction at x, in the outputs' own units: members, cases, quantities."""
        inputs = torch.tensor(x, dtype=torch.float32)
        with torch.no_grad():
            out = np.stack([net(inputs).double().numpy() for net in self.nets])
        return out * self.std + self.mean

    def predict(self, x: Array) -> tuple[Array, Array]:
        """S1's prediction and spread at x: the members' mean and their standard deviation."""
        return scalar.ensemble(self.members(x))

    def save(self, path: Path) -> None:
        torch.save(
            {
                "config": asdict(self.config),
                "mean": [float(v) for v in self.mean],
                "std": [float(v) for v in self.std],
                "members": [net.state_dict() for net in self.nets],
                "losses": self.losses,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> S1:
        saved = torch.load(path, weights_only=True)
        config = Config(**saved["config"])
        nets: list[nn.Sequential] = []
        for state in saved["members"]:
            net = network(config)
            net.load_state_dict(state)
            nets.append(net)
        return cls(config, np.array(saved["mean"]), np.array(saved["std"]), nets, saved["losses"])


# ---------------------------------------------------------------------------------------------
# Writing


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, content: Any) -> None:
    path.write_text(json.dumps(content, indent=2) + "\n")


def number(value: float) -> str:
    """A float as the shortest text that reads back to it."""
    return repr(float(value))


def gate_record(
    mean: Array,
    sigma: Array,
    fine: Array,
    distance: Array,
    quantity: str,
    unflagged: NDArray[np.bool_],
) -> dict[str, Any]:
    """The gate of one surrogate and quantity, set on its validation predictions, with how many of
    them fail and how many the gate and each signal alone flag: over all the cases and over the
    unflagged ones, from the same predictions and the same gate (prereg, "Which cases enter each
    number")."""
    failed = scalar.fails(mean, fine, quantity)
    found = scalar.gate(sigma, distance, failed)
    none = np.zeros(len(mean), dtype=bool)
    flags = found.flags(sigma, distance) if found else none
    by_sigma = sigma > found.sigma if found and found.sigma > 0.0 else none
    by_distance = distance > found.distance if found and found.distance > 0.0 else none

    def counts(kept: NDArray[np.bool_]) -> dict[str, int]:
        return {
            "cases": int(kept.sum()),
            "failing": int(failed[kept].sum()),
            "flagged": int(flags[kept].sum()),
            "flagged_by_sigma": int(by_sigma[kept].sum()),
            "flagged_by_d": int(by_distance[kept].sum()),
        }

    return {
        "gate": {"sigma_95": found.sigma, "d_95": found.distance} if found else None,
        "all": counts(np.ones(len(mean), dtype=bool)),
        "unflagged": counts(unflagged),
    }


def summary(
    chosen: Config,
    scores: dict[Config, float | None],
    s0_fine: dict[str, Any],
    gates: dict[str, dict[str, dict[str, Any]]],
    record: dict[str, Any],
) -> str:
    left_out = sum(value is None for value in scores.values())
    chosen_score = scores[chosen]
    lines = [
        "# S0 and S1: the fits",
        "",
        "Written by `fit.py` from the training and validation cases: no case of a judged set",
        "enters a fit or a prediction. The rules are `prereg.md`'s; what each file holds is in the",
        "README.",
        "",
        "## S1's configuration",
        "",
        f"Picked on the validation set from {len(scalar.GRID)}: {chosen.depth} hidden layers"
        f" {chosen.width} wide, a learning rate of {chosen.lr} and a weight decay of"
        f" {chosen.weight_decay}. Its score, the mean of lift's and drag's validation RMSE in"
        f" training standard deviations, is {chosen_score:.4f}. Configurations left out because a"
        f" member's loss was not finite: {left_out}. Every configuration's score is in"
        " `s1-grid.csv`.",
        "",
        "## S0's kernels, fitted to the fine grid's values of the 500 training cases",
        "",
    ]
    lines += [f"- {quantity}: `{s0_fine[quantity]['kernel']}`" for quantity in scalar.QUANTITIES]
    lines += [
        "",
        "## The trust gate's thresholds, from the validation predictions that do not fail",
        "",
        "Each count cell gives the cases, then of their predictions those that fail the",
        "engineering tolerance, those the gate flags, and those spread alone and distance alone",
        "flag: over all the validation cases, then over the unflagged ones, with the same gate.",
        "",
        "| Surrogate | Quantity | sigma_95 | d_95 | All cases | Unflagged cases |",
        "|---|---|--:|--:|---|---|",
    ]
    for surrogate, quantities in gates.items():
        for quantity, found in quantities.items():
            cells = []
            for part in ("all", "unflagged"):
                c = found[part]
                cells.append(
                    f"{c['cases']}: {c['failing']}, {c['flagged']}, {c['flagged_by_sigma']},"
                    f" {c['flagged_by_d']}"
                )
            gate = found["gate"]
            sigma, d = (f"{gate['sigma_95']:.3g}", f"{gate['d_95']:.3g}") if gate else ("none",) * 2
            lines.append(f"| {surrogate} | {quantity} | {sigma} | {d} | {cells[0]} | {cells[1]} |")
    cost = record["cost"]
    lines += [
        "",
        "## Time",
        "",
        f"The CPU time that made each fine-trained surrogate: S0, {cost['S0_cpu_seconds']:.0f}"
        f" CPU-seconds; S1, {cost['S1_cpu_seconds']:.0f} (its grid, which made the chosen members;"
        f" {record['s1']['grid_wall_seconds']:.0f} s on {THREADS} threads). Each fit's own times"
        " are in `fits.json`.",
        "",
    ]
    return "\n".join(lines)


def run(out: Path) -> None:
    """Fit, check and write everything into ``out``, a staging folder."""
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    fits = out / "fits"
    fits.mkdir()
    train_rows, validation_rows = read()
    raw, raw_validation = scalar.inputs(train_rows), scalar.inputs(validation_rows)
    scale = scalar.Scaling.of(raw)
    x, x_validation = scale(raw), scale(raw_validation)
    fine, validation_fine = labels(train_rows, "fine"), labels(validation_rows, "fine")

    record: dict[str, Any] = {
        "inputs": {
            "order": list(scalar.INPUTS),
            "low": [float(v) for v in scale.low],
            "high": [float(v) for v in scale.high],
        },
        "s0": {"constructor": S0_CONSTRUCTOR, "kernel": str(kernel())},
        "s1": {
            "grid": len(scalar.GRID),
            "members": scalar.MEMBERS,
            "epochs": scalar.EPOCHS,
            "training": "full-batch Adam on the mean squared error, float32, on the CPU",
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
            "torch": torch.__version__,
            "threads": THREADS,
            "cpu": cpu_model(),
        },
        "fits": [],
    }

    # S1's grid, on the fine grid's values of all 500 training cases.
    scores: dict[Config, float | None] = {}
    grid_fits: dict[Config, S1] = {}
    grid_times: dict[Config, dict[str, Any]] = {}
    grid_time: dict[str, Any] = {}
    with timed(grid_time):
        for config in scalar.GRID:
            took: dict[str, Any] = {}
            with timed(took):
                fit = S1.fit(config, x, fine)
            grid_fits[config], grid_times[config] = fit, took
            if not all(math.isfinite(loss) for loss in fit.losses):
                scores[config] = None
            else:
                value = scalar.score(fit.predict(x_validation)[0], validation_fine, fit.std)
                if not math.isfinite(value):
                    raise RuntimeError(
                        f"{config}: finite losses, but a validation score of {value}"
                    )
                scores[config] = value
            print(f"S1 {config}: score {scores[config]}, {took['wall_seconds']} s", flush=True)
    chosen = scalar.pick(scores)
    record["s1"] |= {
        "chosen": asdict(chosen),
        "grid_cpu_seconds": grid_time["cpu_seconds"],
        "grid_wall_seconds": grid_time["wall_seconds"],
        "grid_warnings": [w for fit in grid_fits.values() for w in fit.raised],
    }
    with (out / "s1-grid.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        losses = [f"loss_{m}" for m in range(scalar.MEMBERS)]
        writer.writerow(
            ["depth", "width", "lr", "weight_decay", *losses, "score", "chosen", "cpu_seconds"]
        )
        for config, fit in grid_fits.items():
            value = scores[config]
            writer.writerow(
                [config.depth, config.width, config.lr, config.weight_decay]
                + [number(loss) for loss in fit.losses]
                + ["" if value is None else number(value), config == chosen]
                + [grid_times[config]["cpu_seconds"]]
            )

    # Every fit: S0 and S1 on the fine, coarse and medium grid's values of all 500 cases, then on
    # the fine grid's values of the learning curve's prefixes.
    plan = [(level, len(train_rows)) for level in ("fine", "coarse", "medium")]
    plan += [("fine", size) for size in PREFIXES]
    fitted: dict[tuple[str, str, int], Path] = {}
    s0_in_memory: list[Any] = []
    for level, size in plan:
        y = labels(train_rows, level)[:size]
        name = f"{level}-{size:03d}"
        whole = (level, size) == ("fine", len(train_rows))

        s0_info: dict[str, Any] = {"surrogate": "S0", "labels": level, "cases": size}
        with timed(s0_info):
            s0, raised, gps = fit_s0(x[:size], y)
        if whole:
            s0_in_memory = gps
            record["cost"] = {"S0_cpu_seconds": s0_info["cpu_seconds"]}
        path = fits / f"s0-{name}.json"
        write_json(path, s0)
        fitted["S0", level, size] = path
        s0_info |= {"file": f"fits/{path.name}", "sha256": sha256(path), "warnings": raised}
        record["fits"].append(s0_info)
        print(f"S0 {name}: {s0_info['wall_seconds']} s, {len(raised)} warnings", flush=True)

        s1_info: dict[str, Any] = {"surrogate": "S1", "labels": level, "cases": size}
        if whole:
            # The grid fitted it: its times are its share of the grid's, which count them already.
            s1 = grid_fits[chosen]
            s1_info |= grid_times[chosen] | {"timed_in": "the grid"}
        else:
            with timed(s1_info):
                s1 = S1.fit(chosen, x[:size], y)
        path = fits / f"s1-{name}.pt"
        s1.save(path)
        fitted["S1", level, size] = path
        s1_info |= {
            "file": f"fits/{path.name}",
            "sha256": sha256(path),
            "losses": s1.losses,
            "warnings": s1.raised,
        }
        record["fits"].append(s1_info)
        print(f"S1 {name}: final losses {s1.losses}", flush=True)
    record["cost"] |= {
        "S1_cpu_seconds": grid_time["cpu_seconds"],
        "note": (
            "The CPU time that made each fine-trained surrogate, which the break-even's C_up adds"
            " (prereg.md, 'Also reported'): S0's fit, and S1's whole grid, which made its chosen"
            " members. The refits for question 2 and the learning curve are not counted. Each is"
            " the process's CPU time, summed over its 8 threads with their waiting included: an"
            " upper bound on what the fit needs."
        ),
    }

    # The fine-trained fits on all 500, read back from their files, predict the validation cases.
    size = len(train_rows)
    s0_fine = json.loads(fitted["S0", "fine", size].read_text())
    s0_mean, s0_sigma = predict_s0(s0_fine, x, fine, x_validation)
    for column, gp in enumerate(s0_in_memory):
        mean, spread = gp.predict(x_validation, return_std=True)
        if not (
            np.allclose(mean, s0_mean[:, column], rtol=1e-9, atol=0.0)
            and np.allclose(spread, s0_sigma[:, column], rtol=1e-9, atol=0.0)
        ):
            raise RuntimeError("S0 read back from its file predicts otherwise than the fit")
    s1_fine = S1.load(fitted["S1", "fine", size])
    s1_mean, s1_sigma = s1_fine.predict(x_validation)
    if not np.array_equal(s1_fine.members(x_validation), grid_fits[chosen].members(x_validation)):
        raise RuntimeError("S1 read back from its file predicts otherwise than the fit")
    distance = scalar.distance(x_validation, x)
    unflagged = np.array([row["flagged"] == "False" for row in validation_rows])

    gates: dict[str, dict[str, dict[str, Any]]] = {}
    for surrogate, mean, sigma in (("S0", s0_mean, s0_sigma), ("S1", s1_mean, s1_sigma)):
        gates[surrogate] = {
            quantity: gate_record(
                mean[:, column],
                sigma[:, column],
                validation_fine[:, column],
                distance,
                quantity,
                unflagged,
            )
            for column, quantity in enumerate(scalar.QUANTITIES[:2])
        }
    write_json(out / "gate.json", gates)

    with (out / "validation.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        columns = [
            f"{surrogate}_{quantity}{part}"
            for surrogate in ("S0", "S1")
            for quantity in scalar.QUANTITIES
            for part in ("", "_sigma")
        ]
        writer.writerow(["name", "flagged", "d", *columns])
        for k, row in enumerate(validation_rows):
            values = [
                number(table[k, column])
                for mean, sigma in ((s0_mean, s0_sigma), (s1_mean, s1_sigma))
                for column in range(len(scalar.QUANTITIES))
                for table in (mean, sigma)
            ]
            writer.writerow([row["name"], row["flagged"], number(distance[k]), *values])

    write_json(out / "fits.json", record)
    (out / "summary.md").write_text(summary(chosen, scores, s0_fine, gates, record))
    print(f"S1 chose {chosen}", flush=True)


def publish(staging: Path) -> None:
    """Move a checked run's files into place: ``fits/`` whole, then the rest."""
    replaced = HERE / ".fits-replaced"
    shutil.rmtree(replaced, ignore_errors=True)
    if FITS.exists():
        FITS.rename(replaced)
    (staging / "fits").rename(FITS)
    for name in OUTPUTS:
        os.replace(staging / name, HERE / name)
    shutil.rmtree(replaced, ignore_errors=True)
    staging.rmdir()


def main() -> None:
    left = sorted(path.name for path in HERE.glob(".staging-*"))
    left += [".fits-replaced"] if (HERE / ".fits-replaced").exists() else []
    if left:
        raise SystemExit(
            f"{HERE} holds {', '.join(left)}, left by a run that was stopped or killed: remove"
            " them and run again, which rewrites every output"
        )
    staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=HERE))
    try:
        run(staging)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    publish(staging)
    print(f"wrote {HERE}", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=THREADS):
        main()
