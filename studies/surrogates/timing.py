"""Time each fine-trained surrogate's predictions (prereg.md, "Also reported": the cost): its
seconds per prediction of a case on one CPU core and, for S1 and S2, on the GPU, measured on the
50 validation cases, into ``timing.json`` beside this file, which ``judge.py`` reads.

A prediction is what a surrogate gives a case from its inputs alone, as it predicts a judged case
or a design of question 4's search: S0 and S1, Cl, Cd and Cm with their spreads, from the case's
five inputs; S2, Cl and Cd with their spreads and the case's distance d, from its design and
set-up: its fine grid built in memory, its points and their inputs, the five members and the
integration (``search.S2Search.at``). Each surrogate predicts each validation case alone, in the
manifest's order, after one prediction of the first case that is not timed (the first call's
set-up); the seconds per prediction are their mean, and each case's seconds are kept beside it.
On the CPU every thread of the process, those its libraries started already among them, is held
to one core, with one thread for PyTorch and for the BLAS and OpenMP libraries (threadpoolctl),
from before the surrogates are built there; so the process's CPU time, a prediction's seconds,
is one core's. On the GPU they are the wall time from the call to its result, the GPU waited for
at both ends, S2's grid and inputs built on the CPU as part of each; the CPU's timing comes
first, before anything starts on the GPU. S0 runs on the CPU only, and S1 on the GPU only for
this timing. The surrogates are built from their fits' files (``FITS``: S0's and S1's in ``fits/``,
and ``fits-S2.json``, which names each of S2's members by its SHA-256) before they are timed, and
``timing.json`` names each file with its SHA-256; it is not written if one of them is not the same
after the timing as before it. Only the training and validation rows that head the manifest are
read. It starts only from a commit that is pushed, with no tracked file modified and no file of the
code left out of git (``guard.unready``), as the searches do, and records that commit and the core
the CPU's timing ran on.

Usage: uv run --extra ml python studies/surrogates/timing.py   # with nothing else on the GPU
"""

# scikit-learn ships no type information, which a strict type check reports at every call; torch
# annotates its own functions only in part.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

from __future__ import annotations

import contextlib
import json
import math
import os
import platform
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import fit  # the fits' own code, beside this file
import numpy as np
import physicsnemo
import search  # the searches' script, beside this file: its S2, and the GPU it runs on
import sklearn
import torch
from sklearn.gaussian_process import GaussianProcessRegressor
from threadpoolctl import threadpool_limits

from foam_surrogate import guard, s2train, scalar
from foam_surrogate.judge import Array
from foam_surrogate.runner import cpu_model

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
OUT = HERE / "timing.json"
#: Each surrogate's fit, as the timing builds it: the file it is read from, in the repository.
FITS = {
    "S0": "studies/surrogates/fits/s0-fine-500.json",
    "S1": "studies/surrogates/fits/s1-fine-500.pt",
    "S2": "studies/surrogates/fits-S2.json",
}
#: The clock of a prediction on the CPU: this process's CPU time.
CPU_CLOCK: Callable[[], float] = time.process_time
RULE = (
    "each validation case predicted alone, in the manifest's order, after one untimed prediction"
    " of the first; the mean of their seconds; on the CPU, every thread of the process held to one"
    " core and one thread for each library's pool, from before the surrogates are built, the"
    " process's CPU time; on the GPU, the wall time with the GPU waited for at both ends"
)

#: A surrogate's prediction of a case, from its manifest row.
Predict = Callable[[Mapping[str, str]], object]


def timed(
    predict: Predict, rows: Sequence[Mapping[str, str]], clock: Callable[[], float]
) -> dict[str, Any]:
    """Each case of ``rows`` predicted alone, in order, after one prediction of the first that is
    not timed: each one's seconds by ``clock``, and their mean."""
    predict(rows[0])
    seconds: list[float] = []
    for row in rows:
        start = clock()
        predict(row)
        seconds.append(clock() - start)
    return {"seconds_per_prediction": math.fsum(seconds) / len(seconds), "seconds": seconds}


def tasks() -> list[int]:
    """The ids of this process's threads."""
    return [int(name) for name in os.listdir("/proc/self/task")]


def affinity(tid: int) -> set[int] | None:
    """The cores a thread may run on; None for one that has ended."""
    try:
        return os.sched_getaffinity(tid)
    except ProcessLookupError:
        return None


def pin(tid: int, cores: set[int]) -> None:
    """Hold a thread to ``cores``; nothing for one that has ended."""
    with contextlib.suppress(ProcessLookupError):
        os.sched_setaffinity(tid, cores)


@contextlib.contextmanager
def one_core() -> Generator[int]:
    """This process held to one CPU core, the first this thread may run on, which it gives: every
    thread of it, the worker threads its libraries started already among them, with one thread
    for PyTorch and for the BLAS and OpenMP libraries, for the duration (a thread started inside
    it from one of them is held there too); then as it was, each thread as it was and any started
    inside as this one was."""
    cores = os.sched_getaffinity(0)
    core = min(cores)
    held = {tid: found for tid in tasks() if (found := affinity(tid)) is not None}
    for tid in held:
        pin(tid, {core})
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with threadpool_limits(limits=1):
            yield core
    finally:
        torch.set_num_threads(threads)
        for tid in tasks():
            pin(tid, held.get(tid, cores))


def gpu_clock(device: torch.device) -> Callable[[], float]:
    """The wall clock, read once the GPU has done what it was given."""

    def clock() -> float:
        torch.cuda.synchronize(device)
        return time.perf_counter()

    return clock


def gpu() -> torch.device:
    return search.gpu()


class S0:
    """The fine-trained S0, its posterior for each quantity rebuilt from its committed kernels and
    the training cases without optimising again (as ``fit.predict_s0`` does), once."""

    def __init__(self) -> None:
        train, _ = fit.read()
        raw = scalar.inputs(train)
        self.scale = scalar.Scaling.of(raw)
        x, y = self.scale(raw), fit.labels(train, "fine")
        record = json.loads((REPO / FITS["S0"]).read_text())
        self.gps: list[Any] = []
        for column, quantity in enumerate(scalar.QUANTITIES):
            fixed = fit.kernel().clone_with_theta(np.array(record[quantity]["theta"]))
            gp: Any = GaussianProcessRegressor(fixed, normalize_y=True, optimizer=cast(Any, None))
            self.gps.append(gp.fit(x, y[:, column]))

    def __call__(self, row: Mapping[str, str]) -> list[tuple[Array, Array]]:
        x = self.scale(scalar.inputs([row]))
        return [gp.predict(x, return_std=True) for gp in self.gps]


class S1:
    """The fine-trained S1's five members on ``device``, from its committed file: each case's
    outputs in their own units, the members' mean and their standard deviation (ddof = 1)."""

    def __init__(self, device: torch.device) -> None:
        train, _ = fit.read()
        self.scale = scalar.Scaling.of(scalar.inputs(train))
        self.s1 = fit.S1.load(REPO / FITS["S1"])
        self.nets = [net.to(device) for net in self.s1.nets]
        self.device = device

    def __call__(self, row: Mapping[str, str]) -> tuple[Array, Array]:
        x = torch.tensor(self.scale(scalar.inputs([row])), dtype=torch.float32, device=self.device)
        with torch.no_grad():
            out = np.stack([net(x).double().cpu().numpy() for net in self.nets])
        return scalar.ensemble(out * self.s1.std + self.s1.mean)


class S2:
    """S2 on ``device``, as the search reads it, predicting a case from its design and set-up."""

    def __init__(self, device: torch.device) -> None:
        self.s2 = search.S2Search(REPO / FITS["S2"], search.MEMBERS, device)

    def __call__(self, row: Mapping[str, str]) -> object:
        design = np.array([float(row[name]) for name in ("m", "p", "t", "alpha_deg")])
        return self.s2.at(design, float(row["reynolds"]))


def predictors(where: str, device: torch.device) -> dict[str, Predict]:
    """Each surrogate's prediction of a case on the CPU (``where`` "cpu") or on the GPU
    ``device``, as it is timed there: all three on the CPU, S1 and S2 on the GPU."""
    if where == "cpu":
        cpu = torch.device("cpu")
        return {"S0": S0(), "S1": S1(cpu), "S2": S2(cpu)}
    return {"S1": S1(device), "S2": S2(device)}


def environment(device: torch.device) -> dict[str, Any]:
    """The machine and the libraries the predictions are timed on."""
    return {
        "cpu": cpu_model(),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "driver": s2train.driver(device),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit-learn": sklearn.__version__,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "physicsnemo": physicsnemo.__version__,
    }


def main() -> None:
    problems = guard.unready(REPO, search.SOURCES)
    if problems:
        raise SystemExit(
            "the timing runs from a pushed commit, with nothing of its code modified: "
            + "; ".join(problems)
        )
    device = gpu()
    _, rows = fit.read()
    out: dict[str, Any] = {
        "rule": RULE,
        "cases": [row["name"] for row in rows],
        "code": guard.code_version(REPO, search.SOURCES),
        "fits": {
            surrogate: {"file": name, "sha256": fit.sha256(REPO / name)}
            for surrogate, name in FITS.items()
        },
    }

    def measure(where: str, clock: Callable[[], float]) -> None:
        for surrogate, predict in predictors(where, device).items():
            measured = timed(predict, rows, clock)
            found = out.setdefault(surrogate, {})
            found[f"{where}_seconds_per_prediction"] = measured["seconds_per_prediction"]
            found[f"{where}_seconds"] = measured["seconds"]
            mean = measured["seconds_per_prediction"]
            print(f"{surrogate} on the {where}: {mean:.6g} s a prediction", flush=True)

    # The CPU first, before anything starts on the GPU; the surrogates built on one core there.
    with one_core() as core:
        measure("cpu", CPU_CLOCK)
    measure("gpu", gpu_clock(device))
    # The fits' files as they were when it began: one that is not the same now is refused.
    for surrogate, name in FITS.items():
        if fit.sha256(REPO / name) != out["fits"][surrogate]["sha256"]:
            raise SystemExit(f"{surrogate}'s fit {name} changed while it was timed")
    out["environment"] = environment(device) | {"cpu_core": core}
    OUT.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
