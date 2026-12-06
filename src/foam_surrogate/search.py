"""Question 4's search (prereg.md, "Question 4"): the optimum of a surrogate's lift-to-drag ratio,
plain and gated, as SciPy's differential evolution finds it.

``run`` searches one surrogate with one seed. It takes the surrogate as a function from a design
(m, p, t and the angle of attack, in ``design.csv``'s units) to its prediction at the search's
Reynolds number, so that S0 and S2 are searched alike; ``studies/surrogates/search.py`` builds
them from their committed fits. Every design the optimiser tries is logged with its prediction and
f: the run's log, committed with its candidate before any candidate is solved. ``write_run``
writes a run once, with each of its attempts, and ``write_candidates`` the candidates of the runs
it is given, in the order they are solved. ``gate_of`` reads a surrogate's gate on a quantity
from its gate file, for the gated search and for the numbers alike.
"""

# SciPy's optimiser is typed only in part (its result's fields), which a strict type check reports
# at every use.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

from __future__ import annotations

import csv
import fcntl
import json
import math
import os
import time
import warnings
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import differential_evolution

from foam_surrogate.judge import solves
from foam_surrogate.scalar import INPUTS, Gate, Scaling

#: A design's inputs, in design.csv's order and units: m and p in chords, t in chords and the angle
#: of attack in degrees; the training inputs without the Reynolds number.
DESIGN = INPUTS[:-1]
#: The search's box, in the order of ``DESIGN``. Wider than the training range in m and in the
#: angle.
BOUNDS = ((0.0, 0.08), (0.2, 0.6), (0.12, 0.18), (-4.0, 14.0))
#: The search's Reynolds number.
REYNOLDS = 3.0e6
#: Each search runs once with each of these seeds.
SEEDS = (0, 1, 2)
#: The searches, by surrogate, in the order their candidates are solved: S0's before S2's, the
#: plain search's before the gated search's, each in seed order.
SEARCHES = (("S0", "plain"), ("S0", "gated"), ("S2", "plain"), ("S2", "gated"))
#: The optimiser's call and its box, as a run's record gives them.
CALL = "differential_evolution(f, BOUNDS, rng=seed), its other settings SciPy's defaults"
BOX = {name: list(bound) for name, bound in zip(DESIGN, BOUNDS, strict=True)}
#: A run's attempts that end without a result: after the first, the run is attempted once more
#: from its seed.
ATTEMPTS = 2
#: The columns of an attempt's log. A design that was refused has no f (``nan``).
LOG = ("call", *DESIGN, "Cl", "Cd", "Cl_sigma", "Cd_sigma", "d", "flagged", "f")


@dataclass(frozen=True)
class Prediction:
    """A surrogate's prediction of a design: its lift and drag, their spreads, and the design's
    distance d to the training set (question 3), which the gated search needs."""

    cl: float
    cd: float
    cl_sigma: float
    cd_sigma: float
    distance: float


class Unbuildable(Exception):
    """A design whose grid cannot be built, which S2 cannot predict: its f is +inf."""


class Refused(Exception):
    """A prediction the prereg has no rule for, which ends the run without a result. Not a
    ValueError: SciPy's optimiser turns those into an error of its own."""


@dataclass(frozen=True)
class Code:
    """The code a run is made with, which its record names (``version``), and the rule that
    takes a run written before as this code's (``since``): given the code that run was made
    with, why it is not this code's; nothing, if it is."""

    version: Mapping[str, Any]
    since: Callable[[Mapping[str, Any]], list[str]]


Predict = Callable[[NDArray[np.float64]], Prediction]


@dataclass(frozen=True)
class Call:
    """One design the optimiser tried: its prediction (None if its grid could not be built, or it
    is not a design), whether the gate flagged it (in a gated search, where its f is finite
    before the gate; None otherwise) and its f (NaN where the prediction was refused)."""

    design: tuple[float, ...]
    prediction: Prediction | None
    flagged: bool | None
    f: float


@dataclass(frozen=True)
class Result:
    """The optimiser's result: its best f (+inf where no design had a finite f), its counts and
    message, and the candidate, the call at its result, if its best f is finite."""

    best: float
    evaluations: int
    iterations: int
    success: bool
    message: str
    candidate: Call | None


@dataclass(frozen=True)
class Run:
    """An attempt at a run of the search: every call of f in order and the warnings, with the
    optimiser's result, or why the attempt ended without one."""

    seed: int
    gated: bool
    calls: list[Call]
    warnings: list[str]
    result: Result | None
    refused: str | None


def objective(prediction: Prediction) -> float:
    """f = -cl/cd, or +inf where the predicted drag is not positive and finite, whatever the rest.
    Beside a valid drag, a lift, spread or distance that is not finite has no rule in the prereg,
    and is refused: the attempt ends without a result."""
    if not (math.isfinite(prediction.cd) and prediction.cd > 0.0):
        return math.inf
    rest = (prediction.cl, prediction.cl_sigma, prediction.cd_sigma, prediction.distance)
    if not all(math.isfinite(value) for value in rest):
        raise Refused(f"a predicted lift, spread or distance is not finite: {prediction}")
    return -prediction.cl / prediction.cd


def flagged(prediction: Prediction, gates: Mapping[str, Gate | None]) -> bool:
    """Whether the gate flags a prediction on lift or on drag, on whichever has a gate."""
    spreads = {"Cl": prediction.cl_sigma, "Cd": prediction.cd_sigma}
    distance = np.array([prediction.distance])
    return any(
        bool(gate.flags(np.array([spreads[quantity]]), distance)[0])
        for quantity, gate in gates.items()
        if gate is not None
    )


def gate_of(found: object, where: str) -> Gate | None:
    """A surrogate's gate on one quantity as its gate file holds it (``where``): its thresholds
    ``{"sigma_95": ..., "d_95": ...}``, each a finite number of at least 0, or null where it has
    no gate on that quantity; anything else is refused."""
    if found is None:
        return None
    given = cast("dict[str, object]", found) if isinstance(found, dict) else {}
    thresholds: list[float] = []
    for key in ("sigma_95", "d_95"):
        value = given.get(key)
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
            or value < 0.0
        ):
            raise ValueError(f"{where}: {key} is {value!r}, not a finite number of at least 0")
        thresholds.append(float(value))
    return Gate(*thresholds)


def run(predict: Predict, seed: int, gates: Mapping[str, Gate | None] | None = None) -> Run:
    """One attempt at a run of the search on a surrogate: ``differential_evolution(f, BOUNDS,
    rng=seed)``, its other settings SciPy's defaults, minimising f = -cl/cd. Plain without
    ``gates``; gated with the surrogate's gate on lift and on drag (``"Cl"`` and ``"Cd"``, None
    where it has none), when f is +inf also for a design that a gate flags. With no gate on either
    there is no gated search. A design that is not a number has f = +inf and is not predicted:
    SciPy's polish, from a population whose f is +inf everywhere, tries such designs."""
    if gates is not None and all(gate is None for gate in gates.values()):
        raise ValueError("no gate on lift or on drag: no gated search")
    calls: list[Call] = []

    def f(x: NDArray[np.float64]) -> float:
        design = tuple(float(v) for v in x)
        if not all(math.isfinite(v) for v in design):
            calls.append(Call(design, None, None, math.inf))
            return math.inf
        try:
            prediction = predict(np.array(design))
        except Unbuildable:
            calls.append(Call(design, None, None, math.inf))
            return math.inf
        try:
            value = objective(prediction)
        except Refused:
            calls.append(Call(design, prediction, None, math.nan))
            raise
        flag = None
        if gates is not None and math.isfinite(value):  # an invalid drag has f = +inf already
            flag = flagged(prediction, gates)
            if flag:
                value = math.inf
        calls.append(Call(design, prediction, flag, value))
        return value

    caught: list[warnings.WarningMessage] = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            found = differential_evolution(f, BOUNDS, rng=seed)
    except Refused as refused:
        noted = [str(w.message) for w in caught]
        return Run(seed, gates is not None, calls, noted, None, str(refused))
    best = float(found.fun)
    candidate = None
    if math.isfinite(best):
        at = tuple(float(v) for v in found.x)
        candidate = next(call for call in calls if call.design == at and call.f == best)
    result = Result(
        best=best,
        evaluations=int(found.nfev),
        iterations=int(found.nit),
        success=bool(found.success),
        message=str(found.message),
        candidate=candidate,
    )
    return Run(seed, gates is not None, calls, [str(w.message) for w in caught], result, None)


def text(value: float | bool | None) -> str:
    """A value of a log as text: a float as the shortest text that reads back to it."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value)
    return repr(float(value))


def write_log(path: Path, calls: list[Call]) -> None:
    """An attempt's log: every design it tried, in order, with its prediction, whether its gate
    flagged it and its f."""
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(LOG)
        for k, call in enumerate(calls):
            p = call.prediction
            predicted = [p.cl, p.cd, p.cl_sigma, p.cd_sigma, p.distance] if p else [None] * 5
            writer.writerow(
                [str(k), *(text(v) for v in call.design), *(text(v) for v in predicted)]
                + [text(call.flagged), text(call.f)]
            )


def write_json(path: Path, value: Any) -> None:
    """Write JSON in one step: staged beside ``path``, then moved into place."""
    staged = path.with_name(path.name + ".part")
    staged.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    staged.replace(path)


@contextmanager
def exclusive(out: Path) -> Generator[None]:
    """Hold the folder ``out`` for this process while it writes there: another process that tries
    at the same time is refused. The hold ends with the process."""
    held = os.open(out, os.O_RDONLY)
    try:
        try:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"{out}: another process is writing here") from None
        yield
    finally:
        os.close(held)


def call_record(call: Call | None) -> dict[str, Any] | None:
    if call is None:
        return None
    return {
        "design": dict(zip(DESIGN, call.design, strict=True)),
        "prediction": None if call.prediction is None else asdict(call.prediction),
        "flagged": call.flagged,
        "f": call.f,
    }


def gate_record(gates: Mapping[str, Gate | None] | None) -> dict[str, Any] | None:
    if gates is None:
        return None
    return {quantity: None if g is None else asdict(g) for quantity, g in gates.items()}


def log_name(name: str, attempt: int) -> str:
    return f"{name}-attempt-{attempt}.csv"


def check(
    record: dict[str, Any], out: Path, name: str, seed: int, gate: Any, about: dict[str, Any]
) -> None:
    """Refuse a run written before that is not this run (another name, seed or gate, another call
    or box, another fit or versions in ``about``), or whose logs are not all there, each with
    every call of its attempt."""
    if (record.get("name"), record.get("seed")) != (name, seed):
        raise ValueError(f"{name}.json: written for another name or seed")
    if record.get("gate") != gate:
        raise ValueError(f"{name}.json: written with another gate")
    if (record.get("call"), record.get("bounds")) != (CALL, BOX):
        raise ValueError(f"{name}.json: written with another call or box")
    for key, value in about.items():
        if record.get(key) != value:
            raise ValueError(f"{name}.json: written with another {key}")
    for attempt in record.get("attempts", []):
        if "log" not in attempt:
            continue
        path = out / attempt["log"]
        if not path.exists():
            raise ValueError(f"{name}.json: its log {attempt['log']} is not there")
        with path.open(newline="") as f:
            rows = list(csv.reader(f))
        if rows[:1] != [list(LOG)] or len(rows) - 1 != attempt["calls"]:
            raise ValueError(f"{name}.json: its log {attempt['log']} lacks a header or every call")


def write_run(
    out: Path,
    name: str,
    predict: Predict,
    seed: int,
    gates: Mapping[str, Gate | None] | None,
    about: dict[str, Any],
    code: Code | None = None,
) -> dict[str, Any]:
    """Run a search once and write it into ``out`` as ``name``: each attempt's log
    (``name-attempt-1.csv``) and the run's record (``name.json``: the optimiser's result, the
    candidate, the gate, the attempts, ``about``, the fit searched and the versions, and the
    ``code`` it is made with).

    An attempt that ends without a result is followed by another from the same seed, until one
    ends with a result or ``ATTEMPTS`` have ended without one. The attempts are recorded as they
    start and as they end without a result (``name.attempts.json``, until the run is written);
    one that ends with a result is recorded with the run. So the next start finds an attempt
    whose ending was not recorded, its process ended, even after its search: it is recorded as
    stopped part-way, is not one of the ``ATTEMPTS``, and keeps no log. Each attempt records the
    ``code`` it is made with, and a start that finds attempts recorded before refuses the run,
    before anything runs, unless each is this code's by ``code``'s rule. A run written before is
    checked to be this one (``check``), and this code's by ``code``'s rule, and is returned as it
    is. Another process writing in ``out`` at the same time is refused."""
    with exclusive(out):
        done, progress = out / f"{name}.json", out / f"{name}.attempts.json"
        gate = gate_record(gates)
        if done.exists():
            record: dict[str, Any] = json.loads(done.read_text())
            check(record, out, name, seed, gate, about)
            if code is not None:
                problems = code.since(record.get("code") or {})
                if problems:
                    raise ValueError(f"{name}.json: not this code's: " + "; ".join(problems))
            progress.unlink(missing_ok=True)
            return record
        attempts: list[dict[str, Any]] = (
            json.loads(progress.read_text()) if progress.exists() else []
        )
        made: dict[str, Any] = {} if code is None else {"code": dict(code.version)}
        for attempt in attempts:
            problems = [] if code is None else code.since(attempt.get("code") or {})
            if problems:
                raise ValueError(
                    f"{progress.name}: attempt {attempt['attempt']} is not this code's: "
                    + "; ".join(problems)
                )
        for attempt in attempts:
            if attempt["ended"] is None:
                attempt["ended"] = "stopped part-way"
                (out / log_name(name, attempt["attempt"])).unlink(missing_ok=True)
        found: Run | None = None
        while sum(attempt["ended"] == "without a result" for attempt in attempts) < ATTEMPTS:
            number = len(attempts) + 1
            attempts.append({"attempt": number, **made, "ended": None})
            write_json(progress, attempts)
            cpu, wall = time.process_time(), time.perf_counter()
            tried = run(predict, seed, gates)
            write_log(out / log_name(name, number), tried.calls)
            ended: dict[str, Any] = {"attempt": number, **made}
            if tried.result is None:
                ended |= {"ended": "without a result", "reason": tried.refused}
            else:
                ended |= {"ended": "with a result"}
            attempts[-1] = ended | {
                "log": log_name(name, number),
                "calls": len(tried.calls),
                "warnings": tried.warnings,
                "cpu_seconds": round(time.process_time() - cpu, 1),
                "wall_seconds": round(time.perf_counter() - wall, 1),
            }
            if tried.result is not None:
                found = tried  # recorded with the run, below
                break
            write_json(progress, attempts)
        result = None if found is None else found.result
        record = {
            "name": name,
            "seed": seed,
            "call": CALL,
            "bounds": BOX,
            "reynolds": REYNOLDS,
            "gate": gate,
            "attempts": attempts,
            "result": None
            if result is None
            else {
                # +inf where no design had a finite f, which JSON cannot hold.
                "best": result.best if math.isfinite(result.best) else None,
                "evaluations": result.evaluations,
                "iterations": result.iterations,
                "success": result.success,
                "message": result.message,
            },
            "candidate": None if result is None else call_record(result.candidate),
            **about,
            **({} if code is None else {"code": dict(code.version)}),
        }
        write_json(done, record)
        progress.unlink()
        return record


def candidate_rows(records: Mapping[str, dict[str, Any]], scale: Scaling) -> list[dict[str, str]]:
    """The candidates of the runs ``records`` (each run's record by its name), in the order they
    are solved, each with the candidate whose solve it takes (``judge.solves``, on the inputs
    scaled as for training), as ``candidates.csv`` holds them."""
    rows: list[dict[str, str]] = []
    designs: list[list[float]] = []
    for surrogate, kind in SEARCHES:
        for seed in SEEDS:
            name = f"{surrogate}-{kind}-{seed}"
            record = records.get(name)
            candidate = None if record is None else record["candidate"]
            if candidate is None:
                continue
            design = [float(candidate["design"][k]) for k in DESIGN]
            p = candidate["prediction"]
            designs.append([*design, math.log10(REYNOLDS)])
            rows.append(
                {"name": name, "surrogate": surrogate, "search": kind, "seed": str(seed)}
                | {k: text(v) for k, v in zip(DESIGN, design, strict=True)}
                | {"reynolds": text(REYNOLDS)}
                | {"Cl": text(p["cl"]), "Cd": text(p["cd"]), "Cl_sigma": text(p["cl_sigma"])}
                | {"Cd_sigma": text(p["cd_sigma"]), "d": text(p["distance"])}
                | {"f": text(candidate["f"])}
            )
    taken = solves(scale(np.array(designs).reshape(-1, len(INPUTS)))) if rows else []
    for row, solve in zip(rows, taken, strict=True):
        row["solve"] = rows[solve]["name"]
    return rows


#: The columns of ``candidates.csv``.
CANDIDATES: tuple[str, ...] = (
    *("name", "surrogate", "search", "seed", *DESIGN, "reynolds"),
    *("Cl", "Cd", "Cl_sigma", "Cd_sigma", "d", "f", "solve"),
)


def write_candidates(
    out: Path, records: Mapping[str, dict[str, Any]], scale: Scaling
) -> list[dict[str, str]]:
    """The candidates of the runs ``records`` (each run's record by its name: those a start of
    the searches wrote or kept, not whatever else is in ``out``), in the order they are solved
    (``candidate_rows``), written into ``out`` as ``candidates.csv``."""
    with exclusive(out):
        rows = candidate_rows(records, scale)
        with (out / "candidates.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, CANDIDATES, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        return rows
