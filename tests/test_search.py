"""Question 4's search (``foam_surrogate.search``) on made-up surrogates whose optimum is known: the
bounds, the seeds, f and its +inf rules, the gate, the run's log and the candidate it gives, each
as prereg.md fixes them."""

# SciPy's optimiser is typed only in part, which a strict type check reports at every use.
# pyright: reportUnknownVariableType=false

import csv
import fcntl
import json
import math
import os
import shutil
import warnings
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.optimize import differential_evolution

from foam_surrogate import scalar, search
from foam_surrogate.scalar import Gate

#: A made-up surrogate's optimum: L/D = 1 / 0.01 = 100 at m 0.03, p 0.4, t 0.15 and 5 degrees.
OPTIMUM = (0.03, 0.4, 0.15, 5.0)


def bowl(design: np.ndarray) -> search.Prediction:
    """Lift 1, and a drag that grows from 0.01 away from the optimum; lift's spread is a tenth of
    the angle, and the distance is m."""
    m, p, t, alpha = design
    cd = 0.01 + (m - 0.03) ** 2 + (p - 0.4) ** 2 + (t - 0.15) ** 2 + ((alpha - 5.0) / 100.0) ** 2
    return search.Prediction(cl=1.0, cd=cd, cl_sigma=alpha / 10.0, cd_sigma=0.0, distance=m)


def test_the_search_finds_a_known_optimum_and_logs_every_design_it_tried():
    found = search.run(bowl, seed=0)
    assert found.result is not None and found.refused is None
    candidate = found.result.candidate
    assert candidate is not None
    assert candidate.design == pytest.approx(OPTIMUM, abs=1e-4)
    assert found.result.best == pytest.approx(-100.0, rel=1e-9)
    # Every design the optimiser tried is logged with its prediction and f, and lies in the box.
    assert len(found.calls) == found.result.evaluations
    low = [lower for lower, _ in search.BOUNDS]
    high = [upper for _, upper in search.BOUNDS]
    for call in found.calls:
        assert np.all((np.array(low) <= call.design) & (np.array(call.design) <= np.array(high)))
        assert call.prediction is not None
        assert call.f == -call.prediction.cl / call.prediction.cd
    # The candidate is the logged call at the optimiser's result: judged on the values it computed.
    assert candidate in found.calls
    assert candidate.f == found.result.best


def test_the_candidate_is_the_call_at_the_optimiser_s_result_where_other_calls_tie_its_f():
    # A plateau: L/D 100 wherever m > 0.04, so many calls tie the best f. The candidate is the
    # call at the design the optimiser returns, not the first call of that f.
    def plateau(design: np.ndarray) -> search.Prediction:
        return search.Prediction(1.0, 0.01 if design[0] > 0.04 else 0.02, 0.0, 0.0, 0.0)

    def f(x: np.ndarray) -> float:
        prediction = plateau(x)
        return -prediction.cl / prediction.cd

    found = search.run(plateau, seed=0)
    assert found.result is not None and found.result.candidate is not None
    optimum: Any = differential_evolution(f, search.BOUNDS, rng=0)
    assert found.result.candidate.design == tuple(float(v) for v in optimum.x)
    first = next(call for call in found.calls if call.f == found.result.best)
    assert first.design != found.result.candidate.design  # the rule the test separates


def test_a_run_is_scipy_s_differential_evolution_with_its_defaults_and_the_seed_as_rng():
    # The prereg's words: differential_evolution(f, bounds, rng=seed), its other settings the
    # defaults, bounds in the order m, p, t, alpha.
    assert search.BOUNDS == ((0.0, 0.08), (0.2, 0.6), (0.12, 0.18), (-4.0, 14.0))
    assert (search.SEEDS, search.REYNOLDS) == ((0, 1, 2), 3.0e6)
    tried: list[tuple[float, ...]] = []

    def f(x: np.ndarray) -> float:
        tried.append(tuple(float(v) for v in x))
        prediction = bowl(x)
        return -prediction.cl / prediction.cd

    differential_evolution(f, [(0.0, 0.08), (0.2, 0.6), (0.12, 0.18), (-4.0, 14.0)], rng=1)
    found = search.run(bowl, seed=1)
    assert [call.design for call in found.calls] == tried
    assert [call.design for call in search.run(bowl, seed=2).calls] != tried


def test_f_is_infinite_where_the_predicted_drag_is_not_positive_and_finite_or_the_grid_fails():
    def broken(design: np.ndarray) -> search.Prediction:
        m, _, _, alpha = design
        if m > 0.07:
            raise search.Unbuildable("a fold")
        found = bowl(design)
        if alpha < -2.0:  # drag not finite, and nothing else either
            return search.Prediction(np.nan, np.nan, np.nan, np.nan, 0.0)
        if alpha < 0.0:  # drag not positive, and a negative lift that would give f > 0
            return search.Prediction(-1.0, -0.01, 0.0, 0.0, 0.0)
        return found

    found = search.run(broken, seed=0)
    assert found.result is not None
    # The candidate is the best design with a finite f, not one of those with f = +inf.
    candidate = found.result.candidate
    assert candidate is not None and candidate.f == found.result.best
    m, _, _, alpha = candidate.design
    assert m <= 0.07 and alpha >= 0.0 and found.result.best < -99.0
    unbuilt = [call for call in found.calls if call.design[0] > 0.07]
    invalid = [call for call in found.calls if call.design[0] <= 0.07 and call.design[3] < 0.0]
    assert unbuilt and invalid
    assert all(call.prediction is None and call.f == np.inf for call in unbuilt)
    assert all(call.f == np.inf for call in invalid)
    # In a gated search too: a design with no valid drag gets f = +inf before its gate is asked.
    gated = search.run(broken, seed=0, gates={"Cl": Gate(sigma=0.4, distance=0.0), "Cd": None})
    assert all(call.f == np.inf for call in gated.calls if call.design[3] < 0.0)


@pytest.mark.parametrize("value", ["cl", "cl_sigma", "cd_sigma", "distance"])
def test_a_lift_spread_or_distance_that_is_not_finite_beside_a_valid_drag_ends_the_attempt(
    value: str,
):
    def broken(design: np.ndarray) -> search.Prediction:
        return replace(bowl(design), **{value: np.nan})

    # In the plain search too, and in the gated one whichever gate is asked first: the first
    # design ends the attempt without a result, and is logged without an f.
    both = {"Cl": Gate(sigma=0.4, distance=0.0), "Cd": Gate(sigma=0.0, distance=0.05)}
    for gates in (None, both, dict(reversed(both.items()))):
        found = search.run(broken, seed=0, gates=gates)
        assert found.result is None and found.refused is not None
        assert "not finite" in found.refused
        assert len(found.calls) == 1 and np.isnan(found.calls[0].f)


def test_the_gated_search_sets_f_to_inf_where_the_gate_flags_lift_or_drag():
    # Lift's gate flags a spread above 0.4, an angle above 4 degrees; drag's flags a distance
    # above 0.05, m above 0.05. The optimum, at 5 degrees, is flagged.
    gates = {"Cl": Gate(sigma=0.4, distance=0.0), "Cd": Gate(sigma=0.0, distance=0.05)}
    found = search.run(bowl, seed=0, gates=gates)
    assert found.gated
    for call in found.calls:
        m, _, _, alpha = call.design
        assert call.flagged == (alpha > 4.0 or m > 0.05)
        if call.flagged:
            assert call.f == np.inf
    assert found.result is not None
    candidate = found.result.candidate
    assert candidate is not None and not candidate.flagged
    # The best unflagged design lies at the gate's edge, 4 degrees: L/D 1 / 0.0101 = 99.0.
    assert candidate.design[3] == pytest.approx(4.0, abs=0.05)
    assert all(call.flagged is None for call in search.run(bowl, seed=0).calls)


def test_with_no_gate_on_lift_or_drag_there_is_no_gated_search():
    lift_only = search.run(bowl, seed=0, gates={"Cl": Gate(sigma=0.4, distance=0.0), "Cd": None})
    assert lift_only.result is not None
    candidate = lift_only.result.candidate
    assert candidate is not None and candidate.design[3] <= 4.0
    with pytest.raises(ValueError, match="no gated search"):
        search.run(bowl, seed=0, gates={"Cl": None, "Cd": None})


def test_a_run_whose_best_f_is_not_finite_gives_no_candidate():
    def no_drag(design: np.ndarray) -> search.Prediction:
        return search.Prediction(1.0, 0.0, 0.0, 0.0, 0.0)

    found = search.run(no_drag, seed=0)
    assert found.result is not None
    assert found.result.best == np.inf and found.result.candidate is None
    assert len(found.calls) == found.result.evaluations
    assert all(c.f == np.inf for c in found.calls)


def test_a_design_that_is_not_a_number_has_f_inf_and_is_not_predicted():
    def strict(design: np.ndarray) -> search.Prediction:
        assert np.all(np.isfinite(design)), "a design that is not a number reached the surrogate"
        return search.Prediction(1.0, 0.01, 1.0, 1.0, 1.0)

    # The gate flags every design, so f is +inf everywhere, and SciPy's polish, from such a
    # population, tries designs that are not numbers.
    found = search.run(strict, seed=0, gates={"Cl": Gate(sigma=0.5, distance=0.0), "Cd": None})
    assert found.result is not None
    assert found.result.best == np.inf and found.result.candidate is None
    nan = [call for call in found.calls if not np.all(np.isfinite(call.design))]
    assert nan and all(call.prediction is None and call.f == np.inf for call in nan)


def read_log(path: Path) -> list[dict[str, str]]:
    with path.open() as f:
        return list(csv.DictReader(f))


def nan_lift(design: np.ndarray) -> search.Prediction:
    return search.Prediction(np.nan, 0.01, 0.0, 0.0, 0.0)


def unused(design: np.ndarray) -> search.Prediction:
    raise AssertionError("a run written before was searched again")


def test_a_run_is_written_once_with_its_log_of_every_call_and_its_candidate(tmp_path: Path):
    about = {"fit": {"sha256": "aaaa"}, "environment": {"scipy": "1.18.1"}}
    record = search.write_run(tmp_path, "S9-plain-0", bowl, seed=0, gates=None, about=about)
    path = tmp_path / "S9-plain-0.json"
    found = json.loads(path.read_text())
    assert found == record and found["fit"] == about["fit"]
    assert (found["call"], found["bounds"]["alpha_deg"]) == (search.CALL, [-4.0, 14.0])
    (attempt,) = found["attempts"]
    assert attempt["ended"] == "with a result" and attempt["log"] == "S9-plain-0-attempt-1.csv"
    log = read_log(tmp_path / attempt["log"])
    assert len(log) == found["result"]["evaluations"] == attempt["calls"]
    assert list(log[0]) == list(search.LOG)
    last = found["candidate"]
    row = next(r for r in log if float(r["f"]) == last["f"])
    assert float(row["Cl"]) == last["prediction"]["cl"] and row["flagged"] == ""
    assert sorted(p.name for p in tmp_path.iterdir()) == [attempt["log"], "S9-plain-0.json"]
    # Written once: a second start returns it as it is, if it is the same run: the same name,
    # seed and gate, the same fit and versions, the same call and box, and its logs with every
    # call.
    assert search.write_run(tmp_path, "S9-plain-0", unused, 0, None, about) == record
    # A start that finds the run's journal of attempts left beside its record (the process ended
    # between the two) removes it, and keeps the run.
    (tmp_path / "S9-plain-0.attempts.json").write_text(json.dumps(found["attempts"]))
    assert search.write_run(tmp_path, "S9-plain-0", unused, 0, None, about) == record
    assert not (tmp_path / "S9-plain-0.attempts.json").exists()
    with pytest.raises(ValueError, match="seed"):
        search.write_run(tmp_path, "S9-plain-0", unused, 1, None, about)
    # Another run's record under this one's name, of the same seed, is refused.
    other = tmp_path / "S9-plain-1.json"
    other.write_text(path.read_text())
    with pytest.raises(ValueError, match="S9-plain-1.json: written for another name or seed"):
        search.write_run(tmp_path, "S9-plain-1", unused, 0, None, about)
    other.unlink()
    with pytest.raises(ValueError, match="gate"):
        gates = {"Cl": Gate(0.4, 0.0), "Cd": None}
        search.write_run(tmp_path, "S9-plain-0", unused, 0, gates, about)
    with pytest.raises(ValueError, match="fit"):
        search.write_run(tmp_path, "S9-plain-0", unused, 0, None, about | {"fit": {"sha256": "b"}})
    with pytest.raises(ValueError, match="environment"):
        other = about | {"environment": {"scipy": "1.17.1"}}
        search.write_run(tmp_path, "S9-plain-0", unused, 0, None, other)
    for key, value in (("call", "minimize(f)"), ("bounds", found["bounds"] | {"m": [0.0, 0.1]})):
        path.write_text(json.dumps(found | {key: value}))
        with pytest.raises(ValueError, match="call or box"):
            search.write_run(tmp_path, "S9-plain-0", unused, 0, None, about)
    path.write_text(json.dumps(found))
    logged = tmp_path / attempt["log"]
    header, calls = logged.read_text().split("\n", 1)
    logged.write_text(header.replace("Cl", "Cd") + "\n" + calls)  # every call, under another header
    with pytest.raises(ValueError, match="lacks a header"):
        search.write_run(tmp_path, "S9-plain-0", unused, 0, None, about)
    logged.write_text(header + "\n")  # its header alone
    with pytest.raises(ValueError, match="every call"):
        search.write_run(tmp_path, "S9-plain-0", unused, 0, None, about)
    logged.unlink()
    with pytest.raises(ValueError, match="log"):
        search.write_run(tmp_path, "S9-plain-0", unused, 0, None, about)


def test_a_run_written_before_is_kept_by_later_code_only_as_the_code_s_rule_allows(tmp_path: Path):
    made = {"commit": "a" * 40, "modified": False}
    record = search.write_run(
        tmp_path, "S9-plain-0", bowl, 0, None, {}, code=search.Code(made, lambda found: [])
    )
    assert (
        record["code"] == made and json.loads((tmp_path / "S9-plain-0.json").read_text()) == record
    )
    # A later start, with other code, hands the rule the code the run was made with, and keeps
    # the run as it was written.
    seen: list[dict[str, object]] = []

    def taking(found: Mapping[str, object]) -> list[str]:
        seen.append(dict(found))
        return []

    later = {"commit": "b" * 40, "modified": False}
    assert (
        search.write_run(tmp_path, "S9-plain-0", unused, 0, None, {}, search.Code(later, taking))
        == record
    )
    assert seen == [made]

    def refusing(found: Mapping[str, object]) -> list[str]:
        return ["src/x.py has changed since its commit aaaaaaaaaaaa", "and another"]

    with pytest.raises(
        ValueError, match=r"S9-plain-0.json: not this code's: src/x.py has .*; and an"
    ):
        search.write_run(tmp_path, "S9-plain-0", unused, 0, None, {}, search.Code(later, refusing))
    assert json.loads((tmp_path / "S9-plain-0.json").read_text()) == record


def test_a_run_s_attempts_journaled_before_count_only_as_the_code_s_rule_allows(tmp_path: Path):
    made = {"commit": "a" * 40, "modified": False}
    tried: list[int] = []

    def refused_then_stopped(design: np.ndarray) -> search.Prediction:
        tried.append(1)
        if len(tried) == 1:
            return nan_lift(design)  # attempt 1 ends without a result
        raise KeyboardInterrupt  # attempt 2 is stopped by hand

    with pytest.raises(KeyboardInterrupt):
        search.write_run(
            tmp_path, "S9-plain-0", refused_then_stopped, 0, None, {}, search.Code(made, no_rule)
        )
    journal = tmp_path / "S9-plain-0.attempts.json"
    held = journal.read_text()
    assert [a["code"] for a in json.loads(held)] == [made, made]  # each with its code
    # Started again by code whose rule does not take attempt 1's: refused, before anything runs
    # or is changed.
    later = {"commit": "b" * 40, "modified": False}
    seen: list[dict[str, object]] = []

    def refusing(found: Mapping[str, object]) -> list[str]:
        seen.append(dict(found))
        return ["src/x.py has changed since its commit aaaaaaaaaaaa"]

    with pytest.raises(
        ValueError, match=r"S9-plain-0.attempts.json: attempt 1 is not this code's: src/x.py has"
    ):
        search.write_run(tmp_path, "S9-plain-0", unused, 0, None, {}, search.Code(later, refusing))
    assert seen == [made] and journal.read_text() == held
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "S9-plain-0-attempt-1.csv",
        "S9-plain-0.attempts.json",
    ]
    # By code whose rule takes them: attempt 2 was stopped part-way, and one more is made, by
    # this code.
    record = search.write_run(
        tmp_path, "S9-plain-0", nan_lift, 0, None, {}, search.Code(later, no_rule)
    )
    assert [(a["ended"], a["code"]) for a in record["attempts"]] == [
        ("without a result", made),
        ("stopped part-way", made),
        ("without a result", later),
    ]
    assert record["code"] == later


def test_an_attempt_stopped_part_way_by_other_code_is_refused_before_its_log_is_removed(
    tmp_path: Path,
):
    # Its process ended after its log was written and before its ending was: by code whose rule
    # does not take it, the run is refused before the log is removed or anything runs, though
    # the attempt is not one of the run's two.
    made = {"commit": "a" * 40, "modified": False}
    journal = tmp_path / "S9-plain-0.attempts.json"
    journal.write_text(json.dumps([{"attempt": 1, "code": made, "ended": None}]))
    log = tmp_path / "S9-plain-0-attempt-1.csv"
    log.write_text("its log\n")
    held = journal.read_text()

    def refusing(found: Mapping[str, object]) -> list[str]:
        return ["src/x.py has changed since its commit aaaaaaaaaaaa"]

    later = {"commit": "b" * 40, "modified": False}
    with pytest.raises(
        ValueError, match=r"S9-plain-0.attempts.json: attempt 1 is not this code's: src/x.py has"
    ):
        search.write_run(tmp_path, "S9-plain-0", unused, 0, None, {}, search.Code(later, refusing))
    assert journal.read_text() == held and log.read_text() == "its log\n"


def test_a_run_whose_attempts_all_ended_before_its_record_is_written_as_the_code_s_rule_allows(
    tmp_path: Path,
):
    made = {"commit": "a" * 40, "modified": False}
    ended: list[dict[str, Any]] = [
        {"attempt": k, "code": made, "ended": "without a result", "reason": "x"}
        | {"log": f"S9-plain-0-attempt-{k}.csv", "calls": 0, "warnings": []}
        | {"cpu_seconds": 0.0, "wall_seconds": 0.0}
        for k in (1, 2)
    ]
    for k in (1, 2):
        (tmp_path / f"S9-plain-0-attempt-{k}.csv").write_text(",".join(search.LOG) + "\n")
    (tmp_path / "S9-plain-0.attempts.json").write_text(json.dumps(ended))
    later = {"commit": "b" * 40, "modified": False}

    def refusing(found: Mapping[str, object]) -> list[str]:
        return ["src/x.py has changed since its commit aaaaaaaaaaaa"]

    with pytest.raises(ValueError, match="attempt 1 is not this code's"):
        search.write_run(tmp_path, "S9-plain-0", unused, 0, None, {}, search.Code(later, refusing))
    assert not (tmp_path / "S9-plain-0.json").exists()
    record = search.write_run(
        tmp_path, "S9-plain-0", unused, 0, None, {}, search.Code(later, no_rule)
    )
    assert record["attempts"] == ended and record["code"] == later and record["result"] is None


def no_rule(found: Mapping[str, object]) -> list[str]:
    """A code's rule that takes every run written before as its own."""
    return []


def test_a_gate_is_read_from_its_gate_file_only_as_finite_thresholds_of_at_least_zero():
    found = search.gate_of({"sigma_95": 0.004, "d_95": 1}, "gate.json")
    assert found is not None and found == Gate(sigma=0.004, distance=1.0)
    assert isinstance(found.sigma, float) and isinstance(found.distance, float)
    assert search.gate_of(None, "gate.json") is None  # no gate on that quantity
    assert search.gate_of({"sigma_95": 0.0, "d_95": 0.0}, "gate.json") == Gate(0.0, 0.0)
    for key, value in (
        ("sigma_95", -0.1),
        ("d_95", -1e-12),
        ("sigma_95", math.nan),
        ("d_95", math.inf),
        ("sigma_95", True),
        ("d_95", "0.5"),
        ("sigma_95", None),
    ):
        thresholds: dict[str, object] = {"sigma_95": 0.004, "d_95": 1.0}
        thresholds[key] = value
        with pytest.raises(ValueError, match=f"gate-S2.json: {key} is {value!r}, not a finite"):
            search.gate_of(thresholds, "gate-S2.json")
    with pytest.raises(ValueError, match="gate.json: d_95 is None"):
        search.gate_of({"sigma_95": 0.004}, "gate.json")
    with pytest.raises(ValueError, match=r"gate.json: sigma_95 is None"):
        search.gate_of([0.004, 1.0], "gate.json")


def test_a_run_whose_best_f_is_not_finite_is_written_without_a_candidate(tmp_path: Path):
    def no_drag(design: np.ndarray) -> search.Prediction:
        return search.Prediction(1.0, 0.0, 0.0, 0.0, 0.0)

    record = search.write_run(tmp_path, "S9-plain-0", no_drag, seed=0, gates=None, about={})
    assert record["result"]["best"] is None and record["candidate"] is None
    (attempt,) = record["attempts"]
    assert attempt["ended"] == "with a result"
    log = read_log(tmp_path / attempt["log"])
    assert len(log) == record["result"]["evaluations"]
    assert all(row["f"] == "inf" for row in log)


def test_an_attempt_without_a_result_is_followed_by_one_more_and_both_are_kept(tmp_path: Path):
    gates = {"Cl": Gate(sigma=0.4, distance=0.0), "Cd": None}
    record = search.write_run(tmp_path, "S9-gated-1", nan_lift, seed=1, gates=gates, about={})
    assert [a["ended"] for a in record["attempts"]] == ["without a result"] * 2
    assert all("not finite" in a["reason"] for a in record["attempts"])
    assert (record["result"], record["candidate"]) == (None, None)
    for attempt in record["attempts"]:
        # Each attempt's log holds the design it was refused at, without an f.
        log = read_log(tmp_path / attempt["log"])
        assert len(log) == attempt["calls"] == 1 and log[0]["f"] == "nan"
    assert search.write_run(tmp_path, "S9-gated-1", unused, 1, gates, {}) == record
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "S9-gated-1-attempt-1.csv",
        "S9-gated-1-attempt-2.csv",
        "S9-gated-1.json",
    ]


def test_an_attempt_stopped_part_way_is_recorded_and_not_counted_and_no_start_adds_more(
    tmp_path: Path,
):
    # Attempt 1 ended without a result; attempt 2 was stopped part-way, its process killed while
    # it wrote its log.
    progress = tmp_path / "S9-plain-2.attempts.json"
    ended = {"attempt": 1, "ended": "without a result", "reason": "a lift", "calls": 1}
    ended |= {"log": "S9-plain-2-attempt-1.csv"}
    progress.write_text(json.dumps([ended, {"attempt": 2, "ended": None}]))
    (tmp_path / "S9-plain-2-attempt-1.csv").write_text("call\n0\n")
    (tmp_path / "S9-plain-2-attempt-2.csv").write_text("call\n")
    record = search.write_run(tmp_path, "S9-plain-2", nan_lift, seed=2, gates=None, about={})
    endings = [a["ended"] for a in record["attempts"]]
    assert endings == ["without a result", "stopped part-way", "without a result"]
    assert [a["attempt"] for a in record["attempts"]] == [1, 2, 3]
    assert not progress.exists() and not (tmp_path / "S9-plain-2-attempt-2.csv").exists()
    # A start stopped part-way before the first attempt ended: it is not one of the two.
    (tmp_path / "S9-plain-0.attempts.json").write_text(json.dumps([{"attempt": 1, "ended": None}]))
    record = search.write_run(tmp_path, "S9-plain-0", bowl, seed=0, gates=None, about={})
    assert [a["ended"] for a in record["attempts"]] == ["stopped part-way", "with a result"]
    assert record["candidate"] is not None


def test_an_attempt_whose_record_was_not_written_is_stopped_part_way_though_its_search_ended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # The process ends after the attempt's search and log, before the run's record is written:
    # the next start finds the attempt without an ending, and searches once more.
    write = search.write_json

    class Ended(Exception):
        pass

    def ends_at_the_record(path: Path, value: object) -> None:
        if path.name == "S9-plain-0.json":
            raise Ended
        write(path, value)

    monkeypatch.setattr(search, "write_json", ends_at_the_record)
    with pytest.raises(Ended):
        search.write_run(tmp_path, "S9-plain-0", bowl, seed=0, gates=None, about={})
    monkeypatch.setattr(search, "write_json", write)
    record = search.write_run(tmp_path, "S9-plain-0", bowl, seed=0, gates=None, about={})
    assert [a["ended"] for a in record["attempts"]] == ["stopped part-way", "with a result"]
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "S9-plain-0-attempt-2.csv",
        "S9-plain-0.json",
    ]


def test_a_gated_run_s_log_gives_each_call_s_flag(tmp_path: Path):
    gates = {"Cl": Gate(sigma=0.4, distance=0.0), "Cd": Gate(sigma=0.0, distance=0.05)}
    record = search.write_run(tmp_path, "S9-gated-0", bowl, seed=0, gates=gates, about={})
    log = read_log(tmp_path / record["attempts"][0]["log"])
    flags = [search.text(call.flagged) for call in search.run(bowl, 0, gates).calls]
    assert [row["flagged"] for row in log] == flags
    assert {"True", "False"} <= set(flags)


def test_an_attempt_s_warnings_are_kept_in_its_record(tmp_path: Path):
    said: list[bool] = []

    def noisy(design: np.ndarray) -> search.Prediction:
        if not said:
            said.append(True)
            warnings.warn("a made-up warning", RuntimeWarning, stacklevel=1)
        return bowl(design)

    record = search.write_run(tmp_path, "S9-plain-0", noisy, seed=0, gates=None, about={})
    assert "a made-up warning" in record["attempts"][0]["warnings"]


def test_another_process_writing_in_the_runs_folder_is_refused(tmp_path: Path):
    held = os.open(tmp_path, os.O_RDONLY)
    try:
        fcntl.flock(held, fcntl.LOCK_EX)
        with pytest.raises(RuntimeError, match="another process"):
            search.write_run(tmp_path, "S9-plain-0", unused, seed=0, gates=None, about={})
        with pytest.raises(RuntimeError, match="another process"):
            search.write_candidates(tmp_path, {}, scalar.Scaling.of(np.eye(5)))
    finally:
        os.close(held)
    assert list(tmp_path.iterdir()) == []


def test_the_candidates_are_listed_in_solve_order_each_with_the_solve_it_takes(tmp_path: Path):
    def shifted(dm: float):
        def predict(design: np.ndarray) -> search.Prediction:
            return bowl(design - np.array([dm, 0.0, 0.0, 0.0]))

        return predict

    # S0's plain runs find the optimum (S0 has no gated run here), but the third, written with no
    # candidate; S2's plain run finds an optimum m 0.02 away, and S2's gated run, whose gate flags
    # nothing, the same as S0's plain ones.
    records = {
        f"S0-plain-{seed}": search.write_run(
            tmp_path, f"S0-plain-{seed}", bowl, seed=seed, gates=None, about={}
        )
        for seed in (0, 1)
    }
    records["S0-plain-2"] = {"candidate": None}
    records["S2-plain-0"] = search.write_run(
        tmp_path, "S2-plain-0", shifted(0.02), seed=0, gates=None, about={}
    )
    records["S2-gated-0"] = search.write_run(
        tmp_path, "S2-gated-0", bowl, seed=0, gates={"Cl": None, "Cd": Gate(0.0, 9.0)}, about={}
    )
    # A record in the folder that is not one of the runs given is no candidate's.
    shutil.copy(tmp_path / "S2-gated-0.json", tmp_path / "S2-gated-1.json")
    train = np.array([[0.0, 0.2, 0.08, -4.0, 6.0], [0.06, 0.6, 0.18, 10.0, 7.0]])
    rows = search.write_candidates(tmp_path, records, scalar.Scaling.of(train))
    assert [r["name"] for r in rows] == ["S0-plain-0", "S0-plain-1", "S2-plain-0", "S2-gated-0"]
    assert [r["solve"] for r in rows] == ["S0-plain-0", "S0-plain-0", "S2-plain-0", "S0-plain-0"]
    with (tmp_path / "candidates.csv").open() as f:
        assert [r["solve"] for r in csv.DictReader(f)] == [r["solve"] for r in rows]


def test_a_candidate_s_design_is_read_by_name_not_by_its_place_in_the_record(tmp_path: Path):
    def record(m: float) -> dict[str, Any]:
        design = {"m": m, "p": 0.4, "t": 0.15, "alpha_deg": 5.0}
        prediction = {"cl": 1.0, "cd": 0.01, "cl_sigma": 0.0, "cd_sigma": 0.0, "distance": 0.0}
        candidate = {"design": design, "prediction": prediction, "flagged": None, "f": -100.0}
        return json.loads(json.dumps({"candidate": candidate}, sort_keys=True))

    # 0.0003 apart in m, 0.005 of its training range: two solves, whatever the records' order.
    records = {"S0-plain-0": record(0.0400), "S0-plain-1": record(0.0403)}
    train = np.array([[0.0, 0.2, 0.08, -4.0, 6.0], [0.06, 0.6, 0.18, 10.0, 7.0]])
    rows = search.write_candidates(tmp_path, records, scalar.Scaling.of(train))
    assert [r["solve"] for r in rows] == ["S0-plain-0", "S0-plain-1"]
    assert [r["m"] for r in rows] == ["0.04", "0.0403"]
