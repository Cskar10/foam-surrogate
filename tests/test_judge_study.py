"""The numbers script (``studies/surrogates/judge.py``) end to end on a made-up dataset: each number
comes from the right column, set, fit and population (all the cases, or the unflagged ones), as
prereg.md fixes them, and a malformed file is refused. The values are hand-worked; the rules
themselves are tested in test_judge.py."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from foam_surrogate import scalar, search

STUDY = Path(__file__).resolve().parent.parent / "studies" / "surrogates"


def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("surrogates_judge", STUDY / "judge.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


#: The made-up manifest: 6 training cases, 1 validation case and 10 judged ones.
NAMES = (
    [f"train-{k:03d}" for k in range(1, 7)]
    + ["validation-001"]
    + [f"test-{k:03d}" for k in range(1, 6)]
    + ["thick-001", "thick-002", "high-alpha-001", "high-alpha-002", "230xx-001"]
)
TESTS = [f"test-{k:03d}" for k in range(1, 6)]
#: The test set's lift: phi1, U_num (the change over the last third is zero and there is no
#: u_it, so U is U_num), phi_ext (none on the fifth), the coarse grid's (0.01 off phi_ext) and the
#: manifest's flags.
TEST_CL = [0.5, 0.3, 0.7, 0.1, 0.9]
TEST_U = [0.004, 0.002, 0.004, 0.008, 0.002]
TEST_EXT = [0.5, 0.3, 0.7, 0.1, None]
TEST_FLAGGED = [False, True, False, False, True]
#: S0's and S2's errors on the test set's lift: |E|/U is 0.5, 2, 1.5, 0.25 and 10, and only the
#: fifth (flagged) exceeds 0.01.
LIFT_ERRORS = [0.002, 0.004, 0.006, 0.002, 0.02]
S0_SIGMA = [0.02, 0.001, 0.02, 0.001, 0.001]
#: S0's errors on the test set's drag, whose U is 0.001: |E|/U is 0.5, 0.1, 0, 0.2 and 0.1, and
#: only the first exceeds 2% of its drag (0.011).
DRAG_ERRORS = [0.0005, 0.0001, 0.0, -0.0002, 0.0001]
#: The learning curve's smaller fits are off by these many times U on the test set's lift: a
#: median of 3 over the test cases, and of 2 over the unflagged ones (1, 3 and 2).
CURVE_ERRORS = [1.0, 5.0, 3.0, 2.0, 4.0]
#: S2's OODGuard on the test set: it flags the first and the fifth.
OOD_FLAG = [True, False, False, False, True]
#: S2's error in u on the test cases; the other fields' are 0.1.
BOX_U = [0.05, 0.01, 0.04, 0.03, 0.02]
#: Drag's own values on the test set, apart from lift's: phi_ext 0.0002 below phi1; S0's spreads;
#: the coarse-trained fits' errors from phi_ext (the coarse grid is 0.001 off it); and S1's
#: member k, off by k x 0.0002.
DRAG_EXT_BELOW = 0.0002
S0_DRAG_SIGMA = [0.0001, 0.002, 0.001, 0.003, 0.001]
COARSE_DRAG_ERRORS = [0.0001, -0.0002, 0.0003, 0.0, 0.0001]
#: S0's moment on the thick set is off by these; the second thick case is flagged.
THICK_MOMENT_ERRORS = [0.002, 0.006]


def blank(name: str) -> dict[str, Any]:
    kind = name.rsplit("-", 1)[0]
    k = int(name.rsplit("-", 1)[1])
    row: dict[str, Any] = {
        "name": name,
        "set": kind,
        "family": "230xx" if kind == "230xx" else "4-digit",
        "m": "" if kind == "230xx" else 0.01 * k,
        "p": "" if kind == "230xx" else 0.2 + 0.05 * k,
        "t": 0.08 + 0.02 * k if kind != "thick" else 0.2,
        "alpha_deg": 2.0 * k,
        "reynolds": 1.5e6 + 0.5e6 * k,
        "flagged": False,
        "core_seconds": 3600.0,
    }
    for quantity in ("Cl", "Cd", "Cm"):
        fine = {"Cl": 0.2 * k, "Cd": 0.01 + 0.001 * k, "Cm": -0.05}[quantity]
        row |= {
            f"{quantity}_fine": fine,
            f"{quantity}_coarse": fine,
            f"{quantity}_medium": fine,
            f"{quantity}_phi_ext": fine,
            f"{quantity}_u_num": 0.001,
        }
    for quantity in ("Cl", "Cd"):
        row |= {f"{quantity}_fine_u_it_ratio": "", f"{quantity}_fine_tail_ratio": 0.0}
    return row


def manifest() -> list[dict[str, Any]]:
    rows = [blank(name) for name in NAMES]
    tests = [row for row in rows if row["set"] == "test"]
    for row, cl, u, ext, flag in zip(tests, TEST_CL, TEST_U, TEST_EXT, TEST_FLAGGED, strict=True):
        row |= {"Cl_fine": cl, "Cl_u_num": u, "flagged": flag}
        row["Cl_phi_ext"] = "" if ext is None else ext
        row["Cl_coarse"] = cl if ext is None else ext + 0.01
        row["Cl_medium"] = cl if ext is None else ext + 0.004
        row["Cm_fine"] = 0.1
        drag_ext = row["Cd_fine"] - DRAG_EXT_BELOW
        row |= {"Cd_phi_ext": drag_ext, "Cd_coarse": drag_ext + 0.001}
        row["Cd_medium"] = drag_ext + 0.0004
    # The second thick case's lift has no U, and it is flagged.
    rows[NAMES.index("thick-002")] |= {"Cl_u_num": "", "Cl_fine_tail_ratio": "", "flagged": True}
    # A judged case's camber far beyond the training cases': scaled over every case, m would
    # take two of question 4's candidates (0.0003 apart in m) as one design.
    rows[NAMES.index("high-alpha-002")]["m"] = 0.4
    # The training case at least 12% thick with the highest L/D: train-002, 0.12 thick (L/D 125),
    # not train-001, 0.10 thick (L/D 200).
    rows[0] |= {"Cl_fine": 2.0, "Cd_fine": 0.01}
    rows[1] |= {"Cl_fine": 1.25, "Cd_fine": 0.01}
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open() as f:
        return list(csv.DictReader(f))


def predictions(rows: list[dict[str, Any]], lift_errors: dict[str, float]) -> list[dict[str, Any]]:
    """Predictions of the judged cases: the fine values plus ``lift_errors`` on lift, spreads of
    0.001, and five members each equal to the prediction."""
    out: list[dict[str, Any]] = []
    for row in rows:
        if row["set"] in ("train", "validation"):
            continue
        found: dict[str, Any] = {"name": row["name"]}
        for quantity in ("Cl", "Cd", "Cm"):
            found[quantity] = row[f"{quantity}_fine"]
            found[f"{quantity}_sigma"] = 0.001
        found["Cl"] += lift_errors.get(row["name"], 0.0)
        for quantity in ("Cl", "Cd"):
            found |= {f"{quantity}_member_{k}": found[quantity] for k in range(5)}
        out.append(found)
    return out


#: Question 4's candidates' designs.
DESIGNS = {
    "a": {"m": 0.04, "p": 0.4, "t": 0.15, "alpha_deg": 5.0},
    "b": {"m": 0.0403, "p": 0.4, "t": 0.15, "alpha_deg": 5.0},  # 0.006 from a, scaled
    "c": {"m": 0.03, "p": 0.3, "t": 0.13, "alpha_deg": 4.0},
}


#: The gate of each made-up gated search, as its record holds it: ``gate.json``'s S0's and
#: ``gate-S2.json``'s S2's (below). S1's is its own, and no search's.
GATED: dict[str, dict[str, Any]] = {
    "S0": {"Cl": {"sigma": 0.01, "distance": 1.1}, "Cd": {"sigma": 0.0015, "distance": 1.1}},
    "S2": {"Cl": {"sigma": 0.01, "distance": 1.1}, "Cd": None},
}


def record(name: str, endings: list[str], cl: float | None, design: str | None) -> dict[str, Any]:
    """A run's record as ``foam_surrogate.search.write_run`` writes it, cut to what the numbers
    read: its name, seed, gate and attempts, and its candidate (lift ``cl``, drag 0.01, at one of
    ``DESIGNS``), if it has one."""
    candidate: dict[str, Any] | None = None
    if cl is not None and design is not None:
        prediction = {"cl": cl, "cd": 0.01, "cl_sigma": 0.0, "cd_sigma": 0.0, "distance": 0.0}
        candidate = {"design": DESIGNS[design], "prediction": prediction}
        candidate |= {"flagged": None, "f": -cl / 0.01}
    attempts = [{"attempt": k + 1, "ended": ended} for k, ended in enumerate(endings)]
    seed = int(name.rsplit("-", 1)[1])
    gate = GATED[name.split("-")[0]] if "-gated-" in name else None
    return {"name": name, "seed": seed, "gate": gate, "attempts": attempts, "candidate": candidate}


#: Question 4: each run, its attempts' endings, and its candidate's predicted lift and design.
#: S0's first two plain runs land on one design, and its second gated run too: they take one
#: solve. Its third plain run found no design with a finite f, and its third gated run ended twice
#: without a result. S2's plain search gives one candidate, and its gated search none.
RUNS = (
    ("S0-plain-0", ["with a result"], 1.0, "a"),
    ("S0-plain-1", ["with a result"], 1.01, "a"),
    ("S0-plain-2", ["with a result"], None, None),
    ("S0-gated-0", ["with a result"], 0.8, "b"),
    ("S0-gated-1", ["stopped part-way", "with a result"], 0.98, "a"),
    ("S0-gated-2", ["without a result", "without a result"], None, None),
    ("S2-plain-0", ["with a result"], 1.2, "c"),
    ("S2-plain-1", ["with a result"], None, None),
    ("S2-plain-2", ["with a result"], None, None),
    ("S2-gated-0", ["with a result"], None, None),
    ("S2-gated-1", ["with a result"], None, None),
    ("S2-gated-2", ["with a result"], None, None),
)


def build(root: Path) -> None:
    """The made-up repository: its manifest and every file the numbers read."""
    rows = manifest()
    write_csv(root / "studies" / "dataset" / "manifest.csv", rows)
    write_csv(
        root / "studies" / "dataset" / "manifest-caps.csv",
        [{"name": row["name"], "core_seconds": 1800.0} for row in rows],
    )
    here = root / "studies" / "surrogates"
    folder = here / "predictions"
    s0 = predictions(rows, dict(zip(TESTS, LIFT_ERRORS, strict=True)))
    for found, sigma, error in zip(s0, S0_SIGMA, DRAG_ERRORS, strict=False):
        found |= {"Cl_sigma": sigma, "Cd": found["Cd"] + error}
    for found, error in zip(s0, [0.001, 0.002, 0.003, 0.004, 0.005], strict=False):
        found["Cm"] += error  # S0's moment, 0.1 + E on the test set
    for found, sigma in zip(s0, S0_DRAG_SIGMA, strict=False):
        found["Cd_sigma"] = sigma
    for found in s0:
        if found["name"] in ("thick-001", "thick-002"):
            found["Cm"] += THICK_MOMENT_ERRORS[int(found["name"][-1]) - 1]
    write_csv(folder / "S0-fine-500.csv", s0)
    # S1's members: member k is off by k x 0.001 in lift on the test set.
    s1 = predictions(rows, {})
    for found in s1:
        for k in range(5):
            found[f"Cl_member_{k}"] = found["Cl"] + (0.001 * k if found["name"] in TESTS else 0.0)
            found[f"Cd_member_{k}"] = found["Cd"] + (0.0002 * k if found["name"] in TESTS else 0.0)
    write_csv(folder / "S1-fine-500.csv", s1)
    s2 = predictions(rows, dict(zip(TESTS, LIFT_ERRORS, strict=True)))
    for k, found in enumerate(s2):
        flag = k < 5 and OOD_FLAG[k]
        # Its own score, which ranks the cases as the flag cannot.
        found |= {"ood_score": (0.55 if flag else 0.05) + 0.01 * k, "ood_flag": flag}
    write_csv(folder / "S2-fine-500.csv", s2)
    fields = [{"name": name, "box_u": u} for name, u in zip(TESTS, BOX_U, strict=True)]
    for found in fields:
        found |= {name: 0.1 for name in script().FIELDS if name != "box_u"}
    write_csv(folder / "S2-fine-500-fields.csv", fields)
    for surrogate in ("S0", "S1"):
        # The coarse-trained fits are 0.001, -0.001, 0.002 and 0 from phi_ext on the test set's
        # lift, where its coarse grid is 0.01 off.
        coarse = predictions(rows, {})
        for found, ext, error in zip(
            coarse, TEST_EXT, [0.001, -0.001, 0.002, 0.0, 0.0], strict=False
        ):
            if ext is not None:
                found["Cl"] = ext + error
        # Their drag, from drag's own phi_ext.
        for found, error in zip(coarse, COARSE_DRAG_ERRORS, strict=False):
            found["Cd"] = found["Cd"] - DRAG_EXT_BELOW + error
        write_csv(folder / f"{surrogate}-coarse-500.csv", coarse)
        # The medium-trained fits are 0.002 from phi_ext, where the medium grid is 0.004 off.
        medium = predictions(rows, {})
        for found, ext in zip(medium, TEST_EXT, strict=False):
            if ext is not None:
                found["Cl"] = ext + 0.002
        write_csv(folder / f"{surrogate}-medium-500.csv", medium)
        for size in (64, 128, 256):
            off = {name: k * u for name, k, u in zip(TESTS, CURVE_ERRORS, TEST_U, strict=True)}
            curve = predictions(rows, off)
            for found in curve[:5]:  # drag off by its U (0.001) on each test case
                found["Cd"] += 0.001
            write_csv(folder / f"{surrogate}-fine-{size:03d}.csv", curve)

    # Each gate's d_95 flags thick-001 (d 1.18) and 230xx-001 (1.157, with the inputs scaled by
    # the training cases; 1.008 by every case), and no test case (0.93 at most). S1's sigma_95 is
    # under each of its spreads (0.001).
    def gate(sigma: float) -> dict[str, Any]:
        return {"gate": {"sigma_95": sigma, "d_95": 1.1}}

    gates = {
        "S0": {"Cl": gate(0.01), "Cd": gate(0.0015)},
        "S1": {"Cl": gate(0.0005), "Cd": {"gate": None}},
    }
    (here / "gate.json").write_text(json.dumps(gates))
    (here / "gate-S2.json").write_text(json.dumps({"S2": {"Cl": gate(0.01), "Cd": {"gate": None}}}))
    (here / "fits.json").write_text(
        json.dumps({"cost": {"S0_cpu_seconds": 3600.0, "S1_cpu_seconds": 7200.0}})
    )
    (here / "fits-S2.json").write_text(
        json.dumps({"cost": {"S2_cpu_seconds": 1800.0, "S2_gpu_seconds": 7200.0}})
    )
    theta = [math.log(v) for v in (4.0, 1.0, 2.0, 3.0, 4.0, 5.0, 1e-10)]
    kernels = {q: {"kernel": f"{q} kernel", "theta": theta} for q in ("Cl", "Cd", "Cm")}
    (here / "fits").mkdir()
    (here / "fits" / "s0-fine-500.json").write_text(json.dumps(kernels))
    timing = {
        "S0": {"cpu_seconds_per_prediction": 36.0},
        "S1": {"cpu_seconds_per_prediction": 0.0, "gpu_seconds_per_prediction": 0.001},
        "S2": {"cpu_seconds_per_prediction": 180.0, "gpu_seconds_per_prediction": 0.01},
    }
    (here / "timing.json").write_text(json.dumps(timing))
    (here / "search").mkdir()
    records: dict[str, dict[str, Any]] = {}
    for name, endings, cl, design in RUNS:
        records[name] = record(name, endings, cl, design)
        (here / "search" / f"{name}.json").write_text(json.dumps(records[name]))
    read = read_csv(root / "studies" / "dataset" / "manifest.csv")
    scale = scalar.Scaling.of(scalar.inputs([row for row in read if row["set"] == "train"]))
    candidates = search.write_candidates(here / "search", records, scale)
    # S0's and S1's predictions of every candidate in one batch: S1 predicts a lift of 0.9 for
    # each, and S0 1.5 for S0-plain-0, whose search's own value is 1.0.
    s0_batch = [{"name": c["name"], "Cl": c["Cl"], "Cd": c["Cd"]} for c in candidates]
    s0_batch[0]["Cl"] = "1.5"
    write_csv(folder / "S0-fine-500-candidates.csv", s0_batch)
    s1_batch = [{"name": c["name"], "Cl": 0.9, "Cd": 0.01} for c in candidates]
    write_csv(folder / "S1-fine-500-candidates.csv", s1_batch)

    # S0-plain-0's solve verified L/D 97.04, its lift's U_num 0.002 with a change over the last
    # third of 0.75 of it, and its drag with no U; S0-gated-0's failed; S2-plain-0's verified
    # L/D 110, flagged.
    def design_of(key: str) -> dict[str, Any]:
        return DESIGNS[key] | {"reynolds": search.REYNOLDS}

    solved = blank("train-001") | {"name": "S0-plain-0", "set": "candidate"} | design_of("a")
    solved |= {"Cl_fine": 0.9704, "Cd_fine": 0.01, "Cl_u_num": 0.002, "Cl_fine_tail_ratio": 0.75}
    solved |= {"Cd_u_num": "", "Cd_fine_tail_ratio": ""}
    failed = blank("train-001") | {"name": "S0-gated-0", "set": "candidate"} | design_of("b")
    failed |= {"Cl_fine": "", "Cd_fine": "", "flagged": ""}
    flagged = blank("train-001") | {"name": "S2-plain-0", "set": "candidate", "flagged": True}
    flagged |= design_of("c")
    flagged |= {"Cl_fine": 1.1, "Cd_fine": 0.01}
    write_csv(here / "rerun" / "manifest.csv", [solved, failed, flagged])


@pytest.fixture(scope="module")
def results(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("repo")
    build(root)
    found = script().numbers(root)
    json.dumps(found, allow_nan=False)  # every number is finite or None
    return found


def test_question_1_takes_the_fine_trained_fit_on_each_set_over_all_and_unflagged_cases(
    results: dict[str, Any],
):
    lift = results["question1"]["S0"]["Cl"]
    assert lift["test"]["all"]["ratio_median"]["value"] == pytest.approx(1.5)
    assert lift["test"]["all"]["answer"] == "bigger"
    # The unflagged test cases are the first, third and fourth: |E|/U 0.5, 1.5 and 0.25.
    assert lift["test"]["unflagged"]["ratio_median"]["value"] == pytest.approx(0.5)
    assert lift["test"]["unflagged"]["answer"] == "not bigger"
    assert lift["thick"]["all"]["cases"] == 2 and lift["230xx"]["all"]["cases"] == 1
    assert results["question1"]["S2"]["Cl"]["test"]["all"]["answer"] == "bigger"
    # Drag, with its own U: |E|/U 0.5, 0.1, 0, 0.2 and 0.1; the first exceeds 2% of its drag.
    drag = results["question1"]["S0"]["Cd"]["test"]["all"]
    assert drag["ratio_median"]["value"] == pytest.approx(0.1)
    assert drag["within_tolerance"]["count"] == 4
    # Drag's own phi_ext, 0.0002 below phi1: only the fourth prediction (0.0002 low) is closer.
    assert (drag["closer_than_fine"]["count"], drag["closer_than_fine"]["cases"]) == (1, 5)


def test_question_2_takes_the_coarse_and_medium_fits_and_answers_on_the_test_set_only(
    results: dict[str, Any],
):
    coarse = results["question2"]["S0"]["Cl"]["coarse"]
    test = coarse["test"]["all"]
    assert (test["cases"], test["left_out"]) == (4, 1)
    # |e_S| is 0.001, 0.001, 0.002 and 0 against the coarse grid's 0.01.
    assert test["mean_abs_difference"]["value"] == pytest.approx(0.001 - 0.01)
    assert test["answer"] == "beats the coarse CFD"
    assert coarse["test"]["unflagged"]["cases"] == 3
    assert coarse["thick"]["all"]["answer"] is None
    medium = results["question2"]["S0"]["Cl"]["medium"]["test"]["all"]
    assert (medium["answer"], medium["hypothesis"]) == (None, None)
    # The medium-trained fit against the medium grid: |e_S| is 0.002 against 0.004.
    assert medium["mean_abs_difference"]["value"] == pytest.approx(-0.002)
    # Drag, from its own phi_ext on all five test cases: |e_S| 0.0001, 0.0002, 0.0003, 0 and
    # 0.0001 (a mean of 0.00014) against the coarse grid's 0.001.
    drag = results["question2"]["S0"]["Cd"]["coarse"]["test"]["all"]
    assert (drag["cases"], drag["left_out"]) == (5, 0)
    assert drag["mean_abs_difference"]["value"] == pytest.approx(0.00014 - 0.001)
    assert results["question2"]["S1"]["Cd"]["coarse"]["test"]["all"]["cases"] == 5


def test_question_3_scores_each_fit_s_own_gate_and_s2_s_oodguard_beside_it(
    results: dict[str, Any],
):
    lift = results["question3"]["S0"]["Cl"]["test"]
    # The fifth case fails and its spread is under the gate's 0.01; of the other four, the first
    # and third are flagged.
    assert (lift["all"]["failing"], lift["all"]["gate"]["catch"]["count"]) == (1, 0)
    assert lift["all"]["gate"]["false_alarm"]["count"] == 2
    assert lift["unflagged"]["gate"]["catch"] is None  # the failure is a flagged case
    # Drag's own gate and spreads: the first case fails (its spread 0.0001 under the gate's
    # 0.0015); of the other four, the second and fourth are flagged (0.002 and 0.003).
    drag = results["question3"]["S0"]["Cd"]["test"]["all"]
    assert drag["failing"] == 1
    assert (drag["gate"]["catch"]["count"], drag["gate"]["catch"]["cases"]) == (0, 1)
    assert (drag["gate"]["false_alarm"]["count"], drag["gate"]["false_alarm"]["cases"]) == (2, 4)
    # S1's own gate: its sigma_95 under every spread of its, it flags each test case; none fails.
    s1 = results["question3"]["S1"]["Cl"]["test"]["all"]
    assert (s1["failing"], s1["gate"]["catch"]) == (0, None)
    assert (s1["gate"]["false_alarm"]["count"], s1["gate"]["false_alarm"]["cases"]) == (5, 5)
    # The distance flags 230xx-001 (d 1.157, over d_95 1.1), which does not fail.
    other = results["question3"]["S0"]["Cl"]["230xx"]["all"]["gate"]["false_alarm"]
    assert (other["count"], other["cases"]) == (1, 1)
    assert lift["all"]["extra"] == {}  # OODGuard is S2's alone
    # The distance flags the first thick case, which does not fail.
    thick = results["question3"]["S0"]["Cl"]["thick"]["all"]["gate"]
    assert (thick["catch"], thick["false_alarm"]["count"], thick["false_alarm"]["cases"]) == (
        None,
        1,
        2,
    )
    # S2's guard flags the fifth case, which fails, and the first, which does not.
    guard = results["question3"]["S2"]["Cl"]["test"]["all"]["extra"]["OODGuard"]
    assert (guard["catch"]["count"], guard["catch"]["cases"]) == (1, 1)
    assert (guard["false_alarm"]["count"], guard["false_alarm"]["cases"]) == (1, 4)


def test_question_4_judges_each_candidate_against_its_own_prediction(results: dict[str, Any]):
    candidates = {found["name"]: found for found in results["question4"]["candidates"]}
    order = ["S0-plain-0", "S0-plain-1", "S0-gated-0", "S0-gated-1", "S2-plain-0"]
    assert list(candidates) == order
    solves = ["S0-plain-0", "S0-plain-0", "S0-gated-0", "S0-plain-0", "S2-plain-0"]
    assert [found["solve"] for found in candidates.values()] == solves
    first = candidates["S0-plain-0"]
    assert first["survives"] is True  # 97.04 within 97.02 to 103.02
    # Judged on its search's own values, with S0's batch prediction beside them.
    assert (first["predicted"]["Cl"], first["predictions"]["S0"]["Cl"]) == (1.0, 1.5)
    # The U of its verified lift, 0.002 x sqrt(1 + 0.75^2); its drag has none.
    assert first["verified"]["Cl_U"] == pytest.approx(0.0025)
    assert first["verified"]["Cd_U"] is None
    assert candidates["S0-plain-1"]["survives"] is False  # its own band starts at 98.0
    assert candidates["S0-plain-1"]["verified"]["Cl"] == pytest.approx(0.9704)
    assert candidates["S0-gated-1"]["survives"] is True  # 95.06 to 100.98
    assert candidates["S0-gated-0"]["verified"] is None  # its solve failed: not verified
    assert candidates["S2-plain-0"]["survives"] is False  # 110 below 116.62
    assert candidates["S2-plain-0"]["verified"]["flagged"] is True
    # Every fine-trained surrogate's prediction of every candidate, beside it.
    assert candidates["S0-gated-0"]["predictions"]["S1"]["L/D"] == pytest.approx(90.0)
    assert candidates["S0-gated-0"]["predictions"]["S0"]["Cl"] == pytest.approx(0.8)
    assert "S2" not in candidates["S0-gated-0"]["predictions"]
    assert results["missing"]["S2-fine-500-candidates"]
    assert results["question4"]["comparison"]["name"] == "train-002"


def test_question_4_counts_each_search_s_runs_candidates_and_the_solves_run_for_them(
    results: dict[str, Any],
):
    plain = results["question4"]["searches"]["S0"]["plain"]
    assert plain["runs"]["2"] == {"attempts": ["with a result"], "candidate": False}
    assert plain["all"] == {"candidates": 2, "solves": 1, "survive": 1, "not_verified": 0}
    assert plain["unflagged"] == {"candidates": 2, "solves": 1, "survive": 1}
    gated = results["question4"]["searches"]["S0"]["gated"]
    assert gated["runs"]["2"]["attempts"] == ["without a result", "without a result"]
    # S0-gated-1 takes S0-plain-0's solve, which the plain search ran: the gated search ran one.
    assert gated["all"] == {"candidates": 2, "solves": 1, "survive": 1, "not_verified": 1}
    assert gated["unflagged"] == {"candidates": 1, "solves": 0, "survive": 1}
    # The unflagged numbers take each candidate's own re-run's flag: S2's was flagged.
    s2 = results["question4"]["searches"]["S2"]
    assert s2["plain"]["all"] == {"candidates": 1, "solves": 1, "survive": 0, "not_verified": 0}
    assert s2["plain"]["unflagged"] == {"candidates": 0, "solves": 0, "survive": 0}
    # A search that gave no candidate is counted too.
    assert s2["gated"]["all"] == {"candidates": 0, "solves": 0, "survive": 0, "not_verified": 0}
    assert not results["missing"].keys() & {name for name, *_ in RUNS}  # every run is there


def test_question_4_names_each_run_not_there_and_gives_its_search_no_count(tmp_path: Path):
    build(tmp_path)
    here = tmp_path / "studies" / "surrogates"
    (here / "search" / "S0-gated-2.json").unlink()
    for seed in (0, 1, 2):
        (here / "search" / f"S2-gated-{seed}.json").unlink()
    found = script().numbers(tmp_path)
    assert found["missing"]["S0-gated-2"] == "search/S0-gated-2.json"
    assert {f"S2-gated-{seed}" for seed in (0, 1, 2)} <= found["missing"].keys()
    gated = found["question4"]["searches"]["S0"]["gated"]
    assert gated["runs"]["2"] is None and gated["runs"]["1"] is not None
    assert (gated["all"], gated["unflagged"]) == (None, None)
    assert found["question4"]["searches"]["S2"]["gated"]["runs"] == {
        "0": None,
        "1": None,
        "2": None,
    }
    assert len(found["question4"]["candidates"]) == 5  # each candidate is still judged
    # A surrogate whose gate has neither lift nor drag has no gated search: none is missing.
    (here / "gate-S2.json").write_text(
        json.dumps({"S2": {"Cl": {"gate": None}, "Cd": {"gate": None}}})
    )
    found = script().numbers(tmp_path)
    assert not any(name.startswith("S2-gated") for name in found["missing"])
    assert "gated" not in found["question4"]["searches"]["S2"]
    # With no run there at all, question 4 has no numbers, and its searches are missing.
    for path in (here / "search").glob("*.json"):
        path.unlink()
    found = script().numbers(tmp_path)
    assert found["question4"] is None
    assert found["missing"]["question 4's searches"] == "search/"
    assert not found["missing"].keys() & {name for name, *_ in RUNS}


def test_question_4_reports_a_candidate_a_surrogate_could_not_predict_as_not_predicted(
    tmp_path: Path,
):
    build(tmp_path)
    folder = tmp_path / "studies" / "surrogates" / "predictions"
    candidates = read_csv(tmp_path / "studies" / "surrogates" / "search" / "candidates.csv")
    # S2 could not predict S0-gated-0 (its grid could not be built): both values empty.
    s2 = [{"name": c["name"], "Cl": "1.0", "Cd": "0.0125"} for c in candidates]
    s2[2] |= {"Cl": "", "Cd": ""}
    write_csv(folder / "S2-fine-500-candidates.csv", s2)
    found = {c["name"]: c for c in script().numbers(tmp_path)["question4"]["candidates"]}
    assert [c["name"] for c in candidates][2] == "S0-gated-0"
    assert found["S0-gated-0"]["predictions"]["S2"] is None
    assert found["S0-plain-0"]["predictions"]["S2"] == {"Cl": 1.0, "Cd": 0.0125, "L/D": 80.0}
    # One of the two empty is no rule's.
    for kept in ("Cl", "Cd"):
        s2[2] = {"name": "S0-gated-0", "Cl": "", "Cd": ""} | {kept: "1.0"}
        write_csv(folder / "S2-fine-500-candidates.csv", s2)
        with pytest.raises(ValueError, match="S0-gated-0 C[ld]: '' is not a number"):
            script().numbers(tmp_path)


def test_question_4_refuses_a_run_searched_with_another_gate_than_its_gate_file_s(tmp_path: Path):
    build(tmp_path)
    folder = tmp_path / "studies" / "surrogates" / "search"
    for name, gate in (
        ("S0-plain-0", GATED["S0"]),  # a plain run with a gate
        ("S0-gated-0", None),  # a gated run without one
        (  # its thresholds swapped
            "S0-gated-1",
            {"Cl": {"sigma": 1.1, "distance": 0.01}, "Cd": {"sigma": 1.1, "distance": 0.0015}},
        ),
        ("S2-gated-2", {"Cl": None, "Cd": GATED["S2"]["Cl"]}),  # drag gated on lift's thresholds
        ("S2-gated-1", GATED["S0"]),  # another surrogate's gate
    ):
        path = folder / f"{name}.json"
        held = path.read_text()
        path.write_text(json.dumps(json.loads(held) | {"gate": gate}))
        with pytest.raises(ValueError, match=f"search/{name}.json: searched with another gate"):
            script().numbers(tmp_path)
        path.write_text(held)
    script().numbers(tmp_path)


def test_question_4_refuses_a_gated_run_whose_gate_file_is_not_there_to_check_it_by(
    tmp_path: Path,
):
    build(tmp_path)
    here = tmp_path / "studies" / "surrogates"
    # S0's gated runs gave candidates and S2's none: each refused by its gate file's name, not
    # left out of the runs while its candidates stay in candidates.csv.
    for surrogate, name in (("S0", "gate.json"), ("S2", "gate-S2.json")):
        path = here / name
        held = path.read_text()
        path.unlink()
        with pytest.raises(
            ValueError,
            match=f"search/{surrogate}-gated-0.json: a gated run, and {name} is not there to check",
        ):
            script().numbers(tmp_path)
        path.write_text(held)
    script().numbers(tmp_path)


def test_question_4_refuses_candidates_that_are_not_the_runs_and_a_solve_with_two_rows(
    tmp_path: Path,
):
    build(tmp_path)
    here = tmp_path / "studies" / "surrogates"
    path = here / "search" / "candidates.csv"
    rows = read_csv(path)
    for changed in (
        [rows[0] | {"Cl": "1.5"}, *rows[1:]],  # a value that is not its run's
        [rows[0], rows[1] | {"solve": rows[1]["name"]}, *rows[2:]],  # a solve of its own
        [rows[1], rows[0], *rows[2:]],  # not in the order they are solved
        rows[1:],  # a candidate left out
    ):
        write_csv(path, changed)
        with pytest.raises(ValueError, match="not the runs' candidates"):
            script().numbers(tmp_path)
    write_csv(path, rows)
    reruns = here / "rerun" / "manifest.csv"
    solved = read_csv(reruns)
    write_csv(reruns, [*solved, solved[0] | {"Cl_fine": "0.5"}])
    with pytest.raises(ValueError, match="two rows for S0-plain-0"):
        script().numbers(tmp_path)


@pytest.mark.parametrize(
    ("file", "surrogate", "key", "value", "refused"),
    [
        ("timing.json", "S1", "gpu_seconds_per_prediction", None, "gpu_seconds_per_prediction"),
        ("timing.json", "S0", "cpu_seconds_per_prediction", -36.0, "cpu_seconds_per_prediction"),
        ("fits.json", "cost", "S1_cpu_seconds", "7200", "S1_cpu_seconds"),
        ("fits-S2.json", "cost", "S2_gpu_seconds", float("inf"), "S2_gpu_seconds"),
    ],
)
def test_a_time_that_is_not_there_or_not_a_number_at_least_zero_is_refused(
    tmp_path: Path, file: str, surrogate: str, key: str, value: object, refused: str
):
    build(tmp_path)
    path = tmp_path / "studies" / "surrogates" / file
    found = json.loads(path.read_text())
    if value is None:
        found[surrogate].pop(key)
    else:
        found[surrogate][key] = value
    path.write_text(json.dumps(found))
    with pytest.raises(ValueError, match=refused):
        script().numbers(tmp_path)


def test_question_4_without_its_re_runs_judges_no_candidate(tmp_path: Path):
    build(tmp_path)
    (tmp_path / "studies" / "surrogates" / "rerun" / "manifest.csv").unlink()
    found = script().numbers(tmp_path)
    assert found["missing"]["question 4's re-runs"] == "rerun/manifest.csv"
    assert all(c["survives"] is None for c in found["question4"]["candidates"])
    plain = found["question4"]["searches"]["S0"]["plain"]
    assert (plain["all"], plain["unflagged"]) == ({"candidates": 2, "solves": 1}, None)


def test_the_numbers_without_an_answer(results: dict[str, Any]):
    also = results["also"]
    spearman = also["spearman"]["S0"]["Cl"]["test"]["all"]
    assert (spearman["value"], spearman["cases"]) == (pytest.approx(1.0), 5)
    # Drag's predictions rank as its values do; lift's would not (0.3).
    assert also["spearman"]["S0"]["Cd"]["test"]["all"]["value"] == pytest.approx(1.0)
    assert also["coverage"]["S0"]["Cl"]["test"]["all"]["count"] == 2
    # Drag's own spreads: the first error (0.0005) is beyond 1.96 x 0.0001.
    assert also["coverage"]["S0"]["Cd"]["test"]["all"]["count"] == 4
    # S1's member 2 is 0.002 off: |E|/U 0.5, 1, 0.5, 0.25 and 1; in drag, 0.0004 off, 0.4 each.
    assert also["members"]["S1"]["Cl"]["test"]["all"][2]["value"] == pytest.approx(0.5)
    assert also["members"]["S1"]["Cd"]["test"]["all"][2]["value"] == pytest.approx(0.4)
    # S2's members are its prediction: |E|/U 0.5, 2, 1.5, 0.25 and 10.
    assert also["members"]["S2"]["Cl"]["test"]["all"][0]["value"] == pytest.approx(1.5)
    # On the thick set, one case's lift has no U: it is left out of each member's median.
    member = also["members"]["S1"]["Cl"]["thick"]["all"][0]
    assert (member["cases"], member["left_out"]) == (1, 1)
    curve = also["learning_curve"]["S0"]["Cl"]
    assert curve["64"]["all"]["value"] == pytest.approx(3.0)
    assert curve["64"]["unflagged"]["value"] == pytest.approx(2.0)
    assert curve["500"]["all"]["value"] == pytest.approx(1.5)
    assert also["learning_curve"]["S0"]["Cd"]["64"]["all"]["value"] == pytest.approx(1.0)
    assert also["learning_curve"]["S1"]["Cl"]["64"]["all"]["value"] == pytest.approx(3.0)
    moment = also["moment"]["S0"]["test"]["all"]
    assert moment["error"]["value"] == pytest.approx(0.003)
    assert moment["ratio"]["value"] == pytest.approx(3.0)
    # On the thick set, 0.002 and 0.006 off; the second case is flagged.
    thick = also["moment"]["S0"]["thick"]
    assert thick["all"]["error"]["value"] == pytest.approx(0.004)
    assert thick["unflagged"]["error"]["value"] == pytest.approx(0.002)
    # S2's error in u: 0.03 over the test cases, 0.04 over the unflagged ones (0.05, 0.04, 0.03).
    assert also["fields"]["box_u"]["all"]["value"] == pytest.approx(0.03)
    assert also["fields"]["box_u"]["unflagged"]["value"] == pytest.approx(0.04)
    assert also["fields"]["surface_tau_y"]["all"]["cases"] == 5
    assert also["length_scales"]["Cl"]["length_scales"] == pytest.approx([1.0, 2.0, 3.0, 4.0, 5.0])


def test_the_cost_and_break_even_of_each_surrogate_from_its_cpu_times(results: dict[str, Any]):
    cost = results["also"]["cost"]
    # 17 cases of 1 core-hour, and S0's hour of fitting, over 0.5 - 0.01 core-hours a case.
    assert cost["S0"]["break_even"] == pytest.approx(18.0 / 0.49)
    assert cost["S1"]["prediction_gpu_seconds"] == pytest.approx(0.001)
    # S2: 17 core-hours and half an hour of CPU over 0.5 - 0.05; its 2 GPU hours beside.
    assert cost["S2"]["break_even"] == pytest.approx(17.5 / 0.45)
    assert cost["S2"]["training_gpu_hours"] == pytest.approx(2.0)
    assert cost["S2"]["prediction_gpu_seconds"] == pytest.approx(0.01)
    assert "prediction_gpu_seconds" not in cost["S0"]


def edit(path: Path, name: str, key: str, value: str | None) -> None:
    """Set one cell of a CSV file (``name``'s row), or drop a column (``name`` empty)."""
    rows = read_csv(path)
    for row in rows:
        if not name:
            row.pop(key)
        elif row["name"] == name:
            row[key] = value or ""
    write_csv(path, rows)


@pytest.mark.parametrize(
    ("file", "name", "key", "value", "refused"),
    [
        ("dataset/manifest.csv", "test-002", "Cl_u_num", "inf", "not finite"),
        ("dataset/manifest.csv", "thick-001", "Cl_phi_ext", "nan", "not finite"),
        ("dataset/manifest.csv", "test-003", "Cd_fine", "", "not a number"),
        ("dataset/manifest.csv", "test-004", "flagged", "", "True or False"),
        ("surrogates/predictions/S0-fine-500.csv", "test-001", "Cl", "nan", "not finite"),
        ("surrogates/predictions/S2-fine-500.csv", "test-001", "ood_flag", "yes", "True or False"),
        ("surrogates/predictions/S2-fine-500.csv", "", "ood_score", None, "no column"),
        ("surrogates/predictions/S1-coarse-500.csv", "", "Cd_member_4", None, "no column"),
        ("surrogates/predictions/S2-fine-500-fields.csv", "test-002", "box_p", "", "not a number"),
        ("surrogates/rerun/manifest.csv", "S0-gated-0", "name", "S0-gated-9", "no row"),
        ("surrogates/search/candidates.csv", "S0-gated-1", "name", "S0-gated-2", "not the runs'"),
        # A number not in decimal, a U_num, drag or re-run drag not above zero, and a spread,
        # ratio, time or field error below zero.
        ("dataset/manifest.csv", "test-003", "Cl_fine", "1_0", "decimal"),
        ("dataset/manifest.csv", "test-003", "Cl_fine", " 0.7", "decimal"),
        ("dataset/manifest.csv", "test-002", "Cl_u_num", "-0.002", "above 0"),
        ("dataset/manifest.csv", "test-002", "Cd_u_num", "0", "above 0"),
        ("dataset/manifest.csv", "test-004", "Cd_coarse", "-0.01", "above 0"),
        ("dataset/manifest.csv", "test-001", "Cl_fine_tail_ratio", "-0.5", "at least 0"),
        ("dataset/manifest-caps.csv", "test-001", "core_seconds", "-1800", "at least 0"),
        ("surrogates/predictions/S0-fine-500.csv", "test-001", "Cd_sigma", "-0.001", "at least 0"),
        ("surrogates/predictions/S2-fine-500-fields.csv", "test-002", "box_u", "-0.1", "least 0"),
        ("surrogates/rerun/manifest.csv", "S0-plain-0", "Cd_fine", "0.0", "above 0"),
        ("dataset/manifest.csv", "test-002", "Cm_u_num", "0", "above 0"),
        ("dataset/manifest.csv", "train-003", "Cd_fine", "0", "above 0"),
        ("dataset/manifest.csv", "test-001", "Cl_fine_u_it_ratio", "-0.5", "at least 0"),
        # The inputs read as every number is, and each file's columns named.
        ("dataset/manifest.csv", "test-002", "alpha_deg", "1_0", "decimal"),
        ("dataset/manifest.csv", "train-002", "reynolds", " 3e6", "decimal"),
        ("dataset/manifest.csv", "test-004", "reynolds", "-3e6", "reynolds: '-3e6' is not above 0"),
        ("dataset/manifest.csv", "test-003", "t", "", "test-003 t: '' is not a number"),
        ("dataset/manifest.csv", "", "Cm_u_num", None, "manifest.csv: no column Cm_u_num"),
        ("dataset/manifest-caps.csv", "", "core_seconds", None, "no column core_seconds"),
        ("surrogates/rerun/manifest.csv", "", "Cl_u_num", None, "no column Cl_u_num"),
        # A re-run of another design than its candidate's, solved or not.
        (
            "surrogates/rerun/manifest.csv",
            "S0-plain-0",
            "alpha_deg",
            "2.0",
            "S0-plain-0's alpha_deg",
        ),
        ("surrogates/rerun/manifest.csv", "S0-gated-0", "m", "0.04", "S0-gated-0's m is 0.04, not"),
        ("surrogates/rerun/manifest.csv", "S2-plain-0", "reynolds", "2e6", "S2-plain-0's reynolds"),
        ("surrogates/rerun/manifest.csv", "", "t", None, "no column t"),
        ("dataset/manifest.csv", "", "family", None, "no column family"),
    ],
)
def test_a_malformed_file_is_refused(
    tmp_path: Path, file: str, name: str, key: str, value: str | None, refused: str
):
    build(tmp_path)
    edit(tmp_path / "studies" / file, name, key, value)
    with pytest.raises(ValueError, match=refused):
        script().numbers(tmp_path)


def test_a_file_s_rows_out_of_order_and_a_run_s_record_under_another_name_are_refused(
    tmp_path: Path,
):
    build(tmp_path)
    here = tmp_path / "studies" / "surrogates"
    path = here / "predictions" / "S1-fine-500.csv"
    rows = read_csv(path)
    write_csv(path, [rows[1], rows[0], *rows[2:]])
    with pytest.raises(ValueError, match="S1-fine-500.csv: its rows are not its cases in order"):
        script().numbers(tmp_path)
    write_csv(path, rows)
    held = (here / "search" / "S0-plain-1.json").read_text()
    (here / "search" / "S0-plain-1.json").write_text(
        (here / "search" / "S0-plain-0.json").read_text()
    )
    with pytest.raises(ValueError, match="search/S0-plain-1.json: written for another run"):
        script().numbers(tmp_path)
    (here / "search" / "S0-plain-1.json").write_text(held)
    script().numbers(tmp_path)


def test_the_caps_must_be_the_manifest_s_cases_and_each_re_run_a_candidate_s_solve(
    tmp_path: Path,
):
    build(tmp_path)
    dataset = tmp_path / "studies" / "dataset"
    caps = read_csv(dataset / "manifest-caps.csv")
    write_csv(dataset / "manifest-caps.csv", caps[:5])
    with pytest.raises(ValueError, match="manifest-caps.csv: not the manifest's cases"):
        script().numbers(tmp_path)
    write_csv(dataset / "manifest-caps.csv", caps)
    reruns = tmp_path / "studies" / "surrogates" / "rerun" / "manifest.csv"
    solved = read_csv(reruns)
    # S0-plain-1 takes S0-plain-0's solve: a re-run under its name is no candidate's solve.
    write_csv(reruns, [*solved, solved[0] | {"name": "S0-plain-1"}])
    with pytest.raises(ValueError, match="rerun/manifest.csv: a row for S0-plain-1, which no"):
        script().numbers(tmp_path)


def test_a_record_of_a_search_that_is_not_run_is_refused(tmp_path: Path):
    build(tmp_path)
    here = tmp_path / "studies" / "surrogates"
    # gate-S2.json with no gate on lift or drag: S2 has no gated search, and its records are
    # not to be ignored.
    (here / "gate-S2.json").write_text(
        json.dumps({"S2": {"Cl": {"gate": None}, "Cd": {"gate": None}}})
    )
    with pytest.raises(ValueError, match="S2-gated-0.json: a run of a search prereg.md does not"):
        script().numbers(tmp_path)
    # Refused when it is the only record there too, not reported as the searches missing.
    for path in (here / "search").glob("*.json"):
        if path.name != "S2-gated-0.json":
            path.unlink()
    with pytest.raises(ValueError, match="S2-gated-0.json: a run of a search prereg.md does not"):
        script().numbers(tmp_path)


def test_a_case_s_camber_inputs_are_empty_exactly_when_its_family_has_none(tmp_path: Path):
    build(tmp_path)
    manifest_csv = tmp_path / "studies" / "dataset" / "manifest.csv"
    clean = manifest_csv.read_text()
    # A 4-digit case with neither m nor p: not the 230 mean line's peak.
    edit(manifest_csv, "test-002", "m", "")
    edit(manifest_csv, "test-002", "p", "")
    with pytest.raises(ValueError, match="test-002 m: '' is not a number"):
        script().numbers(tmp_path)
    # A 230xx case with camber inputs of its own.
    manifest_csv.write_text(clean)
    edit(manifest_csv, "230xx-001", "m", "0.07")
    edit(manifest_csv, "230xx-001", "p", "0.5")
    with pytest.raises(ValueError, match="230xx-001 m: '0.07', where a 230xx case has none"):
        script().numbers(tmp_path)
    # A family of neither kind.
    manifest_csv.write_text(clean)
    edit(manifest_csv, "test-001", "family", "5-digit")
    with pytest.raises(ValueError, match="test-001: family '5-digit'"):
        script().numbers(tmp_path)


def test_s2_s_oodguard_is_scored_by_its_score_and_flagged_by_its_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    build(tmp_path)
    module = script()
    seen: list[Any] = []
    question3 = module.judge.question3

    def spy(*args: Any) -> Any:
        if args[6] is not None:
            seen.append(args[6]["OODGuard"])
        return question3(*args)

    monkeypatch.setattr(module.judge, "question3", spy)
    module.numbers(tmp_path)
    s2 = read_csv(tmp_path / "studies" / "surrogates" / "predictions" / "S2-fine-500.csv")
    tests = [row for row in s2 if row["name"] in TESTS]
    score, flag = seen[0]  # S2's lift, on the test set, over all its cases
    assert list(score) == [float(row["ood_score"]) for row in tests]
    assert list(flag) == [row["ood_flag"] == "True" for row in tests]


def test_a_re_run_s_design_is_its_candidate_s_as_numbers_however_written(tmp_path: Path):
    build(tmp_path)
    expected = script().numbers(tmp_path)
    reruns = tmp_path / "studies" / "surrogates" / "rerun" / "manifest.csv"
    solved = read_csv(reruns)
    # The same numbers written otherwise: Re as 3e6, and the rest with 18 significant digits.
    respelled = [
        row
        | {key: f"{float(row[key]):.17e}" for key in ("m", "p", "t", "alpha_deg")}
        | {"reynolds": "3e6"}
        for row in solved
    ]
    assert all(
        new[key] != old[key]
        for new, old in zip(respelled, solved, strict=True)
        for key in ("m", "p", "t", "alpha_deg", "reynolds")
    )
    write_csv(reruns, respelled)
    assert script().numbers(tmp_path) == expected
