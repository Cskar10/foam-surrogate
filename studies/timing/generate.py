"""Five cases across the design space, on all three levels: is the iteration cap enough, and
what does a case cost? The dataset's stop rule and size come from here (README.md).

    uv run python studies/timing/generate.py setup       # cases and meshes under build/
    uv run python studies/timing/generate.py run         # in the pinned container, five at a time
    uv run python studies/timing/generate.py collect     # copies the committed subset here
    uv run python studies/timing/generate.py throughput  # several copies at once, throughput.json
    uv run python studies/timing/generate.py summary     # timings.json and README.md, no solver

``setup``, ``run`` and ``collect`` take case names to act on those cases only (``setup
6218-a8-re4``); without names they act on every case, and ``setup`` deletes the runs already
made. ``throughput`` and ``summary`` cover every case and take no names.

The cases span the planned in-distribution design space (camber 0 to 6%, its position 0.2 to
0.6, thickness 8 to 18%, angle of attack -4 to 10 degrees, Reynolds number 2 to 6 million) at
its corners and middle, the hard corners included: high camber with high angle, thin with high
angle.

``throughput`` measures how many cases the laptop finishes per hour with K solver runs at once:
K copies of one level (K = 4, 10, 16 and 20; 10 again straight after 20, to see whether the
laptop slowed as it warmed up; then 6, 8 and 12, and 12 again because it came out best), each
from the initial fields its real run had, for a few hundred iterations, with the solver's CPU
time read every tenth iteration. It needs the runs under ``build/``. ``summary`` reads only
committed files.

Times are OpenFOAM's ExecutionTime, the solver's CPU seconds. Each run has a core of its own, so
they are its wall-clock seconds too: the container's wall time is 1 to 6 seconds longer, the
start-up and the mesh check.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from foam_verify.report import build_report
from foam_verify.study import assess_study, load_study

from foam_surrogate import case, extract, polymesh, runner
from foam_surrogate.cgrid import LEVELS, GridFamily, generate
from foam_surrogate.geometry import Naca4

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
FAMILY = GridFamily()
ITERATIONS = {"coarse": 4000, "medium": 3000, "fine": 3000}


class Case(NamedTuple):
    """A section and its flow: camber, its position and thickness in chords; degrees; Re."""

    m: float
    p: float
    t: float
    alpha_deg: float
    reynolds: float


CASES = {
    "t08-am4-re2": Case(0.00, 0.4, 0.08, -4.0, 2.0e6),
    "2412-a4-re3": Case(0.02, 0.4, 0.12, 4.0, 3.0e6),
    "4412-a10-re6": Case(0.04, 0.4, 0.12, 10.0, 6.0e6),
    "6218-a8-re4": Case(0.06, 0.2, 0.18, 8.0, 4.0e6),
    "6610-a10-re2": Case(0.06, 0.6, 0.10, 10.0, 2.0e6),
}

#: Each force coefficient: its column in the history ``extract.force_coefficients`` returns,
#: and the column foam-verify reads from the forceCoeffs file.
QUANTITIES = {"Cd": (1, "Cd"), "Cl": (2, "Cl"), "Cm": (3, "CmPitch")}
#: The quantities the stop rule judges. No question of the project uses the pitching moment,
#: and its grid studies are often oscillatory: it is reported, not judged.
JUDGED = ("Cd", "Cl")
#: The stop rule (README.md). On every level, foam-verify's iterative uncertainty u_it (half
#: the range over the last tenth of the run) at most 1/100 of the fine level's U_num, its V&V 20
#: default; and the change over the last third of the run at most 1/10 of U_num, the one order
#: Celik et al. (2008, Appendix A) ask for. The second catches a slow creep the first misses.
TAIL = 1.0 / 3.0
U_IT_LIMIT = 1.0 / 100.0
TAIL_LIMIT = 1.0 / 10.0

#: The throughput test: copies at once, in order, and iterations per copy of each level.
BENCH_COPIES = (4, 10, 16, 20, 10, 6, 8, 12, 12)
BENCH_ITERATIONS = {"fine": 250, "medium": 300, "coarse": 500}
BENCH_ROOT = BUILD / "throughput"
#: Iterations at the start of each copy left out of its rate (start-up: mesh, wall distance).
BENCH_SKIP = 30

#: The dataset's budget (the plan's Compute budget): laptop wall-clock hours, raised from the
#: plan's 60 so the target fits; solver runs at once (README.md says why for both); a margin for
#: run-ons, reruns, set-up and the laptop's other use; the target; and the size under which Re is
#: fixed at 3 million. The floor counts every case, as the plan's N does.
HOURS = 74.0
CONCURRENCY = 12
MARGIN = 1.10
TARGET = {"train": 500, "validation": 50, "test": 150, "ood": 90}
FLOOR = 400
#: The cases whose runs give the cost of a case, and about how many solver runs were active while
#: they ran: together on 10 November beside the NACA 0012 runs, for their full length.
#: (6218-a8-re4 was rerun alone on 11 November.)
COSTED = ("t08-am4-re2", "2412-a4-re3", "4412-a10-re6", "6610-a10-re2")
COSTED_AT = 10

#: README.md carries the text of timings.md between these two lines.
BEGIN, END = "<!-- timings.md: begin -->", "<!-- timings.md: end -->"

Json = dict[str, Any]

STUDY_TOML = """\
# Timing case {name}: camber {m:g}% at {p:g} chords, thickness {t:g}%, {alpha:g} degrees,
# Re = {reynolds:g} million. See README.md.
name = "timing-{name}"
dim = 2                        # one cell thick, empty front and back
formal_order = 2
refined = "mesh"               # every cell, near-wall rows included
grid_sequence = "structured"   # the three levels sample one continuous grid
{levels}{qois}"""


def setup(names: list[str]) -> None:
    for name in names:
        spec = CASES[name]
        for level, multiplier in LEVELS.items():
            target = BUILD / name / level
            if target.exists():
                shutil.rmtree(target)
            grid = generate(Naca4(spec.m, spec.p, spec.t), FAMILY, multiplier)
            polymesh.write(polymesh.build(grid), target)
            flow = case.Flow(spec.reynolds, spec.alpha_deg, iterations=ITERATIONS[level])
            case.write(target, flow)
        print(f"{name}: written")


def run(names: list[str]) -> None:
    chains: list[list[runner.Job]] = []
    for name in names:
        chain: list[runner.Job] = []
        previous: str | None = None
        for level in LEVELS:
            chain.append(runner.Job(f"{name}/{level}", start_from=previous))
            previous = f"{name}/{level}"
        chains.append(chain)
    engine = os.environ.get("ENGINE", "podman")
    for record in runner.run_chains(BUILD, chains, workers=len(chains), engine=engine):
        print(f"{record['case']}: {record['iterations']} iterations, {record['solver_seconds']} s")


def study_toml(name: str) -> str:
    """foam-verify's description of one case's grid study."""
    spec = CASES[name]
    levels = "".join(
        f'\n[[levels]]\nname = "{level}"\npath = "{level}"\n' for level in reversed(LEVELS)
    )
    qois = "".join(
        f'\n[[qoi]]\nname = "{q}"\nfile = "postProcessing/forceCoeffs/*/coefficient.dat"\n'
        f'column = "{column}"\nreduction = "last"\n'
        for q, (_, column) in QUANTITIES.items()
    )
    return STUDY_TOML.format(
        name=name,
        m=round(100 * spec.m, 6),
        p=spec.p,
        t=round(100 * spec.t, 6),
        alpha=spec.alpha_deg,
        reynolds=spec.reynolds / 1e6,
        levels=levels,
        qois=qois,
    )


def collect(names: list[str]) -> None:
    for name in names:
        for level in LEVELS:
            runner.collect(BUILD / name / level, HERE / name / level)
        (HERE / name / "study.toml").write_text(study_toml(name))
    print(f"collected {len(names) * len(LEVELS)} runs into {HERE}")


def _copy_for_test(source: Path, target: Path, iterations: int) -> None:
    """A copy of a solved case's set-up and initial fields that stops after ``iterations``."""
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    for part in ("system", "constant", "0"):
        shutil.copytree(source / part, target / part)
    control = target / "system" / "controlDict"
    text = control.read_text()
    for key in ("endTime", "writeInterval"):
        text, found = re.subn(rf"^{key}\s+\d+;", f"{key:<16}{iterations};", text, flags=re.M)
        if found != 1:
            raise ValueError(f"{control}: {found} '{key}' entries, expected one")
    control.write_text(text)


def throughput() -> None:
    """Run the throughput test and write ``throughput.json`` (CPU seconds of each copy)."""
    engine = os.environ.get("ENGINE", "podman")
    names = sorted(CASES)  # copy k is of case k mod 5, in name order
    tests: list[Json] = []
    for repeat, copies in enumerate(BENCH_COPIES):
        for level, iterations in BENCH_ITERATIONS.items():
            root = BENCH_ROOT / f"{repeat}-{copies:02d}-{level}"
            sources: list[str] = []
            for k in range(copies):
                sources.append(names[k % len(names)])
                _copy_for_test(BUILD / sources[-1] / level, root / f"c{k:02d}", iterations)
            jobs = [[runner.Job(f"c{k:02d}")] for k in range(copies)]
            records = runner.run_chains(root, jobs, workers=copies, engine=engine)
            runs: list[Json] = []
            for k, record in enumerate(records):
                log = (root / record["case"] / "log.simpleFoam").read_text(errors="replace")
                seconds = runner.execution_times(log)
                kept = [i for i in range(len(seconds)) if (i + 1) % 10 == 0]
                if seconds and kept[-1:] != [len(seconds) - 1]:
                    kept.append(len(seconds) - 1)
                runs.append(
                    {
                        "source": sources[k],
                        "returncode": record["returncode"],
                        "started_unix": record["started_unix"],
                        "wall_seconds": record["wall_seconds"],
                        # [iteration, CPU seconds since the solver started], every tenth iteration
                        "clock": [[i + 1, seconds[i]] for i in kept],
                    }
                )
            tests.append(
                {
                    "repeat": repeat,
                    "copies": copies,
                    "level": level,
                    "iterations": iterations,
                    "runs": runs,
                }
            )
            shutil.rmtree(root)
            print(f"{copies} copies of {level}: {sum(r['returncode'] == 0 for r in runs)} ok")
    out = {
        "image": runner.IMAGE,
        "cpu": runner.cpu_model(),
        "cpu_count": os.cpu_count(),
        "tests": tests,
    }
    (HERE / "throughput.json").write_text(json.dumps(out, indent=1) + "\n")


def rate(clock: list[list[float]]) -> float:
    """Seconds per iteration from iteration ``BENCH_SKIP`` to the last, start-up left out."""
    start = next(pair for pair in clock if pair[0] >= BENCH_SKIP)
    end = clock[-1]
    return (end[1] - start[1]) / (end[0] - start[0])


def throughput_summary(raw: Json) -> list[Json]:
    """Seconds per iteration of each level at each number of copies, and what a case costs."""
    rows: dict[int, Json] = {}
    for test in raw["tests"]:
        if any(run["returncode"] != 0 for run in test["runs"]):
            raise ValueError(f"a copy failed in test {test['repeat']} ({test['level']})")
        rates = [rate(run["clock"]) for run in test["runs"]]
        row = rows.setdefault(test["repeat"], {"repeat": test["repeat"], "copies": test["copies"]})
        row[test["level"]] = {
            "seconds_per_iteration": float(np.mean(rates)),
            "slowest": max(rates),
            "fastest": min(rates),
        }
    out: list[Json] = []
    for row in rows.values():
        seconds = sum(ITERATIONS[lv] * row[lv]["seconds_per_iteration"] for lv in LEVELS)
        row["case_seconds"] = seconds
        row["cases_per_hour"] = row["copies"] * 3600.0 / seconds
        row["cases_in_budget"] = HOURS * row["cases_per_hour"]
        out.append(row)
    return out


def dataset_size(case_seconds: float, concurrency: int, hours: float = HOURS) -> Json:
    """The dataset's size and splits from a case's cost, the runs at once and the budget."""
    per_hour = concurrency * 3600.0 / case_seconds
    affordable = math.floor(hours * per_hour / MARGIN / 10) * 10
    target = sum(TARGET.values())
    if affordable >= target:
        splits = dict(TARGET)
    elif affordable >= FLOOR:
        # The sets the questions are scored on keep their size; the training set takes the cut.
        splits = TARGET | {"train": affordable - target + TARGET["train"]}
    else:
        # The plan's rule: Re fixed at 3 million (four inputs), 20 cases in each OOD set.
        splits = {"train": 0, "validation": TARGET["validation"], "test": TARGET["test"], "ood": 60}
        splits["train"] = affordable - sum(splits.values())
    if splits["train"] < 1:
        raise ValueError(
            f"{affordable} cases do not cover the validation, test and OOD sets: no training set"
        )
    return {
        "hours": hours,
        "concurrency": concurrency,
        "margin": MARGIN,
        "case_seconds": case_seconds,
        "cases_per_hour": per_hour,
        "affordable": affordable,
        "target": target,
        "cases": sum(splits.values()),
        "splits": splits,
        "reynolds_fixed": affordable < FLOOR,
        "hours_for_target": target * MARGIN / per_hour,
    }


def _runs_at_once(start: float, end: float, spans: list[tuple[float, float]]) -> float:
    """Solver runs active between start and end, on average (this run included)."""
    busy = sum(max(0.0, min(b, end) - max(a, start)) for a, b in spans)
    return busy / (end - start)


def committed_spans() -> list[tuple[float, float]]:
    """When each committed run (each segment of a resumed one) was solving."""
    spans: list[tuple[float, float]] = []
    for path in sorted(HERE.parent.glob("**/run.json")):
        if "build" in path.relative_to(HERE.parent).parts:
            continue
        record = json.loads(path.read_text())
        for segment in record.get("segments", [record]):
            start = segment["started_unix"]
            spans.append((start, start + segment["wall_seconds"]))
    return spans


def _rule(quantity: str, u_num: float | None, levels: Json) -> str:
    """The stop rule's verdict on one quantity of one case (README.md)."""
    if quantity not in JUDGED:
        return "not judged"
    if u_num is None:
        return "no U_num"  # a flag like a miss: the rule has nothing to measure against
    within = all(
        level["u_it_ratio"] is not None
        and level["u_it_ratio"] <= U_IT_LIMIT
        and level["tail_ratio"] <= TAIL_LIMIT
        for level in levels.values()
    )
    return "pass" if within else "miss"


def assess_case(name: str, spans: list[tuple[float, float]]) -> Json:
    """foam-verify's grid study of one case, the stop rule on each level, and its timings."""
    study = HERE / name
    definition = load_study(study)
    result = assess_study(definition)
    verdicts = {v.name: v for v in build_report(definition, result).qois}
    order = [level.name for level in result.levels]  # finest first, as foam-verify lists them
    out: Json = {"case": name, **CASES[name]._asdict(), "levels": {}, "qoi": {}}
    histories: dict[str, np.ndarray] = {}
    for level in reversed(result.levels):
        record = json.loads((study / level.path / "run.json").read_text())
        histories[level.name] = extract.force_coefficients(study / level.path)
        start = record["started_unix"]
        out["levels"][level.name] = {
            "cells": level.cells,
            "iterations": record["iterations"],
            "solver_seconds": record["solver_seconds"],
            "seconds_per_iteration": record["solver_seconds"] / record["iterations"],
            "runs_at_once": _runs_at_once(start, start + record["wall_seconds"], spans),
        }
    for qoi in result.qois:
        gci = qoi.gci
        rich = gci.richardson
        u_num = gci.uncertainty
        column = QUANTITIES[qoi.name][0]
        levels: Json = {}
        for level_name, iterative in zip(order, qoi.iterative, strict=True):
            history = histories[level_name]
            tail = round(TAIL * history.shape[0])
            change = float(history[-1, column] - history[-1 - tail, column])
            u_it = iterative.uncertainty
            levels[level_name] = {
                "u_it": u_it,
                "tail_change": change,
                "u_it_ratio": None if u_num is None or u_it is None else u_it / u_num,
                "tail_ratio": None if u_num is None else abs(change) / u_num,
            }
        out["qoi"][qoi.name] = {
            "values": dict(zip(order, qoi.values, strict=True)),
            "verdict": str(gci.verdict),
            "observed_order": None if rich is None else rich.p,
            "phi_ext": rich.phi_ext if rich is not None and gci.richardson_used else None,
            "u_num": u_num,
            "u_num_relative": None if u_num is None else u_num / abs(qoi.values[0]),
            "clean_pass": verdicts[qoi.name].clean_pass,
            "blocking": list(verdicts[qoi.name].blocking),
            "levels": {lv: levels[lv] for lv in LEVELS},
            "rule": _rule(qoi.name, u_num, levels),
        }
    return out


def evaluate() -> tuple[Json, str]:
    """Everything the README reports, from the committed runs and ``throughput.json``."""
    unknown = [name for name in COSTED if name not in CASES]
    if unknown:
        raise ValueError(f"COSTED names cases that do not exist: {', '.join(unknown)}")
    spans = committed_spans()
    cases = [assess_case(name, spans) for name in CASES]
    raw = json.loads((HERE / "throughput.json").read_text())
    bench = throughput_summary(raw)
    costed = [row for row in cases if row["case"] in COSTED]
    full = float(
        np.mean([sum(row["levels"][lv]["solver_seconds"] for lv in LEVELS) for row in costed])
    )

    def test_cost(copies: int) -> float:
        return float(np.mean([row["case_seconds"] for row in bench if row["copies"] == copies]))

    # The test's short runs cost more per iteration than full ones; its ratio between two numbers
    # of runs at once is taken to carry over to full runs (README.md).
    scale = test_cost(CONCURRENCY) / test_cost(COSTED_AT)
    rules = [qoi["rule"] for row in cases for qoi in row["qoi"].values()]
    rules = [verdict for verdict in rules if verdict != "not judged"]
    result: Json = {
        "image": runner.IMAGE,
        "cpu": raw["cpu"],
        "iterations": ITERATIONS,
        "rule": {
            "judged": list(JUDGED),
            "u_it_limit": U_IT_LIMIT,
            "tail": TAIL,
            "tail_limit": TAIL_LIMIT,
            "verdicts": {verdict: rules.count(verdict) for verdict in sorted(set(rules))},
        },
        "cases": cases,
        "throughput": bench,
        "cost": {"full_length": full, "full_length_at": COSTED_AT, "test_scale": scale},
        "dataset": dataset_size(full * scale, CONCURRENCY),
        # The same budget at the throughput test's own cost for CONCURRENCY runs at once: short
        # runs, so start-up weighs more in it than in a full run (README.md).
        "dataset_at_test_rate": dataset_size(test_cost(CONCURRENCY), CONCURRENCY),
    }
    return result, markdown(result)


def _num(value: float | None, spec: str) -> str:
    return "none" if value is None else format(value, spec)


def _per_level(qoi: Json, key: str) -> str:
    return " / ".join(_num(qoi["levels"][lv][key], ".3f") for lv in LEVELS)


def markdown(result: Json) -> str:
    rule = result["rule"]
    counts = ", ".join(f"{n} {verdict}" for verdict, n in rule["verdicts"].items())
    lines = [
        "# Timing study",
        "",
        "Written by `generate.py summary` from the committed runs and `throughput.json`.",
        "",
        "## The stop rule on the five cases",
        "",
        f"Caps: {', '.join(f'{lv} {n:,}' for lv, n in result['iterations'].items())} iterations. "
        "Ratios are coarse / medium / fine, as fractions of U_num. The rule: u_it at most "
        f"{rule['u_it_limit']:g} of U_num and the change over the last third at most "
        f"{rule['tail_limit']:g} of it, on every level, for {' and '.join(rule['judged'])}. "
        f"Verdicts on {' and '.join(rule['judged'])}: {counts}.",
        "",
        "| Case | Quantity | Fine | U_num | Order | Grid study | u_it / U | Last third / U "
        "| Rule |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in result["cases"]:
        for name, qoi in row["qoi"].items():
            u = "none" if qoi["u_num_relative"] is None else f"{100 * qoi['u_num_relative']:.2f}%"
            lines.append(
                f"| {row['case']} | {name} | {qoi['values']['fine']:.6g} | {u} | "
                f"{_num(qoi['observed_order'], '.2f')} | {qoi['verdict'].replace('_', ' ')} | "
                f"{_per_level(qoi, 'u_it_ratio')} | {_per_level(qoi, 'tail_ratio')} | "
                f"{qoi['rule']} |"
            )
    lines += [
        "",
        "## What the runs cost",
        "",
        "Core-seconds of each level at its cap (one core per run), and the number of solver runs "
        "that were active at the same time, from the committed run records.",
        "",
        "| Case | Coarse | Medium | Fine | Case | Runs at once |",
        "|---|---|---|---|---|---|",
    ]
    for row in result["cases"]:
        levels = row["levels"]
        once = [levels[lv]["runs_at_once"] for lv in LEVELS]
        total = sum(levels[lv]["solver_seconds"] for lv in LEVELS)
        lines.append(
            f"| {row['case']} | "
            + " | ".join(f"{levels[lv]['solver_seconds']:,.0f}" for lv in LEVELS)
            + f" | {total:,.0f} | {min(once):.1f}-{max(once):.1f} |"
        )
    lines += [
        "",
        "## Throughput",
        "",
        "Seconds per iteration with K copies of one level running at once (mean over the "
        "copies), what a case costs at the caps, and how many cases the laptop finishes per hour "
        f"and in {HOURS:g} hours. Test is the order the tests ran in.",
        "",
        f"| K | Test | Coarse | Medium | Fine | Seconds per case | Cases per hour | Cases in "
        f"{HOURS:g} h |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in sorted(result["throughput"], key=lambda r: (r["copies"], r["repeat"])):
        lines.append(
            f"| {row['copies']} | {row['repeat'] + 1} | "
            + " | ".join(f"{row[lv]['seconds_per_iteration']:.3f}" for lv in LEVELS)
            + f" | {row['case_seconds']:,.0f} | {row['cases_per_hour']:.2f} | "
            f"{row['cases_in_budget']:,.0f} |"
        )
    size = result["dataset"]
    test_rate = result["dataset_at_test_rate"]
    cost = result["cost"]
    splits = size["splits"]
    scaled = (
        ""
        if size["concurrency"] == cost["full_length_at"]
        else f" The throughput test puts a case {100 * (cost['test_scale'] - 1):+.1f}% dearer at "
        f"{size['concurrency']} at once than at {cost['full_length_at']}, so at "
        f"{size['concurrency']} it is taken to cost {size['case_seconds']:,.0f}."
    )
    lines += [
        "",
        "## Dataset size",
        "",
        f"A case costs {cost['full_length']:,.0f} core-seconds at its caps with about "
        f"{cost['full_length_at']} runs at once: the mean of the {len(COSTED)} cases run for "
        f"their full length on 10 November.{scaled} At {size['concurrency']} at once the laptop "
        f"finishes {size['cases_per_hour']:.2f} cases an hour. In {size['hours']:g} hours, less "
        f"a margin of {100 * (size['margin'] - 1):.0f}%: {size['affordable']} cases (rounded down "
        f"to tens), against a target of {size['target']}, which would need "
        f"{size['hours_for_target']:.0f} hours.",
        "",
        f"**N = {size['cases']}**: training {splits['train']}, validation "
        f"{splits['validation']}, test {splits['test']}, out of distribution {splits['ood']}"
        + (" (Re fixed at 3 million)." if size["reynolds_fixed"] else "."),
        "",
        f"At the throughput test's cost for {test_rate['concurrency']} at once "
        f"({test_rate['case_seconds']:,.0f} core-seconds a case, {test_rate['cases_per_hour']:.2f} "
        f"cases an hour), the same budget holds {test_rate['affordable']}.",
        "",
    ]
    return "\n".join(lines)


def readme_block(text: str) -> str:
    """``timings.md`` as a block of the README: without its title, headings one level down."""
    body = text.split("\n", 2)[2]
    return "\n".join("#" + line if line.startswith("## ") else line for line in body.split("\n"))


def with_block(readme: str, block: str) -> str:
    """The README with the text between its two markers replaced by ``block``."""
    if readme.count(BEGIN) != 1 or readme.count(END) != 1:
        raise ValueError("README.md needs each of the two timings.md markers once")
    head, rest = readme.split(BEGIN)
    return f"{head}{BEGIN}\n\n{block}\n{END}{rest.split(END)[1]}"


def summary() -> None:
    result, text = evaluate()
    (HERE / "timings.json").write_text(json.dumps(result, indent=2) + "\n")
    (HERE / "timings.md").write_text(text)
    readme = HERE / "README.md"
    readme.write_text(with_block(readme.read_text(), readme_block(text)))
    print(text)


if __name__ == "__main__":
    for_cases = {"setup": setup, "run": run, "collect": collect}
    for_all = {"throughput": throughput, "summary": summary}
    if len(sys.argv) < 2 or sys.argv[1] not in {*for_cases, *for_all}:
        sys.exit(
            f"usage: python {Path(__file__).name} setup|run|collect [case ...] | "
            "throughput | summary"
        )
    command, names = sys.argv[1], sys.argv[2:]
    if command in for_all:
        if names:
            sys.exit(f"{command} covers every case; give no case names")
        for_all[command]()
    else:
        unknown = [name for name in names if name not in CASES]
        if unknown:
            sys.exit(f"unknown cases: {', '.join(unknown)}; known: {', '.join(CASES)}")
        for_cases[command](names or list(CASES))
