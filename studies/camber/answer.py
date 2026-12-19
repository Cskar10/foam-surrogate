"""The camber study's numbers, worked out by its rule (README.md, "How the answer is decided" and
"What is reported beside it") from the run's manifest and both models' predictions, and their text.

    uv run python studies/camber/answer.py

writes, beside this file, ``results.json`` (every number) and ``results.md`` (the answer and its
tables), and puts the text between the README's two ``results.md`` markers. Until the run has
written ``manifest.csv``, it writes the README's block alone, saying that the design is not run yet.

It reads, beside this file, ``design.csv``, the run's ``manifest.csv`` and ``summary.json``, both
models' predictions (``predictions.csv``) and their record (``predictions.json``), S0-thin's gate
(``gate.json``) and the committed S0's (``studies/surrogates/gate.json``), each once, and checks
and uses each file as read. It refuses any of the README's rule, the design, the predictions and
their record that is not the one the run started from (``summary.json``'s ``started_from``, by its
SHA-256), a gate that is not the one the record names, and a manifest whose solved cases were not
solved from the commit the run started from. It refuses a manifest whose rows are not the design's
cases in its order, each with its design, or whose solved cases do not all name one commit, made
with no tracked file modified, none of them a check case; a summary that names other cases, or
failed solves other than the manifest's rows without values; and predictions that are not both
models' predictions of each case in the design's order. A cell is read as
``studies/surrogates/judge.py`` reads the dataset's manifest (a U from a case's U_num and its
iterative ratios), and each number is ``foam_surrogate.judge``'s, as question 1 works it out.

The numbers are given for lift and for drag over the cases with a fine-grid value, those whose run
did not fail for good: over all of them, over each line's and over the unflagged ones (``flagged``
False in the manifest). A failed case is left out of every number and counted beside it. A model
any of whose predictions (a mean, a spread or d, of any case) is not finite has no numbers.

Usage: uv run python studies/camber/answer.py
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import io
import json
import math
import re
import textwrap
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from foam_surrogate import judge, scalar, search
from foam_surrogate.judge import Array, Mask
from foam_surrogate.readme import readme_block, with_block

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
#: This study's folder and the committed S0's, relative to a root.
CAMBER = Path("studies") / "camber"
SURROGATES = Path("studies") / "surrogates"
MODELS = ("S0", "S0-thin")
QUANTITIES = (("Cl", "lift"), ("Cd", "drag"))
LINES = ("210", "220", "240", "250")
#: The cases each number is given over: all with a fine-grid value, each line's, the unflagged.
POPULATIONS = ("all", *LINES, "unflagged")
#: Each model's gate file, relative to a root.
GATES = {"S0": SURROGATES / "gate.json", "S0-thin": CAMBER / "gate.json"}
#: The files the run starts from (``run.py``'s ``HELD``), which ``summary.json`` names by their
#: SHA-256 with its commit: the README by its rule's.
STARTED = tuple(
    (CAMBER / name).as_posix()
    for name in ("README.md", "design.csv", "predictions.csv", "predictions.json")
)
README = STARTED[0]
#: The design's columns, which a manifest row repeats.
INPUTS = ("name", "set", "seed", "family", "m", "p", "t", "alpha_deg", "reynolds")
#: The comparison's reading, from question 2's (``judge.compared``), whose rule it takes.
READINGS = {
    "beats the coarse CFD": "better",
    "worse than the coarse CFD": "worse",
    "no difference shown": "no difference shown",
}

Json = dict[str, Any]


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@cache
def reader() -> Any:
    """``studies/surrogates/judge.py``: how a cell of a manifest is read, and a case's U."""
    return load("surrogates_judge", REPO / SURROGATES / "judge.py")


@cache
def rules() -> Any:
    """``design.py``: the README's rule, the text above its "Files" heading (``rule``)."""
    return load("camber_design", HERE / "design.py")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@cache
def layout() -> Any:
    """``studies/surrogates/layout.py``: how a number, an interval and a table are written."""
    return load("surrogates_layout", REPO / SURROGATES / "layout.py")


def read_csv(data: bytes) -> tuple[list[str], list[dict[str, str]]]:
    """A CSV file's columns and rows, from its bytes."""
    rows = csv.DictReader(io.StringIO(data.decode()))
    found = list(rows)
    return list(rows.fieldnames or ()), found


def predicted_columns() -> tuple[str, ...]:
    """The columns of ``predictions.csv``, as ``predict_design.py`` writes them."""
    parts = [
        *(f"{q}{part}" for q in ("Cl", "Cd", "Cm") for part in ("", "_sigma")),
        "d",
    ]
    return ("name", *(f"{model}_{part}" for model in MODELS for part in parts))


class Inputs:
    """What the numbers are worked out from, as read and checked: the design, the run's manifest
    and summary, both models' predictions and their gates."""

    def __init__(self, root: Path) -> None:
        here = root / CAMBER
        self.summary = json.loads((here / "summary.json").read_text())
        started = self.summary.get("started_from", {})
        if set(started) != {*STARTED, "commit"}:
            raise ValueError("summary.json: no record of the files the run started from")
        data = {name: (root / name).read_bytes() for name in STARTED}
        for name, given in data.items():
            if name == README and rules().rule(given) != started[name]:
                raise ValueError(f"{name}: its rule is not the one the run started from")
            if name != README and sha256(given) != started[name]:
                raise ValueError(f"{name}: not the file the run started from")
        record = json.loads(data[STARTED[3]])
        gates = {model: (root / path).read_bytes() for model, path in GATES.items()}
        for model, path in GATES.items():
            named = record["models"][model]["gate"]
            if (named["file"], named["sha256"]) != (path.as_posix(), sha256(gates[model])):
                raise ValueError(f"{path.as_posix()}: not the gate predictions.json names")
        _, self.design = read_csv(data[STARTED[1]])
        names = [row["name"] for row in self.design]
        _, self.rows = read_csv((here / "manifest.csv").read_bytes())
        if [row["name"] for row in self.rows] != names:
            raise ValueError("manifest.csv: its rows are not the design's cases in its order")
        for row, given in zip(self.rows, self.design, strict=True):
            if {key: row[key] for key in INPUTS} != {key: given[key] for key in INPUTS}:
                raise ValueError(f"manifest.csv: {row['name']} is not its design")
        solved = [row["Cl_fine"] != "" for row in self.rows]
        for row, values in zip(self.rows, solved, strict=True):
            if values != (row["Cd_fine"] != ""):
                raise ValueError(f"manifest.csv: {row['name']} has one of lift and drag alone")
        self.solved = [row for row, values in zip(self.rows, solved, strict=True) if values]
        self.failed = [
            row["name"] for row, values in zip(self.rows, solved, strict=True) if not values
        ]
        commits = {row["commit"] for row in self.solved}
        if len(commits) > 1 or not all(re.fullmatch(r"[0-9a-f]{40}", c) for c in commits):
            raise ValueError(
                f"manifest.csv: its solved cases name {sorted(commits)}, not one commit"
            )
        self.commit = next(iter(commits), None)
        if self.commit is not None and self.commit != started["commit"]:
            raise ValueError(
                f"manifest.csv: solved from another commit than the run started from"
                f" ({self.commit[:7]}, not {started['commit'][:7]})"
            )
        if any(row["modified"] != "False" or row["check"] != "False" for row in self.solved):
            raise ValueError("manifest.csv: a solved case is a check case, or was made modified")
        if self.summary["design"] != names or list(self.summary["failed"]) != self.failed:
            raise ValueError("summary.json: not the design's cases and the manifest's failures")
        header, predicted = read_csv(data[STARTED[2]])
        if tuple(header) != predicted_columns() or [r["name"] for r in predicted] != names:
            raise ValueError("predictions.csv: not both models' predictions of each case, in order")
        self.predicted = predicted
        self.gates = {model: json.loads(gates[model])[model] for model in GATES}

    def values(
        self, name: str, blank: bool = False, low: float = -math.inf, above: bool = False
    ) -> Array:
        """The solved cases' values in a column of the manifest, read as judge.py reads them."""
        return reader().column(self.solved, name, blank=blank, low=low, above=above)

    def error_bar(self, quantity: str) -> Array:
        return reader().error_bar(self.solved, quantity)

    def prediction(self, model: str, part: str) -> Array:
        """A model's predictions of the solved cases: a column of ``predictions.csv``."""
        by_name = {row["name"]: row for row in self.predicted}
        return np.array([float(by_name[row["name"]][f"{model}_{part}"]) for row in self.solved])

    def not_finite(self, model: str) -> list[str]:
        """The cases, solved or not, any of whose predictions by ``model`` is not finite."""
        parts = [column for column in predicted_columns() if column.startswith(f"{model}_")]
        return [
            row["name"]
            for row in self.predicted
            if not all(math.isfinite(float(row[part])) for part in parts)
        ]

    def masks(self) -> dict[str, Mask]:
        """Each population's cases, as masks over the solved ones."""
        family = np.array([row["family"] for row in self.solved])
        flagged = reader().truth(self.solved, "flagged") if self.solved else np.zeros(0, bool)
        found = {"all": np.ones(len(self.solved), dtype=bool)}
        found |= {line: family == f"{line}xx" for line in LINES}
        return found | {"unflagged": ~flagged}

    def failed_in(self, population: str) -> list[str]:
        """The failed cases a population would hold: by line for a line's, all for all of them,
        none for the unflagged ones (a failed case has no flag)."""
        if population == "all":
            return list(self.failed)
        if population in LINES:
            return [name for name in self.failed if name.startswith(f"{population}xx")]
        return []


def answer_of(readings: Mapping[str, str | None], why: str | None) -> Json:
    """The answer from the three readings: yes if S0-thin's error is not bigger than the CFD's
    and S0-thin is better than the committed S0, no otherwise; none, with why, if a reading has
    no value."""
    if any(value is None for value in readings.values()):
        return {"answer": None, "readings": dict(readings), "why": why}
    held = readings["S0-thin"] == "not bigger" and readings["comparison"] == "better"
    return {"answer": "yes" if held else "no", "readings": dict(readings), "why": None}


def numbers(inputs: Inputs) -> Json:
    """Every number of the rule, by model, quantity and population."""
    masks = inputs.masks()
    unfinished = {model: inputs.not_finite(model) for model in MODELS}
    out: Json = {
        "run": {
            "commit": inputs.commit,
            "cases": len(inputs.rows),
            "solved": len(inputs.solved),
            "failed": dict(inputs.summary["failed"]),
            "flagged": [row["name"] for row in inputs.solved if row["flagged"] == "True"],
            "ran_on": {
                level: sum(level in row["ran_on"].split() for row in inputs.solved)
                for level in ("coarse", "medium", "fine")
            },
            "core_hours": math.fsum(float(row["core_seconds"]) for row in inputs.solved) / 3600,
        },
        "models": {model: {"not_finite": names} for model, names in unfinished.items()},
        "populations": {
            pop: {"cases": int(mask.sum()), "failed": inputs.failed_in(pop)}
            for pop, mask in masks.items()
        },
        "question1": {},
        "comparison": {},
        "answer": {},
        "gate": {},
        "coverage": {},
        "moment": {},
    }
    with_numbers = [model for model in MODELS if not unfinished[model]]
    for quantity, _ in QUANTITIES:
        drag = quantity == "Cd"
        fine = inputs.values(f"{quantity}_fine", low=0.0 if drag else -math.inf, above=drag)
        u = inputs.error_bar(quantity)
        ext = inputs.values(f"{quantity}_phi_ext", blank=True)
        errors: dict[str, Array] = {}
        for model in with_numbers:
            predicted = inputs.prediction(model, quantity)
            sigma = inputs.prediction(model, f"{quantity}_sigma")
            distance = inputs.prediction(model, "d")
            errors[model] = predicted - fine
            gate = search.gate_of(inputs.gates[model][quantity]["gate"], str(GATES[model]))
            for pop, m in masks.items():
                found = judge.question1(predicted[m], fine[m], u[m], ext[m], quantity)
                put(out, ("question1", model, quantity, pop), asdict(found))
                coverage = judge.coverage(predicted[m], fine[m], sigma[m])
                put(out, ("coverage", model, quantity, pop), asdict(coverage))
                failing = scalar.fails(predicted[m], fine[m], quantity)
                flags = None if gate is None else gate.flags(sigma[m], distance[m])
                put(out, ("gate", model, quantity, pop), gate_counts(flags, failing))
        for pop, m in masks.items():
            readings: dict[str, str | None] = {
                model: (
                    out["question1"][model][quantity][pop]["answer"]
                    if model in with_numbers
                    else None
                )
                for model in MODELS
            }
            difference = None
            if len(with_numbers) == len(MODELS):
                found = judge.bootstrap(judge.mean_abs_apart, errors["S0-thin"][m], errors["S0"][m])
                mean = {
                    model: asdict(judge.bootstrap(judge.mean, np.abs(errors[model][m])))
                    for model in MODELS
                }
                reading = judge.compared(found)
                readings["comparison"] = None if reading is None else READINGS[reading]
                difference = {"difference": asdict(found), "mean_abs": mean}
            else:
                readings["comparison"] = None
            put(out, ("comparison", quantity, pop), difference)
            why = no_answer(out, unfinished, quantity, pop)
            put(out, ("answer", quantity, pop), answer_of(readings, why))
    for model in with_numbers:
        predicted = inputs.prediction(model, "Cm")
        fine = inputs.values("Cm_fine")
        u_num = inputs.values("Cm_u_num", blank=True, low=0.0, above=True)
        for pop, m in masks.items():
            put(out, ("moment", model, pop), asdict(judge.moment(predicted[m], fine[m], u_num[m])))
    return out


def gate_counts(flags: Mask | None, failing: Mask) -> Json | None:
    """How many cases the gate flags, and how many of those it flags, and of those it passes,
    fail the tolerance; None without a gate."""
    if flags is None:
        return None
    return {
        "cases": len(failing),
        "flagged": int(flags.sum()),
        "flagged_failing": int((flags & failing).sum()),
        "passed_failing": int((~flags & failing).sum()),
    }


def no_answer(out: Json, unfinished: Mapping[str, list[str]], quantity: str, pop: str) -> str:
    """Why a population has no answer, where it has none."""
    for model, names in unfinished.items():
        if names:
            return f"{model}'s predictions of {', '.join(names)} are not all finite"
    if out["populations"][pop]["cases"] == 0:
        if pop == "unflagged" and out["populations"]["all"]["cases"] > 0:
            return "every solved case is flagged"
        return "no case of them was solved"
    return f"no case of them has a U in {dict(QUANTITIES)[quantity]}"


def put(tree: Json, keys: tuple[str, ...], value: Any) -> None:
    """``tree[keys[0]][keys[1]]... = value``, making the levels as needed."""
    for key in keys[:-1]:
        tree = tree.setdefault(key, {})
    tree[keys[-1]] = value


# The text.

#: How each population is named in a sentence.
NAMED = {line: f"the {line}'s" for line in LINES} | {"unflagged": "the unflagged"}
WRAP = 100


def fill(text: str) -> str:
    return textwrap.fill(text, WRAP, break_long_words=False, break_on_hyphens=False)


def listed(items: Sequence[str]) -> str:
    if len(items) < 3:
        return " and ".join(items)
    return f"{', '.join(items[:-1])} and {items[-1]}"


def interval(found: Json | None, about: float | None = None, unit: str = "") -> str:
    return layout().interval(found, about, unit)


def number(found: float | None, about: float | None = None) -> str:
    return layout().number(found, about)


def share(found: Json | None) -> str:
    """A share as k of n, with its Wilson interval in per cent."""
    if found is None or found["value"] is None:
        return "no value"
    low, high = round(100 * found["low"]), round(100 * found["high"])
    return f"{found['count']} of {found['cases']} ({low}% to {high}%)"


def model_reading(model: str, quantity: str, found: Json | None) -> str:
    """A model's reading under question 1, as a sentence."""
    named = "S0-thin" if model == "S0-thin" else "The committed S0"
    if found is None or found["answer"] is None:
        return f"{named}'s error in {quantity} has no reading."
    ratio = interval(found["ratio_median"], 1.0)
    return (
        f"{named}'s error is {found['answer']} than the CFD's: the median of its |E|/U is {ratio}."
    )


def comparison_reading(found: Json | None, reading: str | None) -> str:
    """The comparison's reading, as a sentence."""
    if found is None or reading is None:
        return "The two models are not compared."
    shown = {
        "better": "S0-thin is better than the committed S0",
        "worse": "S0-thin is worse than the committed S0",
        "no difference shown": "No difference between S0-thin and the committed S0 is shown",
    }[reading]
    difference = interval(found["difference"], 0.0)
    return f"{shown}: its mean |E| less the committed S0's is {difference}."


def answer_sentence(results: Json, quantity: str, name: str) -> str:
    """The answer for one quantity over all the cases, with the three readings it is made of, and
    each population whose readings would make another answer, or none."""
    found = results["answer"][quantity]
    headline = found["all"]
    said = "no answer" if headline["answer"] is None else headline["answer"]
    parts = [f"**{name.capitalize()}: {said}.**"]
    if headline["answer"] is None:
        parts.append(f"No answer is given: {headline['why']}.")
    q1 = results["question1"]
    parts += [
        model_reading(model, name, q1.get(model, {}).get(quantity, {}).get("all"))
        for model in ("S0-thin", "S0")
    ]
    reading = headline["readings"]["comparison"]
    parts.append(comparison_reading(results["comparison"][quantity]["all"], reading))
    other: dict[tuple[str | None, str | None], list[str]] = {}
    for pop in POPULATIONS[1:]:
        given = found[pop]
        if given["answer"] is None or given["answer"] != headline["answer"]:
            other.setdefault((given["answer"], given["why"]), []).append(NAMED[pop])
    for (given, why), pops in other.items():
        if given is None:
            parts.append(f"Over {listed(pops)} cases the readings make no answer: {why}.")
        else:
            parts.append(f"Over {listed(pops)} cases the readings would make {given}.")
    return fill(" ".join(parts))


def cases_cell(results: Json, pop: str) -> str:
    """A population, with its cases that have a fine-grid value and its failed ones beside."""
    found = results["populations"][pop]
    failed = len(found["failed"])
    return f"{pop} ({found['cases']}" + (f"; {failed} failed)" if failed else ")")


def question1_rows(results: Json) -> list[list[str]]:
    rows: list[list[str]] = []
    for quantity, name in QUANTITIES:
        for pop in POPULATIONS:
            for model in MODELS:
                found = results["question1"].get(model, {}).get(quantity, {}).get(pop)
                if found is None:
                    rows.append([cases_cell(results, pop), name, model, *["no value"] * 6])
                    continue
                within = found["within_error_bar"]
                left = within["left_out"]
                high = found["ratio_high"]
                unit = "%" if quantity == "Cd" else ""
                rows.append(
                    [
                        cases_cell(results, pop),
                        name,
                        model,
                        interval(found["ratio_median"], 1.0),
                        "no value" if found["answer"] is None else found["answer"],
                        f"{within['count']} of {within['cases']}"
                        + (f", {left} without a U" if left else ""),
                        interval(high, 1.0)
                        + (
                            " (the largest)"
                            if found["ratio_high_is"] == "maximum" and high["value"] is not None
                            else ""
                        ),
                        interval(found["u_median"], None, unit),
                        share(found["within_tolerance"]),
                    ]
                )
    return rows


def comparison_rows(results: Json) -> list[list[str]]:
    rows: list[list[str]] = []
    for quantity, name in QUANTITIES:
        for pop in POPULATIONS:
            found = results["comparison"][quantity][pop]
            reading = results["answer"][quantity][pop]["readings"]["comparison"]
            if found is None:
                rows.append([cases_cell(results, pop), name, *["no value"] * 4])
                continue
            rows.append(
                [
                    cases_cell(results, pop),
                    name,
                    interval(found["mean_abs"]["S0"]),
                    interval(found["mean_abs"]["S0-thin"]),
                    interval(found["difference"], 0.0),
                    "no value" if reading is None else reading,
                ]
            )
    return rows


def beside_rows(results: Json) -> list[list[str]]:
    rows: list[list[str]] = []
    for quantity, name in QUANTITIES:
        for pop in POPULATIONS:
            for model in MODELS:
                if results["models"][model]["not_finite"]:  # a model with no numbers
                    rows.append([cases_cell(results, pop), name, model, *["no value"] * 4])
                    continue
                gate = results["gate"][model][quantity][pop]
                coverage = results["coverage"][model][quantity][pop]
                counts = (
                    ["no gate"] * 3
                    if gate is None
                    else [str(gate[k]) for k in ("flagged", "flagged_failing", "passed_failing")]
                )
                rows.append([cases_cell(results, pop), name, model, *counts, share(coverage)])
    return rows


def moment_rows(results: Json) -> list[list[str]]:
    rows: list[list[str]] = []
    for pop in POPULATIONS:
        for model in MODELS:
            found = results["moment"].get(model, {}).get(pop)
            if found is None:
                rows.append([cases_cell(results, pop), model, "no value", "no value"])
                continue
            ratio = found["ratio"]
            left = ratio["left_out"]
            rows.append(
                [
                    cases_cell(results, pop),
                    model,
                    interval(found["error"]),
                    interval(ratio) + (f", {left} without a U_num" if left else ""),
                ]
            )
    return rows


def run_paragraph(results: Json) -> str:
    run = results["run"]
    failed = [f"{name} ({why})" for name, why in run["failed"].items()]
    commit = "no commit" if run["commit"] is None else f"commit {run['commit'][:7]}"
    text = (
        f"The run solved {run['solved']} of the design's {run['cases']} cases, from {commit}, with"
        " no tracked file modified when its queue started"
    )
    text += f"; {len(failed)} failed for good: {listed(failed)}." if failed else "; none failed."
    ran = [f"{count} {level}" for level, count in run["ran_on"].items() if count]
    text += (
        f" Levels ran on: {listed(ran)}." if ran else " No level ran on."
    ) + f" The stop rule flags {len(run['flagged'])} of the solved cases"
    text += f" ({', '.join(run['flagged'])})." if run["flagged"] else "."
    return fill(text)


def table(header: Sequence[str], align: str, rows: list[list[str]]) -> list[str]:
    return layout().markdown(header, align, rows)


def markdown(results: Json | None) -> str:
    """``results.md``: the answer and its tables; or, before the run, that it is not run yet."""
    lines = ["# The camber study's result", ""]
    if results is None:
        lines += [
            fill(
                "Not run yet: `run.py` has not written `manifest.csv`. Once it has, `answer.py`"
                " writes the answer and its tables here, by the rule above."
            ),
            "",
        ]
        return "\n".join(lines)
    lines += [
        fill(
            "Written by `answer.py` from the run's manifest (`manifest.csv`) and both models'"
            " predictions (`predictions.csv`), by the rule in this study's [README](README.md):"
            " for lift and for drag, over the cases with a fine-grid value, all of them, each"
            " line's and the unflagged ones, with each 95% interval. A failed case is left out of"
            " every number and counted beside it, in each table's Cases. E is a model's prediction"
            " less the fine-grid value, and U is the fine-grid value's error bar."
        ),
        "",
        run_paragraph(results),
        "",
        "## The answer",
        "",
    ]
    for quantity, name in QUANTITIES:
        lines += [answer_sentence(results, quantity, name), ""]
    header = ["Cases", "Quantity", "Model", "Median of \\|E\\|/U (95% interval)", "Against the CFD"]
    header += ["Within U", "95th percentile of \\|E\\|/U (95% interval)", "U's median"]
    header += ["Within the tolerance (95% interval)"]
    lines += ["## Question 1, for each model", ""]
    lines += [*table(header, "lllrlrrrr", question1_rows(results)), ""]
    lines += ["## The comparison", ""]
    header = ["Cases", "Quantity", "Mean \\|E\\|, S0 (95% interval)"]
    header += ["Mean \\|E\\|, S0-thin (95% interval)"]
    header += ["S0-thin's less S0's (95% interval)", "S0-thin"]
    lines += [*table(header, "llrrrl", comparison_rows(results)), ""]
    lines += ["## The gate and the coverage", ""]
    header = ["Cases", "Quantity", "Model", "Flagged by its gate", "Failing, of the flagged"]
    header += ["Failing, of the passed", "Within 1.96σ (95% interval)"]
    lines += [*table(header, "lllrrrr", beside_rows(results)), ""]
    lines += ["## The moment", ""]
    header = [
        "Cases",
        "Model",
        "Median \\|E\\| (95% interval)",
        "Median \\|E\\|/U_num (95% interval)",
    ]
    lines += [*table(header, "llrr", moment_rows(results)), ""]
    return "\n".join(lines)


def evaluate(root: Path = REPO) -> tuple[Json | None, str]:
    """The numbers and their text from the files under ``root``: None and the text that says the
    design is not run yet, where the run has not written its manifest. Writes nothing."""
    if not (root / CAMBER / "manifest.csv").exists():
        return None, markdown(None)
    results = numbers(Inputs(root))
    return results, markdown(results)


def main() -> None:
    results, text = evaluate()
    if results is not None:
        (HERE / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
        (HERE / "results.md").write_text(text)
    readme = HERE / "README.md"
    readme.write_text(with_block(readme.read_text(), "results.md", readme_block(text)))
    print(f"wrote {'results.json, results.md and ' if results else ''}the README's block")


if __name__ == "__main__":
    main()
