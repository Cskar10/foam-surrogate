"""Work out prereg.md's numbers from the committed predictions: questions 1 to 4, each with its
intervals and answer, and the numbers reported without an answer. Every number over cases is
given twice, from the same predictions and gates: over all of a set's cases and over its
unflagged ones (prereg, "Which cases enter each number"). The rules are ``foam_surrogate.judge``'s.

It reads, under the repository's root:

- ``studies/dataset/manifest.csv``: every case, the judged sets' labels included, and
  ``manifest-caps.csv`` beside it, for the cost of a case at its grids' caps.
- ``studies/surrogates/predictions/``: one file per fit, named surrogate-labels-cases
  (``S0-fine-500.csv``, ``S1-coarse-500.csv``, ``S0-fine-064.csv``), with a row for every judged
  case in the manifest's order, even where only the test set's enter its numbers (the learning
  curve's): the case's name, the predicted Cl and Cd with their spreads (``Cl_sigma``,
  ``Cd_sigma``), Cm for S0 and S1, each member's Cl and Cd for an ensemble (``Cl_member_0`` to
  ``Cd_member_4``), and S2's OODGuard score and flag (``ood_score``, ``ood_flag``). Beside them,
  each fine-trained surrogate's predictions of question 4's candidates
  (``S0-fine-500-candidates.csv``: a row for each candidate, in ``candidates.csv``'s order, with
  its name, Cl and Cd, both empty where the surrogate could not predict it), and S2's field
  errors (``S2-fine-500-fields.csv``: a row for each test case in the manifest's order, with its
  name and each field's error, ``judge.relative_l2``, under the names in ``FIELDS``).
- Each fine-trained surrogate's gate, set on the validation set: ``gate.json`` (S0 and S1) and
  ``gate-S2.json``.
- Each fine-trained surrogate's cost: the CPU seconds of its tuning and training, as the script
  that fitted it wrote them (``fits.json`` for S0 and S1, ``fits-S2.json`` for S2, with S2's GPU
  seconds), and ``timing.json``, its seconds per prediction on one CPU core and, for S1 and S2,
  on the GPU; and ``fits/s0-fine-500.json``, S0's kernels.
- Question 4's searches: each run's record in ``search/``, and ``search/candidates.csv``, the
  candidates in the order they are solved, each with the candidate whose solve it takes; and their
  re-runs (``rerun/manifest.csv``: a row for every solve, in the dataset manifest's columns,
  named by its candidate, its fine values empty where the solve failed).

A value a file must hold and does not is refused: an empty cell, a number that is not finite or not
written in decimal, a U_num or a drag that is not above zero, a spread, ratio, time or field error
below zero, a flag that is not True or False, a column, a JSON number, a case whose m and p are
there or not against its family (empty exactly for the 230xx cases), a ``candidates.csv`` that is
not what the runs' records give, a solve with two re-run rows, a re-run row that is no solve's or
whose design is not its candidate's, a ``manifest-caps.csv`` that is not the manifest's cases, or a
record of a gated search whose surrogate's gate file has a gate on neither lift nor drag (a search
prereg.md does not run). A file that is not there yet leaves its numbers out, and ``missing`` in the
output names it; a run's record too, whose search then gives no count. It writes ``results.json``
beside this file. It reads every judged set's labels, so it runs only after the freeze (prereg, "The
freeze").

Usage: uv run python studies/surrogates/judge.py
"""

from __future__ import annotations

import csv
import json
import math
import re
from collections.abc import Iterable, Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import numpy as np

from foam_surrogate import judge, scalar, search
from foam_surrogate.judge import Array, Mask
from foam_surrogate.scalar import Gate

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
#: The judged sets, in the manifest's order.
JUDGED = ("test", "thick", "high-alpha", "230xx")
#: The quantities judged, the fine-trained surrogates and the scalar ones.
QUANTITIES = ("Cl", "Cd")
FINE_TRAINED = ("S0", "S1", "S2")
SCALAR = ("S0", "S1")
#: The ensembles, and how many members each has.
ENSEMBLES = ("S1", "S2")
MEMBERS = 5
#: The learning curve's fits: prefixes of the training set, and all 500.
CURVE = (64, 128, 256, 500)
#: Each surrogate's gate, and its cost of tuning and training, as the script that fitted it wrote
#: them; the surrogates timed on the GPU as well as on one CPU core.
GATES = {"S0": "gate.json", "S1": "gate.json", "S2": "gate-S2.json"}
COSTS = {"S0": "fits.json", "S1": "fits.json", "S2": "fits-S2.json"}
GPU = ("S1", "S2")
#: S2's fields: u, v, p and nu_t in the box, and p and the wall shear stress's x and y components
#: on the surface.
FIELDS = ("box_u", "box_v", "box_p", "box_nut", "surface_p", "surface_tau_x", "surface_tau_y")
POPULATIONS = ("all", "unflagged")
#: A number as a cell holds it, in decimal as Python writes a float: no space, underscore or word.
DECIMAL = re.compile(r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?")
#: The columns of a case's design and flow (m and p empty together for the 230xx cases).
DESIGN = ("m", "p", "t", "alpha_deg", "reynolds")
#: The columns read from a case's row: of the dataset's manifest, of a re-run's row and of the
#: manifest at the caps.
LABELS = tuple(
    f"{q}_{column}"
    for q in QUANTITIES
    for column in ("fine", "u_num", "fine_u_it_ratio", "fine_tail_ratio")
)
MANIFEST = (
    *("name", "set", "family", "flagged", *DESIGN, "core_seconds", *LABELS),
    *(f"{q}_{level}" for q in QUANTITIES for level in ("coarse", "medium", "phi_ext")),
    *("Cm_fine", "Cm_u_num"),
)
RERUN = ("name", "flagged", *DESIGN, *LABELS)
#: The section families, and the one whose mean line its designation fixes (no m or p).
FAMILIES = ("4-digit", "230xx")
CAPS = ("name", "core_seconds")

Json = dict[str, Any]


def read_csv(path: Path, columns: Iterable[str] = ()) -> list[dict[str, str]]:
    """A CSV file's rows, refused if it lacks one of ``columns``."""
    with path.open() as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        header = reader.fieldnames or []
    absent = [name for name in columns if name not in header]
    if absent:
        raise ValueError(f"{path.name}: no column {', '.join(absent)}")
    return rows


def number(text: str, where: str, low: float = -math.inf, above: bool = False) -> float:
    """A cell as a finite number written in decimal, at least ``low`` (above it, with ``above``);
    anything else is refused."""
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"{where}: {text!r} is not a number") from None
    if not math.isfinite(value):
        raise ValueError(f"{where}: {text!r} is not finite")
    if not DECIMAL.fullmatch(text):
        raise ValueError(f"{where}: {text!r} is not a number written in decimal")
    if value < low or (above and value == low):
        raise ValueError(f"{where}: {text!r} is not {'above' if above else 'at least'} {low:g}")
    return value


def column(
    rows: list[dict[str, str]],
    name: str,
    blank: bool = False,
    low: float = -math.inf,
    above: bool = False,
) -> Array:
    """A column as finite numbers, each at least ``low`` (above it, with ``above``), or, where
    ``blank`` allows it, NaN for an empty cell: a value the case does not have (no U_num, no
    phi_ext)."""
    return np.array(
        [
            math.nan
            if blank and row[name] == ""
            else number(row[name], f"{row['name']} {name}", low, above)
            for row in rows
        ]
    )


def amount(found: object, key: str, where: str) -> float:
    """A number of a JSON file's object (a time, a threshold): finite and at least zero; anything
    else, or none, is refused."""
    value = cast("dict[str, object]", found).get(key) if isinstance(found, dict) else None
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{where}: {key} is {value!r}, not a finite number")
    if value < 0.0:
        raise ValueError(f"{where}: {key} is {value!r}, not at least 0")
    return float(value)


def designs(rows: list[dict[str, str]]) -> Array:
    """``scalar.inputs`` of rows whose design and flow are finite numbers written in decimal, the
    Reynolds number above zero; m and p empty exactly where a row's family is 230xx, whose mean
    line its designation fixes."""
    for row in rows:
        if row["family"] not in FAMILIES:
            raise ValueError(f"{row['name']}: family {row['family']!r}, not one of {FAMILIES}")
        for key in DESIGN:
            if key in ("m", "p") and row["family"] == "230xx":
                if row[key] != "":
                    raise ValueError(
                        f"{row['name']} {key}: {row[key]!r}, where a 230xx case has none"
                    )
                continue
            low = 0.0 if key == "reynolds" else -math.inf
            number(row[key], f"{row['name']} {key}", low=low, above=key == "reynolds")
    return scalar.inputs(rows)


def truth(rows: list[dict[str, str]], name: str) -> Mask:
    """A column of flags, each True or False."""
    for row in rows:
        if row[name] not in ("True", "False"):
            raise ValueError(f"{row['name']} {name}: {row[name]!r} is not True or False")
    return np.array([row[name] == "True" for row in rows], dtype=bool)


def error_bar(rows: list[dict[str, str]], quantity: str) -> Array:
    """Each case's U for lift or drag from its manifest row (prereg, "The error bar"): its U_num
    above zero, its ratios at least zero."""
    return judge.error_bar(
        column(rows, f"{quantity}_u_num", blank=True, low=0.0, above=True),
        column(rows, f"{quantity}_fine_u_it_ratio", blank=True, low=0.0),
        column(rows, f"{quantity}_fine_tail_ratio", blank=True, low=0.0),
    )


def predicted_columns(surrogate: str) -> list[str]:
    """The columns of a fit's predictions file, besides the case's name."""
    columns = [*QUANTITIES, *(f"{quantity}_sigma" for quantity in QUANTITIES)]
    if surrogate in SCALAR:
        columns.append("Cm")
    if surrogate in ENSEMBLES:
        columns += [f"{q}_member_{k}" for q in QUANTITIES for k in range(MEMBERS)]
    if surrogate == "S2":
        columns += ["ood_score", "ood_flag"]
    return columns


class Inputs:
    """What the numbers are worked out from: the manifest, its judged cases and their
    populations, and the committed predictions, gates and costs."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.here = root / "studies" / "surrogates"
        dataset = root / "studies" / "dataset"
        self.rows = read_csv(dataset / "manifest.csv", MANIFEST)
        self.caps = read_csv(dataset / "manifest-caps.csv", CAPS)
        if [row["name"] for row in self.caps] != [row["name"] for row in self.rows]:
            raise ValueError("manifest-caps.csv: not the manifest's cases, in its order")
        designs(self.rows)
        self.train = [row for row in self.rows if row["set"] == "train"]
        self.judged = [row for row in self.rows if row["set"] in JUDGED]
        self.names = [row["name"] for row in self.judged]
        unflagged = ~truth(self.judged, "flagged")
        kinds = np.array([row["set"] for row in self.judged])
        #: Each judged set's cases, and its unflagged ones, as masks over the judged cases.
        self.populations = {
            kind: {"all": kinds == kind, "unflagged": (kinds == kind) & unflagged}
            for kind in JUDGED
        }
        scale = scalar.Scaling.of(scalar.inputs(self.train))
        x_train = scale(scalar.inputs(self.train))
        #: Each judged case's distance d to the training set (question 3).
        self.distance = scalar.distance(scale(scalar.inputs(self.judged)), x_train)
        self.missing: dict[str, str] = {}

    def label(self, quantity: str, level: str) -> Array:
        """The judged cases' values on a grid: ``fine``, ``coarse`` or ``medium``; a drag above
        zero."""
        if quantity == "Cd":
            return column(self.judged, f"{quantity}_{level}", low=0.0, above=True)
        return column(self.judged, f"{quantity}_{level}")

    def ext(self, quantity: str) -> Array:
        """The judged cases' phi_ext, NaN where a case has none."""
        return column(self.judged, f"{quantity}_phi_ext", blank=True)

    def read(
        self, name: str, columns: Iterable[str], cases: list[str]
    ) -> list[dict[str, str]] | None:
        """A file in ``predictions/``: None, and noted as missing, if it is not there; refused
        unless its rows are ``cases`` in order, with ``columns``."""
        path = self.here / "predictions" / f"{name}.csv"
        if not path.exists():
            self.missing[name] = f"predictions/{path.name}"
            return None
        rows = read_csv(path, ["name", *columns])
        if [row["name"] for row in rows] != cases:
            raise ValueError(f"{path.name}: its rows are not its cases in order")
        return rows

    def predictions(self, surrogate: str, labels: str, cases: int) -> dict[str, Array] | None:
        """A fit's predictions of the judged cases, one array per column (S2's OODGuard flag as
        1 or 0); None, and noted as missing, if its file is not there."""
        columns = predicted_columns(surrogate)
        rows = self.read(f"{surrogate}-{labels}-{cases:03d}", columns, self.names)
        if rows is None:
            return None
        # A spread is at least zero.
        out = {
            key: column(rows, key, low=0.0 if key.endswith("_sigma") else -math.inf)
            for key in columns
            if key != "ood_flag"
        }
        if "ood_flag" in columns:
            out["ood_flag"] = truth(rows, "ood_flag").astype(float)
        return out

    def gate(self, surrogate: str, quantity: str) -> tuple[bool, Gate | None]:
        """Whether a surrogate's gates are there, and its gate for a quantity (None where every
        validation prediction failed)."""
        path = self.here / GATES[surrogate]
        found = json.loads(path.read_text()).get(surrogate) if path.exists() else None
        if found is None:
            self.missing[f"{surrogate} gate"] = path.name
            return False, None
        return True, search.gate_of(found[quantity]["gate"], path.name)


def populations(inputs: Inputs, kinds: tuple[str, ...]) -> Iterator[tuple[str, str, Mask]]:
    """Each set of ``kinds`` and each population of its cases (all, then the unflagged ones), with
    its mask over the judged cases."""
    for kind in kinds:
        for pop in POPULATIONS:
            yield kind, pop, inputs.populations[kind][pop]


def put(tree: Json, keys: tuple[str, ...], value: Any) -> None:
    """``tree[keys[0]][keys[1]]... = value``, making the levels as needed."""
    for key in keys[:-1]:
        tree = tree.setdefault(key, {})
    tree[keys[-1]] = value


def question1(inputs: Inputs, fits: dict[str, dict[str, Array]]) -> Json:
    out: Json = {}
    for surrogate, found in fits.items():
        for quantity in QUANTITIES:
            fine, u = inputs.label(quantity, "fine"), error_bar(inputs.judged, quantity)
            ext = inputs.ext(quantity)
            for kind, pop, m in populations(inputs, JUDGED):
                numbers = judge.question1(found[quantity][m], fine[m], u[m], ext[m], quantity)
                put(out, (surrogate, quantity, kind, pop), asdict(numbers))
    return out


def question2(inputs: Inputs) -> Json:
    out: Json = {}
    for surrogate in SCALAR:
        for level in ("coarse", "medium"):
            found = inputs.predictions(surrogate, level, 500)
            if found is None:
                continue
            for quantity in QUANTITIES:
                grid, ext = inputs.label(quantity, level), inputs.ext(quantity)
                for kind, pop, m in populations(inputs, JUDGED):
                    # The answer, and the hypothesis, only for the coarse grid on the test set.
                    decide = level == "coarse" and kind == "test"
                    numbers = judge.question2(found[quantity][m], grid[m], ext[m], decide=decide)
                    put(out, (surrogate, quantity, level, kind, pop), asdict(numbers))
    return out


def question3(inputs: Inputs, fits: dict[str, dict[str, Array]]) -> Json:
    out: Json = {}
    for surrogate, found in fits.items():
        for quantity in QUANTITIES:
            there, gate = inputs.gate(surrogate, quantity)
            if not there:
                continue
            fine, sigma = inputs.label(quantity, "fine"), found[f"{quantity}_sigma"]
            for kind, pop, m in populations(inputs, JUDGED):
                # S2's OODGuard is scored beside its gate.
                guard = (
                    {"OODGuard": (found["ood_score"][m], found["ood_flag"][m] > 0.5)}
                    if surrogate == "S2"
                    else None
                )
                numbers = judge.question3(
                    found[quantity][m], fine[m], sigma[m], inputs.distance[m], gate, quantity, guard
                )
                put(out, (surrogate, quantity, kind, pop), asdict(numbers))
    return out


def verified(row: dict[str, str]) -> Json | None:
    """A re-run's verified lift and drag, with their U where they have one, and its flag; None if
    its solve failed."""
    if row["Cl_fine"] == "" or row["Cd_fine"] == "":
        return None
    cl = number(row["Cl_fine"], f"{row['name']} Cl_fine")
    cd = number(row["Cd_fine"], f"{row['name']} Cd_fine", low=0.0, above=True)
    u = {q: float(error_bar([row], q)[0]) for q in QUANTITIES}
    return {
        "Cl": cl,
        "Cd": cd,
        "L/D": cl / cd,
        "Cl_U": None if math.isnan(u["Cl"]) else u["Cl"],
        "Cd_U": None if math.isnan(u["Cd"]) else u["Cd"],
        "flagged": bool(truth([row], "flagged")[0]),
    }


def lift_to_drag(row: dict[str, str]) -> Json | None:
    """A prediction of a candidate: its Cl, Cd and L/D (none where its drag is zero); None where
    the surrogate could not predict it, its Cl and Cd both empty (S2, for a design whose grid
    cannot be built)."""
    if all(row[q] == "" for q in QUANTITIES):
        return None
    cl, cd = (number(row[q], f"{row['name']} {q}") for q in QUANTITIES)
    return {"Cl": cl, "Cd": cd, "L/D": cl / cd if cd != 0.0 else None}


def searched(inputs: Inputs) -> list[tuple[str, str]]:
    """Question 4's searches that prereg.md runs: each surrogate's plain search, and its gated
    search unless its gates are there with no gate on lift or on drag."""
    out: list[tuple[str, str]] = []
    for surrogate, kind in search.SEARCHES:
        if kind == "gated":
            there, lift = inputs.gate(surrogate, "Cl")
            _, drag = inputs.gate(surrogate, "Cd")
            if there and lift is None and drag is None:
                continue
        out.append((surrogate, kind))
    return out


def runs(inputs: Inputs) -> dict[tuple[str, str], dict[int, Json | None]] | None:
    """Question 4's run records, by search and seed, for each search that prereg.md runs; None if
    not one is there. A record that is not there is None, and noted as missing. A record is
    refused unless it is its run's: its name and seed, and its gate, none for a plain search and
    its surrogate's gate file's for a gated one; a gated run whose gate file is not there to check
    it by is refused too."""
    folder = inputs.here / "search"
    run = searched(inputs)
    # A record of a search that is not run (a gated search, its gates there with neither a gate on
    # lift nor on drag) is refused, not left out, whatever else is there.
    for surrogate, kind in search.SEARCHES:
        if (surrogate, kind) in run:
            continue
        for seed in search.SEEDS:
            path = folder / f"{surrogate}-{kind}-{seed}.json"
            if path.exists():
                raise ValueError(f"search/{path.name}: a run of a search prereg.md does not run")
    names = [f"{s}-{kind}-{seed}" for s, kind in run for seed in search.SEEDS]
    if not any((folder / f"{name}.json").exists() for name in names):
        return None
    out: dict[tuple[str, str], dict[int, Json | None]] = {}
    for name in names:
        surrogate, kind, seed = name.split("-")
        path = folder / f"{name}.json"
        record: Json | None = None
        if path.exists():
            found: Json = json.loads(path.read_text())
            if (found.get("name"), found.get("seed")) != (name, int(seed)):
                raise ValueError(f"search/{path.name}: written for another run")
            gates = {q: inputs.gate(surrogate, q) for q in QUANTITIES}
            if kind == "gated" and not all(there for there, _ in gates.values()):
                raise ValueError(
                    f"search/{path.name}: a gated run, and {GATES[surrogate]} is not there to"
                    " check it by"
                )
            chosen = {q: gate for q, (_, gate) in gates.items()} if kind == "gated" else None
            if found.get("gate") != search.gate_record(chosen):
                raise ValueError(f"search/{path.name}: searched with another gate than its own")
            record = found
        else:
            inputs.missing[name] = f"search/{path.name}"
        out.setdefault((surrogate, kind), {})[int(seed)] = record
    return out


def question4(inputs: Inputs) -> Json | None:
    records = runs(inputs)
    if records is None:
        inputs.missing["question 4's searches"] = "search/"
        return None
    path = inputs.here / "search" / "candidates.csv"
    if not path.exists():
        inputs.missing["question 4's candidates"] = "search/candidates.csv"
        return None
    # The candidates must be what the runs' records give: their values, their order and the
    # solve each takes, worked out again with the inputs scaled as for training.
    written = {
        f"{surrogate}-{kind}-{seed}": record
        for (surrogate, kind), by_seed in records.items()
        for seed, record in by_seed.items()
        if record is not None
    }
    candidates = read_csv(path)
    scale = scalar.Scaling.of(scalar.inputs(inputs.train))
    if candidates != search.candidate_rows(written, scale):
        raise ValueError(
            "search/candidates.csv: not the runs' candidates, in the order they are solved, with"
            " their values and the solves they take"
        )
    names = [row["name"] for row in candidates]
    reruns = inputs.here / "rerun" / "manifest.csv"
    solved: dict[str, dict[str, str]] | None = None
    if reruns.exists():
        rows = read_csv(reruns, RERUN)
        listed = [row["name"] for row in rows]
        repeated = sorted({name for name in listed if listed.count(name) > 1})
        if repeated:
            raise ValueError(f"rerun/manifest.csv: two rows for {', '.join(repeated)}")
        solved = {row["name"]: row for row in rows}
        unsolved = sorted({row["solve"] for row in candidates} - solved.keys())
        if unsolved:
            raise ValueError(f"rerun/manifest.csv: no row for the solve of {', '.join(unsolved)}")
        # Each row is a solve's: of a candidate that takes its own, and of its design.
        by_name = {row["name"]: row for row in candidates}
        for name, row in solved.items():
            if name not in {found["solve"] for found in candidates}:
                raise ValueError(f"rerun/manifest.csv: a row for {name}, which no solve is")
            for key in DESIGN:
                given = number(row[key], f"rerun/manifest.csv {name} {key}")
                if given != number(by_name[name][key], f"search/candidates.csv {name} {key}"):
                    raise ValueError(
                        f"rerun/manifest.csv: {name}'s {key} is {row[key]}, not its candidate's"
                        f" {by_name[name][key]}"
                    )
    else:
        inputs.missing["question 4's re-runs"] = "rerun/manifest.csv"
    # Every fine-trained surrogate's predictions of every candidate, reported beside it.
    others = {s: inputs.read(f"{s}-fine-500-candidates", QUANTITIES, names) for s in FINE_TRAINED}
    judged: list[Json] = []
    for k, found in enumerate(candidates):
        # Judged on the values its search computed (prereg, 1 December 2026).
        cl, cd = (number(found[q], f"{found['name']} {q}") for q in QUANTITIES)
        low, high = judge.band(cl, cd)
        check = None if solved is None else verified(solved[found["solve"]])
        judged.append(
            {
                "name": found["name"],
                "surrogate": found["surrogate"],
                "search": found["search"],
                "seed": int(found["seed"]),
                "solve": found["solve"],
                "predicted": {"Cl": cl, "Cd": cd, "L/D": cl / cd},
                "band": [low, high],
                "verified": check,
                "survives": None
                if check is None
                else judge.survives(check["Cl"], check["Cd"], cl, cd),
                "predictions": {
                    s: lift_to_drag(rows[k]) for s, rows in others.items() if rows is not None
                },
            }
        )
    searches: Json = {}
    for (surrogate, kind), by_seed in records.items():
        mine = [c for c in judged if (c["surrogate"], c["search"]) == (surrogate, kind)]
        summary: Json = {
            "runs": {
                str(seed): None
                if record is None
                else {
                    "attempts": [attempt["ended"] for attempt in record["attempts"]],
                    "candidate": record["candidate"] is not None,
                }
                for seed, record in by_seed.items()
            },
            "all": None,
            "unflagged": None,
        }
        put(searches, (surrogate, kind), summary)
        if any(record is None for record in by_seed.values()):
            continue  # a run not there: its search gives no count
        # A search's solves are those run for its own candidates: one that takes an earlier
        # candidate's solve adds none.
        solves = sum(c["solve"] == c["name"] for c in mine)
        summary["all"] = {"candidates": len(mine), "solves": solves}
        if solved is not None:
            summary["all"] |= {
                "survive": sum(c["survives"] is True for c in mine),
                "not_verified": sum(c["verified"] is None for c in mine),
            }
            # The unflagged numbers take each candidate's own re-run's flag; a candidate that
            # was not verified has none, and is not among them.
            kept = [c for c in mine if c["verified"] is not None and not c["verified"]["flagged"]]
            summary["unflagged"] = {
                "candidates": len(kept),
                "solves": sum(c["solve"] == c["name"] for c in kept),
                "survive": sum(c["survives"] is True for c in kept),
            }
    t, cl = column(inputs.train, "t"), column(inputs.train, "Cl_fine")
    cd = column(inputs.train, "Cd_fine", low=0.0, above=True)
    best = inputs.train[judge.best_lift_to_drag(t, cl, cd)]
    comparison = {
        "name": best["name"],
        "reynolds": float(best["reynolds"]),
        "t": float(best["t"]),
        "Cl": float(best["Cl_fine"]),
        "Cd": float(best["Cd_fine"]),
        "L/D": float(best["Cl_fine"]) / float(best["Cd_fine"]),
    }
    return {"candidates": judged, "searches": searches, "comparison": comparison}


def also(inputs: Inputs, fits: dict[str, dict[str, Array]]) -> Json:
    """The numbers reported without an answer (prereg, "Also reported")."""
    out: Json = {"spearman": {}, "coverage": {}, "members": {}, "learning_curve": {}, "moment": {}}
    for surrogate, found in fits.items():
        for quantity in QUANTITIES:
            fine, u = inputs.label(quantity, "fine"), error_bar(inputs.judged, quantity)
            sigma = found[f"{quantity}_sigma"]
            for kind, pop, m in populations(inputs, JUDGED):
                keys = (surrogate, quantity, kind, pop)
                put(out["spearman"], keys, asdict(judge.spearman(found[quantity][m], fine[m])))
                put(
                    out["coverage"],
                    keys,
                    asdict(judge.coverage(found[quantity][m], fine[m], sigma[m])),
                )
                if surrogate in ENSEMBLES:
                    members = [found[f"{quantity}_member_{k}"][m] for k in range(MEMBERS)]
                    medians = [asdict(judge.ratio_median(v, fine[m], u[m])) for v in members]
                    put(out["members"], keys, medians)
        if surrogate in SCALAR:
            fine = inputs.label("Cm", "fine")
            u_num = column(inputs.judged, "Cm_u_num", blank=True, low=0.0, above=True)
            for kind, pop, m in populations(inputs, JUDGED):
                numbers = judge.moment(found["Cm"][m], fine[m], u_num[m])
                put(out["moment"], (surrogate, kind, pop), asdict(numbers))
    for surrogate in SCALAR:
        for cases in CURVE:
            found = inputs.predictions(surrogate, "fine", cases)
            if found is None:
                continue
            for quantity in QUANTITIES:
                fine, u = inputs.label(quantity, "fine"), error_bar(inputs.judged, quantity)
                for _, pop, m in populations(inputs, ("test",)):
                    numbers = judge.ratio_median(found[quantity][m], fine[m], u[m])
                    put(
                        out["learning_curve"],
                        (surrogate, quantity, str(cases), pop),
                        asdict(numbers),
                    )
    out["fields"] = fields(inputs)
    out["cost"] = cost(inputs)
    out["length_scales"] = length_scales(inputs)
    return out


def fields(inputs: Inputs) -> Json | None:
    """S2's field errors on the test set: each field's median over the cases, with its interval,
    over all the test cases and over the unflagged ones."""
    test = inputs.populations["test"]["all"]
    names = [name for name, taken in zip(inputs.names, test, strict=True) if taken]
    rows = inputs.read("S2-fine-500-fields", FIELDS, names)
    if rows is None:
        return None
    out: Json = {}
    for field in FIELDS:
        errors = column(rows, field, low=0.0)
        for pop in POPULATIONS:
            m = inputs.populations["test"][pop][test]
            put(out, (field, pop), asdict(judge.bootstrap(judge.median, errors[m])))
    return out


def cost(inputs: Inputs) -> Json:
    """Each surrogate's tuning and training time, its time per prediction, and the break-even,
    N = C_up / (C_case - C_inf) in core-hours from its CPU times alone (prereg, "Also reported"):
    C_up is the dataset's solver core-hours at the caps and in the run-ons (the manifest's
    core-seconds at the levels of record) and the CPU time that made the surrogate; C_case a
    case's mean core-seconds over its three grids at their caps."""
    dataset = math.fsum(column(inputs.rows, "core_seconds", low=0.0)) / 3600.0
    case = math.fsum(column(inputs.caps, "core_seconds", low=0.0)) / len(inputs.caps) / 3600.0
    out: Json = {"dataset_core_hours": dataset, "case_core_hours": case}
    timing_path = inputs.here / "timing.json"
    timing: Json | None = None
    if timing_path.exists():
        timing = json.loads(timing_path.read_text())
    else:
        inputs.missing["inference times"] = timing_path.name
    for surrogate in FINE_TRAINED:
        path = inputs.here / COSTS[surrogate]
        if not path.exists():
            inputs.missing[f"{surrogate} cost"] = path.name
            continue
        made = json.loads(path.read_text()).get("cost")
        cpu = amount(made, f"{surrogate}_cpu_seconds", path.name)
        found: Json = {"training_cpu_hours": cpu / 3600.0}
        if surrogate == "S2":
            found["training_gpu_hours"] = amount(made, "S2_gpu_seconds", path.name) / 3600.0
        if timing is not None and surrogate not in timing:
            inputs.missing[f"{surrogate} inference time"] = timing_path.name
        elif timing is not None:
            per, where = timing[surrogate], f"{timing_path.name} {surrogate}"
            upfront = dataset + found["training_cpu_hours"]
            prediction = amount(per, "cpu_seconds_per_prediction", where) / 3600.0
            found |= {
                "upfront_core_hours": upfront,
                "prediction_core_hours": prediction,
                "break_even": judge.break_even(upfront, case, prediction),
            }
            if surrogate in GPU:
                found["prediction_gpu_seconds"] = amount(per, "gpu_seconds_per_prediction", where)
        out[surrogate] = found
    return out


def length_scales(inputs: Inputs) -> Json:
    """S0's fitted kernel parameters for each quantity, from its file: the constant (a variance),
    the five length scales and the noise level."""
    record = json.loads((inputs.here / "fits" / "s0-fine-500.json").read_text())
    out: Json = {}
    for quantity, found in record.items():
        values = [math.exp(v) for v in found["theta"]]
        out[quantity] = {
            "kernel": found["kernel"],
            "constant": values[0],
            "length_scales": values[1 : 1 + len(scalar.INPUTS)],
            "noise_level": values[1 + len(scalar.INPUTS)],
        }
    return out


def numbers(root: Path = ROOT) -> Json:
    """Every number prereg.md asks for, from the files under ``root``."""
    inputs = Inputs(root)
    fits: dict[str, dict[str, Array]] = {}
    for surrogate in FINE_TRAINED:
        found = inputs.predictions(surrogate, "fine", 500)
        if found is not None:
            fits[surrogate] = found
    results: Json = {
        "question1": question1(inputs, fits),
        "question2": question2(inputs),
        "question3": question3(inputs, fits),
        "question4": question4(inputs),
        "also": also(inputs, fits),
    }
    results["missing"] = dict(sorted(inputs.missing.items()))
    return results


def main() -> None:
    path = HERE / "results.json"
    path.write_text(json.dumps(numbers(), indent=2, allow_nan=False) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
