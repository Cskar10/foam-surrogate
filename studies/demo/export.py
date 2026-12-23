"""The demo page's data, from committed files only (README.md beside this file).

    uv run python studies/demo/export.py

writes, under ``demo/data/``:

- ``s0-thin.json``: S0-thin as the camber study committed it (``studies/camber/``): each
  quantity's kernel, as its fit gives it, with scikit-learn's log-scaled hyperparameters, theta
  (``fits/s0-thin-fine-500.json``); its inputs' order and scaling (``fits.json``, the fit's
  record); its gate's thresholds on lift and drag (``gate.json``); the 500 training cases it was
  fitted to, in the dataset manifest's order, each with its design and its fine Cl, Cd and Cm
  (``studies/dataset/manifest.csv``); and how many cases its band S +- 1.96 sigma held the fine
  value on: on each of the dataset's judged sets, from its predictions of them in ``judged.csv``,
  made after the camber study's answer, so that they answer nothing; and on the camber study's
  lines, as that study reports it beside its answer (its ``results.json``).
- ``cases.json``: every verified case, the dataset's 790 (``studies/dataset/manifest.csv``),
  question 4's 12 re-run candidates (``studies/surrogates/rerun/manifest.csv``) and the camber
  study's 32 (``studies/camber/manifest.csv``), in that order: each one's name, set and design;
  for Cl, Cd and Cm its fine value, phi_ext, U_num, foam-verify's verdict and the stop rule's;
  whether the stop rule flagged it, and why; and the CPU time its three grids took, in seconds.

Every source is read from one commit, the one HEAD names when the export starts, which it prints
(each file as that commit holds it, whatever the working tree holds), and each file written names
its sources with their SHA-256. It refuses: the fit, or the gate, unless its SHA-256 is the one the
fit's record names; the training cases unless they are ``train-001`` to ``train-500`` in order;
``judged.csv`` unless its cases are the manifest's judged cases in order; each manifest unless its
cases are the ones it was solved from, in order, in name, set, family and design as far as that
file gives them (the dataset's design, question 4's candidates, the camber study's design); and a
gate threshold that is not a finite number above zero. Nothing is fitted or predicted here, and no
input is worked out: the page (``demo/model.js``) works out each design's inputs itself and
rebuilds S0-thin from these numbers. This script re-serialises committed values and counts the
judged cases inside the band (``judge.coverage``), so the same commit gives the same bytes on any
machine.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple, cast

import numpy as np

from foam_surrogate import judge, thin_airfoil

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
#: Where the page's data are written.
OUT = REPO / "demo" / "data"
CAMBER = REPO / "studies" / "camber"
DATASET = REPO / "studies" / "dataset"
SURROGATES = REPO / "studies" / "surrogates"
MODEL = "S0-thin"
QUANTITIES = ("Cl", "Cd", "Cm")
#: S0-thin's training cases, which head the dataset manifest.
TRAIN = 500
#: The dataset's judged sets, whose cases S0-thin predicted after the fact (``judged.csv``).
JUDGED = ("test", "thick", "high-alpha", "230xx")
#: The camber study's lines, and its results' key for all of their cases.
LINES = ("all", "210", "220", "240", "250")
#: A case's design, as the page takes it.
DESIGN = ("name", "family", "m", "p", "t", "alpha_deg", "reynolds")
#: The columns of ``cases.json``.
CASES = (
    "name",
    "set",
    "family",
    "m",
    "p",
    "t",
    "alpha_deg",
    "reynolds",
    *(
        f"{q}_{part}"
        for q in QUANTITIES
        for part in ("fine", "phi_ext", "u_num", "verdict", "rule")
    ),
    "flagged",
    "flag_reason",
    "core_seconds",
)
#: Columns whose cells are numbers, empty where there is none.
NUMBERS = {"m", "p", "t", "alpha_deg", "reynolds", "core_seconds"} | {
    f"{q}_{part}" for q in QUANTITIES for part in ("fine", "phi_ext", "u_num")
}
#: Each verified case's manifest and the file its cases were solved from, by the manifest's key.
SOLVED = {
    "dataset": (DATASET / "manifest.csv", DATASET / "design.csv"),
    "rerun": (SURROGATES / "rerun" / "manifest.csv", SURROGATES / "search" / "candidates.csv"),
    "camber": (CAMBER / "manifest.csv", CAMBER / "design.csv"),
}
#: The columns that name a case and give its design, held equal between a manifest and the file
#: its cases were solved from, each where that file has it.
COMPARED = ("name", "set", "family", "m", "p", "t", "alpha_deg", "reynolds")


def head() -> str:
    """The commit HEAD names, resolved once: an export reads every source from it."""
    found = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD^{commit}"], cwd=REPO, capture_output=True, text=True
    )
    if found.returncode != 0:
        raise SystemExit(f"no commit to read the sources from: {found.stderr.strip()}")
    return found.stdout.strip()


class Source(NamedTuple):
    """A committed file as read, once: its path in the repository and its bytes."""

    path: str
    data: bytes

    @classmethod
    def of(cls, path: Path, commit: str) -> Source:
        """The file as ``commit`` holds it: its blob's bytes, whatever the working tree holds (an
        edit not committed, line ends a checkout converted)."""
        name = path.relative_to(REPO).as_posix()
        found = subprocess.run(
            ["git", "cat-file", "blob", f"{commit}:{name}"], cwd=REPO, capture_output=True
        )
        if found.returncode != 0:
            raise SystemExit(f"{name}: not in commit {commit} ({found.stderr.decode().strip()})")
        return cls(name, found.stdout)

    def sha256(self) -> str:
        return hashlib.sha256(self.data).hexdigest()

    def header(self) -> list[str]:
        none: list[str] = []
        return next(csv.reader(io.StringIO(self.data.decode())), none)

    def rows(self) -> list[dict[str, str]]:
        return list(csv.DictReader(io.StringIO(self.data.decode())))

    def json(self) -> Any:
        return json.loads(self.data)


def cell(column: str, text: str) -> Any:
    """A manifest's cell as the page takes it: a number, or None where it is empty, in a column of
    numbers; a bool in ``flagged``; the text in any other column."""
    if column in NUMBERS:
        if not text:
            return None
        value = float(text)
        if not math.isfinite(value):
            raise SystemExit(f"{column}: {text!r} is not a finite number")
        return value
    if column == "flagged":
        if text not in ("True", "False"):
            raise SystemExit(f"flagged: {text!r} is neither True nor False")
        return text == "True"
    return text


def table(rows: Sequence[dict[str, str]], columns: Sequence[str]) -> dict[str, Any]:
    """Rows as a table: its columns, then each row's cells in their order."""
    return {"columns": list(columns), "rows": [[cell(c, row[c]) for c in columns] for row in rows]}


def positive(value: Any, what: str) -> float:
    if not (isinstance(value, float) and math.isfinite(value) and value > 0.0):
        raise SystemExit(f"{what}: {value!r} is not a finite number above zero")
    return value


def solved(manifest: Source, design: Source) -> Source:
    """The manifest, refused unless its cases are the ones it was solved from, in order: in each
    column of ``COMPARED`` the design file has, the same text."""
    columns = [c for c in COMPARED if c in design.header()]
    missing = [c for c in columns if c not in manifest.header()]
    if missing:
        raise SystemExit(f"{manifest.path}: it has no {', '.join(missing)} column")
    cases = [[row[c] for c in columns] for row in manifest.rows()]
    if cases != [[row[c] for c in columns] for row in design.rows()]:
        raise SystemExit(f"{manifest.path}: its cases are not {design.path}'s, in order")
    return manifest


def trained(manifest: list[dict[str, str]]) -> list[dict[str, str]]:
    """The training cases that head the manifest, each one's name and set checked."""
    rows = manifest[:TRAIN]
    names = [(row["name"], row["set"]) for row in rows]
    if names != [(f"train-{k:03d}", "train") for k in range(1, TRAIN + 1)]:
        raise SystemExit(f"manifest.csv: its first {TRAIN} rows are not train-001 to train-{TRAIN}")
    return rows


def coverage(
    manifest: list[dict[str, str]], judged: list[dict[str, str]], results: Any
) -> dict[str, Any]:
    """How many cases S0-thin's band held the fine value on: each judged set's, counted from
    ``judged.csv``, and the camber study's lines', as its ``results.json`` gives them."""
    rows = [row for row in manifest if row["set"] in JUDGED]
    if [row["name"] for row in judged] != [row["name"] for row in rows]:
        raise SystemExit("judged.csv: its cases are not the manifest's judged cases, in order")
    after: dict[str, Any] = {}
    for name in JUDGED:
        pick = [k for k, row in enumerate(rows) if row["set"] == name]
        after[name] = {}
        for q in QUANTITIES[:2]:
            found = judge.coverage(
                np.array([float(judged[k][f"{MODEL}_{q}"]) for k in pick]),
                np.array([float(rows[k][f"{q}_fine"]) for k in pick]),
                np.array([float(judged[k][f"{MODEL}_{q}_sigma"]) for k in pick]),
            )
            after[name][q] = {"count": found.count, "cases": found.cases}
    held = results["coverage"][MODEL]
    lines = {
        line: {q: {k: held[q][line][k] for k in ("count", "cases")} for q in QUANTITIES[:2]}
        for line in LINES
    }
    return {
        "band": f"S +- {judge.COVERAGE_WIDTH} sigma",
        "after_the_fact": after,
        "camber_study": lines,
    }


def model(sources: dict[str, Source]) -> dict[str, Any]:
    """``s0-thin.json``'s content."""
    record = sources["fits"].json()
    fit = sources["fit"]
    if record["model"] != MODEL or record["fit"]["file"] != "fits/s0-thin-fine-500.json":
        raise SystemExit(f"{sources['fits'].path}: not the record of {MODEL}'s fit on 500 cases")
    if fit.sha256() != record["fit"]["sha256"]:
        raise SystemExit(f"{fit.path}: not the file its record names (its SHA-256)")
    if sources["gate"].sha256() != record["outputs"]["gate.json"]:
        raise SystemExit(f"{sources['gate'].path}: not the file its record names (its SHA-256)")
    if record["inputs"]["order"] != list(thin_airfoil.INPUTS):
        raise SystemExit(f"{sources['fits'].path}: its inputs are not {thin_airfoil.INPUTS}")
    kernels = fit.json()
    gates = sources["gate"].json()[MODEL]
    manifest = sources["dataset"].rows()
    return {
        "model": MODEL,
        "written_by": "studies/demo/export.py",
        "sources": {source.path: source.sha256() for source in sources.values()},
        "inputs": record["inputs"]["order"],
        "scaling": {key: record["inputs"][key] for key in ("low", "high")},
        "kernels": {
            q: {"kernel": kernels[q]["kernel"], "theta": kernels[q]["theta"]} for q in QUANTITIES
        },
        "gate": {
            q: {
                key: positive(gates[q]["gate"][key], f"{MODEL}'s {q} {key}")
                for key in ("sigma_95", "d_95")
            }
            for q in QUANTITIES[:2]
        },
        "coverage": coverage(manifest, sources["judged"].rows(), sources["results"].json()),
        "train": table(trained(manifest), [*DESIGN, *(f"{q}_fine" for q in QUANTITIES)]),
    }


def cases(sources: dict[str, Source]) -> dict[str, Any]:
    """``cases.json``'s content."""
    read = [sources[key] for key in ("dataset", "rerun", "camber")]
    rows = [row for source in read for row in source.rows()]
    names = [row["name"] for row in rows]
    if len(set(names)) != len(names):
        raise SystemExit("cases.json: a case's name is given twice")
    return {
        "written_by": "studies/demo/export.py",
        "sources": {source.path: source.sha256() for source in read},
        **table(rows, CASES),
    }


def encoded(value: Any, indent: str = "") -> str:
    """JSON, indented by one space a level, with each row of a table, and each object that holds
    no object or list and takes at most 80 characters with its indent, on a line of its own."""
    inner = indent + " "
    if isinstance(value, dict):
        fields = cast(dict[str, Any], value)
        whole = json.dumps(fields, allow_nan=False)
        flat = not any(isinstance(v, dict | list) for v in fields.values())
        if flat and len(indent) + len(whole) <= 80:
            return whole
        items = [f"{inner}{json.dumps(k)}: {encoded(v, inner)}" for k, v in fields.items()]
        return "{\n" + ",\n".join(items) + "\n" + indent + "}"
    if isinstance(value, list):
        rows = cast(list[Any], value)
        if rows and all(isinstance(row, list) for row in rows):
            lines = [inner + json.dumps(row, allow_nan=False) for row in rows]
            return "[\n" + ",\n".join(lines) + "\n" + indent + "]"
    return json.dumps(value, allow_nan=False)


def written(commit: str | None = None) -> dict[str, bytes]:
    """Each file's bytes, by its name under ``OUT``, every source read from ``commit`` (by
    default the one HEAD names, resolved once); nothing is written."""
    if commit is None:
        commit = head()
    manifests = {
        key: solved(Source.of(manifest, commit), Source.of(design, commit))
        for key, (manifest, design) in SOLVED.items()
    }
    sources = {
        "fits": Source.of(CAMBER / "fits.json", commit),
        "fit": Source.of(CAMBER / "fits" / "s0-thin-fine-500.json", commit),
        "gate": Source.of(CAMBER / "gate.json", commit),
        "dataset": manifests["dataset"],
        "judged": Source.of(CAMBER / "judged.csv", commit),
        "results": Source.of(CAMBER / "results.json", commit),
    }
    return {
        "s0-thin.json": (encoded(model(sources)) + "\n").encode(),
        "cases.json": (encoded(cases(manifests)) + "\n").encode(),
    }


def publish(name: str, data: bytes) -> None:
    """``data`` as ``OUT / name``, whole or not at all: written to a temporary file of its own
    beside it, then renamed over it."""
    handle, temporary = tempfile.mkstemp(prefix=f".{name}-", suffix=".part", dir=OUT)
    part = Path(temporary)
    try:
        with os.fdopen(handle, "wb") as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        os.chmod(part, 0o644)
        os.replace(part, OUT / name)
    finally:
        part.unlink(missing_ok=True)


def main() -> None:
    commit = head()
    files = written(commit)
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"read every source from commit {commit}")
    for name, data in files.items():
        publish(name, data)
        print(f"wrote {(OUT / name).relative_to(REPO)} ({len(data):,} bytes)")


if __name__ == "__main__":
    main()
