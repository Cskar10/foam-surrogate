"""S2's gate, its OODGuard and its fit's record (prereg.md, "The surrogates", question 3, and its
entries of 6 and 7 December), from its five members as ``s2fit.py members`` trained them.

S2 predicts each of the 50 validation cases on the GPU as it predicts a judged case: the case's
fine grid rebuilt in memory from its manifest row, as the training script builds it
(``s2fit.grid_of``), its points and inputs from that grid and its set-up alone, each member given
all of them at once in its training precision, and each member's Cl and Cd integrated from its
prediction at the section's faces (``s2ensemble``). Its prediction is the members' mean, σ their
standard deviation (ddof = 1), and d the case's distance to the training set, as for S0 and S1.
The gate's thresholds come from these predictions by the rule that set S0's and S1's
(``fit.gate_record``). Each member's OODGuard is filled with that member's latents of the 500
training cases, each predicted in the same way, and held on the CPU (``s2ensemble.Guards``): a
case's score is the mean over the members of each guard's ``score_geometry``, and the case is
flagged when it exceeds the mean of the members' thresholds.

Writes beside this file:

- ``guards-S2.pt``: the five OODGuards as PyTorch holds them (each one's latents and threshold).
- ``validation-S2.csv``: S2's validation predictions: each case's name, flag and d, S2's Cl and
  Cd with their spreads, each member's Cl and Cd, and the OODGuard's score and flag.
- ``gate-S2.json``: the gate's thresholds on lift and on drag, with how many validation
  predictions fail and how many the gate and each signal alone flag, over all the cases and over
  the unflagged ones, as ``gate.json`` holds S0's and S1's; and how many the OODGuard flags.
- ``summary-S2.md``: the gate, the guards and the cost in words.
- ``fits-S2.json``: S2's fit, as the search, the timing and the numbers read it: each member's
  file and SHA-256, as ``members.json`` names them, with the recipe, size and scaling they were
  trained with; the guards' file, SHA-256 and thresholds; the search's record and the members'
  run they come from; the cost the break-even counts (the recipe search's and the members' CPU and
  GPU seconds); and this run's commit, versions and time.

It refuses members that are not the recorded search's recipe trained whole: ``members.json`` and
``run.json`` not one run's records, from a commit with nothing of the code modified, or not members
0 to 4 in turn, each from its own file and trained the recipe's epochs with every loss finite, on
the training cases and the cache that the committed search record (``search-S2.json``, by its
SHA-256) searched on, with the recipe, size and scaling it chose. Each record is read once, so what
it checks is what it records, and each member's file is read from the bytes whose SHA-256
``members.json`` names. Only the training and validation rows that head the manifest are read. A
validation prediction or a latent that is not finite stops it: the gate's rule and the guards have
no place for one. It runs only on the GPU, from a commit that is pushed, with no tracked file
modified and no file of the code left out of git, and records that commit as it starts; one run at a
time, and only where none of its outputs is there yet (S2's gate is set once). It writes into a
staging folder beside this file and moves the files into place once every check has passed,
``fits-S2.json`` last; a run stopped before then leaves the folder, and the next one will not start
until it, and any file moved from it, is removed.

Usage: uv run --extra ml python studies/surrogates/s2gate.py   # with nothing else on the GPU
"""

# torch annotates some of its own functions only in part.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import fit  # the fits' own code, beside this file: the cases and the gate's rule
import numpy as np
import physicsnemo
import s2fit  # S2's training script, beside this file: a case's grid, as it was trained on
import scipy
import search  # the searches' script, beside this file: the GPU, and the code's files
import torch
from threadpoolctl import threadpool_limits

from foam_surrogate import guard, s2, s2ensemble, s2train, scalar
from foam_surrogate.runner import cpu_model
from foam_surrogate.search import exclusive

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
#: S2's members, as ``s2fit.py members`` trained them (git-ignored), and the search's record
#: they were trained from.
MEMBERS = search.MEMBERS
RECORDED = HERE / "search-S2.json"
#: What it writes beside this file, in the order they are moved into place: the fit's record last.
OUTPUTS = ("guards-S2.pt", "validation-S2.csv", "gate-S2.json", "summary-S2.md", "fits-S2.json")
STAGING = ".s2gate-"
QUANTITIES = ("Cl", "Cd")


def gpu() -> torch.device:
    return search.gpu()


def trained(
    folder: Path, recorded: Path, train: list[str]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """S2's fit as its members' run recorded it (``members.json`` and ``run.json``): each
    member's file and SHA-256, the recipe, size and scaling; and where it comes from: the search's
    record and the members' run's records by their SHA-256s, the commit that trained them, and
    the cost. Each record is read once: what it checks is what it records. Refused unless the two
    records are one run's, of members 0 to 4 in turn, each from its own file and trained the
    recipe's epochs with every loss finite, on the training cases ``train`` and the cache that the
    committed search record (``recorded``, by its SHA-256) searched on, with the recipe, size and
    scaling it chose."""
    read = {name: (folder / name).read_bytes() for name in ("members.json", "run.json")}
    searched = recorded.read_bytes()
    members, run = (json.loads(read[name]) for name in ("members.json", "run.json"))
    chosen = json.loads(searched)
    digest = hashlib.sha256(searched).hexdigest()
    if members["search"] != digest or run["search"] != digest:
        raise ValueError(f"the members were not trained from {recorded.name} (its SHA-256)")
    if any(members[key] != run[key] for key in ("code", "environment", "cache")):
        raise ValueError("members.json and run.json are not one run's")
    if run["code"]["modified"] is not False:
        raise ValueError(
            f"the members were trained with their code modified from {run['code']['commit']}"
        )
    if run["cases"] != {"train": chosen["cases"]["train"]} or chosen["cases"]["train"] != train:
        raise ValueError(
            f"the members were not trained on the training cases {recorded.name} searched on"
        )
    if run["cache"] != chosen["cache"]:
        raise ValueError(f"the members were not trained on the cache {recorded.name} read")
    recipe = members["recipe"]
    if run["recipe"] != recipe or chosen["recipe"] != recipe:
        raise ValueError(f"the members' recipe is not the one {recorded.name} chose")
    if run["size"] != chosen["size"]:
        raise ValueError(f"the members' size is not the one {recorded.name} searched")
    if members["scaling"] != chosen["candidates"][chosen["chosen"]]["scaling"]:
        raise ValueError(f"the members' scaling is not the one {recorded.name} chose")
    if run["members"] != s2.MEMBERS:
        raise ValueError(f"a run of {run['members']} members, not {s2.MEMBERS}")
    entries = members["members"]
    if [entry["member"] for entry in entries] != list(range(s2.MEMBERS)):
        raise ValueError(f"members.json names members {[e['member'] for e in entries]}")
    for entry in entries:
        if entry["file"] != f"member-{entry['member']}/{s2train.MEMBER}":
            raise ValueError(f"member {entry['member']}'s file is {entry['file']}")
        if entry["finite"] is not True or entry["epochs"] != recipe["epochs"]:
            raise ValueError(
                f"member {entry['member']}: {entry['epochs']} epochs, finite {entry['finite']},"
                f" not {recipe['epochs']} epochs with every loss finite"
            )
    if len({entry["sha256"] for entry in entries}) != len(entries):
        raise ValueError("two members' files are the same")
    record = {
        "members": [{key: entry[key] for key in ("member", "file", "sha256")} for entry in entries],
        "recipe": recipe,
        "size": run["size"],
        "scaling": members["scaling"],
    }
    about = {
        "search": {"file": "studies/surrogates/search-S2.json", "sha256": digest},
        "trained": {"commit": run["code"]["commit"]}
        | {name: hashlib.sha256(data).hexdigest() for name, data in read.items()},
        "cost": {
            "S2_cpu_seconds": chosen["cost"]["cpu_seconds"] + members["cost"]["cpu_seconds"],
            "S2_gpu_seconds": chosen["cost"]["gpu_seconds"] + members["cost"]["gpu_seconds"],
            "search": chosen["cost"],
            "members": members["cost"],
            "note": (
                "The CPU and GPU time that made S2, which the break-even's C_up adds (prereg.md,"
                " 'Also reported', and its entries of 3 and 4 December): the recipe search's"
                " invocations, its tuning, and the members' run, its training; each the process's"
                " CPU time with its workers', and its wall time on the GPU as GPU time. This run's"
                " own time, the gate's validation predictions and the guards', is not counted."
            ),
        },
    }
    return record, about


def predicted(ensemble: s2ensemble.Ensemble, row: dict[str, str]) -> tuple[s2.Array, s2.Array]:
    """Each member's Cl and Cd and its latent for a case, from its manifest row: its fine grid
    as the training script builds it, and its points from that grid and its set-up alone."""
    case = s2fit.FIELDS.case_of(row)
    found = s2.points(s2fit.grid_of(row), case.alpha_deg, case.reynolds, ensemble.box)
    return ensemble.outputs(found, case.alpha_deg)


def finite_latent(row: dict[str, str], latent: s2.Array) -> None:
    """Refuse a case's latents (one a member) unless each is finite: a guard filled with, or
    scoring, one that is not would flag nothing, silently."""
    if not np.isfinite(latent).all():
        raise ValueError(f"{row['name']}: S2's latent is not finite")


def number(value: float) -> str:
    return fit.number(value)


def summary(gates: dict[str, Any], record: dict[str, Any]) -> str:
    """The gate, the guards and the cost in words."""
    lines = [
        "# S2: the gate and the OODGuard",
        "",
        "Written by `s2gate.py` from S2's five members and the training and validation cases: no",
        "case of a judged set enters a prediction. The rules are `prereg.md`'s; what each file",
        "holds is in the README.",
        "",
        "## The trust gate's thresholds, from the validation predictions that do not fail",
        "",
        "Each count cell gives the cases, then of their predictions those that fail the",
        "engineering tolerance, those the gate flags, and those spread alone and distance alone",
        "flag: over all the validation cases, then over the unflagged ones, with the same gate.",
        "",
        "| Quantity | sigma_95 | d_95 | All cases | Unflagged cases |",
        "|---|--:|--:|---|---|",
    ]
    for quantity in QUANTITIES:
        found = gates[quantity]
        cells = [
            f"{c['cases']}: {c['failing']}, {c['flagged']}, {c['flagged_by_sigma']},"
            f" {c['flagged_by_d']}"
            for c in (found["all"], found["unflagged"])
        ]
        gate = found["gate"]
        sigma, d = (f"{gate['sigma_95']:.3g}", f"{gate['d_95']:.3g}") if gate else ("none",) * 2
        lines.append(f"| {quantity} | {sigma} | {d} | {cells[0]} | {cells[1]} |")
    guards, ood = record["guards"], gates["OODGuard"]
    thresholds = ", ".join(f"{value:.4f}" for value in guards["thresholds"])
    cost = record["cost"]
    gpu_hours, cpu_hours = cost["S2_gpu_seconds"] / 3600.0, cost["S2_cpu_seconds"] / 3600.0
    lines += [
        "",
        "## The OODGuard",
        "",
        f"Each member's threshold: {thresholds}; their mean, which a case's score must exceed to"
        f" be flagged: {guards['threshold']:.4f}. It flags {ood['all']['flagged']} of the"
        f" {ood['all']['cases']} validation cases, and {ood['unflagged']['flagged']} of the"
        f" {ood['unflagged']['cases']} unflagged ones.",
        "",
        "## Cost",
        "",
        f"S2's tuning and training, the recipe search's and the members': {gpu_hours:.2f}"
        f" GPU-hours and {cpu_hours:.2f} CPU core-hours, which the break-even counts. This"
        " run's own time is in `fits-S2.json`, and is not counted.",
        "",
    ]
    return "\n".join(lines)


def run(out: Path, device: torch.device, code: dict[str, Any]) -> None:
    """Predict, check and write everything into ``out``, a staging folder; ``code`` is the commit
    it started from, as ``guard.code_version`` gave it when ``guard.unready`` passed."""
    cpu, wall = time.process_time(), time.perf_counter()
    train, validation = fit.read()
    record, about = trained(MEMBERS, RECORDED, [row["name"] for row in train])
    ensemble = s2ensemble.load(MEMBERS, record, device)
    # Each member's latents of the training cases, in order, fill its OODGuard.
    latents = np.stack([predicted(ensemble, row)[1] for row in train], axis=1)
    for k, row in enumerate(train):
        finite_latent(row, latents[:, k])
    guards = s2ensemble.Guards.fill(latents)
    found = [predicted(ensemble, row) for row in validation]
    for row, (coefficients, latent) in zip(validation, found, strict=True):
        if not np.isfinite(coefficients).all():
            raise ValueError(f"{row['name']}: S2's validation prediction is not finite")
        finite_latent(row, latent)
    members = np.array([coefficients for coefficients, _ in found])  # (cases, members, 2)
    mean, sigma = scalar.ensemble(members.transpose(1, 0, 2))
    scores = [guards.score(latent) for _, latent in found]
    flags = np.array([guards.flags(score) for score in scores])
    raw = scalar.inputs(train)
    scale = scalar.Scaling.of(raw)
    distance = scalar.distance(scale(scalar.inputs(validation)), scale(raw))
    fine = fit.labels(validation, "fine")
    unflagged = np.array([row["flagged"] == "False" for row in validation])

    gates: dict[str, Any] = {
        quantity: fit.gate_record(
            mean[:, q], sigma[:, q], fine[:, q], distance, quantity, unflagged
        )
        for q, quantity in enumerate(QUANTITIES)
    }
    gates["OODGuard"] = {
        part: {"cases": int(kept.sum()), "flagged": int(flags[kept].sum())}
        for part, kept in (("all", np.ones(len(validation), dtype=bool)), ("unflagged", unflagged))
    }
    fit.write_json(out / "gate-S2.json", {"S2": gates})

    with (out / "validation-S2.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        columns = [f"{q}{part}" for q in QUANTITIES for part in ("", "_sigma")]
        columns += [f"{q}_member_{m}" for q in QUANTITIES for m in range(s2.MEMBERS)]
        writer.writerow(["name", "flagged", "d", *columns, "ood_score", "ood_flag"])
        for k, row in enumerate(validation):
            values = [number(table[k, q]) for q in range(2) for table in (mean, sigma)]
            values += [number(members[k, m, q]) for q in range(2) for m in range(s2.MEMBERS)]
            writer.writerow(
                [row["name"], row["flagged"], number(distance[k]), *values]
                + [number(scores[k]), bool(flags[k])]
            )

    guards.save(out / "guards-S2.pt")
    thresholds = guards.thresholds()
    record |= {
        "folder": (
            MEMBERS.relative_to(REPO) if MEMBERS.is_relative_to(REPO) else MEMBERS
        ).as_posix(),
        **about,
        "guards": {
            "file": "studies/surrogates/guards-S2.pt",
            "sha256": fit.sha256(out / "guards-S2.pt"),
            "constructor": (
                f"OODGuard(buffer_size={latents.shape[1]}, geometry_embed_dim={latents.shape[2]},"
                f" knn_k={s2ensemble.GUARD['knn_k']},"
                f" sensitivity={s2ensemble.GUARD['sensitivity']})"
            ),
            "device": "cpu",
            "thresholds": [float(value) for value in thresholds],
            "threshold": float(np.mean(thresholds)),
        },
        "code": code,
        "environment": {
            "device": device.type,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "driver": s2train.driver(device),
            "cpu": cpu_model(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "physicsnemo": physicsnemo.__version__,
            "threads": fit.THREADS,
        },
        "run": {
            "cpu_seconds": round(time.process_time() - cpu, 1),
            "wall_seconds": round(time.perf_counter() - wall, 1),
        },
    }
    (out / "summary-S2.md").write_text(summary(gates, record))
    fit.write_json(out / "fits-S2.json", record)


def publish(staging: Path) -> None:
    """Move a checked run's files into place, ``fits-S2.json`` last."""
    for name in OUTPUTS:
        os.replace(staging / name, HERE / name)
    staging.rmdir()


def main() -> None:
    problems = guard.unready(REPO, search.SOURCES)
    if problems:
        raise SystemExit(
            "S2's gate is set from a pushed commit, with nothing of its code modified: "
            + "; ".join(problems)
        )
    code = guard.code_version(REPO, search.SOURCES)  # the commit checked, as it starts
    with exclusive(HERE):  # one run at a time
        left = sorted(path.name for path in HERE.glob(f"{STAGING}*"))
        if left:
            raise SystemExit(
                f"{HERE} holds {', '.join(left)}, left by a run that was stopped or killed: remove"
                f" them, and any of {', '.join(OUTPUTS)} moved beside them, and run again"
            )
        present = [name for name in OUTPUTS if (HERE / name).exists()]
        if present:
            raise SystemExit(
                f"{HERE} holds {', '.join(present)} already: S2's gate is set once (remove them"
                " to set it again)"
            )
        device = gpu()
        staging = Path(tempfile.mkdtemp(prefix=STAGING, dir=HERE))
        try:
            run(staging, device, code)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        publish(staging)
    print(f"wrote {', '.join(OUTPUTS)} in {HERE}", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=fit.THREADS):
        main()
