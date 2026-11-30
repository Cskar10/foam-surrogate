"""A case's grid study, and the stop rule on it.

foam-verify assesses the three levels of a case: a grid study of each force coefficient (Cd, Cl
and Cm) gives its extrapolated value φ_ext and its numerical uncertainty U_num, and an iterative
check on each level gives u_it, half the range over the last tenth of the run. The stop rule
then asks, of every level, whether its iterations settled against U_num:

- u_it at most U_num/100, foam-verify's V&V 20 default; and
- the change over the last third of the run at most U_num/10, the one order Celik et al. (2008,
  Appendix A) ask for. The second catches a slow creep the first misses.

Drag and lift are judged. No question of the project uses the pitching moment, and its grid
studies are often oscillatory: it is reported, not judged. A judged quantity with no U_num (no
grid study to measure the iterations against) is flagged as a miss is.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from foam_verify.study import assess_study, load_study

from foam_surrogate import extract
from foam_surrogate.cgrid import LEVELS

Json = dict[str, Any]

#: Each force coefficient: its column in the history ``extract.force_coefficients`` returns,
#: and the column foam-verify reads from the forceCoeffs file.
QUANTITIES = {"Cd": (1, "Cd"), "Cl": (2, "Cl"), "Cm": (3, "CmPitch")}
#: The quantities the stop rule judges.
JUDGED = ("Cd", "Cl")
#: The share of a run whose change the rule bounds, and the two limits, as fractions of U_num.
TAIL = 1.0 / 3.0
U_IT_LIMIT = 1.0 / 100.0
TAIL_LIMIT = 1.0 / 10.0

STUDY_TOML = """\
{comment}name = "{name}"
dim = 2                        # one cell thick, empty front and back
formal_order = 2
refined = "mesh"               # every cell, near-wall rows included
grid_sequence = "structured"   # the three levels sample one continuous grid
{levels}{qois}"""


def study_toml(name: str, comment: str = "", paths: Mapping[str, str] | None = None) -> str:
    """foam-verify's description of a case's grid study (its ``study.toml``).

    The levels are listed finest first, each at its folder relative to the case: ``paths``
    gives the folders that are not named after their level. ``comment`` goes at the top, as
    whole lines.
    """
    folders = {level: level for level in LEVELS} | dict(paths or {})
    levels = "".join(
        f'\n[[levels]]\nname = "{level}"\npath = "{folders[level]}"\n' for level in reversed(LEVELS)
    )
    qois = "".join(
        f'\n[[qoi]]\nname = "{q}"\nfile = "postProcessing/forceCoeffs/*/coefficient.dat"\n'
        f'column = "{column}"\nreduction = "last"\n'
        for q, (_, column) in QUANTITIES.items()
    )
    return STUDY_TOML.format(comment=comment, name=name, levels=levels, qois=qois)


def _within(level: Json) -> bool:
    """Whether one level's iterations meet both limits."""
    u_it = level["u_it_ratio"]
    return u_it is not None and u_it <= U_IT_LIMIT and level["tail_ratio"] <= TAIL_LIMIT


def rule(quantity: str, u_num: float | None, levels: Mapping[str, Json]) -> str:
    """The stop rule's verdict on one quantity of a case, from each level's ratios."""
    if quantity not in JUDGED:
        return "not judged"
    if u_num is None:
        return "no U_num"
    return "pass" if all(_within(level) for level in levels.values()) else "miss"


def missed_levels(assessment: Json) -> list[str]:
    """The levels on which a judged quantity with a U_num misses the rule, coarse first."""
    missed = {
        level
        for qoi in assessment["qoi"].values()
        if qoi["rule"] == "miss"
        for level, ratios in qoi["levels"].items()
        if not _within(ratios)
    }
    return [level for level in LEVELS if level in missed]


def flag_reason(assessment: Json) -> str:
    """Why a case is flagged, in one line: each judged quantity that does not pass, with the
    levels whose iterations had not settled, or its grid study's verdict when it has no U_num.
    Empty when the case is not flagged."""
    reasons: list[str] = []
    for quantity in JUDGED:
        qoi = assessment["qoi"][quantity]
        if qoi["rule"] == "miss":
            levels = [level for level in LEVELS if not _within(qoi["levels"][level])]
            reasons.append(f"{quantity} unsettled on {', '.join(levels)}")
        elif qoi["rule"] == "no U_num":
            reasons.append(f"{quantity} no U_num ({qoi['verdict'].replace('_', ' ')})")
    return "; ".join(reasons)


def relative(u_num: float | None, fine: float) -> float | None:
    """``U_num`` relative to the fine-grid value; none without a ``U_num`` or where the fine-grid
    value is exactly zero."""
    return None if u_num is None or fine == 0.0 else u_num / abs(fine)


def assess(study: str | Path) -> Json:
    """foam-verify's grid study of one case and the stop rule on each of its levels.

    ``study`` is the case's ``study.toml``, or the folder holding it. Each level's record
    (``run.json``) gives its iterations and solver seconds.
    """
    definition = load_study(study)
    result = assess_study(definition)
    order = [level.name for level in result.levels]  # finest first, as foam-verify lists them
    out: Json = {"levels": {}, "qoi": {}}
    histories: dict[str, np.ndarray] = {}
    for level in reversed(result.levels):
        folder = definition.root / level.path
        record = json.loads((folder / "run.json").read_text())
        histories[level.name] = extract.force_coefficients(folder)
        out["levels"][level.name] = {
            "cells": level.cells,
            "iterations": record["iterations"],
            "solver_seconds": record["solver_seconds"],
            "seconds_per_iteration": record["solver_seconds"] / record["iterations"],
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
            "observed_order": rich.p if rich is not None and gci.richardson_used else None,
            "phi_ext": rich.phi_ext if rich is not None and gci.richardson_used else None,
            "u_num": u_num,
            "u_num_relative": relative(u_num, qoi.values[0]),
            "levels": {lv: levels[lv] for lv in LEVELS},
            "rule": rule(qoi.name, u_num, levels),
        }
    return out
