"""S2's five members as one surrogate (prereg.md, "The surrogates"): each read from its file's
bytes, refused unless their SHA-256 is the one its fit's record names, and given all of a case's
points at once, in the precision it was trained in, each member's Cl and Cd integrated from its
prediction at the section's faces; none, as for a validation case (``s2fit.py``), where that
prediction or the Cl or Cd from it is not finite. Its prediction takes no random draw: it is the
members' mean, and its spread their standard deviation (``scalar.ensemble``), worked out by its
callers; neither is finite where a member's Cl and Cd are not.

The record (``studies/surrogates/fits-S2.json``) names each member's file under the members'
folder (``member-0/member.pt`` and on, members 0 to 4 in turn) with its SHA-256, the recipe the
members were trained with (its box and precision), their size, and the training cases' scaling.
Needs the [ml] extra (PyTorch and PhysicsNeMo).
"""

# torch annotates some of its own functions only in part.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import hashlib
import io
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from physicsnemo.models.transolver import Transolver

from foam_surrogate import s2, s2train


@dataclass(frozen=True, eq=False)
class Ensemble:
    """S2's members, with the scaling, box and precision they were trained with, on ``device``:
    refused unless every member's parameters are there, so that S2 predicts where it says."""

    nets: tuple[Transolver, ...]
    scalings: s2.Scalings
    box: s2.Box
    precision: str
    device: torch.device

    def __post_init__(self) -> None:
        for member, net in enumerate(self.nets):
            found = {parameter.device for parameter in net.parameters()}
            if found != {self.device}:
                where = ", ".join(sorted(str(device) for device in found))
                raise ValueError(f"member {member}'s parameters are on {where}, not {self.device}")

    def predictions(self, found: s2.Points) -> list[s2train.Prediction]:
        """Each member's prediction at every point of a case (``s2.points``'), given at once."""
        x = s2train.given(found, self.scalings, self.device)
        return [
            s2train.predict(net, x, found.n_cells, self.scalings, self.precision)
            for net in self.nets
        ]

    def coefficients(self, found: s2.Points, alpha_deg: float) -> s2.Array:
        """Each member's Cl and Cd for a case at ``alpha_deg`` degrees, integrated from its
        prediction at the section's faces: one row a member, in order; NaN for both where that
        prediction, or the Cl or Cd from it, is not finite."""
        rows: list[tuple[float, float]] = []
        for predicted in self.predictions(found):
            cl = cd = math.nan
            if np.isfinite(predicted.faces).all():
                cl, cd = s2train.lift_drag(found.area, alpha_deg, predicted.faces)
                if not (math.isfinite(cl) and math.isfinite(cd)):
                    cl = cd = math.nan
            rows.append((cl, cd))
        return np.array(rows)


def load(folder: Path, record: Mapping[str, Any], device: torch.device) -> Ensemble:
    """S2 as its fit's ``record`` names it, its members read from ``folder`` onto ``device`` (none
    by default: S2's judged and searched predictions are made on the GPU): each file's bytes
    refused unless their SHA-256 is the record's, and the member read from those bytes, not from
    the file again; the record refused unless it names members 0 to 4 in turn."""
    entries = list(record["members"])
    if [entry["member"] for entry in entries] != list(range(s2.MEMBERS)):
        raise ValueError(
            f"S2's record names members {[e['member'] for e in entries]}, not "
            f"members 0 to {s2.MEMBERS - 1}"
        )
    nets: list[Transolver] = []
    for entry in entries:
        data = (folder / entry["file"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError(f"{entry['file']}: not the file its record names (its SHA-256)")
        # Training's own reader: torch.load takes a file's bytes as it takes its path.
        nets.append(s2train.load(cast(Path, io.BytesIO(data)), record["size"], device))
    recipe = record["recipe"]
    return Ensemble(
        nets=tuple(nets),
        scalings=s2.Scalings.from_json(record["scaling"]),
        box=s2.BOXES[recipe["box"]],
        precision=recipe["precision"],
        device=device,
    )
