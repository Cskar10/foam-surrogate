"""S2's five members as one surrogate (prereg.md, "The surrogates"): each read from its file's
bytes, refused unless their SHA-256 is the one its fit's record names, and given all of a case's
points at once, in the precision it was trained in, each member's Cl and Cd integrated from its
prediction at the section's faces; none, as for a validation case (``s2fit.py``), where that
prediction or the Cl or Cd from it is not finite. Its prediction takes no random draw: it is the
members' mean, and its spread their standard deviation (``scalar.ensemble``), worked out by its
callers; neither is finite where a member's Cl and Cd are not.

S2's OODGuard (prereg.md, question 3) is one PhysicsNeMo ``OODGuard`` a member (``Guards``),
filled with that member's latents of the training cases and held on the CPU: a case's score is
the mean over the members of each guard's ``score_geometry`` of the member's latent for it, and
the case is flagged when that exceeds the mean of the members' thresholds.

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
from physicsnemo.experimental.guardrails.embedded import OODGuard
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

    def outputs(self, found: s2.Points, alpha_deg: float) -> tuple[s2.Array, s2.Array]:
        """Each member's Cl and Cd for a case at ``alpha_deg`` degrees, integrated from its
        prediction at the section's faces (NaN for both where that prediction, or the Cl or Cd
        from it, is not finite), and its latent (``s2train.Prediction``'s): one row a member, in
        order, from one prediction each."""
        rows: list[tuple[float, float]] = []
        latents: list[s2.Array] = []
        for predicted in self.predictions(found):
            cl = cd = math.nan
            if np.isfinite(predicted.faces).all():
                cl, cd = s2train.lift_drag(found.area, alpha_deg, predicted.faces)
                if not (math.isfinite(cl) and math.isfinite(cd)):
                    cl = cd = math.nan
            rows.append((cl, cd))
            latents.append(predicted.latent)
        return np.array(rows), np.array(latents)

    def coefficients(self, found: s2.Points, alpha_deg: float) -> s2.Array:
        """Each member's Cl and Cd for a case at ``alpha_deg`` degrees (``outputs``'): one row a
        member, in order; NaN for both where its prediction at the faces, or the Cl or Cd from it,
        is not finite."""
        return self.outputs(found, alpha_deg)[0]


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


#: Each member's OODGuard as prereg.md builds it, but for its buffer, which holds the training
#: cases' latents (500), and their width (256 features, the members' width): a case's 10 nearest
#: training latents, and a threshold of 1.5 times the 99th percentile of the training latents' own.
KNN_K = 10
SENSITIVITY = 1.5
GUARD = {"knn_k": KNN_K, "sensitivity": SENSITIVITY}


@dataclass(frozen=True, eq=False)
class Guards:
    """S2's OODGuard: one PhysicsNeMo ``OODGuard`` a member, filled by ``collect`` with that
    member's latents of the training cases, in order, and its threshold from
    ``compute_threshold``: 1.5 times the 99th percentile of each training latent's mean distance
    to its 10 nearest others, each latent first divided by its length plus 1e-8 (PhysicsNeMo's
    scaling to unit length). Held on the CPU, where PhysicsNeMo's
    nearest-neighbour search is SciPy's exact one (on the GPU, without cuML, it would be its own
    in float32), and its global bounds check left off (prereg.md, question 3)."""

    guards: tuple[OODGuard, ...]

    @classmethod
    def fill(cls, latents: s2.Array) -> Guards:
        """The guards of ``latents`` (members, training cases, 256): each member's latents of the
        training cases, in their order."""
        guards: list[OODGuard] = []
        for member in latents:
            guard: Any = OODGuard(
                buffer_size=len(member),
                geometry_embed_dim=member.shape[1],
                knn_k=KNN_K,
                sensitivity=SENSITIVITY,
            )
            guard.collect(geometry_latent=torch.from_numpy(np.asarray(member, dtype=np.float64)))
            guard.compute_threshold()
            guards.append(guard)
        return cls(tuple(guards))

    def thresholds(self) -> s2.Array:
        """Each member's threshold, in order."""
        return np.array([float(cast(Any, guard).knn_threshold) for guard in self.guards])

    def score(self, latents: s2.Array) -> float:
        """A case's score from each member's latent for it (members, 256): the mean over the
        members of each guard's ``score_geometry``, the mean distance from the member's latent to
        its 10 nearest training latents, each divided by its length plus 1e-8."""
        if len(latents) != len(self.guards):
            raise ValueError(f"{len(latents)} latents for {len(self.guards)} members' guards")
        scores: list[float] = []
        for guard, latent in zip(self.guards, latents, strict=True):
            given = torch.from_numpy(np.asarray(latent, dtype=np.float64)[None])
            scores.append(float(cast(Any, guard).score_geometry(given)[0]))
        return float(np.mean(scores))

    def flags(self, score: float) -> bool:
        """Whether a case of score ``score`` is flagged: above the mean of the members'
        thresholds."""
        return score > float(np.mean(self.thresholds()))

    def save(self, path: Path) -> None:
        """The guards as PyTorch holds them (each one's latents, pointer and threshold)."""
        torch.save({"settings": GUARD, "guards": [g.state_dict() for g in self.guards]}, path)

    @classmethod
    def load(cls, path: Path, sha256: str) -> Guards:
        """The guards of a file written by ``save``, refused unless its SHA-256 is ``sha256``,
        read from the bytes checked."""
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != sha256:
            raise ValueError(f"{path.name}: not the file its record names (its SHA-256)")
        saved = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        if saved["settings"] != GUARD:
            raise ValueError(f"{path.name}: guards of {saved['settings']}, not {GUARD}")
        guards: list[OODGuard] = []
        for state in saved["guards"]:
            buffer, width = state["geo_embeddings"].shape
            guard: Any = OODGuard(
                buffer_size=buffer, geometry_embed_dim=width, knn_k=KNN_K, sensitivity=SENSITIVITY
            )
            guard.load_state_dict(state)
            guards.append(guard)
        return cls(tuple(guards))
