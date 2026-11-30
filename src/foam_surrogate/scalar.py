"""The scalar surrogates' rules from the pre-registration (``prereg.md``), in numpy alone.

S0 (a Gaussian process per quantity) and S1 (an ensemble of five MLPs) take five inputs: the
maximum camber m, its position p, the thickness t, the angle of attack in degrees and log10 of the
Reynolds number, each mapped to [0, 1] by its extremes over the training cases and not clipped.
This module holds what the prereg fixes around the fits: those inputs and their scaling, question
3's distance, S1's grid and the rule that picks from it, an ensemble's prediction and spread, the
engineering tolerance and the trust gate's thresholds. The fits need scikit-learn and PyTorch (the
[ml] extra) and are in ``studies/surrogates/fit.py``; with these rules apart, CI, which installs
neither, tests them.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from foam_surrogate.geometry import R230, Naca5

Array = NDArray[np.float64]

#: The inputs, in their column order.
INPUTS = ("m", "p", "t", "alpha_deg", "log10_reynolds")
#: The quantities S0 and S1 predict, in their column order.
QUANTITIES = ("Cl", "Cd", "Cm")
#: The engineering tolerance (prereg, question 1): absolute for lift, a share of |phi1| for drag.
LIFT_TOLERANCE = 0.01
DRAG_TOLERANCE = 0.02


def mean_line_peak() -> tuple[float, float]:
    """The NACA 230 mean line's maximum camber and its position, in chords.

    Ahead of x = r the mean line is k1/6 (x^3 - 3 r x^2 + r^2 (3 - r) x), whose slope is zero at
    x = r (1 - sqrt(r / 3)); ``Naca5`` gives the height there. A 230xx case has no m or p of its
    own, and S0, S1 and question 3's distance take these (prereg, "The data").
    """
    x = R230 * (1.0 - math.sqrt(R230 / 3.0))
    height = Naca5(0.12).camber(np.array([x]))[0]
    return float(height[0]), x


def inputs(rows: Iterable[Mapping[str, str]]) -> Array:
    """The five inputs of rows laid out as ``design.csv``'s, one row each.

    A row with neither m nor p (the 230xx set) takes the 230 mean line's peak; a row with one of
    them and not the other is refused.
    """
    peak = mean_line_peak()
    out: list[list[float]] = []
    for row in rows:
        if bool(row["m"]) != bool(row["p"]):
            raise ValueError(f"a row needs both m and p or neither: {dict(row)!r}")
        m, p = (float(row["m"]), float(row["p"])) if row["m"] else peak
        out.append(
            [m, p, float(row["t"]), float(row["alpha_deg"]), math.log10(float(row["reynolds"]))]
        )
    return np.array(out, dtype=float).reshape(-1, len(INPUTS))


@dataclass(frozen=True, eq=False)
class Scaling:
    """Each input mapped to [0, 1] by its minimum and maximum over the training cases, and not
    clipped: a value outside the training range maps outside [0, 1]."""

    low: Array
    high: Array

    @classmethod
    def of(cls, train: Array) -> Scaling:
        return cls(train.min(axis=0), train.max(axis=0))

    def __call__(self, x: Array) -> Array:
        return (x - self.low) / (self.high - self.low)


#: Question 3's distance: the mean over this many nearest training cases.
NEAREST = 5


def distance(cases: Array, train: Array, nearest: int = NEAREST) -> Array:
    """Question 3's distance d: for each case, the mean Euclidean distance from its scaled inputs
    to those of its ``nearest`` nearest training cases."""
    apart = np.linalg.norm(cases[:, None, :] - train[None, :, :], axis=2)
    return np.sort(apart, axis=1)[:, :nearest].mean(axis=1)


def score(predicted: Array, actual: Array, std: Array) -> float:
    """S1's selection score: the mean of the RMSEs of lift and of drag over the validation cases,
    each in the training set's standard deviation of that output. The columns are lift, drag and
    moment; moment is not scored."""
    rmse = np.sqrt(np.mean(((predicted - actual) / std) ** 2, axis=0))
    return float((rmse[0] + rmse[1]) / 2.0)


@dataclass(frozen=True, order=True)
class Config:
    """A point of S1's grid. Its fields are in the tie-break's order: depth, width, learning rate
    and weight decay, each ascending (prereg, "The surrogates")."""

    depth: int
    width: int
    lr: float
    weight_decay: float


#: S1's grid: 2 or 3 hidden layers, 64, 128 or 256 wide, a learning rate of 0.0003 or 0.001 and a
#: weight decay of 0 or 0.0001.
GRID = tuple(
    Config(depth, width, lr, decay)
    for depth in (2, 3)
    for width in (64, 128, 256)
    for lr in (0.0003, 0.001)
    for decay in (0.0, 0.0001)
)
#: S1's ensemble: members 0 to 4, each trained by full-batch Adam for this many epochs.
MEMBERS = 5
EPOCHS = 5000


def pick(scores: Mapping[Config, float | None]) -> Config:
    """The configuration with the lowest score. One scored None, because a member's loss was not
    finite, is left out, and a tie goes to the configuration that comes first in ``Config``'s
    order."""
    scored = [(value, config) for config, value in scores.items() if value is not None]
    if not scored:
        raise ValueError("no configuration has every member's loss finite")
    return min(scored)[1]


def ensemble(members: Array) -> tuple[Array, Array]:
    """An ensemble's prediction and spread: its members' mean and their standard deviation with
    ddof = 1, over the first axis, one member to a row."""
    return members.mean(axis=0), members.std(axis=0, ddof=1)


def finite(*values: Array) -> None:
    """Refuse a value that is not finite. Compared with a tolerance or a threshold, NaN would pass
    or drop a signal without a word; the prereg has no rule for it, so it stops the count."""
    if not all(np.isfinite(v).all() for v in values):
        raise ValueError("a value is not finite")


def fails(predicted: Array, fine: Array, quantity: str) -> NDArray[np.bool_]:
    """Question 3's failure: an error |S - phi1| beyond the engineering tolerance, 0.01 for lift
    and 2% of |phi1| for drag. A prediction at the tolerance passes."""
    finite(predicted, fine)
    error = np.abs(predicted - fine)
    if quantity == "Cl":
        return error > LIFT_TOLERANCE
    if quantity == "Cd":
        return error > DRAG_TOLERANCE * np.abs(fine)
    raise ValueError(f"only Cl and Cd have a tolerance, not {quantity!r}")


@dataclass(frozen=True)
class Gate:
    """Question 3's trust gate: thresholds on the spread sigma and on the distance d."""

    sigma: float
    distance: float

    def score(self, sigma: Array, distance: Array) -> Array:
        """g = max(sigma / sigma_95, d / d_95), a threshold of zero leaving its signal out (g is
        zero with both out)."""
        finite(sigma, distance)
        parts = [
            values / threshold
            for values, threshold in ((sigma, self.sigma), (distance, self.distance))
            if threshold > 0.0
        ]
        if not parts:
            return np.zeros(np.broadcast(sigma, distance).shape)
        return np.max(np.stack(parts), axis=0)

    def flags(self, sigma: Array, distance: Array) -> NDArray[np.bool_]:
        """A prediction is flagged when g exceeds 1."""
        return self.score(sigma, distance) > 1.0


def gate(sigma: Array, distance: Array, failed: NDArray[np.bool_]) -> Gate | None:
    """The gate set on validation predictions: the 95th percentiles (numpy's default, linear) of
    sigma and of d over those that do not fail. With every one failing there is no gate."""
    finite(sigma, distance)
    kept = ~failed
    if not kept.any():
        return None
    return Gate(float(np.percentile(sigma[kept], 95)), float(np.percentile(distance[kept], 95)))
