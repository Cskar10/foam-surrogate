"""The pre-registration's numbers (``prereg.md``), in numpy alone.

Each question's numbers and answer for one population of cases, as prereg.md fixes them: the error
bar, the Wilson and bootstrap intervals, questions 1 to 3 over a set's cases, question 4's band
and the duplicates among its candidates, and the numbers reported without an answer. A caller
gives each function the cases of one set, or of its unflagged ones, in the manifest's order
(prereg, "Which cases enter each number"); ``studies/surrogates/judge.py`` reads the committed
files and calls them. A missing value (no U_num, no phi_ext) is NaN.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cache
from statistics import NormalDist

import numpy as np
from numpy.typing import NDArray

from foam_surrogate.scalar import DRAG_TOLERANCE, LIFT_TOLERANCE, Gate, fails, finite

Array = NDArray[np.float64]
Mask = NDArray[np.bool_]

#: The normal distribution's 97.5th percentile, for a 95% Wilson interval.
Z = NormalDist().inv_cdf(0.975)
#: The bootstrap: this many resamples, drawn by a generator seeded so, fresh for each interval.
RESAMPLES = 10_000
SEED = 2026
#: With fewer cases than this, question 1 gives |E|/U's maximum instead of its 95th percentile.
PERCENTILE_CASES = 20
#: Question 3 gives an AUROC, and an answer, only with at least this many failures and others.
CLASS_CASES = 5
#: Question 4: a candidate this close to an earlier one in every scaled input takes its solve.
SAME_DESIGN = 0.001
#: Question 4's comparison case: the training case at least this thick with the highest L/D.
COMPARISON_THICKNESS = 0.12


def error_bar(u_num: Array, u_it_ratio: Array, tail_ratio: Array) -> Array:
    """Each value's error bar U = sqrt(U_num^2 + U_it^2) (prereg, "The error bar"), NaN where it
    has no U_num. U_it is the larger of foam-verify's u_it and the change over the last third of
    the fine run, which the manifest gives as ratios to U_num, or the change alone where
    foam-verify gave no u_it. A value with U_num and no change has no rule, and is refused."""
    if np.any(np.isfinite(u_num) & np.isnan(tail_ratio)):
        raise ValueError("a value has U_num and no change over the last third of its run")
    ratio = np.where(np.isnan(u_it_ratio), tail_ratio, np.fmax(u_it_ratio, tail_ratio))
    return u_num * np.sqrt(1.0 + ratio**2)


@dataclass(frozen=True)
class Share:
    """A share of the cases it counts with Wilson's 95% interval, without continuity correction
    (prereg, "How the intervals are worked out"); the cases left out are counted beside it. With
    no case to count it has no value."""

    count: int
    cases: int
    left_out: int
    value: float | None
    low: float | None
    high: float | None


def share(counted: Mask, left_out: int = 0) -> Share:
    """The share of the cases in ``counted`` that are True."""
    n, k = len(counted), int(np.count_nonzero(counted))
    if n == 0:
        return Share(k, n, left_out, None, None, None)
    p = k / n
    scale = 1.0 + Z * Z / n
    centre = (p + Z * Z / (2 * n)) / scale
    half = Z * math.sqrt(p * (1.0 - p) / n + Z * Z / (4 * n * n)) / scale
    low = 0.0 if k == 0 else centre - half
    high = 1.0 if k == n else centre + half
    return Share(k, n, left_out, p, low, high)


@dataclass(frozen=True)
class Estimate:
    """A median, percentile, mean or difference over the cases it takes, with the 95% interval of
    the bootstrap (prereg, "How the intervals are worked out"); the cases left out are counted
    beside it. With no case to take it has no value."""

    value: float | None
    low: float | None
    high: float | None
    cases: int
    left_out: int


@cache
def resamples(n: int) -> NDArray[np.int64]:
    """The bootstrap's indices for n cases, one resample to a row: a fresh
    ``numpy.random.default_rng(2026)`` draws ``rng.integers(0, n, n)`` 10,000 times in turn. Each
    interval over n cases takes these same rows, as a fresh generator would draw them."""
    rng = np.random.default_rng(SEED)
    rows = np.stack([rng.integers(0, n, n) for _ in range(RESAMPLES)])
    rows.flags.writeable = False
    return rows


@cache
def class_resamples(first: int, second: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """The bootstrap's indices for two classes of cases resampled apart, keeping their counts:
    each resample draws the first class's indices, then the second's, from one fresh generator
    (question 3: the failures, then the others)."""
    rng = np.random.default_rng(SEED)
    a: list[NDArray[np.int64]] = []
    b: list[NDArray[np.int64]] = []
    for _ in range(RESAMPLES):
        a.append(rng.integers(0, first, first))
        b.append(rng.integers(0, second, second))
    rows = np.stack(a), np.stack(b)
    for part in rows:
        part.flags.writeable = False
    return rows


def ends(values: Array) -> tuple[float, float]:
    """The interval: the 2.5th and 97.5th percentiles of the resampled values, numpy's default."""
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


Statistic = Callable[..., Array]


def bootstrap(statistic: Statistic, *columns: Array, left_out: int = 0) -> Estimate:
    """``statistic`` of the cases, given one array per column (a case's values in each, paired by
    case), with its interval: every column is resampled with the same indices. ``statistic``
    takes each column with the cases on its last axis, and is given all the resamples at once."""
    n = len(columns[0])
    if n == 0:
        return Estimate(None, None, None, 0, left_out)
    rows = resamples(n)
    low, high = ends(statistic(*(column[rows] for column in columns)))
    return Estimate(float(statistic(*columns)), low, high, n, left_out)


def bootstrap_classes(statistic: Statistic, first: Array, second: Array) -> Estimate:
    """``statistic`` of two classes of cases with its interval, each class resampled apart and
    keeping its count (``class_resamples``)."""
    if len(first) == 0 or len(second) == 0:
        return Estimate(None, None, None, len(first) + len(second), 0)
    a, b = class_resamples(len(first), len(second))
    low, high = ends(statistic(first[a], second[b]))
    return Estimate(float(statistic(first, second)), low, high, len(first) + len(second), 0)


def auroc(failures: Array, others: Array) -> Array:
    """The AUROC of a score for ranking the failures above the others: the Mann-Whitney statistic,
    the share of the pairs of a failure and another in which the failure scores higher, a tie
    counted as half (prereg, question 3). The cases are on the last axis; rows of resamples are
    taken a block at a time."""
    if failures.ndim == 1:
        a, b = failures[:, None], others[None, :]
        pairs = len(failures) * len(others)
        wins, ties = np.count_nonzero(a > b), np.count_nonzero(a == b)
        return np.asarray((wins + 0.5 * ties) / pairs, dtype=float)
    out = np.empty(failures.shape[0])
    for start in range(0, failures.shape[0], 1000):
        a = failures[start : start + 1000, :, None]
        b = others[start : start + 1000, None, :]
        out[start : start + 1000] = np.mean(a > b, axis=(1, 2)) + 0.5 * np.mean(a == b, axis=(1, 2))
    return out


def median(values: Array) -> Array:
    return np.median(values, axis=-1)


def percentile_95(values: Array) -> Array:
    return np.percentile(values, 95, axis=-1)


def mean(values: Array) -> Array:
    return np.mean(values, axis=-1)


@dataclass(frozen=True)
class Question1:
    """Question 1 on a quantity and a population of cases (prereg, "Question 1")."""

    cases: int
    #: |E| <= U, over the cases with a U.
    within_error_bar: Share
    #: |E|/U's median, over the cases with a U: the answer is read from it.
    ratio_median: Estimate
    #: |E|/U's 95th percentile, or its maximum, without an interval, below 20 cases with a U.
    ratio_high: Estimate
    ratio_high_is: str
    #: U's median, in Cl for lift and in per cent of phi1 for drag.
    u_median: Estimate
    #: |E| within the engineering tolerance, over every case.
    within_tolerance: Share
    #: |S - phi_ext| < |phi1 - phi_ext|, over the cases with a phi_ext.
    closer_than_fine: Share
    #: "bigger" if the median of |E|/U exceeds 1, "not bigger" otherwise; None with no U.
    answer: str | None


def ratios(predicted: Array, fine: Array, u: Array) -> Array:
    """|E|/U over the cases with a U, in the manifest's order."""
    finite(predicted, fine)
    with_u = np.isfinite(u)
    return np.abs(predicted - fine)[with_u] / u[with_u]


def ratio_median(predicted: Array, fine: Array, u: Array) -> Estimate:
    """The median of |E|/U over the cases with a U, with its interval: question 1's answer is read
    from it, and each member of an ensemble and each fit of the learning curve are reported by
    it."""
    found = ratios(predicted, fine, u)
    return bootstrap(median, found, left_out=len(fine) - len(found))


def question1(predicted: Array, fine: Array, u: Array, phi_ext: Array, quantity: str) -> Question1:
    """Question 1's numbers for lift or drag: the predictions S, the fine-grid values phi1, their
    error bars U and their extrapolated values phi_ext, NaN where a case has none."""
    error = np.abs(predicted - fine)
    n = len(error)
    with_u = np.isfinite(u)
    ratio = ratios(predicted, fine, u)
    left = n - len(ratio)
    ratio_median = bootstrap(median, ratio, left_out=left)
    if len(ratio) >= PERCENTILE_CASES:
        ratio_high, high_is = bootstrap(percentile_95, ratio, left_out=left), "95th percentile"
    else:
        largest = float(ratio.max()) if len(ratio) else None
        ratio_high, high_is = Estimate(largest, None, None, len(ratio), left), "maximum"
    size = u[with_u] if quantity == "Cl" else 100.0 * u[with_u] / np.abs(fine[with_u])
    with_ext = np.isfinite(phi_ext)
    closer = np.abs(predicted - phi_ext)[with_ext] < np.abs(fine - phi_ext)[with_ext]
    answer = None
    if ratio_median.value is not None:
        answer = "bigger" if ratio_median.value > 1.0 else "not bigger"
    return Question1(
        cases=n,
        within_error_bar=share(error[with_u] <= u[with_u], left_out=left),
        ratio_median=ratio_median,
        ratio_high=ratio_high,
        ratio_high_is=high_is,
        u_median=bootstrap(median, size, left_out=left),
        within_tolerance=share(~fails(predicted, fine, quantity)),
        closer_than_fine=share(closer, left_out=n - len(closer)),
        answer=answer,
    )


def sd(values: Array) -> Array:
    return np.std(values, axis=-1, ddof=1)


def mean_abs_apart(a: Array, b: Array) -> Array:
    return np.mean(np.abs(a), axis=-1) - np.mean(np.abs(b), axis=-1)


def sd_apart(a: Array, b: Array) -> Array:
    return sd(a) - sd(b)


def mean_apart(a: Array, b: Array) -> Array:
    return mean(a) - mean(b)


@dataclass(frozen=True)
class Question2:
    """Question 2 on a quantity and a population of cases (prereg, "Question 2"): a surrogate
    trained on a grid's values against that grid's own values, both against phi_ext, over the
    cases with a phi_ext. e_S = S - phi_ext and e_C = phi_grid - phi_ext."""

    cases: int
    left_out: int
    #: |e_S| < |e_C|.
    closer: Share
    #: The bias of each: the mean of e_S and of e_C.
    mean_surrogate: Estimate
    mean_grid: Estimate
    #: The scatter of each: the standard deviation of e_S and of e_C (ddof = 1), without an
    #: interval, which the prereg gives only to their difference.
    sd_surrogate: float | None
    sd_grid: float | None
    mean_abs_surrogate: Estimate
    mean_abs_grid: Estimate
    #: mean |e_S| - mean |e_C|, the two resampled together: the answer is read from its interval.
    mean_abs_difference: Estimate
    #: sd(e_S) - sd(e_C) and mean e_S - mean e_C: the hypothesis is read from theirs.
    sd_difference: Estimate
    mean_difference: Estimate
    answer: str | None
    hypothesis: str | None


def question2(predicted: Array, phi_grid: Array, phi_ext: Array, decide: bool = True) -> Question2:
    """Question 2's numbers for lift or drag: the predictions S of the surrogate trained on a
    grid's values, that grid's own values and phi_ext, NaN where a case has none. With ``decide``
    (the coarse grid on the test set) the answer and the hypothesis; without it (the medium grid,
    and the out-of-range sets), the numbers alone."""
    finite(predicted, phi_grid)
    taken = np.isfinite(phi_ext)
    e_s, e_c = (predicted - phi_ext)[taken], (phi_grid - phi_ext)[taken]
    n, left = len(e_s), len(phi_ext) - len(e_s)
    scatter = n >= 2  # a standard deviation with ddof = 1 needs two cases
    sd_difference = (
        bootstrap(sd_apart, e_s, e_c, left_out=left)
        if scatter
        else Estimate(None, None, None, n, left)
    )
    found = Question2(
        cases=n,
        left_out=left,
        closer=share(np.abs(e_s) < np.abs(e_c), left_out=left),
        mean_surrogate=bootstrap(mean, e_s, left_out=left),
        mean_grid=bootstrap(mean, e_c, left_out=left),
        sd_surrogate=float(sd(e_s)) if scatter else None,
        sd_grid=float(sd(e_c)) if scatter else None,
        mean_abs_surrogate=bootstrap(mean, np.abs(e_s), left_out=left),
        mean_abs_grid=bootstrap(mean, np.abs(e_c), left_out=left),
        mean_abs_difference=bootstrap(mean_abs_apart, e_s, e_c, left_out=left),
        sd_difference=sd_difference,
        mean_difference=bootstrap(mean_apart, e_s, e_c, left_out=left),
        answer=None,
        hypothesis=None,
    )
    if not decide:
        return found
    return replace(
        found,
        answer=compared(found.mean_abs_difference),
        hypothesis=averaged_out(found.sd_difference, found.mean_difference),
    )


def compared(difference: Estimate) -> str | None:
    """Question 2's answer, from the interval of mean |e_S| - mean |e_C|: the surrogate beats the
    coarse CFD if it lies below zero, is worse if it lies above, and otherwise no difference is
    shown; an interval that ends at zero lies on neither side. None without an interval."""
    if difference.low is None or difference.high is None:
        return None
    if difference.high < 0.0:
        return "beats the coarse CFD"
    if difference.low > 0.0:
        return "worse than the coarse CFD"
    return "no difference shown"


def averaged_out(spread: Estimate, shift: Estimate) -> str | None:
    """Question 2's hypothesis: supported if the interval of sd(e_S) - sd(e_C) lies below zero and
    that of mean e_S - mean e_C contains zero, its ends included. None without both intervals."""
    if spread.high is None or shift.low is None or shift.high is None:
        return None
    held = spread.high < 0.0 and shift.low <= 0.0 <= shift.high
    return "supported" if held else "not supported"


@dataclass(frozen=True)
class Signal:
    """A signal of question 3 on the predictions of a set: its catch rate, the share of the
    failing predictions it flags (where some fail), its false-alarm rate, the share of the others
    it flags (where some do not), and the AUROC of its score for ranking the failures above the
    others (with at least 5 of each)."""

    catch: Share | None
    false_alarm: Share | None
    auroc: Estimate | None


@dataclass(frozen=True)
class Question3:
    """Question 3 on a quantity and a population of cases (prereg, "Question 3")."""

    cases: int
    failing: int
    others: int
    #: The gate, scored on its flag and on the AUROC of its score g; None with no gate.
    gate: Signal | None
    #: The AUROCs of the spread and of the distance alone.
    sigma: Estimate | None
    distance: Estimate | None
    #: Signals scored beside the gate, outside g and the answer (S2's OODGuard).
    extra: dict[str, Signal]
    #: "knows when it is wrong" if the interval of g's AUROC lies above 0.5, "not shown to rank
    #: its failures" otherwise; None without a gate, or with fewer than 5 failures or others.
    answer: str | None


def signal(score: Array, flag: Mask | None, failed: Mask) -> Signal:
    """A signal's rates at its flag and the AUROC of its score, the failures and the others
    resampled apart for its interval."""
    failures, others = score[failed], score[~failed]
    catch = share(flag[failed]) if flag is not None and len(failures) else None
    false_alarm = share(flag[~failed]) if flag is not None and len(others) else None
    ranked = len(failures) >= CLASS_CASES and len(others) >= CLASS_CASES
    return Signal(
        catch, false_alarm, bootstrap_classes(auroc, failures, others) if ranked else None
    )


def question3(
    predicted: Array,
    fine: Array,
    sigma: Array,
    distance: Array,
    gate: Gate | None,
    quantity: str,
    extra: dict[str, tuple[Array, Mask]] | None = None,
) -> Question3:
    """Question 3's numbers for lift or drag: the predictions S, the fine-grid values phi1, each
    prediction's spread and distance, and the gate set on the validation set (None if every
    validation prediction failed). ``extra`` maps another signal's name to its score and flag."""
    failed = fails(predicted, fine, quantity)
    finite(sigma, distance, *(score for score, _ in (extra or {}).values()))
    scored = None
    if gate is not None:
        scored = signal(gate.score(sigma, distance), gate.flags(sigma, distance), failed)
    alone = {
        name: signal(values, None, failed).auroc
        for name, values in (("sigma", sigma), ("d", distance))
    }
    others = {name: signal(score, flag, failed) for name, (score, flag) in (extra or {}).items()}
    answer = None
    if scored is not None and scored.auroc is not None and scored.auroc.low is not None:
        answer = (
            "knows when it is wrong" if scored.auroc.low > 0.5 else "not shown to rank its failures"
        )
    return Question3(
        cases=len(failed),
        failing=int(np.count_nonzero(failed)),
        others=int(np.count_nonzero(~failed)),
        gate=scored,
        sigma=alone["sigma"],
        distance=alone["d"],
        extra=others,
        answer=answer,
    )


def band(cl: float, cd: float) -> tuple[float, float]:
    """Question 4's band about a prediction of lift and drag: the smallest and the largest of
    (cl +- 0.01) k / cd with k = 0.98 or 1.02, the L/D of every lift within 0.01 of the predicted
    one and every drag that the predicted drag is within 2% of."""
    corners = [
        (cl + sign * LIFT_TOLERANCE) * k / cd
        for sign in (-1.0, 1.0)
        for k in (1.0 - DRAG_TOLERANCE, 1.0 + DRAG_TOLERANCE)
    ]
    return min(corners), max(corners)


def survives(verified_cl: float, verified_cd: float, cl: float, cd: float) -> bool:
    """Whether a candidate survives: its verified L/D lies within the band about its predicted
    lift and drag, ends included."""
    low, high = band(cl, cd)
    return low <= verified_cl / verified_cd <= high


def solves(scaled: Array) -> list[int]:
    """For each of question 4's candidates, in the order they are solved, the candidate whose
    solve it takes: its own, or, where it lies within 0.001 of an earlier one in every scaled
    input, the solve of the first such."""
    taken: list[int] = []
    for k in range(len(scaled)):
        near = [j for j in range(k) if np.all(np.abs(scaled[j] - scaled[k]) <= SAME_DESIGN)]
        taken.append(taken[near[0]] if near else k)
    return taken


def best_lift_to_drag(t: Array, cl: Array, cd: Array) -> int:
    """Question 4's comparison: the index of the training case with t of 12% or more and the
    highest fine-grid L/D, the first of them on a tie."""
    eligible = np.flatnonzero(t >= COMPARISON_THICKNESS)
    ratio = cl[eligible] / cd[eligible]
    return int(eligible[np.argmax(ratio)])


def ranks(values: Array) -> Array:
    """Each value's rank from 1, ties at the mean of the ranks they span."""
    order = np.argsort(values, kind="stable")
    ranked = np.empty(len(values))
    ranked[order] = np.arange(1, len(values) + 1)
    for value in np.unique(values):
        tied = values == value
        ranked[tied] = ranked[tied].mean()
    return ranked


def spearman(predicted: Array, fine: Array) -> Estimate:
    """Spearman's rank correlation over the cases: the Pearson correlation of the two columns'
    ranks, ties at their mean rank. Reported without an interval, as prereg.md gives it; with no
    value where it is not defined, with fewer than two cases or a column all of one value."""
    finite(predicted, fine)
    a, b = ranks(predicted) - (len(predicted) + 1) / 2, ranks(fine) - (len(fine) + 1) / 2
    scale = math.sqrt(float(np.sum(a * a)) * float(np.sum(b * b)))
    value = float(np.sum(a * b)) / scale if scale > 0.0 else None
    return Estimate(value, None, None, len(predicted), 0)


#: The band S +- 1.96 sigma whose coverage is measured.
COVERAGE_WIDTH = 1.96


def coverage(predicted: Array, fine: Array, sigma: Array) -> Share:
    """The empirical coverage of S +- 1.96 sigma: the share of cases with |E| <= 1.96 sigma."""
    finite(predicted, fine, sigma)
    return share(np.abs(predicted - fine) <= COVERAGE_WIDTH * sigma)


def relative_l2(predicted: Array, fine: Array) -> float:
    """A field's error on a case: the L2 norm of S - phi1 over the points, over that of phi1,
    unweighted."""
    finite(predicted, fine)
    return float(np.linalg.norm(predicted - fine) / np.linalg.norm(fine))


def break_even(upfront: float, case: float, prediction: float) -> float | None:
    """The number of predictions at which a surrogate has cost less than the CFD,
    N = C_up / (C_case - C_inf), all in core-hours; None if a prediction costs as much as a case
    or more, when it never does."""
    if case <= prediction:
        return None
    return upfront / (case - prediction)


@dataclass(frozen=True)
class Moment:
    """The moment's numbers, without a tolerance or an answer (prereg, "Also reported")."""

    #: The median |E| over every case.
    error: Estimate
    #: The median |E| / U_num over the cases whose moment has a U_num.
    ratio: Estimate


def moment(predicted: Array, fine: Array, u_num: Array) -> Moment:
    """The moment's median |E|, and its median |E| / U_num, NaN where a case has no U_num."""
    finite(predicted, fine)
    error = np.abs(predicted - fine)
    with_u = np.isfinite(u_num)
    ratio = error[with_u] / u_num[with_u]
    return Moment(
        bootstrap(median, error), bootstrap(median, ratio, left_out=len(error) - len(ratio))
    )
