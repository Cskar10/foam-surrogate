"""The pre-registration's numbers (``foam_surrogate.judge``) on hand-worked cases, each as prereg.md
fixes it: the error bar, the intervals, each question's numbers and answer, question 4's band and
the numbers reported without an answer."""

import math

import numpy as np
import pytest

from foam_surrogate import judge


def test_the_error_bar_adds_u_num_and_the_larger_iterative_part_by_root_sum_square():
    # U_num 0.004 and an iterative part of 0.75 U_num, 0.003: U is 0.005, a 3-4-5 triangle. The
    # iterative part is the larger ratio of the two (u_it's, then the change's), or the change's
    # alone where foam-verify gave no u_it.
    u = judge.error_bar(
        u_num=np.array([0.004, 0.004, 0.004, np.nan]),
        u_it_ratio=np.array([0.75, 0.25, np.nan, np.nan]),
        tail_ratio=np.array([0.25, 0.75, 0.75, np.nan]),
    )
    assert u[:3].tolist() == pytest.approx([0.005, 0.005, 0.005])
    assert math.isnan(u[3])  # no U_num, no U
    with pytest.raises(ValueError, match="change"):
        judge.error_bar(np.array([0.004]), np.array([0.5]), np.array([np.nan]))


def test_a_share_has_wilson_s_95_percent_interval_without_continuity_correction():
    share = judge.share(np.array([True] * 3 + [False] * 7), left_out=2)
    assert (share.count, share.cases, share.left_out) == (3, 10, 2)
    assert share.value == pytest.approx(0.3)
    # Wilson's interval for 3 of 10 is 0.1078 to 0.6032; with continuity correction it would be
    # 0.0809 to 0.6463.
    assert (share.low, share.high) == (
        pytest.approx(0.10779, abs=1e-4),
        pytest.approx(0.60322, abs=1e-4),
    )
    none, every = judge.share(np.zeros(5, dtype=bool)), judge.share(np.ones(5, dtype=bool))
    assert (none.low, none.high) == (0.0, pytest.approx(0.43448, abs=1e-4))
    assert (every.low, every.high) == (pytest.approx(0.56552, abs=1e-4), 1.0)
    empty = judge.share(np.zeros(0, dtype=bool), left_out=4)
    assert (empty.cases, empty.left_out, empty.value, empty.low, empty.high) == (
        0,
        4,
        None,
        None,
        None,
    )


def mean(values: np.ndarray) -> np.ndarray:
    return np.mean(values, axis=-1)


#: Square roots of primes: no two resamples' means coincide, so each end of an interval moves with
#: the seed, the number of resamples, the order of the draws and the percentile's method.
ROOTS = np.sqrt([2.0, 3.0, 5.0, 7.0, 11.0, 13.0, 17.0, 19.0, 23.0, 29.0, 31.0, 37.0, 41.0])


def test_an_interval_comes_from_10000_resamples_drawn_in_turn_by_a_fresh_generator_seeded_2026():
    # The ends below come from a loop written from prereg.md's words alone: rng =
    # numpy.random.default_rng(2026); 10,000 times, the means of values[rng.integers(0, n, n)];
    # their 2.5th and 97.5th percentiles, interpolated linearly.
    for _ in range(2):  # a fresh generator each time: the second interval is the first again
        found = judge.bootstrap(mean, ROOTS[:12], left_out=3)
        assert found.value == pytest.approx(3.7719822930882945, rel=1e-12)
        assert (found.low, found.high) == (
            pytest.approx(2.9301119940736124, rel=1e-12),
            pytest.approx(4.597803782869974, rel=1e-12),
        )
        assert (found.cases, found.left_out) == (12, 3)
    one = judge.bootstrap(mean, np.array([0.25]))
    assert (one.value, one.low, one.high) == (0.25, 0.25, 0.25)
    empty = judge.bootstrap(mean, np.zeros(0), left_out=2)
    assert (empty.value, empty.low, empty.high, empty.cases, empty.left_out) == (
        None,
        None,
        None,
        0,
        2,
    )


def test_two_columns_are_resampled_together_case_by_case():
    x = ROOTS[:8]
    y = x + np.array([0.3, -0.1, 0.2, 0.05, -0.2, 0.15, 0.1, -0.05])

    def apart(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.mean(np.abs(a), axis=-1) - np.mean(np.abs(b), axis=-1)

    found = judge.bootstrap(apart, x, y)
    assert found.value == pytest.approx(-0.05625)
    # Resampled apart, the two columns would give -1.046 to 0.918.
    assert (found.low, found.high) == (pytest.approx(-0.1625), pytest.approx(0.05))


def test_two_classes_are_resampled_apart_drawing_the_first_s_indices_then_the_other_s():
    first, second = ROOTS[:6], ROOTS[6:]

    def apart(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return mean(a) - mean(b)

    found = judge.bootstrap_classes(apart, first, second)
    assert found.value == pytest.approx(-2.7535260502552297, rel=1e-12)
    # Drawing the second class's indices first would give -3.6266 to -1.8806.
    assert (found.low, found.high) == (
        pytest.approx(-3.619695199608663, rel=1e-12),
        pytest.approx(-1.894592383320878, rel=1e-12),
    )
    assert found.cases == 13


def test_the_auroc_is_the_mann_whitney_statistic_with_ties_counted_as_half():
    # Of the 6 pairs of a failure and another, 5 rank the failure above, and in 1 the two tie:
    # (5 + 0.5) / 6.
    failures, others = np.array([3.0, 1.0, 2.0]), np.array([1.0, 0.0])
    assert judge.auroc(failures, others) == pytest.approx(5.5 / 6.0)
    # It takes the resamples a row at a time; here the second row swaps the two classes.
    rows = judge.auroc(
        np.array([[3.0, 1.0, 2.0], [1.0, 0.0, 0.0]]), np.array([[1.0, 0.0], [3.0, 2.0]])
    )
    assert rows.tolist() == [pytest.approx(5.5 / 6.0), 0.0]


#: Lift and drag values in steps of 2^-10 (about 0.001): exact in binary, so that a tie or a value
#: at a bound is exactly one.
STEP = 2.0**-10


def test_question_1_s_numbers_and_answer_for_lift_on_cases_with_and_without_u_and_phi_ext():
    fine = STEP * np.array([512.0, 205.0, -307.0, 819.0, 102.0, 410.0])
    predicted = fine + STEP * np.array([3.0, 10.0, -10.0, 0.0, 31.0, -5.0])
    u = STEP * np.array([2.0, 5.0, np.nan, 1.0, 10.0, 10.0])
    phi_ext = STEP * np.array([514.0, np.nan, -312.0, 819.0, 125.0, 420.0])
    found = judge.question1(predicted, fine, u, phi_ext, "Cl")
    assert found.cases == 6
    # |E| <= U on the fourth and sixth of the five cases with a U.
    bar = found.within_error_bar
    assert (bar.count, bar.cases, bar.left_out) == (2, 5, 1)
    # |E|/U is 1.5, 2, 0, 3.1 and 0.5: a median of 1.5, and with fewer than 20 cases the maximum,
    # 3.1, which has no interval.
    assert (found.ratio_median.value, found.ratio_median.cases) == (pytest.approx(1.5), 5)
    assert found.ratio_median.low is not None
    assert found.ratio_high_is == "maximum"
    high = found.ratio_high
    assert (high.value, high.low, high.high, high.cases) == (pytest.approx(3.1), None, None, 5)
    assert found.u_median.value == pytest.approx(5.0 * STEP)  # in Cl
    # Only the fifth error, 31 steps, exceeds 0.01.
    tolerance = found.within_tolerance
    assert (tolerance.count, tolerance.cases, tolerance.left_out) == (5, 6, 0)
    # Closer to phi_ext than the fine grid: the first and fifth; the third and fourth are as far.
    closer = found.closer_than_fine
    assert (closer.count, closer.cases, closer.left_out) == (2, 5, 1)
    assert found.answer == "bigger"  # the median, 1.5, exceeds 1
    none = judge.question1(predicted, fine, np.full(6, np.nan), phi_ext, "Cl")
    assert (none.ratio_median.value, none.answer) == (None, None)


def test_question_1_takes_the_95th_percentile_from_20_cases_and_a_median_of_1_is_not_bigger():
    fine = np.full(20, 2.0**-7)  # a drag of 0.0078125
    u = np.full(20, 2.0**-13)  # 1.5625% of it
    ratio = np.array([k / 16 for k in range(1, 10)] + [1.0, 1.0] + [k / 16 for k in range(17, 26)])
    predicted = fine + ratio * u
    found = judge.question1(predicted, fine, u, np.full(20, np.nan), "Cd")
    assert found.ratio_median.value == 1.0
    assert found.answer == "not bigger"  # 1 does not exceed 1
    # The 95th percentile, interpolated linearly: 1.5 + 0.05 (1.5625 - 1.5).
    assert found.ratio_high_is == "95th percentile"
    assert found.ratio_high.value == pytest.approx(1.503125)
    assert found.ratio_high.low is not None and found.ratio_high.high is not None
    assert found.u_median.value == pytest.approx(1.5625)  # drag's U in per cent of phi1
    # |E| <= U up to the ratio 1; within 2% of phi1 up to the ratio 1.28.
    assert (found.within_error_bar.count, found.within_tolerance.count) == (11, 15)
    closer = found.closer_than_fine
    assert (closer.cases, closer.left_out, closer.value) == (0, 20, None)


def errors_about(phi_ext: np.ndarray, e_s: list[float], e_c: list[float]):
    """A coarse-trained surrogate's predictions and the coarse grid's values that are e_s and e_c
    steps from phi_ext."""
    return phi_ext + STEP * np.array(e_s), phi_ext + STEP * np.array(e_c)


def test_question_2_beats_the_coarse_grid_when_every_case_s_error_is_smaller():
    phi_ext = STEP * np.array([100.0, -50.0, 30.0, 200.0, -80.0, np.nan])
    predicted, coarse = errors_about(phi_ext, [1, -1, 0, 1, -1, 0], [4, 6, 5, 3, 7, 0])
    predicted[5], coarse[5] = 0.5, 0.4  # a case with no phi_ext is left out
    found = judge.question2(predicted, coarse, phi_ext)
    assert (found.cases, found.left_out) == (5, 1)
    assert (found.closer.count, found.closer.cases) == (5, 5)
    assert found.mean_surrogate.value == pytest.approx(0.0)
    assert found.mean_grid.value == pytest.approx(5.0 * STEP)
    assert found.sd_surrogate == pytest.approx(1.0 * STEP)  # ddof = 1: sqrt(4 / 4)
    assert found.sd_grid == pytest.approx(math.sqrt(10.0 / 4.0) * STEP)
    assert found.mean_abs_surrogate.value == pytest.approx(0.8 * STEP)
    assert found.mean_abs_grid.value == pytest.approx(5.0 * STEP)
    difference = found.mean_abs_difference
    assert difference.value == pytest.approx(-4.2 * STEP)
    assert difference.high is not None and difference.high < 0.0  # every resample's is negative
    assert found.answer == "beats the coarse CFD"
    # Its bias moved, from 5 steps to 0: the hypothesis (less scatter, the same bias) fails.
    assert found.mean_difference.high is not None and found.mean_difference.high < 0.0
    assert found.hypothesis == "not supported"


def test_two_candidates_0_001_apart_in_a_scaled_input_take_one_solve():
    # 0.001 exactly in m: one design. A little more: two.
    designs = np.array([[0.0, 0.5, 0.5, 0.5, 0.5], [0.001, 0.5, 0.5, 0.5, 0.5]])
    assert judge.solves(designs) == [0, 0]
    designs[1, 0] = 0.0011
    assert judge.solves(designs) == [0, 1]


def test_question_2_s_scatter_needs_two_cases_with_phi_ext_and_no_more():
    # Two cases with phi_ext: e_S 1 and 3 steps (sd sqrt(2)), e_C 4 and 6 (sd sqrt(2) too).
    phi_ext = STEP * np.array([100.0, -50.0, np.nan])
    predicted, coarse = errors_about(phi_ext, [1, 3, 0], [4, 6, 0])
    predicted[2], coarse[2] = 0.5, 0.4
    found = judge.question2(predicted, coarse, phi_ext)
    assert (found.cases, found.left_out) == (2, 1)
    assert found.sd_surrogate == pytest.approx(math.sqrt(2.0) * STEP)
    assert found.sd_grid == pytest.approx(math.sqrt(2.0) * STEP)
    assert found.sd_difference.value == pytest.approx(0.0, abs=1e-15)
    # One: no standard deviation with ddof = 1, and so no scatter's difference.
    one = judge.question2(predicted[:1], coarse[:1], phi_ext[:1])
    assert (one.sd_surrogate, one.sd_grid, one.sd_difference.value) == (None, None, None)
    assert (one.sd_difference.cases, one.sd_difference.left_out) == (1, 0)


def test_question_2_is_worse_when_every_case_s_error_is_larger():
    phi_ext = STEP * np.array([100.0, -50.0, 30.0, 200.0, -80.0])
    predicted, coarse = errors_about(phi_ext, [5, 7, 6, 5, 8], [4, 6, 5, 3, 7])
    found = judge.question2(predicted, coarse, phi_ext)
    assert found.mean_abs_difference.value == pytest.approx(1.2 * STEP)
    assert found.answer == "worse than the coarse CFD"


def test_question_2_reads_its_answer_at_the_interval_s_ends_not_at_the_difference_itself():
    # |e_S| - |e_C| is -1, -1, -1 and +1 steps: -0.5 steps, its interval -1 to +0.5 steps.
    phi_ext = STEP * np.array([100.0, -50.0, 30.0, 200.0])
    predicted, coarse = errors_about(phi_ext, [1, 1, 1, 1], [2, 2, 2, 0])
    found = judge.question2(predicted, coarse, phi_ext)
    difference = found.mean_abs_difference
    assert difference.value == pytest.approx(-0.5 * STEP)
    assert (difference.low, difference.high) == (pytest.approx(-STEP), pytest.approx(0.5 * STEP))
    assert found.answer == "no difference shown"


def test_question_2_s_hypothesis_holds_with_less_scatter_and_no_shift_and_no_difference_shown():
    # e_S = 5 + (e_C - 5) / 4: the same mean, a quarter of the scatter, and |e_S| - |e_C| spread
    # evenly about zero.
    e_c = [3.0, 7.0, 5.0, 1.0, 9.0, 2.0, 8.0, 4.0, 6.0, 5.0]
    e_s = [5.0 + (e - 5.0) / 4.0 for e in e_c]
    phi_ext = STEP * np.array([90.0, -40.0, 35.0, 210.0, -75.0, 12.0, 64.0, -9.0, 150.0, 3.0])
    predicted, coarse = errors_about(phi_ext, e_s, e_c)
    found = judge.question2(predicted, coarse, phi_ext)
    # |e_S| < |e_C| in 4 cases; in the two where both are 5 steps, neither is smaller.
    assert (found.closer.count, found.closer.cases) == (4, 10)
    assert found.mean_abs_difference.value == pytest.approx(0.0, abs=1e-15)
    assert found.answer == "no difference shown"
    assert found.sd_difference.value == pytest.approx(-0.75 * float(np.std(e_c, ddof=1)) * STEP)
    assert found.sd_difference.high is not None and found.sd_difference.high < 0.0
    low, high = found.mean_difference.low, found.mean_difference.high
    assert low is not None and high is not None and low <= 0.0 <= high
    assert found.hypothesis == "supported"
    # The medium grid and the out-of-range sets get the numbers without an answer.
    plain = judge.question2(predicted, coarse, phi_ext, decide=False)
    assert (plain.answer, plain.hypothesis) == (None, None)
    assert plain.mean_abs_difference == found.mean_abs_difference


def test_question_2_s_rules_take_an_interval_that_ends_at_zero_as_not_lying_beside_it():
    def interval(low: float | None, high: float | None) -> judge.Estimate:
        return judge.Estimate(None if low is None else 0.0, low, high, 4, 0)

    tiny = 2.0**-30
    # The answer: below zero it beats the coarse CFD, above zero it is worse; an interval that
    # ends at zero lies on neither side.
    assert judge.compared(interval(-1.0, -tiny)) == "beats the coarse CFD"
    assert judge.compared(interval(tiny, 1.0)) == "worse than the coarse CFD"
    assert judge.compared(interval(-1.0, 0.0)) == "no difference shown"
    assert judge.compared(interval(0.0, 1.0)) == "no difference shown"
    assert judge.compared(interval(None, None)) is None
    # The hypothesis: the scatter's difference below zero, and the bias's interval contains zero,
    # an end at zero included.
    less = interval(-1.0, -tiny)
    for low, high in ((0.0, 1.0), (-1.0, 0.0), (-1.0, 1.0)):
        assert judge.averaged_out(less, interval(low, high)) == "supported"
    assert judge.averaged_out(less, interval(tiny, 1.0)) == "not supported"
    assert judge.averaged_out(less, interval(-1.0, -tiny)) == "not supported"
    assert judge.averaged_out(interval(-1.0, 0.0), interval(-1.0, 1.0)) == "not supported"
    assert judge.averaged_out(interval(None, None), interval(-1.0, 1.0)) is None


#: Twelve lift predictions for question 3: errors in steps (about 0.001), the first five beyond
#: 0.01 and so failing; each case's spread and distance.
ERRORS = [20.0, 15.0, 11.0, 30.0, 12.0, 1.0, 2.0, 3.0, 10.0, 0.0, 5.0, 4.0]
SIGMA = [3.0, 1.0, 2.5, 4.0, 0.5, 1.0, 0.2, 2.2, 0.5, 0.1, 1.5, 0.3]
DISTANCE = [0.2, 0.9, 0.3, 0.1, 0.6, 0.1, 0.2, 0.3, 0.6, 0.1, 0.2, 0.4]


def lift_cases():
    fine = STEP * np.array(
        [300.0, -120.0, 45.0, 610.0, -8.0, 77.0, 0.0, 512.0, -64.0, 90.0, 31.0, 400.0]
    )
    signs = np.array([1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1])  # errors on both sides
    return fine + signs * STEP * np.array(ERRORS), fine, np.array(SIGMA), np.array(DISTANCE)


def test_question_3_scores_the_gate_on_its_catch_rate_false_alarm_rate_and_auroc():
    predicted, fine, sigma, distance = lift_cases()
    gate = judge.Gate(sigma=2.0, distance=0.5)
    found = judge.question3(predicted, fine, sigma, distance, gate, "Cl")
    assert (found.cases, found.failing, found.others) == (12, 5, 7)
    # g = max(sigma / 2, d / 0.5) is 1.5, 1.8, 1.25, 2 and 1.2 for the failures, all flagged, and
    # 0.5, 0.4, 1.1, 1.2, 0.2, 0.75 and 0.8 for the others, 2 of them flagged.
    assert found.gate is not None
    catch, false_alarm = found.gate.catch, found.gate.false_alarm
    assert catch is not None and (catch.count, catch.cases) == (5, 5)
    assert false_alarm is not None and (false_alarm.count, false_alarm.cases) == (2, 7)
    # Of the 35 pairs of a failure and another, g ranks 34 right and ties 1 (1.2 and 1.2); sigma
    # ranks 28 right and ties 2; d ranks 19 right and ties 6.
    assert found.gate.auroc is not None and found.gate.auroc.value == pytest.approx(34.5 / 35)
    assert found.sigma is not None and found.sigma.value == pytest.approx(29.0 / 35)
    assert found.distance is not None and found.distance.value == pytest.approx(22.0 / 35)
    low = found.gate.auroc.low
    assert low is not None and low > 0.5
    assert found.answer == "knows when it is wrong"


def test_question_3_s_gate_is_not_shown_to_rank_when_its_auroc_s_interval_reaches_0_5():
    predicted, fine, _, _ = lift_cases()
    gate = judge.Gate(sigma=2.0, distance=0.5)
    # The same g for every case: every pair ties, and every resample's AUROC is 0.5.
    found = judge.question3(predicted, fine, np.ones(12), np.full(12, 0.1), gate, "Cl")
    assert found.gate is not None and found.gate.auroc is not None
    assert (found.gate.auroc.value, found.gate.auroc.low) == (0.5, 0.5)
    assert found.answer == "not shown to rank its failures"


def test_question_3_reads_its_answer_at_the_interval_s_end_not_at_the_auroc_itself():
    # Six failures and six others whose g ranks 24 of the 36 pairs right: an AUROC of 0.67, but
    # its interval reaches below 0.5.
    fine = STEP * np.array([100.0, -50.0, 30.0, 200.0, -80.0, 12.0] * 2)
    failing, passing = [20.0, -15.0, 11.0, 30.0, -12.0, 25.0], [1.0, -2.0, 3.0, 10.0, 0.0, -5.0]
    errors = STEP * np.array(failing + passing)
    g = np.array([1.0, 0.2, 0.8, 0.4, 0.9, 0.3, 0.5, 0.7, 0.1, 0.6, 0.35, 0.25])
    gate = judge.Gate(sigma=1.0, distance=0.0)  # g is the spread itself
    found = judge.question3(fine + errors, fine, g, np.zeros(12), gate, "Cl")
    assert (found.failing, found.others) == (6, 6)
    assert found.gate is not None and found.gate.auroc is not None
    assert found.gate.auroc.value == pytest.approx(24.0 / 36.0)
    low = found.gate.auroc.low
    assert low is not None and low <= 0.5
    assert found.answer == "not shown to rank its failures"


def test_question_3_has_no_auroc_and_no_answer_below_5_failures_and_no_gate_when_none_was_set():
    predicted, fine, sigma, distance = lift_cases()
    gate = judge.Gate(sigma=2.0, distance=0.5)
    few = judge.question3(predicted[3:], fine[3:], sigma[3:], distance[3:], gate, "Cl")
    assert (few.failing, few.others) == (2, 7)  # two failures: rates, and no AUROC or answer
    assert few.gate is not None and few.gate.catch is not None and few.gate.catch.count == 2
    assert (few.gate.auroc, few.sigma, few.distance, few.answer) == (None, None, None, None)
    passing = judge.question3(fine, fine, sigma, distance, gate, "Cl")  # none fails
    assert passing.gate is not None and passing.gate.catch is None
    assert passing.gate.false_alarm is not None and passing.gate.false_alarm.cases == 12
    # With no gate, only the AUROCs of sigma and of d alone.
    lone = judge.question3(predicted, fine, sigma, distance, None, "Cl")
    assert (lone.gate, lone.answer) == (None, None)
    assert lone.sigma is not None and lone.sigma.value == pytest.approx(29.0 / 35)
    assert lone.distance is not None and lone.distance.value == pytest.approx(22.0 / 35)


def test_question_3_ranks_from_5_failures_and_5_others_and_not_from_4_of_either():
    score = np.arange(10.0)
    five = judge.signal(score, None, np.arange(10) < 5)
    assert five.auroc is not None and five.auroc.value == 0.0  # the failures score lowest
    for failed in (np.arange(9) < 4, np.arange(9) < 5):  # 4 and 5, then 5 and 4
        assert judge.signal(score[:9], None, failed).auroc is None


def test_question_3_scores_another_signal_at_its_own_flag_and_leaves_it_out_of_the_answer():
    predicted, fine, sigma, distance = lift_cases()
    score = np.array([0.9, 0.1, 0.8, 0.7, 0.2, 0.3, 0.1, 0.4, 0.6, 0.0, 0.5, 0.2])
    flag = score > 0.55
    found = judge.question3(
        predicted, fine, sigma, distance, None, "Cl", extra={"OODGuard": (score, flag)}
    )
    guard = found.extra["OODGuard"]
    assert guard.catch is not None and (guard.catch.count, guard.catch.cases) == (3, 5)
    assert guard.false_alarm is not None and (guard.false_alarm.count, guard.false_alarm.cases) == (
        1,
        7,
    )
    # 0.9, 0.8 and 0.7 beat all 7 others; 0.2 beats 2 and ties 1; 0.1 beats 1 and ties 1.
    assert guard.auroc is not None and guard.auroc.value == pytest.approx(25.0 / 35)
    assert found.answer is None  # no gate, and the extra signal does not answer
    score[0] = np.nan  # a score that is not finite is refused
    with pytest.raises(ValueError, match="finite"):
        judge.question3(predicted, fine, sigma, distance, None, "Cl", {"OODGuard": (score, flag)})


def test_question_4_s_band_runs_over_every_lift_within_0_01_and_every_drag_within_2_percent():
    # Lift 1 within 0.01 and drag 0.01, of which the prediction is within 2%: L/D from
    # 0.99 x 0.98 / 0.01 = 97.02 to 1.01 x 1.02 / 0.01 = 103.02. Taking 2% of the predicted drag
    # instead would give 97.06 to 103.06.
    low, high = judge.band(1.0, 0.01)
    assert (low, high) == (pytest.approx(97.02), pytest.approx(103.02))
    assert judge.survives(0.9704, 0.01, 1.0, 0.01)  # L/D 97.04
    assert not judge.survives(1.0305, 0.01, 1.0, 0.01)  # 103.05
    # Lift near zero: the band's ends are corners of the other two, -1.53 and 0.51.
    assert judge.band(-0.005, 0.01) == (pytest.approx(-1.53), pytest.approx(0.51))
    assert judge.survives(-0.015, 0.01, -0.005, 0.01)  # -1.5
    assert not judge.survives(0.0052, 0.01, -0.005, 0.01)  # 0.52


def test_a_candidate_survives_at_either_end_of_its_band():
    # A verified drag of 1 makes the verified L/D its lift, exactly.
    low, high = judge.band(1.0, 0.01)
    for end, outward in ((low, -math.inf), (high, math.inf)):
        assert judge.survives(end, 1.0, 1.0, 0.01)
        assert not judge.survives(math.nextafter(end, outward), 1.0, 1.0, 0.01)


def test_a_candidate_within_0_001_of_an_earlier_one_in_every_scaled_input_takes_its_solve():
    q = 2.0**-12  # 4q = 0.00098 is within 0.001 and 5q = 0.00122 is not, exactly in binary
    first = np.array([0.5, 0.5, 0.5, 0.5, 0.75])
    offsets = [
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [2.0, -2.0, 0.0, 4.0, 0.0],  # within 4q of the first in each input
        [0.0, 0.0, 0.0, 10.0, 0.0],  # 10q from the first and 6q from the second in the angle
        [6.0, 0.0, 0.0, 0.0, 0.0],  # 6q from the first, within 4q of the second
        [0.0, 0.0, 0.0, 7.0, 0.0],  # near the second and the third: the second comes first
    ]
    scaled = first + q * np.array(offsets)
    assert judge.solves(scaled) == [0, 0, 2, 0, 0]


def test_the_comparison_case_is_the_highest_fine_grid_l_d_of_12_percent_thick_or_more():
    t = np.array([0.10, 0.12, 0.15, 0.18])
    cl = np.array([1.2, 1.0, 1.0, 1.1])
    cd = np.array([0.008, 0.008, 0.0085, 0.0095])  # L/D 150, 125, 117.6 and 115.8
    assert judge.best_lift_to_drag(t, cl, cd) == 1


def test_a_median_ratio_alone_leaves_out_the_cases_without_a_u():
    # Each member's and each learning-curve fit's median |E|/U (prereg, "Also reported").
    fine = STEP * np.array([10.0, 20.0, 30.0, 40.0])
    predicted = fine + STEP * np.array([1.0, 4.0, 3.0, 2.0])
    u = STEP * np.array([1.0, np.nan, 2.0, 4.0])
    found = judge.ratio_median(predicted, fine, u)
    # |E|/U is 1, 1.5 and 0.5 on the three cases with a U.
    assert (found.value, found.cases, found.left_out) == (pytest.approx(1.0), 3, 1)


def test_spearman_s_correlation_ranks_ties_at_their_mean_rank():
    # b's ranks are 1, 2, 3.5, 5 and 3.5: the Pearson correlation of the ranks is 8 / sqrt(95).
    # The formula without ties would give 0.825, and ranks broken by order 0.9.
    a, b = np.array([1.0, 2.0, 3.0, 4.0, 5.0]), np.array([5.0, 6.0, 7.0, 8.0, 7.0])
    found = judge.spearman(a, b)
    assert found.value == pytest.approx(8.0 / math.sqrt(95.0))
    assert (found.low, found.high, found.cases, found.left_out) == (None, None, 5, 0)
    # With one case, or a column all of one value, it is not defined.
    assert judge.spearman(a[:1], b[:1]).value is None
    assert judge.spearman(a, np.ones(5)) == judge.Estimate(None, None, None, 5, 0)


def test_the_coverage_is_the_share_of_errors_within_1_96_sigma():
    predicted, fine = np.array([1.1, 1.3, 0.8, 1.05]), np.ones(4)
    sigma = np.array([0.1, 0.1, 0.1, 0.02])
    covered = judge.coverage(predicted, fine, sigma)  # 0.1 is within 0.196; 0.2 and 0.05 are not
    assert (covered.count, covered.cases) == (1, 4)
    # An error of exactly 1.96 sigma is within the band.
    assert judge.coverage(np.array([1.96]), np.zeros(1), np.ones(1)).count == 1


def test_a_field_s_error_is_the_l2_norm_of_the_difference_over_that_of_the_cfd_s_field():
    assert judge.relative_l2(np.array([1.0, 2.0, 2.0]), np.array([1.0, 2.0, 3.0])) == pytest.approx(
        1.0 / math.sqrt(14.0)
    )


def test_the_break_even_is_the_upfront_cost_over_the_saving_per_prediction():
    assert judge.break_even(upfront=100.0, case=1.25, prediction=0.25) == pytest.approx(100.0)
    assert judge.break_even(upfront=100.0, case=0.25, prediction=0.25) is None  # never


def test_the_moment_gets_its_median_error_and_its_median_error_over_u_num_with_no_answer():
    fine = STEP * np.array([40.0, -25.0, 10.0, 0.0])
    predicted = fine + STEP * np.array([2.0, -4.0, 1.0, 3.0])
    u_num = STEP * np.array([1.0, np.nan, 2.0, 3.0])
    found = judge.moment(predicted, fine, u_num)
    assert (found.error.value, found.error.cases) == (pytest.approx(2.5 * STEP), 4)
    # |E| / U_num is 2, 0.5 and 1 on the three cases with a U_num.
    ratio = found.ratio
    assert (ratio.value, ratio.cases, ratio.left_out) == (pytest.approx(1.0), 3, 1)
