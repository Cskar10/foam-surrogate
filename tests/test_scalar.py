"""The scalar surrogates' rules (``foam_surrogate.scalar``) on made-up rows, each as prereg.md
fixes it: the five inputs and their scaling, question 3's distance, S1's score and pick, an
ensemble's prediction and spread, the engineering tolerance and the trust gate."""

import math

import numpy as np
import pytest

from foam_surrogate import scalar
from foam_surrogate.geometry import Naca5


def test_a_4_digit_row_gives_m_p_t_the_angle_and_log10_of_re():
    row = {"m": "0.02", "p": "0.4", "t": "0.12", "alpha_deg": "-1.5", "reynolds": "1000000.0"}
    assert scalar.inputs([row]).tolist() == [[0.02, 0.4, 0.12, -1.5, 6.0]]


def test_a_230xx_row_takes_the_230_mean_line_s_peak_as_m_and_p():
    x = np.linspace(0.0, 1.0, 2_000_001)
    height = Naca5(0.12).camber(x)[0]
    m, p = scalar.mean_line_peak()
    assert p == pytest.approx(x[np.argmax(height)], abs=1e-6)
    assert m == pytest.approx(height.max(), abs=1e-12)
    # NACA Report 824's table of the 230 mean line gives 1.838% of the chord at 15%.
    assert 100.0 * m == pytest.approx(1.838, abs=0.001)
    row = {"m": "", "p": "", "t": "0.15", "alpha_deg": "4.0", "reynolds": "2000000.0"}
    assert scalar.inputs([row]).tolist() == [[m, p, 0.15, 4.0, 6.301029995663981]]


def test_a_row_with_only_one_of_m_and_p_is_refused():
    row = {"m": "0.02", "p": "", "t": "0.12", "alpha_deg": "0.0", "reynolds": "3000000.0"}
    with pytest.raises(ValueError, match="both m and p or neither"):
        scalar.inputs([row])


def test_the_scaling_maps_the_training_extremes_to_0_and_1_and_does_not_clip():
    # Each input's extremes sit in different rows.
    train = np.array(
        [[0.03, 0.6, 0.08, 10.0, 6.5], [0.0, 0.4, 0.18, -4.0, 7.0], [0.06, 0.2, 0.1, 0.0, 6.0]]
    )
    scale = scalar.Scaling.of(train)
    assert scale(train).tolist() == [
        pytest.approx([0.5, 1.0, 0.0, 1.0, 0.5]),
        pytest.approx([0.0, 0.5, 1.0, 0.0, 1.0]),
        pytest.approx([1.0, 0.0, 0.2, 4.0 / 14.0, 0.0]),
    ]
    # A thick case at 14 degrees, outside the training range, maps outside [0, 1].
    outside = scale(np.array([[0.03, 0.4, 0.24, 14.0, 6.5]]))
    assert outside.tolist() == [pytest.approx([0.5, 0.5, 1.6, 18.0 / 14.0, 0.5])]


def test_the_distance_is_the_mean_distance_to_the_5_nearest_training_cases():
    train = np.zeros((8, 5))
    train[:, 0] = [5.0, 0.0, 7.0, 2.0, 4.0, 1.0, 6.0, 3.0]  # eight cases 1 apart, out of order
    case = np.array([[0.0, 0.0, 0.0, 0.0, 3.0]])  # 3 away from the first along the last input
    # Its distances are sqrt(k^2 + 9) for k = 0 to 7; the five nearest are k = 0 to 4.
    nearest = [3.0, math.sqrt(10.0), math.sqrt(13.0), math.sqrt(18.0), 5.0]
    assert scalar.distance(case, train).tolist() == [pytest.approx(sum(nearest) / 5)]


def test_s1_s_score_is_the_mean_of_lift_s_and_drag_s_rmse_in_training_standard_deviations():
    actual = np.array([[0.5, 0.010, 0.0], [0.7, 0.012, 0.0], [0.6, 0.011, 0.0]])
    predicted = np.array([[0.7, 0.010, 9.0], [0.7, 0.018, 9.0], [0.2, 0.009, 9.0]])  # no moment
    std = np.array([0.2, 0.002, 1.0])
    # Lift is off by 1, 0 and -2 standard deviations, drag by 0, 3 and -1: an RMSE of sqrt(5/3)
    # for lift and of sqrt(10/3) for drag.
    expected = (math.sqrt(5.0 / 3.0) + math.sqrt(10.0 / 3.0)) / 2
    assert scalar.score(predicted, actual, std) == pytest.approx(expected)


def test_s1_s_pick_leaves_out_a_failed_configuration_and_breaks_a_tie_by_the_order():
    config = scalar.Config
    scores = {
        config(3, 256, 0.001, 0.0): None,  # a member's loss was not finite: left out
        config(2, 128, 0.001, 0.0): 0.5,
        config(2, 64, 0.001, 0.0001): 0.5,  # the tie goes to the narrower network
        config(2, 64, 0.0003, 0.0): 0.6,
    }
    assert scalar.pick(scores) == config(2, 64, 0.001, 0.0001)
    deeper = {config(3, 64, 0.001, 0.0): 0.5, config(2, 256, 0.001, 0.0): 0.5}
    assert scalar.pick(deeper) == config(2, 256, 0.001, 0.0)  # depth decides before width
    tied = {config(2, 64, 0.001, 0.0): 0.5, config(2, 64, 0.0003, 0.0): 0.5}
    assert scalar.pick(tied) == config(2, 64, 0.0003, 0.0)  # then the lower learning rate
    decay = {config(2, 64, 0.001, 0.0001): 0.5, config(2, 64, 0.001, 0.0): 0.5}
    assert scalar.pick(decay) == config(2, 64, 0.001, 0.0)  # then the lower weight decay
    with pytest.raises(ValueError, match="finite"):
        scalar.pick({config(2, 64, 0.001, 0.0): None})


def test_an_ensemble_predicts_its_members_mean_and_their_standard_deviation_with_ddof_1():
    members = np.array([[1.0, 10.0], [2.0, 10.0], [3.0, 10.0]])  # three members, two cases
    mean, spread = scalar.ensemble(members)
    assert mean.tolist() == [2.0, 10.0]
    assert spread.tolist() == [1.0, 0.0]


def test_a_prediction_fails_beyond_the_engineering_tolerance_and_passes_at_it():
    # Binary-exact values put the first two predictions of each quantity exactly at the tolerance.
    predicted = np.array([0.01, -0.01, 0.0100001, -0.0100001, 0.008])
    fine = np.array([0.0, 0.0, 0.0, 0.0, -0.008])  # the last is right in size, of the wrong sign
    lift = scalar.fails(predicted, fine, "Cl")
    assert lift.tolist() == [False, False, True, True, True]
    fine = np.array([1.5625] * 4 + [-1.5625] * 2)  # 2% of |phi1| is 0.03125
    drag = scalar.fails(np.array([1.59375, 1.53125, 1.6, 1.5, -1.59375, -1.6]), fine, "Cd")
    assert drag.tolist() == [False, False, True, True, False, True]
    with pytest.raises(ValueError, match="Cm"):
        scalar.fails(np.zeros(1), np.zeros(1), "Cm")


def test_the_gate_s_thresholds_are_95th_percentiles_over_the_predictions_that_do_not_fail():
    sigma = np.append(np.arange(20.0), 100.0)  # 20 predictions that pass and one that fails
    distance = np.append(np.arange(20.0) / 10.0, 50.0)
    failed = np.append(np.zeros(20, dtype=bool), True)
    gate = scalar.gate(sigma, distance, failed)
    assert gate is not None
    # numpy's default percentile interpolates linearly: the 95th of 0, 1, ..., 19 is 18.05.
    assert (gate.sigma, gate.distance) == (pytest.approx(18.05), pytest.approx(1.805))


def test_the_gate_flags_a_spread_or_a_distance_beyond_its_threshold():
    gate = scalar.Gate(sigma=2.0, distance=0.5)
    sigma, distance = np.array([1.0, 2.0, 2.5, 1.0]), np.array([0.1, 0.5, 0.1, 0.75])
    assert gate.score(sigma, distance).tolist() == [0.5, 1.0, 1.25, 1.5]
    assert gate.flags(sigma, distance).tolist() == [False, False, True, True]  # 1 is no flag


def test_a_zero_threshold_leaves_its_signal_out_of_the_gate():
    gate = scalar.Gate(sigma=0.0, distance=0.5)
    assert gate.score(np.array([5.0]), np.array([0.25])).tolist() == [0.5]
    no_distance = scalar.Gate(sigma=2.0, distance=0.0)
    assert no_distance.flags(np.array([1.0, 3.0]), np.array([5.0, 0.0])).tolist() == [False, True]
    neither = scalar.Gate(sigma=0.0, distance=0.0)
    assert neither.flags(np.array([5.0]), np.array([5.0])).tolist() == [False]


def test_there_is_no_gate_when_every_validation_prediction_fails():
    assert scalar.gate(np.ones(3), np.ones(3), np.ones(3, dtype=bool)) is None


def test_a_non_finite_value_is_refused_rather_than_passed_or_left_out():
    with pytest.raises(ValueError, match="finite"):
        scalar.fails(np.array([np.nan]), np.array([0.5]), "Cl")
    with pytest.raises(ValueError, match="finite"):
        scalar.fails(np.array([0.5]), np.array([np.inf]), "Cd")
    passing = np.zeros(2, dtype=bool)
    with pytest.raises(ValueError, match="finite"):
        scalar.gate(np.array([1.0, np.nan]), np.array([0.1, 0.2]), passing)
    with pytest.raises(ValueError, match="finite"):
        scalar.gate(np.array([1.0, 2.0]), np.array([0.1, np.nan]), passing)
    with pytest.raises(ValueError, match="finite"):
        scalar.Gate(sigma=1.0, distance=0.5).score(np.array([np.nan]), np.array([0.1]))


def test_s1_s_grid_members_and_epochs_are_the_prereg_s():
    expected = {
        scalar.Config(depth, width, lr, decay)
        for depth in (2, 3)
        for width in (64, 128, 256)
        for lr in (0.0003, 0.001)
        for decay in (0.0, 0.0001)
    }
    assert len(scalar.GRID) == 24
    assert set(scalar.GRID) == expected
    assert (scalar.MEMBERS, scalar.EPOCHS) == (5, 5000)
