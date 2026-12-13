"""Metric tests. Expected kappa values are worked out by hand in the comments."""

import pytest

from evals.metrics import confusion_matrix, exact_match_rate, weighted_kappa

# --- confusion matrix -------------------------------------------------------------------


def test_confusion_matrix_rows_are_human_columns_are_judge():
    human = [0, 0, 1, 2, 2]
    judge = [0, 1, 1, 2, 0]
    assert confusion_matrix(human, judge) == [
        [1, 1, 0],  # human 0: judge said 0 once, 1 once
        [0, 1, 0],  # human 1
        [1, 0, 1],  # human 2: judge said 0 once, 2 once
    ]


def test_confusion_matrix_of_nothing_is_all_zeros():
    assert confusion_matrix([], []) == [[0, 0, 0], [0, 0, 0], [0, 0, 0]]


def test_mismatched_lengths_rejected():
    with pytest.raises(ValueError, match="length"):
        confusion_matrix([0, 1], [0])
    with pytest.raises(ValueError, match="length"):
        exact_match_rate([0, 1], [0])


@pytest.mark.parametrize("bad", [3, -1])
def test_scores_outside_the_scale_rejected(bad):
    with pytest.raises(ValueError, match="outside"):
        confusion_matrix([0, bad], [0, 1])


# --- exact match ------------------------------------------------------------------------


def test_exact_match_rate():
    assert exact_match_rate([0, 1, 2, 2], [0, 1, 2, 0]) == 0.75
    assert exact_match_rate([0, 1], [0, 1]) == 1.0
    assert exact_match_rate([0, 1], [1, 0]) == 0.0


def test_exact_match_of_nothing_is_undefined():
    assert exact_match_rate([], []) is None


# --- weighted kappa ---------------------------------------------------------------------


@pytest.mark.parametrize("weights", ["quadratic", "linear"])
def test_perfect_agreement_is_one(weights):
    scores = [0, 1, 2, 2, 1, 0, 0]
    assert weighted_kappa(scores, scores, weights=weights) == pytest.approx(1.0)


@pytest.mark.parametrize("weights", ["quadratic", "linear"])
def test_total_opposition_is_minus_one(weights):
    # Observed disagreement 2 (two full-distance misses); chance disagreement 1.
    assert weighted_kappa([0, 2], [2, 0], weights=weights) == pytest.approx(-1.0)


@pytest.mark.parametrize("weights", ["quadratic", "linear"])
def test_a_judge_that_always_answers_the_same_scores_zero(weights):
    # A constant rater agrees with the human exactly as often as chance predicts.
    assert weighted_kappa([0, 1, 2, 0, 1, 2], [1] * 6, weights=weights) == pytest.approx(0.0)


def test_hand_computed_example_where_both_weightings_agree():
    # Uniform marginals (2, 2, 2) on both sides, N = 6, so every expected cell is 2/3.
    # Misses: (0,1), (1,2) at distance 1 and (2,0) at distance 2.
    #   linear:    observed 0.5 + 0.5 + 1 = 2.0;   expected (4*0.5  + 2*1) * 2/3 = 8/3
    #   quadratic: observed 0.25 + 0.25 + 1 = 1.5; expected (4*0.25 + 2*1) * 2/3 = 2
    # Both give 1 - 0.75 = 0.25.
    human = [0, 0, 1, 1, 2, 2]
    judge = [0, 1, 1, 2, 2, 0]
    assert weighted_kappa(human, judge, weights="linear") == pytest.approx(0.25)
    assert weighted_kappa(human, judge, weights="quadratic") == pytest.approx(0.25)


def test_hand_computed_example_where_the_weightings_differ():
    # Rows (human) 3, 2, 3; columns (judge) 2, 4, 2; N = 8. Two adjacent misses.
    #   linear:    observed 1.0; expected (6 + 6 + 2 + 2 + 6 + 6) / 8 = 3.5 -> 1 - 1/3.5 = 5/7
    #   quadratic: observed 0.5; expected (3 + 6 + 1 + 1 + 6 + 3) / 8 = 2.5 -> 1 - 0.5/2.5 = 0.8
    human = [0, 0, 0, 2, 2, 2, 1, 1]
    judge = [0, 0, 1, 2, 2, 1, 1, 1]
    assert weighted_kappa(human, judge, weights="linear") == pytest.approx(5 / 7)
    assert weighted_kappa(human, judge, weights="quadratic") == pytest.approx(0.8)


def test_quadratic_weights_punish_a_far_miss_more_than_a_near_one():
    human = [0, 0, 0, 1, 1, 2, 2, 2]
    near = [1, 0, 0, 1, 1, 2, 2, 2]  # one 0 scored as 1
    far = [2, 0, 0, 1, 1, 2, 2, 2]  # one 0 scored as 2
    assert weighted_kappa(human, far) < weighted_kappa(human, near) < 1


def test_kappa_is_symmetric_in_the_two_raters():
    human = [0, 0, 0, 2, 2, 2, 1, 1]
    judge = [0, 0, 1, 2, 2, 1, 1, 1]
    assert weighted_kappa(human, judge) == pytest.approx(weighted_kappa(judge, human))


def test_kappa_is_undefined_without_any_variation():
    # Everyone gave everything a 2: there is no chance disagreement to compare against.
    assert weighted_kappa([2, 2, 2], [2, 2, 2]) is None
    assert weighted_kappa([], []) is None


def test_unknown_weighting_rejected():
    with pytest.raises(ValueError, match="weights"):
        weighted_kappa([0, 1], [0, 1], weights="cubic")
