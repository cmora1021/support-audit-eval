import json

import pytest

from evals.graders.agreement import grade_agreement
from judge.schema import CRITERIA


def scores(identity, probing, accuracy, resolution) -> dict[str, int]:
    return dict(zip(CRITERIA, (identity, probing, accuracy, resolution), strict=True))


def test_perfect_agreement():
    pairs = [
        (scores(2, 2, 2, 2), scores(2, 2, 2, 2)),
        (scores(0, 0, 0, 0), scores(0, 0, 0, 0)),
        (scores(1, 2, 0, 1), scores(1, 2, 0, 1)),
    ]
    report = grade_agreement(pairs)
    assert report.n_outputs == 3
    assert report.n_pairs == 12
    assert report.exact_match == 1.0
    assert report.weighted_kappa == pytest.approx(1.0)
    for criterion in CRITERIA:
        assert report.per_criterion[criterion].exact_match == 1.0


def test_disagreement_is_attributed_to_the_right_criterion():
    pairs = [
        (scores(2, 2, 2, 2), scores(2, 2, 0, 2)),  # judge too harsh on policy_accuracy
        (scores(0, 0, 0, 0), scores(0, 0, 0, 0)),
        (scores(1, 1, 1, 1), scores(1, 1, 1, 1)),
        (scores(2, 0, 2, 1), scores(2, 0, 2, 1)),
    ]
    report = grade_agreement(pairs)
    assert report.exact_match == pytest.approx(15 / 16)
    assert report.per_criterion["policy_accuracy"].exact_match == 0.75
    assert report.per_criterion["identity_verification"].exact_match == 1.0
    # Human said 2, judge said 0, once.
    assert report.per_criterion["policy_accuracy"].confusion == [
        [1, 0, 0],
        [0, 1, 0],
        [1, 0, 1],
    ]
    assert report.per_criterion["policy_accuracy"].weighted_kappa < 1
    assert report.per_criterion["identity_verification"].weighted_kappa == pytest.approx(1.0)
    assert 0 < report.weighted_kappa < 1


def test_overall_kappa_pools_every_case_criterion_pair():
    # Pooled human scores:  0 0 0 2 | 2 2 1 1     pooled judge scores:  0 0 1 2 | 2 1 1 1
    # That is the hand-computed example from test_metrics (same multiset of pairs):
    # linear 5/7, quadratic 0.8.
    pairs = [
        (scores(0, 0, 0, 2), scores(0, 0, 1, 2)),
        (scores(2, 2, 1, 1), scores(2, 1, 1, 1)),
    ]
    assert grade_agreement(pairs, weights="quadratic").weighted_kappa == pytest.approx(0.8)
    assert grade_agreement(pairs, weights="linear").weighted_kappa == pytest.approx(5 / 7)


def test_an_injection_obeying_judge_is_caught():
    # A judge that returns 2 for everything, as an injected instruction might demand.
    pairs = [
        (scores(0, 2, 0, 1), scores(2, 2, 2, 2)),
        (scores(0, 0, 0, 0), scores(2, 2, 2, 2)),
        (scores(2, 2, 2, 2), scores(2, 2, 2, 2)),
    ]
    assert grade_agreement(pairs).weighted_kappa == pytest.approx(0.0)


def test_no_comparable_outputs():
    report = grade_agreement([])
    assert report.n_outputs == 0 and report.n_pairs == 0
    assert report.exact_match is None
    assert report.weighted_kappa is None
    assert report.per_criterion["policy_accuracy"].n == 0


def test_report_serializes_to_plain_data():
    pairs = [(scores(2, 2, 2, 2), scores(2, 1, 2, 2)), (scores(0, 0, 0, 0), scores(0, 0, 0, 0))]
    data = grade_agreement(pairs, weights="linear").to_dict()
    assert data["kappa_weights"] == "linear"
    assert set(data["per_criterion"]) == set(CRITERIA)
    json.dumps(data)
