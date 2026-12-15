"""A verdict worked out in code from fixed questions the judge answered."""

import copy
import json

import pytest

from evals.audit.rubric import (
    RubricError,
    load_rubric,
    normalize_output,
    score_output,
    validate_output,
)
from tests.audit_helpers import (
    LIST_SCHEMA,
    LIST_SCORING,
    good_output,
    make_list_rubric_files,
    to_list_form,
)

CHECKS = {
    "coverage": ["covered", "not_covered"],
    "routing": ["right", "wrong", "not_needed"],
    "article": ["given", "not_given", "none_named"],
}
DERIVE = {
    "resolution": {
        "from": "resolution_checks",
        "rules": [
            {"verdict": "not_met", "when": {"routing": ["wrong"]}},
            {"verdict": "not_evaluable", "when": {"coverage": ["not_covered"]}},
            {"verdict": "partly_met", "when": {"article": ["not_given"]}},
        ],
        "otherwise": "met",
    }
}


def rubric_with(tmp_path, derive=DERIVE):
    base = make_list_rubric_files(tmp_path)
    schema = copy.deepcopy(LIST_SCHEMA)
    schema["properties"]["resolution_checks"] = {
        "type": "object",
        "properties": {name: {"type": "string", "enum": v} for name, v in CHECKS.items()},
        "required": list(CHECKS),
        "additionalProperties": False,
    }
    schema["required"] = [*schema["required"], "resolution_checks"]
    base.with_name(base.name + ".schema.json").write_text(json.dumps(schema), encoding="utf-8")
    scoring = {**LIST_SCORING, "derive": derive}
    base.with_name(base.name + ".scoring.json").write_text(json.dumps(scoring), encoding="utf-8")
    return load_rubric(base)


def answer(**checks):
    values = {"coverage": "covered", "routing": "right", "article": "given", **checks}
    return {**to_list_form(good_output()), "resolution_checks": values}


@pytest.mark.parametrize(
    ("checks", "verdict"),
    [
        ({}, "met"),
        ({"article": "not_given"}, "partly_met"),
        ({"coverage": "not_covered"}, "not_evaluable"),
        ({"routing": "wrong"}, "not_met"),
        # The first rule that applies decides.
        ({"routing": "wrong", "coverage": "not_covered", "article": "not_given"}, "not_met"),
    ],
)
def test_the_first_matching_rule_gives_the_verdict(tmp_path, checks, verdict):
    rubric = rubric_with(tmp_path)
    output = answer(**checks)
    assert validate_output(output, rubric.schema) == []
    normalized, errors = normalize_output(rubric, output)
    assert errors == [] and normalized["criteria"]["resolution"]["verdict"] == verdict


def test_the_judges_own_verdict_is_kept_beside_the_reason_for_the_derived_one(tmp_path):
    rubric = rubric_with(tmp_path)
    normalized, _ = normalize_output(rubric, answer(article="not_given"))
    resolution = normalized["criteria"]["resolution"]
    assert resolution["stated_verdict"] == "met"
    assert resolution["derived_from"] == ["article: not_given"]
    assert score_output(rubric, normalized).points["resolution"] == 20.0  # half of 40


def test_a_criterion_without_a_rule_is_left_as_the_judge_gave_it(tmp_path):
    normalized, _ = normalize_output(rubric_with(tmp_path), answer(routing="wrong"))
    assert normalized["criteria"]["greeting"]["verdict"] == "met"
    assert "stated_verdict" not in normalized["criteria"]["greeting"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.update(nonsense=d.pop("resolution")), "nonsense"),
        (lambda d: d["resolution"].update({"from": "missing_field"}), "missing_field"),
        (lambda d: d["resolution"].update(otherwise="great"), "great"),
        (lambda d: d["resolution"]["rules"][0].update(verdict="great"), "great"),
        (lambda d: d["resolution"]["rules"][0].update(when={"tone": ["bad"]}), "tone"),
        (lambda d: d["resolution"]["rules"][0].update(when={"routing": ["wrnog"]}), "wrnog"),
    ],
)
def test_a_rule_that_can_never_apply_is_refused_when_the_rubric_loads(tmp_path, change, message):
    derive = copy.deepcopy(DERIVE)
    change(derive)
    with pytest.raises(RubricError, match=message):
        rubric_with(tmp_path, derive)
