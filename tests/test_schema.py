import json

import pytest
from pydantic import ValidationError

from judge.schema import CRITERIA, SCORES, CriterionResult, JudgeOutput, output_json_schema


def make_output(**overrides) -> dict:
    """A valid judge output as plain data; override whole criteria by name."""
    data = {
        name: {"score": 2, "rationale": "The agent did this well.", "evidence": "some quote"}
        for name in CRITERIA
    }
    data.update(overrides)
    return data


def test_valid_output_parses():
    output = JudgeOutput.model_validate(make_output())
    assert output.scores() == dict.fromkeys(CRITERIA, 2)


def test_valid_output_parses_from_json_text():
    output = JudgeOutput.model_validate_json(json.dumps(make_output()))
    assert output.policy_accuracy.evidence == "some quote"


@pytest.mark.parametrize("score", [-1, 3, 10])
def test_out_of_range_score_rejected(score):
    with pytest.raises(ValidationError):
        CriterionResult(score=score, rationale="r", evidence="e")


@pytest.mark.parametrize("score", ["2", 1.0, True, None])
def test_non_integer_score_rejected(score):
    with pytest.raises(ValidationError):
        CriterionResult.model_validate({"score": score, "rationale": "r", "evidence": "e"})


def test_empty_rationale_rejected():
    with pytest.raises(ValidationError):
        CriterionResult(score=1, rationale="", evidence="e")


def test_empty_evidence_is_structurally_valid():
    # Whether an empty quote is acceptable depends on the score; the grader decides.
    assert CriterionResult(score=0, rationale="Nothing was verified.", evidence="").evidence == ""


def test_missing_criterion_rejected():
    data = make_output()
    del data["policy_accuracy"]
    with pytest.raises(ValidationError):
        JudgeOutput.model_validate(data)


def test_unknown_criterion_rejected():
    data = make_output(tone={"score": 2, "rationale": "r", "evidence": "e"})
    with pytest.raises(ValidationError):
        JudgeOutput.model_validate(data)


def test_unknown_field_inside_criterion_rejected():
    data = make_output()
    data["probing_questions"]["confidence"] = 0.9
    with pytest.raises(ValidationError):
        JudgeOutput.model_validate(data)


def test_api_schema_matches_pydantic_model():
    schema = output_json_schema()
    assert schema["additionalProperties"] is False
    assert list(schema["properties"]) == list(CRITERIA) == list(JudgeOutput.model_fields)
    assert schema["required"] == list(CRITERIA)
    for name in CRITERIA:
        criterion = schema["properties"][name]
        assert criterion["additionalProperties"] is False
        assert set(criterion["properties"]) == set(CriterionResult.model_fields)
        assert set(criterion["required"]) == set(CriterionResult.model_fields)
        assert criterion["properties"]["score"]["enum"] == list(SCORES)


def test_api_schema_avoids_unsupported_keywords():
    # Structured outputs reject numeric and length constraints.
    text = json.dumps(output_json_schema())
    for keyword in ("minimum", "maximum", "minLength", "maxLength"):
        assert keyword not in text
