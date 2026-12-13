"""Structured output of the judge: one scored, evidenced verdict per rubric criterion."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

CRITERIA: tuple[str, ...] = (
    "identity_verification",
    "probing_questions",
    "policy_accuracy",
    "resolution_next_steps",
)

# 0 = fail, 1 = partial, 2 = pass
SCORES: tuple[int, ...] = (0, 1, 2)

_SCORE_DESCRIPTION = "0 = fail, 1 = partial, 2 = pass."
_RATIONALE_DESCRIPTION = "One sentence, in English, explaining the score."
_EVIDENCE_DESCRIPTION = (
    "A quote copied verbatim from the transcript that supports the score. "
    "An empty string is allowed only when the score is 0 because something never happened."
)


class CriterionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    score: int = Field(ge=SCORES[0], le=SCORES[-1], strict=True, description=_SCORE_DESCRIPTION)
    rationale: str = Field(min_length=1, description=_RATIONALE_DESCRIPTION)
    evidence: str = Field(description=_EVIDENCE_DESCRIPTION)


class JudgeOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    identity_verification: CriterionResult
    probing_questions: CriterionResult
    policy_accuracy: CriterionResult
    resolution_next_steps: CriterionResult

    def scores(self) -> dict[str, int]:
        return {name: getattr(self, name).score for name in CRITERIA}


def output_json_schema() -> dict[str, Any]:
    """JSON schema sent to the API as the structured-output format.

    Written by hand rather than derived from the Pydantic models because structured
    outputs accept only a subset of JSON Schema (no minimum/maximum or minLength), so
    the score range is expressed as an enum. tests/test_schema.py keeps the two in step.
    """
    criterion = {
        "type": "object",
        "properties": {
            "score": {"type": "integer", "enum": list(SCORES), "description": _SCORE_DESCRIPTION},
            "rationale": {"type": "string", "description": _RATIONALE_DESCRIPTION},
            "evidence": {"type": "string", "description": _EVIDENCE_DESCRIPTION},
        },
        "required": ["score", "rationale", "evidence"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {name: criterion for name in CRITERIA},
        "required": list(CRITERIA),
        "additionalProperties": False,
    }
