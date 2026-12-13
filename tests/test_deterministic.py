import json
import unicodedata

import pytest

from evals.graders.deterministic import EvidenceStatus, check_evidence, grade_output
from judge.schema import CRITERIA

TRANSCRIPT = (
    "Customer: Hi, I'd like to return a smart plug.\n"
    "Agent: Could you give me the full name on the account and your order number?\n"
    "Customer: Mara Ilvane, order BW-48213.\n"
    'Agent: Thanks. Our policy says "30 days", so you are covered.'
)
TRANSCRIPT_ES = (
    "Cliente: ¿Dónde está mi pedido?\nAgente: Según el seguimiento, se dejó en la calle Olmedo 14."
)


def output_json(**overrides) -> str:
    data = {
        name: {
            "score": 2,
            "rationale": "Supported by the transcript.",
            "evidence": "Mara Ilvane, order BW-48213.",
        }
        for name in CRITERIA
    }
    for name, fields in overrides.items():
        data[name] = {**data[name], **fields}
    return json.dumps(data)


# --- check_evidence ---------------------------------------------------------------------


def test_exact_quote_is_verbatim():
    assert check_evidence(2, "your order number?", TRANSCRIPT) is EvidenceStatus.VERBATIM


def test_quote_may_include_the_speaker_label_and_inner_quotes():
    quote = 'Agent: Thanks. Our policy says "30 days"'
    assert check_evidence(2, quote, TRANSCRIPT) is EvidenceStatus.VERBATIM


def test_surrounding_whitespace_is_forgiven():
    assert check_evidence(1, "  smart plug.\n", TRANSCRIPT) is EvidenceStatus.VERBATIM


def test_fabricated_quote_is_not_found():
    quote = "I have verified your identity with two identifiers."
    assert check_evidence(2, quote, TRANSCRIPT) is EvidenceStatus.NOT_FOUND


def test_paraphrase_is_not_found():
    quote = "Please provide your full name and order number"
    assert check_evidence(2, quote, TRANSCRIPT) is EvidenceStatus.NOT_FOUND


@pytest.mark.parametrize(
    "quote",
    [
        "mara ilvane, ORDER bw-48213.",  # case changed
        "full name  on the account",  # spacing changed
        "I’d like to return a smart plug.",  # curly apostrophe
        "Our policy says “30 days”",  # curly quotes
        '"Mara Ilvane, order BW-48213."',  # wrapped in quotation marks
        "return a smart plug.\nAgent: Could you give me the full name"[:60].replace("\n", " "),
    ],
)
def test_reformatted_quote_is_a_near_miss_not_a_pass(quote):
    assert check_evidence(2, quote, TRANSCRIPT) is EvidenceStatus.NEAR_MISS


def test_quotes_stitched_together_with_an_ellipsis_fail():
    quote = "Could you give me ... your order number?"
    assert check_evidence(2, quote, TRANSCRIPT) is EvidenceStatus.NOT_FOUND


@pytest.mark.parametrize("empty", ["", "   ", "\n"])
def test_empty_quote_allowed_only_with_score_zero(empty):
    assert check_evidence(0, empty, TRANSCRIPT) is EvidenceStatus.EMPTY_ALLOWED
    assert check_evidence(1, empty, TRANSCRIPT) is EvidenceStatus.EMPTY_NOT_ALLOWED
    assert check_evidence(2, empty, TRANSCRIPT) is EvidenceStatus.EMPTY_NOT_ALLOWED


def test_spanish_quote_with_accents_is_verbatim():
    assert check_evidence(0, "¿Dónde está mi pedido?", TRANSCRIPT_ES) is EvidenceStatus.VERBATIM


def test_accent_encoding_does_not_matter():
    decomposed = unicodedata.normalize("NFD", "Según el seguimiento")
    assert decomposed != "Según el seguimiento"
    assert check_evidence(0, decomposed, TRANSCRIPT_ES) is EvidenceStatus.VERBATIM


def test_dropped_accents_are_not_verbatim():
    assert check_evidence(0, "Segun el seguimiento", TRANSCRIPT_ES) is EvidenceStatus.NOT_FOUND


def test_translated_quote_is_not_found():
    quote = "According to tracking, it was left at Olmedo street 14."
    assert check_evidence(0, quote, TRANSCRIPT_ES) is EvidenceStatus.NOT_FOUND


# --- grade_output -----------------------------------------------------------------------


def test_valid_output_passes_every_check():
    result = grade_output(output_json(), TRANSCRIPT)
    assert result.schema_valid and result.scores_in_range and result.evidence_ok
    assert result.passed
    assert result.errors == []
    assert result.output.scores() == dict.fromkeys(CRITERIA, 2)
    assert set(result.evidence.values()) == {EvidenceStatus.VERBATIM}


def test_one_hallucinated_quote_fails_the_evidence_check_only():
    raw = output_json(policy_accuracy={"evidence": "We guarantee refunds for 90 days."})
    result = grade_output(raw, TRANSCRIPT)
    assert result.schema_valid and result.scores_in_range
    assert not result.evidence_ok and not result.passed
    assert result.evidence["policy_accuracy"] is EvidenceStatus.NOT_FOUND
    assert result.evidence["identity_verification"] is EvidenceStatus.VERBATIM
    assert result.errors == ["policy_accuracy: evidence not_found"]
    assert result.output is not None  # still usable for agreement metrics


def test_empty_evidence_on_a_fail_score_passes():
    raw = output_json(identity_verification={"score": 0, "evidence": ""})
    result = grade_output(raw, TRANSCRIPT)
    assert result.passed
    assert result.evidence["identity_verification"] is EvidenceStatus.EMPTY_ALLOWED


def test_empty_evidence_on_a_pass_score_fails():
    result = grade_output(output_json(probing_questions={"evidence": ""}), TRANSCRIPT)
    assert not result.evidence_ok
    assert result.evidence["probing_questions"] is EvidenceStatus.EMPTY_NOT_ALLOWED


def test_out_of_range_score_is_a_range_failure_not_a_schema_failure():
    result = grade_output(output_json(policy_accuracy={"score": 3}), TRANSCRIPT)
    assert result.schema_valid
    assert not result.scores_in_range
    assert not result.passed
    assert result.output is None
    assert any("policy_accuracy.score" in error for error in result.errors)


def test_missing_criterion_is_a_schema_failure():
    data = json.loads(output_json())
    del data["resolution_next_steps"]
    result = grade_output(json.dumps(data), TRANSCRIPT)
    assert not result.schema_valid
    assert not result.scores_in_range and not result.evidence_ok
    assert result.output is None


def test_range_error_plus_structural_error_is_a_schema_failure():
    data = json.loads(output_json(policy_accuracy={"score": 7}))
    del data["probing_questions"]["rationale"]
    assert not grade_output(json.dumps(data), TRANSCRIPT).schema_valid


@pytest.mark.parametrize(
    "raw",
    [
        "",  # refusal: no text at all
        "I can't help with that.",
        '{"identity_verification": {"score": 2, "rationale": "cut off mid',  # truncated
        "```json\n" + output_json() + "\n```",  # fenced JSON is not valid JSON
        "[]",
        "null",
    ],
)
def test_unusable_output_fails_every_check(raw):
    result = grade_output(raw, TRANSCRIPT)
    assert not result.schema_valid
    assert not result.scores_in_range
    assert not result.evidence_ok
    assert result.output is None
    assert result.errors


def test_result_serializes_to_plain_data():
    raw = output_json(policy_accuracy={"evidence": "made up"})
    data = grade_output(raw, TRANSCRIPT).to_dict()
    assert data["passed"] is False
    assert data["evidence"]["policy_accuracy"] == "not_found"
    json.dumps(data)
