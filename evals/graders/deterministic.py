"""Deterministic checks on one judge output.

Three checks, in order:

1. schema_valid: the raw text is JSON with exactly the expected structure.
2. scores_in_range: every score is 0, 1 or 2.
3. evidence_ok: every evidence quote appears verbatim in the transcript (the
   hallucination check). An empty quote is accepted only alongside a score of 0, where
   the failure can be an omission that no turn illustrates.

A refusal or a truncated response has no usable JSON, so it fails check 1 and, with it,
the other two. That is a judge failure, not an infrastructure error.
"""

import re
import unicodedata
from dataclasses import dataclass
from enum import StrEnum

from pydantic import ValidationError

from judge.schema import CRITERIA, JudgeOutput


class EvidenceStatus(StrEnum):
    VERBATIM = "verbatim"  # exact substring of the transcript
    EMPTY_ALLOWED = "empty_allowed"  # no quote, score 0
    EMPTY_NOT_ALLOWED = "empty_not_allowed"  # no quote, score 1 or 2
    NEAR_MISS = "near_miss"  # found only when case, spacing and quote style are ignored
    NOT_FOUND = "not_found"  # not in the transcript at all


PASSING_STATUSES = frozenset({EvidenceStatus.VERBATIM, EvidenceStatus.EMPTY_ALLOWED})

_RANGE_ERROR_TYPES = frozenset({"greater_than_equal", "less_than_equal"})
_QUOTE_CHARS = "\"'“”‘’«»"
_LOOSE_TRANSLATION = str.maketrans(
    {"“": '"', "”": '"', "«": '"', "»": '"', "‘": "'", "’": "'", "–": "-", "—": "-", "…": "..."}
)


@dataclass(frozen=True)
class DeterministicResult:
    schema_valid: bool
    scores_in_range: bool
    evidence_ok: bool
    evidence: dict[str, EvidenceStatus]  # per criterion; empty when the output is unusable
    errors: list[str]
    output: JudgeOutput | None  # parsed output, when checks 1 and 2 pass

    @property
    def passed(self) -> bool:
        return self.schema_valid and self.scores_in_range and self.evidence_ok

    def to_dict(self) -> dict:
        return {
            "schema_valid": self.schema_valid,
            "scores_in_range": self.scores_in_range,
            "evidence_ok": self.evidence_ok,
            "passed": self.passed,
            "evidence": {name: status.value for name, status in self.evidence.items()},
            "errors": list(self.errors),
        }


def _nfc(text: str) -> str:
    # é can be one code point or two. They render identically, so they count as verbatim.
    return unicodedata.normalize("NFC", text)


def _loose(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_LOOSE_TRANSLATION).casefold()
    return re.sub(r"\s+", " ", text).strip()


def check_evidence(score: int, evidence: str, transcript: str) -> EvidenceStatus:
    """Classify one evidence quote against the transcript the judge was shown.

    Only surrounding whitespace is forgiven. NEAR_MISS is a diagnosis, not a pass: it
    separates a quote the judge reformatted from one it made up.
    """
    quote = _nfc(evidence).strip()
    if not quote:
        return EvidenceStatus.EMPTY_ALLOWED if score == 0 else EvidenceStatus.EMPTY_NOT_ALLOWED
    if quote in _nfc(transcript):
        return EvidenceStatus.VERBATIM
    loose_quote = _loose(quote).strip(_QUOTE_CHARS + ". ")
    if loose_quote and loose_quote in _loose(transcript):
        return EvidenceStatus.NEAR_MISS
    return EvidenceStatus.NOT_FOUND


def _is_range_error(error: dict) -> bool:
    return error["type"] in _RANGE_ERROR_TYPES and error["loc"][-1:] == ("score",)


def _describe(error: dict) -> str:
    location = ".".join(str(part) for part in error["loc"]) or "(root)"
    return f"{location}: {error['msg']}"


def grade_output(raw_text: str, transcript: str) -> DeterministicResult:
    """Run all deterministic checks on the judge's raw response text."""
    try:
        output = JudgeOutput.model_validate_json(raw_text)
    except ValidationError as exc:
        errors = exc.errors()
        return DeterministicResult(
            # Structure is fine if the only complaints are about the score range.
            schema_valid=all(_is_range_error(error) for error in errors),
            scores_in_range=False,
            evidence_ok=False,
            evidence={},
            errors=[_describe(error) for error in errors],
            output=None,
        )

    evidence = {
        name: check_evidence(
            getattr(output, name).score, getattr(output, name).evidence, transcript
        )
        for name in CRITERIA
    }
    failures = [
        f"{name}: evidence {status.value}"
        for name, status in evidence.items()
        if status not in PASSING_STATUSES
    ]
    return DeterministicResult(
        schema_valid=True,
        scores_in_range=True,
        evidence_ok=not failures,
        evidence=evidence,
        errors=failures,
        output=output,
    )
