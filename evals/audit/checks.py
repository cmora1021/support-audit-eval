"""Checks on a judge answer that need no model: are the quotes really in the record, and
does the judge agree with what code can read off the record directly?"""

import unicodedata
from typing import Any

from evals.audit.record import Record, response_gaps
from evals.audit.rubric import Rubric


def _normalize(text: str) -> str:
    """NFC, with runs of whitespace collapsed: a quote may span a line break of the export."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def evidence_failures(output: dict[str, Any], record_text: str) -> list[dict[str, str]]:
    """Every quote (evidence and incident quotes) that is not verbatim in the record."""
    haystack = _normalize(record_text)
    failures = []
    for name, result in output["criteria"].items():
        quotes = list(result.get("evidence", []))
        quotes += [item["quote"] for item in result.get("incidents", []) if "quote" in item]
        for quote in quotes:
            if not _normalize(quote) or _normalize(quote) not in haystack:
                failures.append({"criterion": name, "quote": quote})
    return failures


def code_disagreements(rubric: Rubric, output: dict[str, Any], record: Record) -> list[dict]:
    """Where the judge's verdict differs from a fact computed from the record.

    The rubric's scoring table names which criterion each fact belongs to. A verdict the
    scoring table leaves out (not evaluable) is not compared.
    """
    gaps_rule = rubric.code_checks.get("response_time")
    gaps = response_gaps(record, gaps_rule["min_gap_minutes"]) if gaps_rule else []
    facts: list[tuple[str, bool, str]] = []  # (criterion, met according to code, detail)
    if "short_description_present" in rubric.code_checks:
        present = bool(record.short_description)
        detail = "short description has text" if present else "short description is empty"
        facts.append((rubric.code_checks["short_description_present"], present, detail))
    if "work_notes_present" in rubric.code_checks:
        present = bool(record.work_notes)
        detail = "work notes have text" if present else "work notes are empty"
        facts.append((rubric.code_checks["work_notes_present"], present, detail))
    if gaps_rule and record.audited:
        waits = ", ".join(
            f"{gap['teammate_time']} to {gap['agent_time']} ({gap['minutes']} min)" for gap in gaps
        )
        facts.append((gaps_rule["criterion"], not gaps, waits or "no long wait"))

    disagreements = []
    for criterion, met, detail in facts:
        verdict = output["criteria"][criterion]["verdict"]
        if verdict in rubric.excluded_verdicts:
            continue
        judge_met = rubric.verdict_share.get(verdict, 0.0) == 1.0
        if judge_met != met:
            disagreements.append(
                {
                    "criterion": criterion,
                    "judge": verdict,
                    "code": "met" if met else "not_met",
                    "detail": detail,
                }
            )
    return disagreements
