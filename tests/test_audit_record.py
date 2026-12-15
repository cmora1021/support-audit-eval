"""Parsing a redacted chat record, and the facts code can establish without a model."""

import pytest

from evals.audit.checks import code_disagreements, evidence_failures
from evals.audit.record import parse_record, response_gaps
from evals.audit.rubric import load_rubric
from tests.audit_helpers import (
    RECORD_GOOD,
    RECORD_SLOW,
    good_output,
    make_rubric_files,
    slow_output,
    verdict,
)


def test_header_fields_are_split_at_the_work_notes_label():
    record = parse_record(RECORD_GOOD)
    assert record.short_description == "Missing check"
    assert record.work_notes.endswith("[TEAMMATE] is missing a check.")


def test_empty_header_fields_are_empty_strings():
    record = parse_record(RECORD_SLOW)
    assert record.short_description == "" and record.work_notes == ""


def test_turns_are_split_even_when_several_share_a_line():
    record = parse_record(RECORD_GOOD)
    assert [turn.speaker for turn in record.turns[:4]] == [
        "Virtual Agent",
        "Teammate",
        "System",
        "Agent",
    ]
    assert record.turns[1].time == "09:30" and record.turns[1].text == "agent please"


def test_the_audited_part_starts_after_the_last_agent_join():
    text = RECORD_SLOW.replace(
        "[10:02] Teammate:",
        "[10:02] System: Agent has left. [10:02] System: Agent has joined. [10:02] Teammate:",
    )
    audited = parse_record(text).audited
    assert audited[0].text == "i need help with my deposit"
    assert all("will be with you shortly" not in turn.text for turn in audited)


def test_the_automatic_welcome_is_marked_and_header_lines_stay_out_of_turns():
    text = RECORD_GOOD.replace(
        "[09:31] Teammate: my check is missing",
        "\nOpened for: Assigned At: Assignment group: Assigned to:\n\n"
        "[TEAMMATE] [DATE] 09:31:00 Live Chat Agents [AGENT_NAME]\n\n"
        "[09:31] Teammate: my check is missing",
    )
    audited = parse_record(text).audited
    assert audited[0].automatic and audited[0].speaker == "Agent"
    assert audited[0].text.endswith("What is your question about?")
    assert not any(turn.automatic for turn in audited[1:])


def test_a_record_without_a_live_agent_has_nothing_to_audit():
    record = parse_record("Short description: x Work notes:\n\nTranscript:\n")
    assert record.turns == [] and record.audited == []


def test_no_gap_when_every_reply_comes_within_three_minutes():
    assert response_gaps(parse_record(RECORD_GOOD)) == []


def test_a_gap_runs_from_the_first_unanswered_message_to_the_next_typed_reply():
    # 10:02 and 10:03 from the teammate, reply at 10:09: one gap of 7 minutes.
    # 10:10 -> 10:13 is 3 minutes: at one-minute precision that is not over the limit.
    assert response_gaps(parse_record(RECORD_SLOW)) == [
        {"teammate_time": "10:02", "agent_time": "10:09", "minutes": 7}
    ]


def test_gaps_cross_midnight_and_ignore_a_message_that_never_got_a_reply():
    text = (
        "Transcript: [23:57] System: Agent has joined. [23:58] Teammate: hello "
        "[00:03] Agent: hi [00:04] Teammate: are you there"
    )
    assert response_gaps(parse_record(text)) == [
        {"teammate_time": "23:58", "agent_time": "00:03", "minutes": 5}
    ]


def test_quotes_copied_from_the_record_pass_the_evidence_check():
    assert evidence_failures(good_output(), RECORD_GOOD) == []


def test_a_quote_that_is_not_in_the_record_is_reported_with_its_criterion():
    output = good_output()
    output["criteria"]["greeting"] = verdict("met", "Good morning, I am here to help")
    output["criteria"]["clear_writing"]["incidents"] = [{"quote": "recieve", "kind": "x"}]
    assert evidence_failures(output, RECORD_GOOD) == [
        {"criterion": "greeting", "quote": "Good morning, I am here to help"},
        {"criterion": "clear_writing", "quote": "recieve"},
    ]


def test_a_quote_may_span_a_line_break_in_the_export():
    output = good_output()
    output["criteria"]["greeting"] = verdict("met", "missing a check. Opened for:")
    assert evidence_failures(output, RECORD_GOOD) == []


@pytest.fixture
def rubric(tmp_path):
    return load_rubric(make_rubric_files(tmp_path))


def test_no_disagreement_when_the_judge_matches_the_record(rubric):
    assert code_disagreements(rubric, good_output(), parse_record(RECORD_GOOD)) == []
    assert code_disagreements(rubric, slow_output(), parse_record(RECORD_SLOW)) == []


def test_a_judge_that_misreads_the_header_or_the_clock_is_reported(rubric):
    output = slow_output()
    output["criteria"]["notes_present"] = verdict("met", "Work notes:")
    output["criteria"]["response_time"] = verdict("met", gaps=[])
    found = code_disagreements(rubric, output, parse_record(RECORD_SLOW))
    assert [item["criterion"] for item in found] == ["notes_present", "response_time"]
    assert found[0]["code"] == "not_met" and found[0]["judge"] == "met"
    assert "10:02" in found[1]["detail"]


def test_a_criterion_the_judge_could_not_evaluate_is_not_a_disagreement(rubric):
    output = slow_output()
    output["criteria"]["response_time"] = verdict("not_evaluable", gaps=[])
    assert code_disagreements(rubric, output, parse_record(RECORD_SLOW)) == []
