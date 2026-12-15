"""A tiny invented rubric and records for the audit tests. No real material, no network."""

# ruff: noqa: E501  (the sample records mirror the export layout, which has long lines)

import asyncio
import json
from pathlib import Path

from judge.client import JudgeResponse

TEST_MODEL = "test-model"

PROMPT = "You audit one chat.\n\n**1. `greeting` (10 points).**\n- `met`: greeted.\n"

VERDICTS = ["met", "partly_met", "not_met", "not_applicable", "not_evaluable"]


def _criterion(extra: dict | None = None) -> dict:
    properties = {
        "verdict": {"type": "string", "enum": VERDICTS},
        "evidence": {"type": "array", "items": {"type": "string"}},
        "rationale": {"type": "string"},
    }
    properties.update(extra or {})
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


_INCIDENTS = {
    "incidents": {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {"quote": {"type": "string"}, "kind": {"type": "string"}},
            "required": ["quote", "kind"],
            "additionalProperties": False,
        },
    }
}
_GAPS = {
    "gaps": {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {
                "teammate_time": {"type": "string"},
                "agent_time": {"type": "string"},
                "minutes": {"type": "integer"},
            },
            "required": ["teammate_time", "agent_time", "minutes"],
            "additionalProperties": False,
        },
    }
}
CRITERIA = {
    "greeting": _criterion(),
    "resolution": _criterion(),
    "notes_present": _criterion(),
    "clear_writing": _criterion(_INCIDENTS),
    "response_time": _criterion(_GAPS),
}
SCHEMA = {
    "type": "object",
    "properties": {
        "issue_summary": {"type": "string"},
        "criteria": {
            "type": "object",
            "properties": CRITERIA,
            "required": list(CRITERIA),
            "additionalProperties": False,
        },
        "limits": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["issue_summary", "criteria", "limits"],
    "additionalProperties": False,
}
SCORING = {
    "points": {
        "greeting": 10,
        "resolution": 40,
        "notes_present": 10,
        "clear_writing": 20,
        "response_time": 20,
    },
    "verdict_share": {"met": 1.0, "not_applicable": 1.0, "partly_met": 0.5, "not_met": 0.0},
    "excluded_verdicts": ["not_evaluable"],
    "per_incident": {"clear_writing": {"field": "incidents", "penalty": 5}},
    "code_checks": {
        "work_notes_present": "notes_present",
        "response_time": {"criterion": "response_time", "min_gap_minutes": 4},
    },
}

RECORD_GOOD = """Interaction Details

IMS0000001 Chat Closed Complete User Ended

Short description: Missing check Work notes: [DATE] 09:40:00 - [AGENT_NAME] (Work notes) [TEAMMATE] is missing a check.

Opened for: Assigned At: Assignment group: Assigned to:

[TEAMMATE] [DATE] 09:31:00 Live Chat Agents [AGENT_NAME]

Transcript: [09:30] Virtual Agent: Hello, how can I help you today? [09:30] Teammate: agent please
[09:31] System: Agent has joined. [09:31] Agent: Welcome to [PORTAL] live help! Somebody will be with you shortly. What is your question about?
[09:31] Teammate: my check is missing [09:32] Agent: Hello, my name is [AGENT_NAME] and I will be helping you today! [09:33] Agent: I created a case for you, UR0000001. [09:34] Teammate: thank you
[09:34] Agent: You're welcome! [09:35] Virtual Agent: This chat has ended
"""

RECORD_SLOW = """IMS0000002 Chat Closed Complete Agent Ended

Short description: Work notes:

Transcript: [10:00] Virtual Agent: Hello [10:01] System: Agent has joined. [10:01] Agent: Welcome to live help! Somebody will be with you shortly.
[10:02] Teammate: i need help with my deposit [10:03] Teammate: hello?
[10:09] Agent: Hello, wich deposit do you mean? [10:10] Teammate: direct deposit [10:10] System: The conversation is timing out, please see if you are still there. [10:13] Agent: pls wait
[10:20] System: Agent has ended the conversation.
"""

RECORDS = {"chat-001": RECORD_GOOD, "chat-002": RECORD_SLOW}


def verdict(value: str, *evidence: str, **extra) -> dict:
    return {"verdict": value, "evidence": list(evidence), "rationale": "because", **extra}


def good_output() -> dict:
    """What a careful judge would return for RECORD_GOOD."""
    return {
        "issue_summary": "The teammate's check is missing.",
        "criteria": {
            "greeting": verdict("met", "Hello, my name is [AGENT_NAME]"),
            "resolution": verdict("met", "I created a case for you, UR0000001."),
            "notes_present": verdict("met", "is missing a check."),
            "clear_writing": verdict("met", incidents=[]),
            "response_time": verdict("met", gaps=[]),
        },
        "limits": [],
    }


def slow_output() -> dict:
    """What a careful judge would return for RECORD_SLOW."""
    return {
        "issue_summary": "Help with a direct deposit.",
        "criteria": {
            "greeting": verdict("met", "Hello, wich deposit do you mean?"),
            "resolution": verdict("not_evaluable"),
            "notes_present": verdict("not_met"),
            "clear_writing": verdict(
                "not_met",
                incidents=[
                    {"quote": "wich", "kind": "misspelling"},
                    {"quote": "pls", "kind": "slang"},
                ],
            ),
            "response_time": verdict(
                "not_met",
                gaps=[{"teammate_time": "10:02", "agent_time": "10:09", "minutes": 7}],
            ),
        },
        "limits": [],
    }


OUTPUTS = {"chat-001": good_output, "chat-002": slow_output}


def make_rubric_files(folder: Path, name: str = "tiny-v1") -> Path:
    """Write the three rubric files and return the base path (without extension)."""
    folder.mkdir(parents=True, exist_ok=True)
    base = folder / name
    base.with_name(name + ".md").write_text(PROMPT, encoding="utf-8")
    base.with_name(name + ".schema.json").write_text(json.dumps(SCHEMA), encoding="utf-8")
    base.with_name(name + ".scoring.json").write_text(json.dumps(SCORING), encoding="utf-8")
    return base


class FakeAuditJudge:
    """Answers from a table keyed by the record id found in the request. No network."""

    def __init__(self, outputs: dict[str, object] | None = None, fail: set[str] | None = None):
        self.outputs = outputs or {key: make() for key, make in OUTPUTS.items()}
        self.fail = fail or set()
        self.requests: list[dict] = []
        self.in_flight = 0
        self.max_in_flight = 0

    async def __call__(self, request: dict) -> JudgeResponse:
        self.requests.append(request)
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        await asyncio.sleep(0)
        self.in_flight -= 1
        user = request["messages"][0]["content"]
        record_id = next(key for key, text in RECORDS.items() if text.strip() in user)
        if record_id in self.fail:
            raise RuntimeError("simulated API failure")
        output = self.outputs[record_id]
        raw = output if isinstance(output, str) else json.dumps(output)
        return JudgeResponse(
            raw_text=raw,
            stop_reason="end_turn",
            served_model=request["model"],
            input_tokens=1000,
            output_tokens=200,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
            latency_s=0.01,
        )


# --- the same rubric with its criteria as one list --------------------------------------
# A schema with one object per criterion can be too large for the API to compile. The
# flat form has a single entry shape; code then checks what the schema no longer can.

LIST_SCHEMA = {
    "type": "object",
    "properties": {
        "issue_summary": {"type": "string"},
        "criteria": {
            "type": "array",
            "items": _criterion({"id": {"type": "string", "enum": list(CRITERIA)}}),
        },
        "writing_incidents": _INCIDENTS["incidents"],
        "response_gaps": _GAPS["gaps"],
        "limits": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["issue_summary", "criteria", "writing_incidents", "response_gaps", "limits"],
    "additionalProperties": False,
}
LIST_SCORING = {
    **SCORING,
    # criterion -> {field inside the criterion: top-level list of the answer}
    "attach": {
        "clear_writing": {"incidents": "writing_incidents"},
        "response_time": {"gaps": "response_gaps"},
    },
    "verdicts": {"notes_present": ["met", "not_met"]},
}


def to_list_form(output: dict) -> dict:
    """The answer a judge gives under LIST_SCHEMA for the same findings."""
    criteria = output["criteria"]
    entries = [
        {"id": name, **{key: result[key] for key in ("verdict", "evidence", "rationale")}}
        for name, result in criteria.items()
    ]
    return {
        "issue_summary": output["issue_summary"],
        "criteria": entries,
        "writing_incidents": criteria["clear_writing"]["incidents"],
        "response_gaps": criteria["response_time"]["gaps"],
        "limits": output["limits"],
    }


def make_list_rubric_files(folder: Path, name: str = "flat-v1") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    base = folder / name
    base.with_name(name + ".md").write_text(PROMPT, encoding="utf-8")
    base.with_name(name + ".schema.json").write_text(json.dumps(LIST_SCHEMA), encoding="utf-8")
    base.with_name(name + ".scoring.json").write_text(json.dumps(LIST_SCORING), encoding="utf-8")
    return base
