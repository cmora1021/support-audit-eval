"""Read one redacted chat record: its header fields and its transcript turns.

The layout is the ticket-system export after `tools.redact`: a `Short description:` /
`Work notes:` line, and a transcript whose entries look like `[hh:mm] Speaker: text`,
several to a line. Only the labels below are relied on.
"""

import re
from dataclasses import dataclass

TURN = re.compile(r"\[(\d\d:\d\d)\] (Virtual Agent|System|Agent|Teammate):")
TRANSCRIPT_MARK = "Transcript:"
AGENT_JOINED = "Agent has joined"
# The message the system posts under the agent's label when a live agent joins.
AUTOMATIC_WELCOME = re.compile(r"will be with you shortly", re.IGNORECASE)
# The export prints these two header lines wherever a page starts, even mid-transcript.
HEADER_IN_TRANSCRIPT = re.compile(r"(?m)^Opened for:.*\n+(?!\[\d\d:\d\d\]).*$")
HEADER_FIELDS = re.compile(
    r"Short description:(?P<description>.*?)Work notes:(?P<notes>.*?)(?:\n\s*\n|\Z)", re.DOTALL
)


@dataclass(frozen=True)
class Turn:
    time: str
    speaker: str
    text: str
    automatic: bool = False


@dataclass(frozen=True)
class Record:
    short_description: str
    work_notes: str
    turns: list[Turn]
    audited: list[Turn]  # from the last "Agent has joined." on


def parse_record(text: str) -> Record:
    header = HEADER_FIELDS.search(text)
    description = " ".join(header["description"].split()) if header else ""
    notes = " ".join(header["notes"].split()) if header else ""
    if TRANSCRIPT_MARK in notes:  # an empty work-notes field runs straight into the chat
        notes = notes.split(TRANSCRIPT_MARK)[0].strip()

    start = text.find(TRANSCRIPT_MARK)
    body = HEADER_IN_TRANSCRIPT.sub("", text[start:]) if start >= 0 else ""
    markers = list(TURN.finditer(body))
    ends = [marker.start() for marker in markers[1:]] + [len(body)] * bool(markers)
    turns = [
        Turn(marker.group(1), marker.group(2), " ".join(body[marker.end() : end].split()))
        for marker, end in zip(markers, ends, strict=True)
    ]

    joins = [
        index
        for index, turn in enumerate(turns)
        if turn.speaker == "System" and AGENT_JOINED in turn.text
    ]
    audited = turns[joins[-1] + 1 :] if joins else []
    if audited and audited[0].speaker == "Agent" and AUTOMATIC_WELCOME.search(audited[0].text):
        first = audited[0]
        audited[0] = Turn(first.time, first.speaker, first.text, automatic=True)
    return Record(description, notes, turns, audited)


def _minutes(clock: str) -> int:
    hours, minutes = clock.split(":")
    return int(hours) * 60 + int(minutes)


def response_gaps(record: Record, min_gap_minutes: int = 4) -> list[dict]:
    """Waits of `min_gap_minutes` or more between the teammate's first unanswered message
    and the agent's next typed reply.

    Time stamps have one-minute precision, so with a 3-minute limit a difference of 3 may
    or may not be over it; only 4 or more is certain. System lines and the automatic
    welcome are not replies. A message that never got a reply is not a gap.
    """
    gaps: list[dict] = []
    waiting_since: str | None = None
    for turn in record.audited:
        if turn.speaker == "Teammate":
            waiting_since = waiting_since or turn.time
        elif turn.speaker == "Agent" and not turn.automatic and waiting_since:
            minutes = (_minutes(turn.time) - _minutes(waiting_since)) % (24 * 60)
            if minutes >= min_gap_minutes:
                gaps.append(
                    {"teammate_time": waiting_since, "agent_time": turn.time, "minutes": minutes}
                )
            waiting_since = None
    return gaps
