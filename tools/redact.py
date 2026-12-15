"""Redact exported chat transcripts on this machine, before anyone else reads them.

    python -m tools.redact --config private/redaction.toml

Input: text extracted from ticket-system chat exports (one file per chat). Output: one
redacted file per chat, a private map from real identifiers to placeholders, and a private
review list of everything removed by guesswork.

What is replaced, in this order:

1. Names the export states outright: transcript speakers, "opened for", "assigned to",
   work-note authors and "run by". They are replaced everywhere, in every chat.
2. Structured identifiers: links, emails, URLs, phone numbers, record numbers, long digit
   runs and dates.
3. The organisation's own terms, listed in the private config file.
4. Words the vocabulary does not know. A capitalised unknown word is treated as a proper
   noun. A lowercase unknown word is removed only from the customer's turns, because the
   agent's spelling is part of what the QA rubric grades.

Step 4 is a heuristic. It over-redacts rare words and can miss a name that is also an
ordinary word, so a person must spot-check the output before it leaves the machine.

The module never prints redacted values: the command line reports counts only.
"""

import argparse
import json
import re
import sys
import tomllib
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree

SPEAKER = re.compile(r"\[(\d\d:\d\d)\] ([^:\[\]\n]{1,40}):")
NON_PERSON_SPEAKERS = {"Agent", "System", "Agent, Virtual"}
HEADER_VALUES = re.compile(
    r"(?m)^(?P<opened>.+?) \d{4}-\d\d-\d\d \d\d:\d\d:\d\d "
    r"(?P<group>.*?Agents)(?: (?P<assigned>.+))?$"
)
RUN_BY_HEADER = re.compile(r"(?m)\d\d:\d\d:\d\d \w+ \w+ Time (?P<name>.+) interaction$")
RUN_BY_LINE = re.compile(r"(?m)^Run By : (?P<name>.+)$")
WORK_NOTE_AUTHOR = re.compile(r"\d\d:\d\d:\d\d - (?P<name>.+?) \(Work notes\)")
SELF_INTRODUCTION = re.compile(
    r"(?:[Mm]y name is|[Tt]his is|I am|I'm|I’m) (?P<name>[A-Z][a-zÀ-ÿ'’-]+(?: [A-Z][a-zÀ-ÿ'’-]+)?)"
)

TRANSCRIPT_MARK = "Transcript:"
RELATED_LISTS_MARK = "Related List Title:"

TEAMMATE = "[TEAMMATE]"
AGENT_NAME = "[AGENT_NAME]"
PERSON = "[PERSON]"
UNKNOWN = "[REDACTED]"

MENTION_LINK = re.compile(r"@\w*\[[^|\]\n]*\|([^\]\n]*)\]")
# The dot in the domain is optional: people mistype addresses, and a name inside one is
# glued to other letters where the name list cannot see it.
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)*")
URL = re.compile(
    r"https?://\S+|\bwww\.\S+|\b[\w-]+(?:\.[\w-]+)*\.(?:com|net|org|io|gov|edu)\b\S*"
    r"|\S*\.do\?\S*"
)
STREET_WORD = (
    r"(?:st|street|ave|avenue|rd|road|dr|drive|blvd|boulevard|ln|lane|ct|court|way|pl|place"
    r"|hwy|highway|pkwy|parkway|cir|circle|ter|terrace|trl|trail)"
)
# "1234 NE 16th Terrace, Springfield FL 33101", "1234 NE 3rd st. Springfield FL 33101",
# or a street line on its own. Checked before numbers are replaced.
ADDRESS = re.compile(
    r"\b\d{1,6} [A-Za-z0-9 .,#'-]{3,60}?,? [A-Z]{2},? \d{5}(?:-\d{4})?\b"
    rf"|\b\d{{1,6}} (?:[A-Za-z0-9.]+ ){{1,4}}?{STREET_WORD}\b\.?",
    re.IGNORECASE,
)
SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
# Hyphens include the typographic ones (U+2010 to U+2014) that word processors insert.
_DASH = r"[-.\u2010-\u2014 ]"
PHONE = re.compile(rf"(?<!\d)(?:\+?1{_DASH}?)?\(?\d{{3}}\)?{_DASH}?\d{{3}}{_DASH}\d{{4}}(?!\d)")
HEX_ID = re.compile(r"\b[0-9a-f]{32}\b")
RECORD_ID = re.compile(r"\b([A-Z]{2,5})(\d{5,})\b")
ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
SLASH_DATE = re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b")
MONTH = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
    r"|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
# "December 25, 1962", "Dec 25th", "25 December 1962". A month on its own is kept.
WRITTEN_DATE = re.compile(
    rf"\b{MONTH}\.? \d{{1,2}}(?:st|nd|rd|th)?(?:,? \d{{4}})?\b"
    rf"|\b\d{{1,2}}(?:st|nd|rd|th)? (?:of )?{MONTH}\.?(?:,? \d{{4}})?\b",
    re.IGNORECASE,
)
LONG_NUMBER = re.compile(r"(?<![A-Za-z0-9])\d{5,}(?![A-Za-z0-9])")
SHORT_NUMBER = re.compile(
    r"(?<![A-Za-z0-9$.,:/-])(?!(?:19|20)\d\d(?!\d))\d{4}(?![A-Za-z0-9:/-]|[.,]\d)"
)

NAME_TOKEN = re.compile(r"[A-Za-zÀ-ÿ]+(?:['’-][A-Za-zÀ-ÿ]+)*")
PLACEHOLDER_OR_WORD = re.compile(
    r"\[[A-Z_]+\]|(?<![A-Za-z0-9À-ÿ])[A-Za-zÀ-ÿ]+(?:['’-][A-Za-zÀ-ÿ]+)*(?![A-Za-z0-9À-ÿ])"
)
SUFFIXES = ("'s", "ing", "ed", "es", "ly", "s", "d")
CONTRACTIONS = frozenset(
    "i'm i'll i've i'd you're you'll you've you'd we're we'll we've we'd they're they'll "
    "they've they'd he's she's it's that's there's what's here's let's who's don't doesn't "
    "didn't can't couldn't won't wouldn't shouldn't isn't aren't wasn't weren't haven't "
    "hasn't hadn't".split()
)
CONTRACTIONS |= {word.replace("'", "") for word in CONTRACTIONS} - {"ill", "id", "were", "well"}
CALENDAR_WORDS = frozenset(
    "january february march april may june july august september october november december "
    "jan feb mar apr jun jul aug sep sept oct nov dec monday tuesday wednesday thursday "
    "friday saturday sunday mon tue tues wed thu thur thurs fri sat sun".split()
)
# What the export prints at every page break, which lands in the middle of long chats.
PAGE_FURNITURE = re.compile(
    r"(?m)^Run By : .+\n+\d{4}-\d\d-\d\d \d\d:\d\d:\d\d .*Time\n+"
    r"\f?Interaction Details\n*(?:page \d+\n+)?"
)
MIN_TOKEN = 3
WIDESPREAD_CHATS = 4
FREQUENT_PROPER_NOUN = 5


class RedactionError(Exception):
    """The redaction could not be set up or run."""


# --- reading inputs ---------------------------------------------------------------------


def _parse_xml(data: bytes, path: Path) -> ElementTree.Element:
    # An office document never needs a DTD. Refusing one rules out external entities and
    # entity-expansion bombs without adding an XML library.
    if b"<!DOCTYPE" in data or b"<!ENTITY" in data:
        raise RedactionError(f"{path}: XML with a DTD or entity declarations is not accepted")
    return ElementTree.fromstring(data)


def _read_xlsx(path: Path) -> str:
    """Each sheet as a "## name" line followed by its rows, cells joined with " | "."""
    main = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    relation = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    with zipfile.ZipFile(path) as archive:
        members = set(archive.namelist())
        shared: list[str] = []
        if "xl/sharedStrings.xml" in members:
            strings = _parse_xml(archive.read("xl/sharedStrings.xml"), path)
            shared = [
                "".join(node.text or "" for node in item.iter(f"{main}t"))
                for item in strings.iter(f"{main}si")
            ]
        targets = {
            node.get("Id"): node.get("Target")
            for node in _parse_xml(archive.read("xl/_rels/workbook.xml.rels"), path)
        }
        lines: list[str] = []
        for sheet in _parse_xml(archive.read("xl/workbook.xml"), path).iter(f"{main}sheet"):
            target = targets[sheet.get(relation)]
            member = target.lstrip("/") if target.startswith("/") else f"xl/{target}"
            lines.append(f"## {sheet.get('name')}")
            for row in _parse_xml(archive.read(member), path).iter(f"{main}row"):
                cells = []
                for cell in row.iter(f"{main}c"):
                    value = cell.find(f"{main}v")
                    if cell.get("t") == "s" and value is not None:
                        text = shared[int(value.text)]
                    elif cell.get("t") == "inlineStr":
                        text = "".join(node.text or "" for node in cell.iter(f"{main}t"))
                    else:
                        text = value.text if value is not None else ""
                    text = " ".join((text or "").split())
                    if text:
                        cells.append(text)
                if cells:
                    lines.append(" | ".join(cells))
    return "\n".join(lines)


def read_text(path: Path) -> str:
    """Text of a .txt, .docx or .xlsx file, using only the standard library."""
    suffix = path.suffix.lower()
    if suffix == ".xlsx":
        return _read_xlsx(path)
    if suffix != ".docx":
        return path.read_text(encoding="utf-8")
    word = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    with zipfile.ZipFile(path) as archive:
        data = archive.read("word/document.xml")
    root = _parse_xml(data, path)
    paragraphs = (
        "".join(node.text or "" for node in paragraph.iter(f"{word}t"))
        for paragraph in root.iter(f"{word}p")
    )
    return "\n".join(paragraphs)


@dataclass(frozen=True)
class Config:
    input_dir: Path
    output_dir: Path
    map_path: Path
    review_path: Path
    terms: dict[str, str]
    vocab_files: tuple[Path, ...] = ()
    word_files: tuple[Path, ...] = ()
    allow_words: frozenset[str] = frozenset()
    extra_names: tuple[str, ...] = ()
    keep_id_prefixes: frozenset[str] = frozenset({"KB"})
    redact_unknown_lowercase: bool = True
    # Reference documents (scripts, article lists, routing tables): output name -> source.
    reference_files: tuple[tuple[str, Path], ...] = ()
    reference_dir: Path | None = None
    reference_review_path: Path | None = None
    # (output name or "", regular expression, replacement) applied to reference text.
    reference_masks: tuple[tuple[str, str, str], ...] = ()


def load_config(path: str | Path) -> Config:
    path = Path(path)
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise RedactionError(f"cannot read {path}: {exc}") from exc
    base = path.parent
    paths = raw.get("paths", {})
    options = raw.get("options", {})
    reference = raw.get("reference", {})
    try:
        return Config(
            input_dir=base / paths["input_dir"],
            output_dir=base / paths["output_dir"],
            map_path=base / paths.get("map_file", "redaction_map.json"),
            review_path=base / paths.get("review_file", "redaction_review.txt"),
            terms={str(term): str(label) for term, label in raw.get("terms", {}).items()},
            vocab_files=tuple(base / name for name in paths.get("vocab_files", [])),
            word_files=tuple(
                found
                for pattern in paths.get("word_files", [])
                for found in sorted(base.glob(pattern))
            ),
            allow_words=frozenset(word.lower() for word in options.get("allow_words", [])),
            extra_names=tuple(options.get("extra_names", [])),
            keep_id_prefixes=frozenset(options.get("keep_id_prefixes", ["KB"])),
            redact_unknown_lowercase=bool(options.get("redact_unknown_lowercase", True)),
            reference_files=tuple(
                (str(name), base / source) for name, source in reference.get("files", {}).items()
            ),
            reference_dir=base / reference.get("output_dir", "reference_redacted"),
            reference_review_path=base / reference.get("review_file", "reference_review.txt"),
            reference_masks=tuple(
                (str(mask.get("file", "")), mask["pattern"], mask["replacement"])
                for mask in reference.get("mask", [])
            ),
        )
    except KeyError as exc:
        raise RedactionError(f"{path}: missing [paths] entry {exc}") from exc


# --- names ------------------------------------------------------------------------------


@dataclass(frozen=True)
class DocumentNames:
    """The people an export names outright, by the role they play in that chat."""

    teammates: frozenset[str] = frozenset()
    agents: frozenset[str] = frozenset()
    others: frozenset[str] = frozenset()

    def all(self) -> frozenset[str]:
        return self.teammates | self.agents | self.others


def find_names(text: str) -> DocumentNames:
    teammates = {label for _, label in SPEAKER.findall(text) if label not in NON_PERSON_SPEAKERS}
    agents: set[str] = set()
    others: set[str] = set()
    header = HEADER_VALUES.search(text)
    if header:
        teammates.add(header["opened"])
        if header["assigned"]:
            agents.add(header["assigned"])
    agents.update(match["name"] for match in WORK_NOTE_AUTHOR.finditer(text))
    # A nickname differs from the name on the record, so take introductions at their word.
    for speaker, turn in speaker_turns(text):
        if speaker in ("System", "Agent, Virtual"):
            continue
        introduced = {match["name"] for match in SELF_INTRODUCTION.finditer(turn)}
        (agents if speaker == "Agent" else teammates).update(introduced)
    others.update(match["name"] for match in RUN_BY_HEADER.finditer(text))
    others.update(match["name"] for match in RUN_BY_LINE.finditer(text))
    return DocumentNames(_clean(teammates), _clean(agents) - _clean(teammates), _clean(others))


def speaker_turns(text: str) -> list[tuple[str, str]]:
    """(speaker label, what they wrote) for every turn of the transcript."""
    markers = list(SPEAKER.finditer(text, max(text.find(TRANSCRIPT_MARK), 0)))
    if not markers:
        return []
    ends = [marker.start() for marker in markers[1:]] + [len(text)]
    return [
        (marker.group(2), text[marker.end() : end])
        for marker, end in zip(markers, ends, strict=True)
    ]


def _clean(names: set[str]) -> frozenset[str]:
    return frozenset(name.strip() for name in names if name.strip())


def name_variants(name: str) -> list[str]:
    """The name as written, and "First Last" when it was written "Last, First"."""
    variants = [name]
    if "," in name:
        last, first = (part.strip() for part in name.split(",", 1))
        variants += [f"{first} {last}", f"{last} {first}"]
    return variants


def name_tokens(name: str) -> set[str]:
    return {token for token in NAME_TOKEN.findall(name) if len(token) >= MIN_TOKEN}


# --- vocabulary -------------------------------------------------------------------------


def build_vocabulary(
    documents: list[str],
    reference_texts: list[str],
    allow_words: frozenset[str],
    names: frozenset[str] = frozenset(),
    word_texts: list[str] | None = None,
) -> set[str]:
    """Words considered ordinary: anything in the reference material, plus words that
    appear in lowercase in at least two chats.

    A person's name counts as ordinary only if the reference material uses the word
    ("Will", "May"); a customer typing a name in lowercase does not make it ordinary.
    """
    # From the reference material: every word used in lowercase, plus proper nouns it uses
    # often (systems, vendors). A capitalised word it mentions once or twice may be a person.
    lowercase_words: set[str] = set()
    capitalised: Counter = Counter()
    for text in reference_texts:
        for word in NAME_TOKEN.findall(text.replace("’", "'")):
            if word.islower():
                lowercase_words.add(word)
            else:
                capitalised[word.lower()] += 1
    reference = lowercase_words | {
        word for word, count in capitalised.items() if count >= FREQUENT_PROPER_NOUN
    }
    lowercase_in: Counter = Counter()
    any_case_in: Counter = Counter()
    for text in documents:
        text = text.replace("’", "'")
        lowercase_in.update(
            set(re.findall(r"(?<![A-Za-z])[a-z]+(?:['-][a-z]+)*(?![A-Za-z])", text))
        )
        any_case_in.update({word.lower() for word in NAME_TOKEN.findall(text)})
    # Lowercase in two chats, or any spelling in four: export boilerplate ("Transcript")
    # and sentence openers ("Enjoy") only ever appear capitalised.
    from_chats = {word for word, count in lowercase_in.items() if count >= 2}
    from_chats |= {word for word, count in any_case_in.items() if count >= WIDESPREAD_CHATS}
    # General prose (word files) widens the vocabulary with its lowercase words only, so a
    # name mentioned there never becomes ordinary.
    for text in word_texts or []:
        from_chats.update(re.findall(r"(?<![A-Za-z'])[a-z]+(?:'[a-z]+)?(?![A-Za-z'])", text))
    name_words = {token.lower() for name in names for token in name_tokens(name)}
    builtin = CONTRACTIONS | CALENDAR_WORDS
    return reference | set(allow_words) | builtin | (from_chats - name_words)


def _edit_distance_at_most(a: str, b: str, limit: int) -> bool:
    if abs(len(a) - len(b)) > limit:
        return False
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        current = [i]
        for j, char_b in enumerate(b, 1):
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (char_a != char_b))
            )
        if min(current) > limit:
            return False
        previous = current
    return previous[-1] <= limit


# --- the redactor -----------------------------------------------------------------------


@dataclass
class Redactor:
    terms: dict[str, str]
    vocabulary: set[str]
    all_names: frozenset[str] = frozenset()
    keep_id_prefixes: frozenset[str] = frozenset({"KB"})
    redact_unknown_lowercase: bool = True
    id_map: dict[str, str] = field(default_factory=dict)
    review: list[tuple[str, str, str]] = field(default_factory=list)
    _typo_cache: dict[str, bool] = field(default_factory=dict)
    _serials: Counter = field(default_factory=Counter)

    # -- names

    def _is_ordinary_word(self, token: str) -> bool:
        return token.lower() in self.vocabulary

    def _replace_names(self, text: str, names: frozenset[str], label: str, local: bool) -> str:
        for name in sorted(names, key=len, reverse=True):
            for variant in name_variants(name):
                # Whole words only: a short name must not match inside "resolution".
                text = re.sub(
                    rf"(?<![A-Za-zÀ-ÿ]){re.escape(variant)}(?![A-Za-zÀ-ÿ])",
                    label,
                    text,
                    flags=re.IGNORECASE,
                )
        for token in sorted(
            {t for name in names for t in name_tokens(name)}, key=len, reverse=True
        ):
            if self._is_ordinary_word(token):
                # "May", "Will", "Mark": only the capitalised forms, and only in the
                # chats where that person takes part, so ordinary sentences survive.
                if not local:
                    continue
                forms = {token, token.capitalize(), token.upper()} - {token.lower()}
                pattern = "|".join(re.escape(form) for form in sorted(forms, key=len, reverse=True))
                text = re.sub(rf"(?<![A-Za-zÀ-ÿ])(?:{pattern})(?![A-Za-zÀ-ÿ])", label, text)
            else:
                text = re.sub(
                    rf"(?<![A-Za-zÀ-ÿ]){re.escape(token)}(?![A-Za-zÀ-ÿ])",
                    label,
                    text,
                    flags=re.IGNORECASE,
                )
        return text

    # -- identifiers

    def _fake_id(self, match: re.Match) -> str:
        prefix, real = match.group(1), match.group(0)
        if prefix in self.keep_id_prefixes:
            return real
        if real not in self.id_map:
            self._serials[prefix] += 1
            self.id_map[real] = f"{prefix}{self._serials[prefix]:07d}"
        return self.id_map[real]

    def _replace_identifiers(self, text: str, personal: bool = True) -> str:
        """`personal=False` is for policy text: contact details and record numbers still
        go, but dates, short numbers and street-like phrases are content there."""
        text = MENTION_LINK.sub(lambda match: f"(link: {match.group(1)})", text)
        text = EMAIL.sub("[EMAIL]", text)
        text = URL.sub("[URL]", text)
        text = HEX_ID.sub("[RECORD_ID]", text)
        if not personal:
            text = PHONE.sub("[PHONE]", text)
            text = RECORD_ID.sub(self._fake_id, text)
            return LONG_NUMBER.sub("[NUMBER]", text)
        text = ADDRESS.sub("[ADDRESS]", text)
        text = SSN.sub("[SSN]", text)
        text = PHONE.sub("[PHONE]", text)
        text = RECORD_ID.sub(self._fake_id, text)
        text = ISO_DATE.sub("[DATE]", text)
        text = SLASH_DATE.sub("[DATE]", text)
        text = WRITTEN_DATE.sub("[DATE]", text)
        # Remapped record numbers keep their letter prefix, so this cannot touch them.
        text = LONG_NUMBER.sub("[NUMBER]", text)
        return SHORT_NUMBER.sub("[NUMBER]", text)

    # -- organisation terms

    def _replace_terms(self, text: str) -> str:
        for term in sorted(self.terms, key=len, reverse=True):
            escaped = re.escape(term)
            # Short terms need word boundaries or they would match inside ordinary words.
            pattern = escaped if len(term) >= 6 else rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])"
            text = re.sub(pattern, self.terms[term], text, flags=re.IGNORECASE)
        return text

    # -- unknown words

    def _is_known(self, word: str) -> bool:
        lowered = word.lower().replace("’", "'").strip("'-")
        if len(lowered) < MIN_TOKEN or lowered in self.vocabulary:
            return True
        if "-" in lowered and all(self._is_known(part) for part in lowered.split("-")):
            return True
        return any(
            lowered.endswith(suffix) and lowered[: -len(suffix)] in self.vocabulary
            for suffix in SUFFIXES
        )

    def _looks_like_a_typo(self, word: str) -> bool:
        """A lowercase word close to a known one is a misspelling, not a name."""
        if len(word) < 5:
            return False
        if word not in self._typo_cache:
            limit = 1 if len(word) < 7 else 2
            self._typo_cache[word] = any(
                _edit_distance_at_most(word, known, limit)
                for known in self.vocabulary
                if abs(len(known) - len(word)) <= limit and len(known) >= 4
            )
        return self._typo_cache[word]

    def _replace_unknown_words(self, segment: str, customer_turn: bool, doc_id: str) -> str:
        def decide(match: re.Match) -> str:
            word = match.group(0)
            if word.startswith("[") or self._is_known(word):
                return word
            if word.islower():
                if not (customer_turn and self.redact_unknown_lowercase):
                    return word
                if self._looks_like_a_typo(word):
                    return word
            self.review.append((doc_id, "customer" if customer_turn else "other", word))
            return UNKNOWN

        return PLACEHOLDER_OR_WORD.sub(decide, segment)

    def _replace_unknown_by_speaker(self, text: str, doc_id: str) -> str:
        start = text.find(TRANSCRIPT_MARK)
        if start < 0:
            return self._replace_unknown_words(text, False, doc_id)
        pieces = [self._replace_unknown_words(text[:start], False, doc_id)]
        position, customer = start, False
        for marker in SPEAKER.finditer(text, start):
            pieces.append(
                self._replace_unknown_words(text[position : marker.start()], customer, doc_id)
            )
            pieces.append(marker.group(0))
            position, customer = marker.end(), marker.group(2) == "Teammate"
        pieces.append(self._replace_unknown_words(text[position:], customer, doc_id))
        return "".join(pieces)

    # -- one document

    def redact(self, text: str, doc_id: str) -> str:
        names = find_names(text)

        # Keep the record itself, drop the export's trailing lists of related tables.
        transcript_at = text.find(TRANSCRIPT_MARK)
        tail_at = text.find(RELATED_LISTS_MARK, max(transcript_at, 0))
        if tail_at >= 0:
            text = text[:tail_at].rstrip() + "\n"
        text = PAGE_FURNITURE.sub("", text).replace("\f", "")
        text = re.sub(r"(?m)^page \d+\n+", "", text)

        def speaker_label(match: re.Match) -> str:
            label = match.group(2)
            if label == "Agent, Virtual":
                label = "Virtual Agent"
            elif label not in NON_PERSON_SPEAKERS:
                label = "Teammate"
            return f"[{match.group(1)}] {label}:"

        text = SPEAKER.sub(speaker_label, text)
        text = self._replace_names(text, names.teammates, TEAMMATE, local=True)
        text = self._replace_names(text, names.agents, AGENT_NAME, local=True)
        text = self._replace_names(text, names.others, PERSON, local=True)
        text = self._replace_names(text, self.all_names - names.all(), PERSON, local=False)
        text = self._replace_identifiers(text)
        text = self._replace_terms(text)
        return self._replace_unknown_by_speaker(text, doc_id)

    def redact_reference(self, text: str, masks: list[tuple[str, str]]) -> str:
        """Policy text: known names, contact details and organisation terms are replaced.
        Nothing is removed by guesswork, which would shred a document full of proper
        nouns, so `possible_names` lists what a person should look at."""
        text = self._replace_names(text, self.all_names, PERSON, local=False)
        text = self._replace_identifiers(text, personal=False)
        text = self._replace_terms(text)
        for pattern, replacement in masks:
            text = re.sub(pattern, replacement, text)
        return text


# --- checking the result ----------------------------------------------------------------


def find_leaks(redacted: str, names: frozenset[str], terms: dict[str, str], vocabulary: set[str]):
    """Count things that should be gone. Returns {kind: count}; empty means clean."""
    leaks: Counter = Counter()
    for kind, pattern in (("email", EMAIL), ("url", URL), ("phone", PHONE), ("record id", HEX_ID)):
        leaks[kind] += len(pattern.findall(redacted))
    leaks["long number"] += len(LONG_NUMBER.findall(redacted))
    lowered = redacted.lower()
    leaks["organisation term"] += sum(term.lower() in lowered for term in terms if len(term) >= 6)
    for name in names:
        for token in name_tokens(name):
            if token.lower() in vocabulary:
                continue  # an ordinary word too; cannot be told apart by a text search
            if re.search(
                rf"(?<![A-Za-zÀ-ÿ]){re.escape(token)}(?![A-Za-zÀ-ÿ])", redacted, re.IGNORECASE
            ):
                leaks["name"] += 1
    return {kind: count for kind, count in leaks.items() if count}


CAPITALISED_PAIR = re.compile(r"\b([A-Z][a-zà-ÿ'’-]+) ([A-Z][a-zà-ÿ'’-]+)\b")


def possible_names(texts: list[str], vocabulary: set[str]) -> Counter:
    """Capitalised word pairs in which neither word is ever written in lowercase: the
    shape of a person's name. Headings and product names show up too; a person decides."""
    lowercase = set(vocabulary)
    for text in texts:
        lowercase.update(re.findall(r"(?<![A-Za-zÀ-ÿ])[a-zà-ÿ]+(?![A-Za-zÀ-ÿ])", text))
    found: Counter = Counter()
    for text in texts:
        for first, second in CAPITALISED_PAIR.findall(text):
            if first.lower() not in lowercase and second.lower() not in lowercase:
                found[f"{first} {second}"] += 1
    return found


def redact_references(config: Config, redactor: Redactor) -> dict:
    """Write one redacted text file per reference document, under a neutral name."""
    if not config.reference_files:
        return {"files": 0, "possible_names": 0, "leaks": {}, "chars": 0}
    assert config.reference_dir is not None and config.reference_review_path is not None
    config.reference_dir.mkdir(parents=True, exist_ok=True)
    texts: dict[str, str] = {}
    leaks: dict[str, dict] = {}
    for name, source in config.reference_files:
        if not re.fullmatch(r"[a-z0-9_]+", name):
            raise RedactionError(f"reference name {name!r}: use lowercase letters, digits and _")
        if not source.is_file():
            raise RedactionError(f"reference file for {name!r} not found")
        masks = [(p, r) for target, p, r in config.reference_masks if target in ("", name)]
        text = redactor.redact_reference(read_text(source), masks).rstrip() + "\n"
        (config.reference_dir / f"{name}.txt").write_text(text, encoding="utf-8", newline="\n")
        texts[name] = text
        found = find_leaks(text, redactor.all_names, config.terms, redactor.vocabulary)
        if found:
            leaks[f"reference:{name}"] = found
    candidates = possible_names(list(texts.values()), redactor.vocabulary)
    config.reference_review_path.write_text(
        "Capitalised word pairs in the redacted reference documents that could be people\n"
        "(count, words). Add real names to extra_names and run again.\n\n"
        + "\n".join(f"{count}\t{pair}" for pair, count in candidates.most_common())
        + "\n",
        encoding="utf-8",
    )
    return {
        "files": len(texts),
        "possible_names": len(candidates),
        "leaks": leaks,
        "chars": sum(len(text) for text in texts.values()),
    }


# --- command line -----------------------------------------------------------------------


def run(config: Config) -> dict:
    sources = sorted(config.input_dir.glob("*.txt"))
    if not sources:
        raise RedactionError(f"no .txt files in {config.input_dir}")
    documents = [path.read_text(encoding="utf-8") for path in sources]
    references = [read_text(path) for path in config.vocab_files]

    per_document = [find_names(text) for text in documents]
    all_names = frozenset().union(*(names.all() for names in per_document)) | frozenset(
        config.extra_names
    )
    word_texts = [
        path.read_text(encoding="utf-8", errors="replace").replace("’", "'")
        for path in config.word_files
    ]
    vocabulary = build_vocabulary(documents, references, config.allow_words, all_names, word_texts)

    redactor = Redactor(
        terms=config.terms,
        vocabulary=vocabulary,
        all_names=all_names,
        keep_id_prefixes=config.keep_id_prefixes,
        redact_unknown_lowercase=config.redact_unknown_lowercase,
    )
    config.output_dir.mkdir(parents=True, exist_ok=True)
    for stale in config.output_dir.glob("chat-*.txt"):
        stale.unlink()

    chat_ids: dict[str, str] = {}
    placeholders: Counter = Counter()
    leaks: dict[str, dict] = {}
    for index, (source, text) in enumerate(zip(sources, documents, strict=True), 1):
        chat_id = f"chat-{index:03d}"
        chat_ids[source.stem] = chat_id
        redacted = redactor.redact(text, chat_id)
        (config.output_dir / f"{chat_id}.txt").write_text(redacted, encoding="utf-8", newline="\n")
        placeholders.update(re.findall(r"\[[A-Z_]+\]", redacted))
        found = find_leaks(redacted, all_names, config.terms, vocabulary)
        if found:
            leaks[chat_id] = found

    reference = redact_references(config, redactor)
    leaks.update(reference["leaks"])

    config.map_path.write_text(
        json.dumps(
            {"chats": chat_ids, "record_ids": redactor.id_map, "names": sorted(all_names)},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    config.review_path.write_text(
        "Words removed by guesswork (chat, speaker, word). Check for wrongly removed words\n"
        "and add them to allow_words; a name that is NOT in this list and still appears in\n"
        "a redacted chat belongs in extra_names.\n\n"
        + "\n".join(f"{doc}\t{speaker}\t{word}" for doc, speaker, word in redactor.review)
        + "\n",
        encoding="utf-8",
    )
    return {
        "chats": len(sources),
        "names_found": len(all_names),
        "vocabulary_size": len(vocabulary),
        "placeholders": dict(sorted(placeholders.items())),
        "record_ids_mapped": len(redactor.id_map),
        "guessed_removals": len(redactor.review),
        "guessed_removals_distinct": len({word.lower() for _, _, word in redactor.review}),
        "leaks": leaks,
        "reference": reference,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tools.redact", description="Redact exported chat transcripts locally."
    )
    parser.add_argument("--config", required=True, help="private TOML file with paths and terms")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        summary = run(config)
    except RedactionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(f"chats redacted        {summary['chats']}")
    print(f"names found           {summary['names_found']}")
    print(f"vocabulary size       {summary['vocabulary_size']}")
    print(f"record ids remapped   {summary['record_ids_mapped']}")
    print(
        f"removed by guesswork  {summary['guessed_removals']} "
        f"({summary['guessed_removals_distinct']} distinct words)"
    )
    for label, count in summary["placeholders"].items():
        print(f"  {label:<16}{count}")
    if summary["reference"]["files"]:
        print(f"reference files       {summary['reference']['files']}")
        print(f"reference size        {summary['reference']['chars']} characters")
        print(f"possible names        {summary['reference']['possible_names']}")
    if summary["leaks"]:
        print("LEAK CHECK FAILED (counts only):", file=sys.stderr)
        for chat_id, found in summary["leaks"].items():
            print(f"  {chat_id}: {found}", file=sys.stderr)
        return 1
    print("leak check            clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
