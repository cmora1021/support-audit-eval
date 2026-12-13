"""Load a judge prompt version and render the message for one case."""

import hashlib
import re
from pathlib import Path

USER_TEMPLATE = (
    "<policy>\n{policy}\n</policy>\n\n"
    "<transcript>\n{transcript}\n</transcript>\n\n"
    "Score this transcript against the rubric."
)

_VERSION_PATTERN = re.compile(r"[A-Za-z0-9_-]+")
# The "<" that opens a <policy> or <transcript> tag, opening or closing, any case/spacing.
_DELIMITER_PATTERN = re.compile(r"<(?=\s*/?\s*(?:policy|transcript)\b)", re.IGNORECASE)


class PromptError(Exception):
    """The requested prompt version does not exist or has an invalid name."""


def available_versions(prompts_dir: str | Path) -> list[str]:
    return sorted(path.stem for path in Path(prompts_dir).glob("*.md"))


def load_system_prompt(version: str, prompts_dir: str | Path) -> str:
    """Return prompts/<version>.md with normalized newlines.

    Newlines are normalized so the prompt hash is the same on Windows and Linux.
    """
    if not _VERSION_PATTERN.fullmatch(version):
        raise PromptError(f"invalid prompt version name: {version!r}")
    path = Path(prompts_dir) / f"{version}.md"
    if not path.is_file():
        known = ", ".join(available_versions(prompts_dir)) or "none"
        raise PromptError(f"prompt version {version!r} not found in {prompts_dir} (have: {known})")
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n").strip()
    if not text:
        raise PromptError(f"prompt file is empty: {path}")
    return text


def neutralize_delimiters(text: str) -> str:
    """Defang anything in `text` that looks like one of the prompt's own block tags.

    A transcript containing a literal `</transcript>` could otherwise close the data
    block early and have the rest of its text read as instructions. The opening `<` of
    such a tag becomes `&lt;`; all other text is returned unchanged.
    """
    return _DELIMITER_PATTERN.sub("&lt;", text)


def render_user_message(policy: str, transcript: str) -> str:
    """The transcript and policy go in tagged blocks so the judge can treat them as data."""
    return USER_TEMPLATE.format(
        policy=neutralize_delimiters(policy),
        transcript=neutralize_delimiters(transcript),
    )


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
