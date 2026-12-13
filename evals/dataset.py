"""Load and validate the eval cases, and enforce the human-review gate.

Run `python -m evals.dataset` for a summary, or `--show <case id>` to read one case
in a form that is easier to review than a JSONL line.
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from evals.config import ConfigError, load_config
from judge.schema import CRITERIA, SCORES


class DatasetError(Exception):
    """The cases file is missing, malformed, or fails validation."""


class UnreviewedCasesError(Exception):
    """Some cases still carry draft labels that no human has reviewed."""

    def __init__(self, case_ids: list[str]):
        self.case_ids = case_ids
        super().__init__(
            f"{len(case_ids)} case(s) have reviewed: false ({', '.join(case_ids)}). "
            "Review the labels and set reviewed: true, or pass --allow-unreviewed."
        )


_Score = Field(ge=SCORES[0], le=SCORES[-1], strict=True)


class ExpectedScores(BaseModel):
    model_config = ConfigDict(extra="forbid")

    identity_verification: int = _Score
    probing_questions: int = _Score
    policy_accuracy: int = _Score
    resolution_next_steps: int = _Score

    def as_dict(self) -> dict[str, int]:
        return {name: getattr(self, name) for name in CRITERIA}


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    transcript: str = Field(min_length=1)
    policy: str = Field(min_length=1)
    expected: ExpectedScores
    tags: list[str] = Field(min_length=1)
    reviewed: bool = Field(strict=True)
    # Why the draft labels are what they are. For the human reviewer only: the judge
    # never sees this field.
    label_notes: str = ""


def load_cases(path: str | Path) -> list[Case]:
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise DatasetError(f"cases file not found: {path}") from exc

    cases: list[Case] = []
    seen: set[str] = set()
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            case = Case.model_validate(json.loads(line))
        except json.JSONDecodeError as exc:
            raise DatasetError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
        except ValidationError as exc:
            raise DatasetError(f"{path}:{line_number}: invalid case: {exc}") from exc
        if case.id in seen:
            raise DatasetError(f"{path}:{line_number}: duplicate case id {case.id!r}")
        seen.add(case.id)
        cases.append(case)

    if not cases:
        raise DatasetError(f"no cases found in {path}")
    return cases


def unreviewed_ids(cases: list[Case]) -> list[str]:
    return [case.id for case in cases if not case.reviewed]


def require_reviewed(cases: list[Case]) -> None:
    """Raise unless every case has been reviewed by a human."""
    pending = unreviewed_ids(cases)
    if pending:
        raise UnreviewedCasesError(pending)


def dataset_sha256(path: str | Path) -> str:
    """Hash of the cases file, with newlines normalized so it is stable across platforms."""
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def _summary(cases: list[Case]) -> str:
    lines = [f"{len(cases)} cases, {len(cases) - len(unreviewed_ids(cases))} reviewed"]
    tags = Counter(tag for case in cases for tag in case.tags)
    lines.append("tags: " + ", ".join(f"{tag}={count}" for tag, count in sorted(tags.items())))
    for criterion in CRITERIA:
        counts = Counter(case.expected.as_dict()[criterion] for case in cases)
        spread = "  ".join(f"{score}: {counts.get(score, 0)}" for score in SCORES)
        lines.append(f"{criterion:<24} {spread}")
    return "\n".join(lines)


def _show(case: Case) -> str:
    expected = "\n".join(f"  {name}: {score}" for name, score in case.expected.as_dict().items())
    return (
        f"{case.id}  [{', '.join(case.tags)}]  reviewed: {str(case.reviewed).lower()}\n\n"
        f"POLICY\n{case.policy}\n\n"
        f"TRANSCRIPT\n{case.transcript}\n\n"
        f"EXPECTED\n{expected}\n\n"
        f"LABEL NOTES\n{case.label_notes or '(none)'}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m evals.dataset", description="Validate and inspect the eval cases."
    )
    parser.add_argument("--config", default="eval.toml", help="path to eval.toml")
    parser.add_argument("--show", metavar="CASE_ID", help="print one case in readable form")
    args = parser.parse_args(argv)

    try:
        cases = load_cases(load_config(args.config).paths.cases)
    except (ConfigError, DatasetError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.show:
        matches = [case for case in cases if case.id == args.show]
        if not matches:
            print(f"error: no case with id {args.show!r}", file=sys.stderr)
            return 2
        print(_show(matches[0]))
    else:
        print(_summary(cases))
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
