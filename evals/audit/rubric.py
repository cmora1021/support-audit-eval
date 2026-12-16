"""A rubric is three files next to each other: the judge prompt (`<name>.md`), the JSON
schema of the judge's answer (`<name>.schema.json`) and the table that turns verdicts
into points (`<name>.scoring.json`). The judge reports verdicts; the points are computed
here, so the arithmetic is the same on every run.

The schema may give `criteria` as an object with one entry per criterion, or as a list of
entries that each carry the criterion's `id`. The list form compiles to a much smaller
grammar, which matters once a rubric has more than a handful of criteria: the API rejects
schemas whose grammar is too large. `normalize_output` brings both into the object form.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class RubricError(Exception):
    """A rubric file is missing, unreadable or inconsistent with the others."""


@dataclass(frozen=True)
class Rubric:
    name: str
    system_prompt: str
    schema: dict[str, Any]
    points: dict[str, float]
    verdict_share: dict[str, float]
    excluded_verdicts: frozenset[str] = frozenset()
    # criterion -> {"field": list of incidents in the criterion, "penalty": points each}
    per_incident: dict[str, dict[str, Any]] = field(default_factory=dict)
    # facts computed from the record -> the criterion they are compared with
    code_checks: dict[str, Any] = field(default_factory=dict)
    # criterion -> {field inside the criterion: top-level list of the answer}
    attach: dict[str, dict[str, str]] = field(default_factory=dict)
    # criterion -> verdicts it accepts, where that is narrower than the schema's enum
    verdicts: dict[str, list[str]] = field(default_factory=dict)
    # Below this share of evaluable points a record gets no total: three criteria met
    # out of three is not the same finding as twelve out of twelve.
    min_evaluable_share: float = 0.0
    # criterion -> {"from": object of answers, "rules": [{"verdict", "when"}], "otherwise"}:
    # the verdict is worked out here from fixed questions, not taken from the judge
    derive: dict[str, dict[str, Any]] = field(default_factory=dict)


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RubricError(f"cannot read rubric file {path.name}: {exc.strerror}") from exc


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(_read(path))
    except json.JSONDecodeError as exc:
        raise RubricError(f"{path.name} is not valid JSON: {exc}") from exc


def _entry_schema(schema: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """The schema of one criterion entry and the criterion ids, for either form."""
    criteria = schema["properties"]["criteria"]
    if criteria.get("type") == "array":
        entry = criteria["items"]
        return entry, list(entry["properties"]["id"]["enum"])
    return next(iter(criteria["properties"].values())), list(criteria["properties"])


def verdict_names(schema: dict[str, Any]) -> list[str]:
    """Every verdict the schema allows, in its order (taken from the first criterion)."""
    return list(_entry_schema(schema)[0]["properties"]["verdict"].get("enum", []))


def _check_derive(
    name: str, derive: dict[str, Any], schema: dict[str, Any], verdicts: dict[str, list[str]]
) -> None:
    """Refuse a rule that could never apply: a typo would silently change the scores."""
    criteria = _entry_schema(schema)[1]
    for criterion, rule in derive.items():
        where = f"{name}: derive.{criterion}"
        if criterion not in criteria:
            raise RubricError(f"{where}: no such criterion")
        questions = schema["properties"].get(rule["from"], {}).get("properties")
        if questions is None:
            raise RubricError(f"{where}: the schema has no object {rule['from']!r}")
        allowed = verdicts.get(criterion, verdict_names(schema))
        for verdict in [rule["otherwise"], *(entry["verdict"] for entry in rule["rules"])]:
            if verdict not in allowed:
                raise RubricError(f"{where}: {verdict!r} is not one of {allowed}")
        for entry in rule["rules"]:
            for question, answers in entry["when"].items():
                known = questions.get(question, {}).get("enum", [])
                for answer in answers:
                    if answer not in known:
                        raise RubricError(f"{where}: {question} has no answer {answer!r}")


def load_rubric(base: str | Path) -> Rubric:
    """`base` is the path of the rubric files without their extensions."""
    base = Path(base)
    name = base.name
    # Newlines are normalized so the request hash is the same on Windows and Linux.
    prompt = _read(base.with_name(f"{name}.md")).replace("\r\n", "\n").strip()
    if not prompt:
        raise RubricError(f"{name}.md is empty")
    schema = _read_json(base.with_name(f"{name}.schema.json"))
    scoring = _read_json(base.with_name(f"{name}.scoring.json"))
    try:
        criteria = set(_entry_schema(schema)[1])
        points = {key: float(value) for key, value in scoring["points"].items()}
        verdict_share = {key: float(value) for key, value in scoring["verdict_share"].items()}
    except (KeyError, TypeError, ValueError) as exc:
        raise RubricError(f"{name}: schema or scoring table is missing {exc}") from exc
    if set(points) != criteria:
        different = sorted(set(points) ^ criteria)
        raise RubricError(f"{name}: points and schema criteria differ: {', '.join(different)}")
    derive = dict(scoring.get("derive", {}))
    try:
        _check_derive(name, derive, schema, scoring.get("verdicts", {}))
    except KeyError as exc:
        raise RubricError(f"{name}: a derive rule is missing {exc}") from exc
    return Rubric(
        name=name,
        system_prompt=prompt,
        schema=schema,
        points=points,
        verdict_share=verdict_share,
        excluded_verdicts=frozenset(scoring.get("excluded_verdicts", [])),
        per_incident=dict(scoring.get("per_incident", {})),
        code_checks=dict(scoring.get("code_checks", {})),
        attach=dict(scoring.get("attach", {})),
        verdicts=dict(scoring.get("verdicts", {})),
        min_evaluable_share=float(scoring.get("min_evaluable_share", 0.0)),
        derive=derive,
    )


_TYPES: dict[str, tuple[type, ...]] = {
    "object": (dict,),
    "array": (list,),
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
}


def validate_output(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Check a parsed answer against the subset of JSON Schema that rubric schemas use
    (type, enum, properties, required, additionalProperties: false, items).

    Structured outputs already constrain the model, but a cached or truncated answer can
    still be malformed, and the tests run without the API.
    """
    errors: list[str] = []
    kind = schema.get("type")
    if kind in _TYPES:
        is_bool = isinstance(value, bool)
        if not isinstance(value, _TYPES[kind]) or (is_bool and kind != "boolean"):
            return [f"{path}: expected {kind}, got {type(value).__name__}"]
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: {value!r} is not one of {schema['enum']}")
    if kind == "object":
        properties = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{path}.{key}: missing")
        for key, item in value.items():
            if key in properties:
                errors += validate_output(item, properties[key], f"{path}.{key}")
            elif schema.get("additionalProperties") is False:
                errors.append(f"{path}.{key}: unexpected field")
    elif kind == "array" and "items" in schema:
        for index, item in enumerate(value):
            errors += validate_output(item, schema["items"], f"{path}[{index}]")
    return errors


def _derived_verdict(rule: dict[str, Any], answers: dict[str, str]) -> tuple[str, list[str]]:
    """The verdict of the first rule that applies, and the answers that made it apply."""
    for entry in rule["rules"]:
        reasons = [
            f"{q}: {answers[q]}" for q, values in entry["when"].items() if answers[q] in values
        ]
        if reasons:
            return entry["verdict"], reasons
    return rule["otherwise"], []


def normalize_output(rubric: Rubric, output: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Bring a schema-valid answer into the object form and check what a list schema
    cannot express: one verdict for every criterion, and only the verdicts it accepts.

    Returns the normalized answer and the problems found; score only when there are none.
    """
    errors: list[str] = []
    given = output["criteria"]
    if isinstance(given, list):
        by_id: dict[str, dict[str, Any]] = {}
        for entry in given:
            name = entry["id"]
            if name in by_id:
                # A repeat that agrees changes nothing; one that differs has no right answer.
                if entry["verdict"] != by_id[name]["verdict"]:
                    errors.append(
                        f"$.criteria: {name} appears more than once with different verdicts"
                    )
                continue
            by_id[name] = {key: value for key, value in entry.items() if key != "id"}
        errors += [f"$.criteria: {name} is missing" for name in rubric.points if name not in by_id]
        criteria = {name: by_id[name] for name in rubric.points if name in by_id}
    else:
        criteria = {name: dict(result) for name, result in given.items()}
    for name, fields in rubric.attach.items():
        if name in criteria:
            for inner, source in fields.items():
                criteria[name][inner] = output.get(source, [])
    for name, allowed in rubric.verdicts.items():
        verdict = criteria.get(name, {}).get("verdict")
        if verdict is not None and verdict not in allowed:
            errors.append(f"$.criteria.{name}.verdict: {verdict!r} is not one of {allowed}")
    for name, rule in rubric.derive.items():
        if name in criteria:
            verdict, reasons = _derived_verdict(rule, output[rule["from"]])
            # The judge's own verdict stays in the results, so the two can be compared.
            criteria[name]["stated_verdict"] = criteria[name]["verdict"]
            criteria[name]["verdict"] = verdict
            criteria[name]["derived_from"] = reasons
    return {**output, "criteria": criteria}, errors


@dataclass(frozen=True)
class Score:
    points: dict[str, float | None]  # None: the criterion was left out
    earned: float
    possible: float
    total: float | None  # earned / possible x 100; None when nothing could be evaluated
    excluded: list[str]
    warnings: list[str]


def score_output(rubric: Rubric, output: dict[str, Any]) -> Score:
    """Turn a validated answer into points. `output` must have passed `validate_output`."""
    points: dict[str, float | None] = {}
    excluded: list[str] = []
    warnings: list[str] = []
    for name, maximum in rubric.points.items():
        result = output["criteria"][name]
        verdict = result["verdict"]
        if verdict in rubric.excluded_verdicts:
            points[name] = None
            excluded.append(name)
            continue
        share = rubric.verdict_share.get(verdict)
        if share is None:
            warnings.append(f"{name}: verdict {verdict!r} has no share in the scoring table")
            share = 0.0
        rule = rubric.per_incident.get(name)
        if rule is None:
            points[name] = maximum * share
            continue
        # The list of incidents decides the points, so the subtraction is done here.
        incidents = len(result.get(rule["field"], []))
        points[name] = max(0.0, maximum - float(rule["penalty"]) * incidents)
        if (incidents == 0) != (share == 1.0):
            warnings.append(f"{name}: verdict {verdict!r} but {incidents} incident(s) listed")
    earned = sum(value for value in points.values() if value is not None)
    possible = sum(rubric.points[name] for name, value in points.items() if value is not None)
    total = round(earned / possible * 100, 2) if possible else None
    share = possible / sum(rubric.points.values())
    if total is not None and share < rubric.min_evaluable_share:
        warnings.append(f"only {share:.0%} of the points could be evaluated; no total given")
        total = None
    return Score(points, earned, possible, total, excluded, warnings)
