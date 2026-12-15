"""A sheet for a human reviewer to score records criterion by criterion.

    python -m evals.audit.labels sheet --rubric BASE --ids chat-001,chat-002 --out sheet.csv
    python -m evals.audit.labels check --rubric BASE --sheet sheet.csv
    python -m evals.audit.labels compare --rubric BASE --sheet sheet.csv --results RUN.json

The sheet is a CSV with one row per record and one column per criterion of the rubric, so
that the judge can be compared with a person on each criterion instead of on a total.
A criterion scored per incident gets a second column for the number of incidents.
"""

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

from evals.audit.agreement import compare, render_comparison
from evals.audit.rubric import Rubric, RubricError, load_rubric, verdict_names

# What a reviewer may reasonably type, mapped to the rubric's verdict names.
_ALIASES = {
    "yes": "met",
    "y": "met",
    "no": "not_met",
    "n": "not_met",
    "partly": "partly_met",
    "partial": "partly_met",
    "partially_met": "partly_met",
    "na": "not_applicable",
    "n/a": "not_applicable",
    "ne": "not_evaluable",
    "n/e": "not_evaluable",
}


def _count_column(criterion: str) -> str:
    return f"{criterion}_incidents"


def sheet_columns(rubric: Rubric, extra: list[str] | None = None) -> list[str]:
    columns = ["id", *(extra or [])]
    for criterion in rubric.points:
        columns.append(criterion)
        if criterion in rubric.per_incident:
            columns.append(_count_column(criterion))
    return [*columns, "comment"]


def write_sheet(
    rubric: Rubric,
    ids: list[str],
    path: Path,
    extra_values: dict[str, dict[str, str]] | None = None,
    delimiter: str = ",",
) -> None:
    """Write a blank sheet. `extra_values` adds read-only columns: {id: {column: text}}."""
    extra_values = extra_values or {}
    extra: list[str] = []
    for values in extra_values.values():
        extra.extend(column for column in values if column not in extra)
    columns = sheet_columns(rubric, extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig: without the mark, Excel misreads accented letters in comments.
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle, delimiter=delimiter)
        writer.writerow(columns)
        for record_id in ids:
            known = extra_values.get(record_id, {})
            writer.writerow(
                [record_id, *(known.get(c, "") for c in extra)]
                + [""] * (len(columns) - 1 - len(extra))
            )


def _verdict(text: str) -> str:
    cleaned = "_".join(text.strip().lower().replace("-", " ").split())
    return _ALIASES.get(cleaned, _ALIASES.get(text.strip().lower(), cleaned))


def _delimiter(header_line: str) -> str:
    """Excel writes semicolons or tabs in some regional settings; accept what it wrote."""
    return max(",;\t", key=header_line.count)


def read_sheet(path: Path, rubric: Rubric) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Labels of the completely filled rows, and what is wrong with the others."""
    text = path.read_text(encoding="utf-8-sig")
    rows = list(csv.reader(text.splitlines(), delimiter=_delimiter(text.split("\n", 1)[0])))
    header = [cell.strip() for cell in rows[0]] if rows else []
    needed = [c for c in sheet_columns(rubric) if c != "comment"]
    missing = [column for column in needed if column not in header]
    if missing:
        return {}, [f"missing column(s): {', '.join(missing)}"]

    every_verdict = verdict_names(rubric.schema)
    labels: dict[str, dict[str, Any]] = {}
    problems: list[str] = []
    for cells in rows[1:]:
        row = dict(zip(header, (cell.strip() for cell in cells), strict=False))
        record_id = row.get("id", "")
        if not record_id:
            continue
        if not any(row.get(column) for column in needed[1:]):
            problems.append(f"{record_id}: not filled in")
            continue
        found: list[str] = []
        verdicts: dict[str, str] = {}
        incidents: dict[str, int] = {}
        for criterion in rubric.points:
            raw = row.get(criterion, "")
            verdict = _verdict(raw)
            allowed = rubric.verdicts.get(criterion, every_verdict)
            if not raw:
                found.append(f"{record_id} {criterion}: blank")
            elif verdict not in every_verdict:
                found.append(f"{record_id} {criterion}: {raw!r} is not a verdict")
            elif verdict not in allowed:
                found.append(
                    f"{record_id} {criterion}: {raw!r} is not accepted here ({', '.join(allowed)})"
                )
            else:
                verdicts[criterion] = verdict
            if criterion not in rubric.per_incident:
                continue
            column = _count_column(criterion)
            count = row.get(column, "")
            if count and not count.isdigit():
                found.append(f"{record_id} {column}: {count!r} is not a whole number")
            elif criterion in verdicts:
                number = int(count or 0)
                # The same rule the judge's answer is held to: incidents exactly when not met.
                if (number == 0) != (verdicts[criterion] != "not_met"):
                    found.append(
                        f"{record_id} {column}: {count or 'blank'}, "
                        f"but {criterion} is {verdicts[criterion]}"
                    )
                incidents[criterion] = number
        if found:
            problems.extend(found)
        else:
            labels[record_id] = {
                "verdicts": verdicts,
                "incidents": incidents,
                "comment": row.get("comment", ""),
            }
    return labels, problems


def _sheet_command(arguments: argparse.Namespace, rubric: Rubric) -> int:
    out = Path(arguments.out)
    if out.exists() and not arguments.force:
        print(
            f"error: {out} already exists; a reviewer's work may be in it. "
            "Choose another --out, or pass --force to replace it.",
            file=sys.stderr,
        )
        return 2
    ids = [part.strip() for part in arguments.ids.split(",") if part.strip()]
    extra = (
        json.loads(Path(arguments.columns).read_text(encoding="utf-8")) if arguments.columns else {}
    )
    write_sheet(rubric, ids, out, extra, arguments.delimiter)
    print(f"wrote {out}: {len(ids)} records, {len(rubric.points)} criteria")
    return 0


def _check_command(arguments: argparse.Namespace, rubric: Rubric) -> int:
    labels, problems = read_sheet(Path(arguments.sheet), rubric)
    if problems and problems[0].startswith("missing column"):
        print(f"error: {problems[0]}", file=sys.stderr)
        return 2
    records = len(labels) + len({problem.split(" ")[0].rstrip(":") for problem in problems})
    print(f"{len(labels)} of {records} records complete")
    for problem in problems:
        print(f"  {problem}")
    return 1 if problems else 0


def _compare_command(arguments: argparse.Namespace, rubric: Rubric) -> int:
    try:
        labels, problems = read_sheet(Path(arguments.sheet), rubric)
        results = [json.loads(Path(p).read_text(encoding="utf-8")) for p in arguments.results]
    except (OSError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if not labels:
        print(f"error: no complete row in {arguments.sheet}", file=sys.stderr)
        for problem in problems[:10]:
            print(f"  {problem}", file=sys.stderr)
        return 2
    comparisons = [compare(rubric, labels, result) for result in results]
    report = render_comparison(rubric, labels, comparisons, problems)
    if arguments.out:
        out = Path(arguments.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report, encoding="utf-8", newline="\n")
    print(report)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.audit.labels", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sheet = commands.add_parser("sheet", help="write a blank sheet for a reviewer")
    sheet.add_argument("--rubric", required=True, help="rubric base path, without extension")
    sheet.add_argument("--ids", required=True, help="record ids, separated by commas")
    sheet.add_argument("--out", required=True, help="the CSV file to write")
    sheet.add_argument("--columns", help='JSON file of extra columns: {"id": {"column": "text"}}')
    sheet.add_argument("--delimiter", default=",", help="use ';' where Excel expects it")
    sheet.add_argument("--force", action="store_true", help="replace an existing sheet")
    check = commands.add_parser("check", help="check a filled sheet")
    check.add_argument("--rubric", required=True)
    check.add_argument("--sheet", required=True)
    versus = commands.add_parser("compare", help="compare a filled sheet with one or more runs")
    versus.add_argument("--rubric", required=True)
    versus.add_argument("--sheet", required=True)
    versus.add_argument("--results", required=True, nargs="+", help="results files of runs")
    versus.add_argument("--out", help="also write the report to this Markdown file")
    arguments = parser.parse_args(argv)
    try:
        rubric = load_rubric(arguments.rubric)
    except RubricError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    commands_by_name = {"sheet": _sheet_command, "check": _check_command}
    return commands_by_name.get(arguments.command, _compare_command)(arguments, rubric)


if __name__ == "__main__":
    raise SystemExit(main())
