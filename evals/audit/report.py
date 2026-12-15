"""The Markdown report written next to each audit results file."""

from typing import Any


def _cell(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _table(header: list[str], rows: list[list[Any]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(" --- " for _ in header) + "|"]
    lines += ["| " + " | ".join(_cell(value) for value in row) + " |" for row in rows]
    return lines + [""]


def _lost(record: dict, points: dict[str, float]) -> str:
    """Criteria that did not earn full points, and those left out of the total."""
    score = record["score"]
    lost = [
        name
        for name, earned in score["points"].items()
        if earned is not None and earned < points[name]
    ]
    left_out = [f"{name} (not evaluable)" for name in score["excluded"]]
    return ", ".join(lost + left_out)


def render_report(result: dict[str, Any]) -> str:
    run, summary = result["run"], result["summary"]
    points: dict[str, float] = run["points"]
    scored = [record for record in result["records"] if record["score"] is not None]
    unscored = [record for record in result["records"] if record["score"] is None]

    lines = [
        f"# Audit: rubric `{run['rubric']}` on `{run['model']}`",
        "",
        f"Run at {run['timestamp']}. Prompt `{run['prompt_sha256'][:12]}`, "
        f"schema `{run['schema_sha256'][:12]}`, "
        f"reference documents: {', '.join(run['reference']) or 'none'}.",
        "",
        "## Summary",
        "",
    ]
    lines += _table(
        ["measure", "value"],
        [
            ["records", summary["records"]],
            ["scored", summary["valid"]],
            ["failed (API error)", summary["errors"]],
            ["answer did not fit the schema", len(unscored)],
            ["mean total", summary["mean_total"]],
            ["median total", summary["median_total"]],
            ["records at 100", summary["perfect"]],
            ["share of records whose quotes were all found", summary["evidence_pass_rate"]],
            ["disagreements between code and judge", summary["code_disagreements"]],
            [
                "records with a criterion the judge could not evaluate",
                summary["needs_human_review"],
            ],
            ["cost (USD, without the disk cache)", summary["cost_usd"]],
        ],
    )

    labels = summary["labels"]
    if labels:
        lines += [
            "## Compared with the reviewers",
            "",
            "The reviewers scored on their own form, so totals are not compared point for "
            "point. A chat counts as *perfect* at 100 and as *flagged* below that.",
            "",
        ]
        lines += _table(
            ["", "judge: perfect", "judge: flagged"],
            [
                ["reviewer: perfect", labels["both_perfect"], labels["judge_only_flagged"]],
                ["reviewer: flagged", labels["human_only_flagged"], labels["both_flagged"]],
            ],
        )
        lines += [
            f"Agreement: {labels['agreement']:.0%} of {labels['labelled']} labelled records. "
            f"Mean judge total where the reviewer gave 100: "
            f"{_cell(labels['mean_judge_total_when_human_perfect'])}; where the reviewer "
            f"flagged something: {_cell(labels['mean_judge_total_when_human_flagged'])}.",
            "",
        ]

    names = run["verdict_names"]
    lines += ["## Verdicts by criterion", ""]
    lines += _table(
        ["criterion", "points", *names],
        [
            [name, points[name], *(summary["verdicts"][name].get(verdict, 0) for verdict in names)]
            for name in points
        ],
    )

    lines += ["## Records", ""]
    lines += _table(
        ["record", "judge total", "reviewer total", "points lost on", "reviewer comment"],
        [
            [
                record["id"],
                record["score"]["total"],
                record["label"]["human_total"] if record["label"] else None,
                _lost(record, points),
                record["label"]["comment"] if record["label"] else None,
            ]
            for record in scored
        ],
    )

    disagreements = [
        [record["id"], item["criterion"], item["judge"], item["code"], item["detail"]]
        for record in scored
        for item in record["code_disagreements"]
    ]
    if disagreements:
        lines += [
            "## Where code and judge disagree",
            "",
            "These facts are read straight from the record, so a difference is usually a "
            "judge mistake or a rule the prompt states unclearly.",
            "",
        ]
        lines += _table(["record", "criterion", "judge", "code", "detail"], disagreements)

    missing = [
        [record["id"], item["criterion"], item["quote"]]
        for record in scored
        for item in record["evidence_failures"]
    ]
    if missing:
        lines += ["## Quotes not found in the record", ""]
        lines += _table(["record", "criterion", "quote"], missing)

    warnings = [
        [record["id"], warning] for record in scored for warning in record["score"]["warnings"]
    ]
    if warnings:
        lines += ["## Scoring warnings", ""]
        lines += _table(["record", "warning"], warnings)

    if unscored:
        lines += ["## Answers that did not fit the schema", ""]
        lines += _table(
            ["record", "stop reason", "first problem"],
            [
                [record["id"], record["stop_reason"], record["schema_errors"][0]]
                for record in unscored
            ],
        )

    if result["errors"]:
        lines += ["## API errors", ""]
        lines += _table(
            ["record", "error"], [[item["id"], item["error"]] for item in result["errors"]]
        )

    limits = [
        [record["id"], limit]
        for record in scored
        for limit in (record["output"].get("limits") or [])
    ]
    if limits:
        lines += ["## Limits the judge reported", ""]
        lines += _table(["record", "limit"], limits)

    return "\n".join(lines).rstrip() + "\n"
