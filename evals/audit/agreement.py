"""The judge beside a reviewer's sheet, criterion by criterion.

Agreement is counted on the verdict. Direction (which side was stricter) is taken from the
points each side gave, because two different verdicts can be worth the same (met and
not_applicable) and the same verdict can be worth different points (incident counts).
Counts are reported as they are, without kappa: a sheet has tens of rows, and on a
criterion that is nearly always met a chance-corrected figure says little.
"""

from typing import Any

from evals.audit.rubric import Rubric, score_output


def label_output(rubric: Rubric, label: dict[str, Any]) -> dict[str, Any]:
    """A reviewer's row in the shape of a judge's answer, so both are scored by one rule."""
    criteria: dict[str, Any] = {}
    for name, verdict in label["verdicts"].items():
        criteria[name] = {"verdict": verdict}
        rule = rubric.per_incident.get(name)
        if rule:
            criteria[name][rule["field"]] = [None] * label["incidents"].get(name, 0)
    return {"criteria": criteria}


def compare(rubric: Rubric, labels: dict[str, dict], result: dict[str, Any]) -> dict[str, Any]:
    """Compare one run with the complete rows of a sheet."""
    judged = {record["id"]: record for record in result["records"]}
    criteria = {
        name: {
            "compared": 0,
            "agree": 0,
            "judge_stricter": 0,
            "judge_more_lenient": 0,
            "not_evaluated": 0,
            "disagreements": [],
        }
        for name in rubric.points
    }
    incidents: dict[str, list[dict]] = {name: [] for name in rubric.per_incident}
    compared: list[str] = []
    not_compared: dict[str, str] = {}
    totals: list[dict] = []
    for record_id, label in labels.items():
        record = judged.get(record_id)
        if record is None:
            not_compared[record_id] = "not in this run"
            continue
        if not record.get("score"):
            not_compared[record_id] = "the judge's answer was not scored"
            continue
        compared.append(record_id)
        reviewer = score_output(rubric, label_output(rubric, label))
        judge_points = record["score"]["points"]
        totals.append(
            {"id": record_id, "reviewer": reviewer.total, "judge": record["score"]["total"]}
        )
        for name, row in criteria.items():
            ours, theirs = label["verdicts"][name], record["output"]["criteria"][name]
            row["compared"] += 1
            if ours == theirs["verdict"]:
                row["agree"] += 1
            else:
                row["disagreements"].append(
                    {"id": record_id, "reviewer": ours, "judge": theirs["verdict"]}
                )
            mine, yours = reviewer.points[name], judge_points[name]
            if mine is None or yours is None:
                row["not_evaluated"] += (mine is None) != (yours is None)
            elif yours < mine:
                row["judge_stricter"] += 1
            elif yours > mine:
                row["judge_more_lenient"] += 1
            if name in incidents:
                field = rubric.per_incident[name]["field"]
                incidents[name].append(
                    {
                        "id": record_id,
                        "reviewer": label["incidents"].get(name, 0),
                        "judge": len(theirs.get(field, [])),
                    }
                )

    paired = [t for t in totals if t["reviewer"] is not None and t["judge"] is not None]

    def mean(values: list[float]) -> float | None:
        return round(sum(values) / len(values), 2) if values else None

    return {
        "run": result["run"]["rubric"],
        "compared": compared,
        "not_compared": not_compared,
        "criteria": criteria,
        "overall": {
            "agree": sum(row["agree"] for row in criteria.values()),
            "compared": sum(row["compared"] for row in criteria.values()),
        },
        "totals": totals,
        "mean_reviewer_total": mean([t["reviewer"] for t in paired]),
        "mean_judge_total": mean([t["judge"] for t in paired]),
        "mean_absolute_difference": mean([abs(t["reviewer"] - t["judge"]) for t in paired]),
        "incidents": incidents,
    }


def _of(agree: int, compared: int, percent: bool = False) -> str:
    if not compared:
        return "-"
    text = f"{agree} of {compared}"
    return f"{text} ({agree / compared:.0%})" if percent else text


def _number(value: float | None) -> str:
    return "-" if value is None else f"{value:g}"


def _cell(text: str) -> str:
    return " ".join(str(text).replace("|", "/").split())


def render_comparison(
    rubric: Rubric, labels: dict[str, dict], comparisons: list[dict], problems: list[str]
) -> str:
    runs = [comparison["run"] for comparison in comparisons]
    lines = ["# Judge against reviewer, criterion by criterion", ""]
    lines.append(f"Reviewer rows complete: {len(labels)}. Agreement is counted on the verdict.")
    lines += ["", "## Verdicts that agree", ""]
    lines.append("| Criterion | Points | " + " | ".join(runs) + " |")
    lines.append("| --- | --- | " + " | ".join("---" for _ in runs) + " |")
    for name, points in rubric.points.items():
        cells = [
            _of(c["criteria"][name]["agree"], c["criteria"][name]["compared"]) for c in comparisons
        ]
        lines.append(f"| {name} | {points:g} | " + " | ".join(cells) + " |")
    cells = [
        _of(c["overall"]["agree"], c["overall"]["compared"], percent=True) for c in comparisons
    ]
    lines.append(f"| All criteria | {sum(rubric.points.values()):g} | " + " | ".join(cells) + " |")

    lines += ["", "## Totals", ""]
    lines.append("| | " + " | ".join(runs) + " |")
    lines.append("| --- | " + " | ".join("---" for _ in runs) + " |")
    for title, key in (
        ("Records compared", None),
        ("Mean total, reviewer", "mean_reviewer_total"),
        ("Mean total, judge", "mean_judge_total"),
        ("Mean absolute difference", "mean_absolute_difference"),
    ):
        cells = [str(len(c["compared"])) if key is None else _number(c[key]) for c in comparisons]
        lines.append(f"| {title} | " + " | ".join(cells) + " |")

    for comparison in comparisons:
        lines += ["", f"## {comparison['run']}", ""]
        lines.append(
            "Stricter and more lenient compare the points each side gave, so a different "
            "count of incidents shows here even when the verdicts agree."
        )
        lines += [
            "",
            "| Criterion | Agree | Judge stricter | Judge more lenient | Not evaluated by one |",
        ]
        lines.append("| --- | --- | --- | --- | --- |")
        for name, row in comparison["criteria"].items():
            lines.append(
                f"| {name} | {_of(row['agree'], row['compared'])} | {row['judge_stricter']} "
                f"| {row['judge_more_lenient']} | {row['not_evaluated']} |"
            )
        disagreements = [
            (item, name)
            for name, row in comparison["criteria"].items()
            for item in row["disagreements"]
        ]
        if disagreements:
            lines += ["", "| Record | Criterion | Reviewer | Judge | Reviewer's comment |"]
            lines.append("| --- | --- | --- | --- | --- |")
            for item, name in sorted(disagreements, key=lambda pair: pair[0]["id"]):
                comment = _cell(labels[item["id"]].get("comment", ""))
                lines.append(
                    f"| {item['id']} | {name} | {item['reviewer']} | {item['judge']} | {comment} |"
                )
        for name, rows in comparison["incidents"].items():
            differing = [row for row in rows if row["reviewer"] != row["judge"]]
            if differing:
                listed = ", ".join(
                    f"{row['id']} ({row['reviewer']} against {row['judge']})" for row in differing
                )
                lines += [
                    "",
                    f"Incident counts that differ for {name}, reviewer against judge: {listed}.",
                ]
        lines += ["", "| Record | Reviewer total | Judge total |", "| --- | --- | --- |"]
        for total in comparison["totals"]:
            lines.append(
                f"| {total['id']} | {_number(total['reviewer'])} | {_number(total['judge'])} |"
            )
        if comparison["not_compared"]:
            listed = "; ".join(f"{k}: {v}" for k, v in comparison["not_compared"].items())
            lines += ["", f"Not compared: {listed}."]

    if problems:
        lines += ["", "## Rows of the sheet left out", ""]
        lines += [f"- {problem}" for problem in problems]
    return "\n".join(lines) + "\n"
