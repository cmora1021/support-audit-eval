"""Compare two runs: which scores flipped and how the metrics moved.

    python -m evals.compare v1 v2

Each argument is a prompt version, in which case the latest results/*_<version>.json is
used, or a path to a results file. The first run is the baseline.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from evals.config import ConfigError, load_config
from judge.schema import CRITERIA

FIXED = "fixed"
REGRESSED = "regressed"
STILL_WRONG = "changed, still wrong"


class CompareError(Exception):
    """A results file could not be found or read."""


def find_results(spec: str, results_dir: Path) -> Path:
    """Resolve a prompt version or a file path to a results file."""
    if Path(spec).is_file():
        return Path(spec)
    # File names start with a sortable UTC timestamp, so the last one is the latest.
    candidates = sorted(results_dir.glob(f"*_{spec}.json"))
    if not candidates:
        raise CompareError(
            f"no results for {spec!r} in {results_dir}. "
            f"Run `python -m evals.run --prompt {spec}` first, or pass a results file path."
        )
    return candidates[-1]


def load_results(path: Path) -> dict[str, Any]:
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
        result["summary"]["agreement"]["per_criterion"]  # noqa: B018 (shape check)
        result["records"]  # noqa: B018
        return result
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise CompareError(f"{path} is not a results file from evals.run: {exc}") from exc


def classify_flip(human: int, before: int | None, after: int | None) -> str:
    """Name a score change relative to the human label."""
    if after == human:
        return FIXED
    if before == human:
        return REGRESSED
    return STILL_WRONG


def _first_rep(result: dict[str, Any]) -> dict[str, dict]:
    """One record per case. With several reps, flips are judged on rep 0."""
    return {record["case_id"]: record for record in result["records"] if record["rep"] == 0}


def score_flips(baseline: dict[str, Any], candidate: dict[str, Any]) -> list[dict[str, Any]]:
    before_records, after_records = _first_rep(baseline), _first_rep(candidate)
    flips = []
    for case_id in sorted(before_records.keys() | after_records.keys()):
        before_record = before_records.get(case_id)
        after_record = after_records.get(case_id)
        expected = (after_record or before_record)["expected"]
        before_scores = (before_record or {}).get("judged") or {}
        after_scores = (after_record or {}).get("judged") or {}
        for criterion in CRITERIA:
            before, after = before_scores.get(criterion), after_scores.get(criterion)
            if before != after:
                flips.append(
                    {
                        "case_id": case_id,
                        "criterion": criterion,
                        "human": expected[criterion],
                        "before": before,
                        "after": after,
                        "change": classify_flip(expected[criterion], before, after),
                    }
                )
    return flips


def evidence_flips(baseline: dict[str, Any], candidate: dict[str, Any]) -> list[dict[str, Any]]:
    """Cases whose hallucination check changed between the two runs."""
    before_records, after_records = _first_rep(baseline), _first_rep(candidate)
    flips = []
    for case_id in sorted(before_records.keys() & after_records.keys()):
        before = before_records[case_id]["deterministic"]["evidence_ok"]
        after = after_records[case_id]["deterministic"]["evidence_ok"]
        if before != after:
            flips.append({"case_id": case_id, "change": "now passes" if after else "now fails"})
    return flips


def _metric_rows(baseline: dict[str, Any], candidate: dict[str, Any]) -> list[tuple]:
    """(label, baseline value, candidate value, kind) for every compared metric."""

    def pick(path: list[str]) -> tuple[Any, Any]:
        values = []
        for result in (baseline, candidate):
            value: Any = result["summary"]
            for key in path:
                value = value.get(key) if isinstance(value, dict) else None
            values.append(value)
        return values[0], values[1]

    rows = [
        ("Weighted kappa, overall", *pick(["agreement", "weighted_kappa"]), "number"),
        ("Exact match, overall", *pick(["agreement", "exact_match"]), "rate"),
    ]
    for criterion in CRITERIA:
        base = ["agreement", "per_criterion", criterion]
        rows.append((f"Exact match, {criterion}", *pick([*base, "exact_match"]), "rate"))
        rows.append((f"Weighted kappa, {criterion}", *pick([*base, "weighted_kappa"]), "number"))
    rows += [
        ("Valid schema", *pick(["deterministic", "schema_valid_rate"]), "rate"),
        ("Evidence pass rate", *pick(["deterministic", "evidence_pass_rate"]), "rate"),
        (
            "Evidence pass rate, per quote",
            *pick(["deterministic", "evidence_quote_pass_rate"]),
            "rate",
        ),
        ("Cost of full run (USD)", *pick(["usage", "cost_usd"]), "usd"),
        ("Mean latency (s)", *pick(["usage", "latency_s_mean"]), "seconds"),
    ]
    return rows


def _format(value: float | None, kind: str, signed: bool = False) -> str:
    if value is None:
        return "n/a"
    sign = "+" if signed else ""
    if kind == "rate":
        return f"{value * 100:{sign}.1f}{' pts' if signed else '%'}"
    if kind == "usd":
        return f"{value:{sign}.4f}"
    if kind == "seconds":
        return f"{value:{sign}.2f}"
    return f"{value:{sign}.3f}"


def _table(header: list[str], rows: list[list[Any]]) -> list[str]:
    cells = [header, *[[str(value) for value in row] for row in rows]]
    widths = [max(len(row[column]) for row in cells) for column in range(len(header))]

    def line(row: list[str]) -> str:
        return (
            "| "
            + " | ".join(value.ljust(width) for value, width in zip(row, widths, strict=True))
            + " |"
        )

    return [line(cells[0]), "|" + "|".join("-" * (width + 2) for width in widths) + "|"] + [
        line(row) for row in cells[1:]
    ]


def _warnings(
    baseline: dict[str, Any], candidate: dict[str, Any], names: tuple[str, str]
) -> list[str]:
    warnings = []
    run_a, run_b = baseline["run"], candidate["run"]
    if run_a["model"] != run_b["model"]:
        warnings.append(
            f"different models ({run_a['model']} vs {run_b['model']}): "
            "changes are not attributable to the prompt alone"
        )
    if run_a.get("dataset_sha256") != run_b.get("dataset_sha256"):
        warnings.append("the dataset changed between the runs: transcripts or labels differ")
    for name, result in zip(names, (baseline, candidate), strict=True):
        run = result["run"]
        if run["unreviewed_case_ids"]:
            warnings.append(
                f"{name}: {len(run['unreviewed_case_ids'])} case(s) have unreviewed draft labels"
            )
        if result["summary"]["n_errors"]:
            warnings.append(
                f"{name}: {result['summary']['n_errors']} judge call(s) failed; metrics are partial"
            )
        if run.get("limit"):
            warnings.append(f"{name}: partial run (--limit {run['limit']})")
        if run["reps"] > 1:
            warnings.append(f"{name}: {run['reps']} reps; flips below use rep 0 only")
    return warnings


def render_comparison(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    names: tuple[str, str] = ("baseline", "candidate"),
) -> str:
    name_a, name_b = names
    lines = [f"# Comparison: {name_a} -> {name_b}", ""]
    for name, result in zip(names, (baseline, candidate), strict=True):
        run = result["run"]
        lines.append(
            f"{name}: prompt {run['prompt_version']} ({run['prompt_sha256'][:12]}), "
            f"model {run['model']}, {run['n_cases']} cases, run {run.get('timestamp', 'n/a')}"
        )
    lines.append("")
    for warning in _warnings(baseline, candidate, names):
        lines.append(f"WARNING: {warning}")
    if lines[-1]:
        lines.append("")

    lines += ["## Metric deltas", ""]
    metric_rows = []
    for label, before, after, kind in _metric_rows(baseline, candidate):
        delta = None if before is None or after is None else after - before
        metric_rows.append(
            [label, _format(before, kind), _format(after, kind), _format(delta, kind, signed=True)]
        )
    lines += _table(["Metric", name_a, name_b, "Delta"], metric_rows)

    flips = score_flips(baseline, candidate)
    counts = {
        kind: sum(flip["change"] == kind for flip in flips)
        for kind in (FIXED, REGRESSED, STILL_WRONG)
    }
    lines += ["", "## Score flips", ""]
    if flips:
        lines += [
            f"{len(flips)} score(s) changed: {counts[FIXED]} fixed, {counts[REGRESSED]} regressed, "
            f"{counts[STILL_WRONG]} changed but still wrong.",
            "",
        ]
        lines += _table(
            ["Case", "Criterion", "Human", name_a, name_b, "Change"],
            [
                [
                    flip["case_id"],
                    flip["criterion"],
                    flip["human"],
                    "-" if flip["before"] is None else flip["before"],
                    "-" if flip["after"] is None else flip["after"],
                    flip["change"],
                ]
                for flip in flips
            ],
        )
    else:
        lines.append("No score flips: both runs gave every case the same scores.")

    evidence = evidence_flips(baseline, candidate)
    lines += ["", "## Evidence check flips", ""]
    if evidence:
        lines += _table(
            ["Case", "Change"], [[flip["case_id"], flip["change"]] for flip in evidence]
        )
    else:
        lines.append("No case changed its evidence check result.")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m evals.compare", description="Compare two eval runs."
    )
    parser.add_argument("baseline", help="prompt version or results file, e.g. v1")
    parser.add_argument("candidate", help="prompt version or results file, e.g. v2")
    parser.add_argument("--config", default="eval.toml", help="path to eval.toml")
    args = parser.parse_args(argv)

    try:
        results_dir = load_config(args.config).paths.results_dir
        baseline_path = find_results(args.baseline, results_dir)
        candidate_path = find_results(args.candidate, results_dir)
        baseline = load_results(baseline_path)
        candidate = load_results(candidate_path)
    except (ConfigError, CompareError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(f"{args.baseline}: {baseline_path}")
    print(f"{args.candidate}: {candidate_path}")
    print()
    print(render_comparison(baseline, candidate, (args.baseline, args.candidate)), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
