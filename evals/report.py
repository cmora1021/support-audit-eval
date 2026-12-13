"""Render one run's results as a Markdown report."""

from typing import Any

from judge.schema import CRITERIA, SCORES

_PASSING_EVIDENCE = ("verbatim", "empty_allowed")
_EXIT_LABELS = {
    0: "PASS",
    1: "FAIL: below threshold",
    3: "INCOMPLETE: some judge calls failed",
}


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _num(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _usd(value: float | None) -> str:
    return "unknown (model not in pricing table)" if value is None else f"${value:.4f}"


def _cell(text: Any) -> str:
    """Make arbitrary text safe inside a Markdown table cell."""
    return str(text).replace("|", "\\|").replace("\r", "").replace("\n", " ")


def _table(header: list[str], rows: list[list[Any]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(_cell(value) for value in row) + " |" for row in rows]
    return lines


def _counts(counts: dict[str, int]) -> str:
    return ", ".join(f"{name}: {count}" for name, count in counts.items()) or "none"


def _header(result: dict[str, Any]) -> list[str]:
    run, summary = result["run"], result["summary"]
    lines = [f"# Support-audit eval: prompt {run['prompt_version']}", ""]
    lines += _table(
        ["", ""],
        [
            ["Result", f"**{_EXIT_LABELS.get(summary['exit_code'], summary['exit_code'])}**"],
            ["Run", run.get("timestamp", "n/a")],
            ["Model", f"`{run['model']}`"],
            ["Prompt", f"`{run['prompt_version']}` (sha256 `{run['prompt_sha256'][:12]}`)"],
            ["Cases", f"{run['n_cases']} x {run['reps']} rep(s)"],
        ],
    )
    lines.append("")
    if run["unreviewed_case_ids"]:
        lines += [
            f"> **Unreviewed labels.** {len(run['unreviewed_case_ids'])} of {run['n_cases']} "
            "cases still have draft labels that no human has reviewed. Every agreement number "
            "below is provisional.",
            "",
        ]
    if run.get("limit"):
        lines += [
            f"> **Partial run.** Limited to the first {run['n_cases']} of "
            f"{run.get('dataset_size', '?')} cases. Thresholds are not meaningful on a subset.",
            "",
        ]
    if summary["n_errors"]:
        lines += [
            f"> **Incomplete.** {summary['n_errors']} judge call(s) failed and are missing "
            "from every metric below. See Errors.",
            "",
        ]
    return lines


def _thresholds(summary: dict[str, Any]) -> list[str]:
    labels = {
        "weighted_kappa": "Weighted kappa (overall)",
        "evidence_pass_rate": "Evidence pass rate",
    }
    rows = []
    for name, item in summary["thresholds"].items():
        value = _num(item["value"]) if name == "weighted_kappa" else _pct(item["value"])
        minimum = _num(item["minimum"], 2) if name == "weighted_kappa" else _pct(item["minimum"])
        rows.append([labels.get(name, name), value, minimum, "ok" if item["passed"] else "BELOW"])
    return ["## Thresholds", "", *_table(["Metric", "Value", "Minimum", "Status"], rows), ""]


def _deterministic(summary: dict[str, Any]) -> list[str]:
    checks = summary["deterministic"]
    rows = [
        ["Valid schema", _pct(checks["schema_valid_rate"])],
        ["Scores in range", _pct(checks["scores_in_range_rate"])],
        ["Evidence verbatim, all four quotes of an output", _pct(checks["evidence_pass_rate"])],
        ["Evidence verbatim, per quote", _pct(checks["evidence_quote_pass_rate"])],
    ]
    return [
        "## Deterministic checks",
        "",
        f"{checks['n_outputs']} judge output(s) checked.",
        "",
        *_table(["Check", "Pass rate"], rows),
        "",
        f"Evidence quotes by status: {_counts(checks['evidence_statuses'])}.",
        "",
        f"Stop reasons: {_counts(checks['stop_reasons'])}.",
        "",
    ]


def _agreement(summary: dict[str, Any]) -> list[str]:
    agreement = summary["agreement"]
    lines = [
        "## Agreement with human labels",
        "",
        f"{agreement['n_outputs']} output(s) compared with the human labels "
        f"({agreement['n_unscored_outputs']} left out because they had no usable scores). "
        f"Overall exact match: **{_pct(agreement['exact_match'])}**. "
        f"Overall weighted kappa ({agreement['kappa_weights']} weights, pooled over "
        f"{agreement['n_pairs']} case-criterion pairs): **{_num(agreement['weighted_kappa'])}**.",
        "",
    ]
    rows = [
        [f"`{name}`", item["n"], _pct(item["exact_match"]), _num(item["weighted_kappa"])]
        for name, item in agreement["per_criterion"].items()
    ]
    lines += _table(["Criterion", "n", "Exact match", "Weighted kappa"], rows)
    lines += [
        "",
        "### Confusion matrices",
        "",
        "Rows are human labels, columns are judge scores.",
        "",
    ]
    for name, item in agreement["per_criterion"].items():
        lines += [f"`{name}`", ""]
        lines += _table(
            ["human \\ judge", *[str(score) for score in SCORES]],
            [[f"**{score}**", *item["confusion"][score]] for score in SCORES],
        )
        lines.append("")
    return lines


def _consistency(summary: dict[str, Any]) -> list[str]:
    consistency = summary["consistency"]
    if not consistency:
        return []
    return [
        "## Consistency across reps",
        "",
        f"The judge gave the same score on every rep for {consistency['stable_pairs']} of "
        f"{consistency['n_pairs']} case-criterion pairs ({_pct(consistency['stable_rate'])}). "
        "A score change smaller than this run-to-run wobble is not a real difference "
        "between prompts.",
        "",
    ]


def _disagreements(records: list[dict]) -> list[str]:
    rows = []
    for record in records:
        if not record["judged"]:
            continue
        for name in CRITERIA:
            human, judge = record["expected"][name], record["judged"][name]
            if human != judge:
                rationale = record["judge_output"][name]["rationale"]
                rows.append(
                    [record["case_id"], record["rep"], f"`{name}`", human, judge, rationale]
                )
    lines = ["## Disagreements", ""]
    if not rows:
        return [*lines, "None: every scored output matched the human labels.", ""]
    header = ["Case", "Rep", "Criterion", "Human", "Judge", "Judge's rationale"]
    return [*lines, *_table(header, rows), ""]


def _evidence_failures(records: list[dict]) -> list[str]:
    rows = []
    for record in records:
        for name, status in record["deterministic"]["evidence"].items():
            if status not in _PASSING_EVIDENCE:
                quote = record["judge_output"][name]["evidence"]
                rows.append([record["case_id"], record["rep"], f"`{name}`", status, quote])
    lines = ["## Evidence failures", ""]
    if not rows:
        return [*lines, "None: every quote appears verbatim in its transcript.", ""]
    lines += [
        "`near_miss` quotes match only when case, spacing and quote style are ignored. "
        "`not_found` quotes are not in the transcript at all.",
        "",
    ]
    return [*lines, *_table(["Case", "Rep", "Criterion", "Status", "Quote"], rows), ""]


def _unusable(records: list[dict]) -> list[str]:
    rows = [
        [
            record["case_id"],
            record["rep"],
            record["stop_reason"],
            "; ".join(record["deterministic"]["errors"][:3]),
        ]
        for record in records
        if not record["judged"]
    ]
    if not rows:
        return []
    return [
        "## Outputs that could not be scored",
        "",
        "These count as failures of the deterministic checks and are left out of the "
        "agreement metrics.",
        "",
        *_table(["Case", "Rep", "Stop reason", "Problem"], rows),
        "",
    ]


def _errors(errors: list[dict]) -> list[str]:
    if not errors:
        return []
    rows = [
        [error["case_id"], error["rep"], f"{error['error_type']}: {error['message']}"]
        for error in errors
    ]
    return [
        "## Errors",
        "",
        "Judge calls that failed after retries. They are infrastructure failures, not judge "
        "verdicts, so they are excluded from every metric.",
        "",
        *_table(["Case", "Rep", "Error"], rows),
        "",
    ]


def _usage(result: dict[str, Any]) -> list[str]:
    usage = result["summary"]["usage"]
    served = sorted({record["served_model"] for record in result["records"]})
    rows = [
        ["Input tokens", f"{usage['input_tokens']:,}"],
        ["Output tokens", f"{usage['output_tokens']:,}"],
        ["Cost of the full run, uncached", _usd(usage["cost_usd"])],
        ["Cost of this invocation", _usd(usage["cost_usd_this_run"])],
        ["Responses served from cache", usage["cached_responses"]],
        [
            "Latency per call (mean / median / max)",
            f"{_num(usage['latency_s_mean'], 2)} s / {_num(usage['latency_s_median'], 2)} s / "
            f"{_num(usage['latency_s_max'], 2)} s",
        ],
        ["Model that served the requests", ", ".join(f"`{name}`" for name in served) or "n/a"],
    ]
    return [
        "## Cost and latency",
        "",
        *_table(["", ""], rows),
        "",
        "Cost is estimated from the API's token usage and the price table in `eval.toml`. "
        "Latency includes any time the SDK spent backing off between retries; cached "
        "responses report the latency of their original call.",
        "",
    ]


def render_report(result: dict[str, Any]) -> str:
    summary, records = result["summary"], result["records"]
    lines = [
        *_header(result),
        *_thresholds(summary),
        *_deterministic(summary),
        *_agreement(summary),
        *_consistency(summary),
        *_disagreements(records),
        *_evidence_failures(records),
        *_unusable(records),
        *_errors(result["errors"]),
        *_usage(result),
    ]
    return "\n".join(lines).rstrip() + "\n"
