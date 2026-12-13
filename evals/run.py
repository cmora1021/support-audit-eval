"""Run the judge over the dataset and grade it.

    python -m evals.run --prompt v2

Exit codes:
    0  both thresholds in eval.toml were met
    1  weighted kappa or the evidence pass rate is below its threshold
    2  the run could not start (config, dataset, prompt, or unreviewed labels)
    3  some judge calls failed, so the metrics cover only part of the dataset
"""

import argparse
import asyncio
import json
import os
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evals.cache import DiskCache
from evals.config import API_KEY_ENV_VAR, Config, ConfigError, load_config, model_from_env
from evals.dataset import (
    Case,
    DatasetError,
    UnreviewedCasesError,
    dataset_sha256,
    load_cases,
    unreviewed_ids,
)
from evals.graders.agreement import grade_agreement
from evals.graders.deterministic import PASSING_STATUSES, grade_output
from evals.report import render_report
from judge.client import AnthropicJudge, JudgeResponse, build_request, request_hash
from judge.prompt import PromptError, load_system_prompt, neutralize_delimiters, sha256_text
from judge.schema import CRITERIA

EXIT_OK = 0
EXIT_BELOW_THRESHOLD = 1
EXIT_USAGE = 2
EXIT_INCOMPLETE = 3

RESULTS_SCHEMA_VERSION = 1

JudgeFn = Callable[[dict[str, Any]], Awaitable[JudgeResponse]]


@dataclass(frozen=True)
class Attempt:
    """One judge call for one (case, rep): a response, or the error that prevented it."""

    case: Case
    rep: int
    response: JudgeResponse | None
    cached: bool
    error: Exception | None


async def collect_responses(
    cases: list[Case],
    requests: dict[str, dict[str, Any]],
    model: str,
    judge: JudgeFn,
    cache: DiskCache,
    reps: int,
    concurrency: int,
    read_cache: bool,
) -> list[Attempt]:
    """Get a response for every (case, rep), from the cache or from the judge."""
    semaphore = asyncio.Semaphore(concurrency)

    async def one(case: Case, rep: int) -> Attempt:
        request = requests[case.id]
        prompt_hash = request_hash(request)
        if read_cache:
            cached = cache.get(model, prompt_hash, case.id, rep)
            if cached is not None:
                return Attempt(case, rep, cached, cached=True, error=None)
        async with semaphore:
            try:
                response = await judge(request)
            except Exception as exc:
                # One failed call must not sink the run. It is reported as an error,
                # kept out of the metrics and never cached.
                return Attempt(case, rep, None, cached=False, error=exc)
        cache.put(model, prompt_hash, case.id, response, rep)
        return Attempt(case, rep, response, cached=False, error=None)

    return await asyncio.gather(*(one(case, rep) for case in cases for rep in range(reps)))


def build_record(attempt: Attempt, config: Config, model: str) -> dict[str, Any]:
    """Grade one response and lay out its per-case detail."""
    case, response = attempt.case, attempt.response
    assert response is not None
    # The evidence check runs against the transcript exactly as the judge saw it.
    graded = grade_output(response.raw_text, neutralize_delimiters(case.transcript))
    price = config.price_for(model)
    cost = None
    if price is not None:
        cost = price.cost(
            response.input_tokens,
            response.output_tokens,
            response.cache_read_input_tokens,
            response.cache_creation_input_tokens,
        )
    return {
        "case_id": case.id,
        "rep": attempt.rep,
        "tags": case.tags,
        "expected": case.expected.as_dict(),
        "judged": graded.output.scores() if graded.output else None,
        "judge_output": graded.output.model_dump() if graded.output else None,
        "raw_output": response.raw_text,
        "deterministic": graded.to_dict(),
        "cached": attempt.cached,
        "stop_reason": response.stop_reason,
        "served_model": response.served_model,
        "latency_s": round(response.latency_s, 3),
        "usage": {
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
            "cache_read_input_tokens": response.cache_read_input_tokens,
            "cache_creation_input_tokens": response.cache_creation_input_tokens,
        },
        "cost_usd": cost,
    }


def _rate(count: int, total: int) -> float | None:
    return count / total if total else None


def _deterministic_summary(records: list[dict]) -> dict[str, Any]:
    total = len(records)
    checks = [record["deterministic"] for record in records]
    statuses = Counter()
    for check in checks:
        if check["evidence"]:
            statuses.update(check["evidence"].values())
        else:
            statuses["no_usable_output"] += len(CRITERIA)
    quotes_passed = sum(statuses[status.value] for status in PASSING_STATUSES)
    return {
        "n_outputs": total,
        "schema_valid_rate": _rate(sum(check["schema_valid"] for check in checks), total),
        "scores_in_range_rate": _rate(sum(check["scores_in_range"] for check in checks), total),
        # The hallucination check: share of outputs whose four quotes all pass.
        "evidence_pass_rate": _rate(sum(check["evidence_ok"] for check in checks), total),
        "evidence_quote_pass_rate": _rate(quotes_passed, total * len(CRITERIA)),
        "evidence_statuses": dict(sorted(statuses.items())),
        "stop_reasons": dict(Counter(str(record["stop_reason"]) for record in records)),
    }


def _consistency_summary(records: list[dict], reps: int) -> dict[str, Any] | None:
    """With several reps: how often the judge gave a case the same score every time."""
    if reps < 2:
        return None
    by_case: dict[str, list[dict[str, int]]] = defaultdict(list)
    for record in records:
        if record["judged"]:
            by_case[record["case_id"]].append(record["judged"])
    repeated = {case_id: scores for case_id, scores in by_case.items() if len(scores) > 1}
    stable = sum(
        len({scores[criterion] for scores in runs}) == 1
        for runs in repeated.values()
        for criterion in CRITERIA
    )
    total = len(repeated) * len(CRITERIA)
    return {
        "n_cases": len(repeated),
        "n_pairs": total,
        "stable_pairs": stable,
        "stable_rate": _rate(stable, total),
    }


def _usage_summary(records: list[dict]) -> dict[str, Any]:
    costs = [record["cost_usd"] for record in records]
    priced = bool(records) and all(cost is not None for cost in costs)
    latencies = [record["latency_s"] for record in records]
    return {
        "input_tokens": sum(record["usage"]["input_tokens"] for record in records),
        "output_tokens": sum(record["usage"]["output_tokens"] for record in records),
        "cached_responses": sum(record["cached"] for record in records),
        # What the whole run costs when nothing comes from the disk cache.
        "cost_usd": sum(costs) if priced else None,
        # What this invocation actually spent: cache hits made no API call.
        "cost_usd_this_run": (
            sum(record["cost_usd"] for record in records if not record["cached"])
            if priced
            else None
        ),
        "latency_s_mean": statistics.fmean(latencies) if latencies else None,
        "latency_s_median": statistics.median(latencies) if latencies else None,
        "latency_s_max": max(latencies) if latencies else None,
    }


def summarize(records: list[dict], errors: list[dict], config: Config, reps: int) -> dict[str, Any]:
    deterministic = _deterministic_summary(records)
    scored = [(record["expected"], record["judged"]) for record in records if record["judged"]]
    agreement = grade_agreement(scored, weights=config.kappa_weights).to_dict()
    agreement["n_unscored_outputs"] = len(records) - len(scored)

    def check(value: float | None, minimum: float) -> dict[str, Any]:
        return {
            "value": value,
            "minimum": minimum,
            "passed": value is not None and value >= minimum,
        }

    thresholds = {
        "weighted_kappa": check(agreement["weighted_kappa"], config.thresholds.min_weighted_kappa),
        "evidence_pass_rate": check(
            deterministic["evidence_pass_rate"], config.thresholds.min_evidence_pass_rate
        ),
    }
    passed = all(item["passed"] for item in thresholds.values())
    if errors:
        exit_code = EXIT_INCOMPLETE
    elif not passed:
        exit_code = EXIT_BELOW_THRESHOLD
    else:
        exit_code = EXIT_OK
    return {
        "deterministic": deterministic,
        "agreement": agreement,
        "consistency": _consistency_summary(records, reps),
        "usage": _usage_summary(records),
        "thresholds": thresholds,
        "thresholds_passed": passed,
        "n_errors": len(errors),
        "exit_code": exit_code,
    }


async def run_eval(
    cases: list[Case],
    prompt_version: str,
    system_prompt: str,
    model: str,
    judge: JudgeFn,
    cache: DiskCache,
    config: Config,
    reps: int = 1,
    read_cache: bool = True,
) -> dict[str, Any]:
    """Judge and grade `cases`. Returns the run's records, errors and summary."""
    requests = {
        case.id: build_request(
            model,
            system_prompt,
            case.policy,
            case.transcript,
            config.runner.max_tokens,
            config.runner.effort,
        )
        for case in cases
    }
    attempts = await collect_responses(
        cases, requests, model, judge, cache, reps, config.runner.concurrency, read_cache
    )
    records = [
        build_record(attempt, config, model) for attempt in attempts if attempt.error is None
    ]
    errors = [
        {
            "case_id": attempt.case.id,
            "rep": attempt.rep,
            "error_type": type(attempt.error).__name__,
            "message": str(attempt.error),
        }
        for attempt in attempts
        if attempt.error is not None
    ]
    return {
        "schema_version": RESULTS_SCHEMA_VERSION,
        "run": {
            "prompt_version": prompt_version,
            "prompt_sha256": sha256_text(system_prompt),
            "model": model,
            "reps": reps,
            "n_cases": len(cases),
            "unreviewed_case_ids": unreviewed_ids(cases),
            "settings": {
                "max_tokens": config.runner.max_tokens,
                "effort": config.runner.effort,
                "concurrency": config.runner.concurrency,
                "max_retries": config.runner.max_retries,
                "timeout_seconds": config.runner.timeout_seconds,
                "kappa_weights": config.kappa_weights,
            },
        },
        "summary": summarize(records, errors, config, reps),
        "records": records,
        "errors": errors,
    }


def write_results(result: dict[str, Any], results_dir: Path, stem: str) -> tuple[Path, Path]:
    """Write <stem>.json (per-case detail) and <stem>.md (the report)."""
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / f"{stem}.json"
    json_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    report_path = results_dir / f"{stem}.md"
    report_path.write_text(render_report(result), encoding="utf-8", newline="\n")
    return json_path, report_path


def _format(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def console_summary(result: dict[str, Any]) -> str:
    run, summary = result["run"], result["summary"]
    lines = [
        f"prompt {run['prompt_version']} | model {run['model']} | "
        f"{run['n_cases']} cases x {run['reps']} rep(s)"
    ]
    if run["unreviewed_case_ids"]:
        lines.append(
            f"WARNING: {len(run['unreviewed_case_ids'])} case(s) have unreviewed draft "
            "labels; agreement numbers are provisional."
        )
    for name, item in summary["thresholds"].items():
        verdict = "ok" if item["passed"] else "BELOW THRESHOLD"
        lines.append(f"{name:<20} {_format(item['value'])}  (min {item['minimum']:.2f})  {verdict}")
    lines.append(f"exact match          {_format(summary['agreement']['exact_match'])}")
    cost = summary["usage"]["cost_usd_this_run"]
    cost_text = "unknown (model not in pricing table)" if cost is None else f"${cost:.4f}"
    lines.append(f"cost this run        {cost_text}")
    if summary["n_errors"]:
        lines.append(f"ERRORS: {summary['n_errors']} judge call(s) failed; metrics are partial.")
        for error in result["errors"][:5]:
            lines.append(
                f"  {error['case_id']} rep {error['rep']}: "
                f"{error['error_type']}: {error['message']}"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None, judge: JudgeFn | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m evals.run", description="Run the support-audit judge eval."
    )
    parser.add_argument("--prompt", required=True, help="prompt version, e.g. v1 or v2")
    parser.add_argument(
        "--allow-unreviewed",
        action="store_true",
        help="run even though some cases still have reviewed: false",
    )
    parser.add_argument("--config", default="eval.toml", help="path to eval.toml")
    parser.add_argument(
        "--reps", type=int, default=1, help="judge each case this many times (default 1)"
    )
    parser.add_argument(
        "--no-cache", action="store_true", help="ignore cached responses and call the API again"
    )
    parser.add_argument("--limit", type=int, help="only run the first N cases (smoke test)")
    args = parser.parse_args(argv)
    if args.reps < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--reps and --limit must be at least 1")

    try:
        config = load_config(args.config)
        cases = load_cases(config.paths.cases)
        system_prompt = load_system_prompt(args.prompt, config.paths.prompts_dir)
        pending = unreviewed_ids(cases)
        if pending and not args.allow_unreviewed:
            raise UnreviewedCasesError(pending)
        model = model_from_env()
    except (ConfigError, DatasetError, PromptError, UnreviewedCasesError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    selected = cases[: args.limit] if args.limit else cases
    if judge is None:
        if not os.environ.get(API_KEY_ENV_VAR):
            print(
                f"warning: {API_KEY_ENV_VAR} is not set; only cached cases can be served.",
                file=sys.stderr,
            )
        judge = AnthropicJudge(config.runner.max_retries, config.runner.timeout_seconds)
    if config.price_for(model) is None:
        print(
            f"warning: no [pricing] entry for {model!r} in eval.toml; cost will be null.",
            file=sys.stderr,
        )

    started = datetime.now(UTC)
    result = asyncio.run(
        run_eval(
            selected,
            args.prompt,
            system_prompt,
            model,
            judge,
            DiskCache(config.paths.cache_dir),
            config,
            reps=args.reps,
            read_cache=not args.no_cache,
        )
    )
    result["run"].update(
        {
            "timestamp": started.isoformat(timespec="seconds"),
            "dataset_sha256": dataset_sha256(config.paths.cases),
            "dataset_size": len(cases),
            "limit": args.limit,
        }
    )

    stem = f"{started:%Y%m%dT%H%M%SZ}_{args.prompt}"
    results_path, report_path = write_results(result, config.paths.results_dir, stem)
    print(console_summary(result))
    print(f"results: {results_path}")
    print(f"report:  {report_path}")
    return result["summary"]["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
