"""Audit redacted chat records with a rubric kept outside the repository.

    python -m evals.audit --rubric private/prompts/<name> --records private/redacted \\
        --reference private/reference_redacted --labels private/reference/human_scores.json

`--dry-run` shows what would be sent and a rough cost without calling the API. Results
go next to the records (a `results` folder beside the records folder), never into the
repository's tracked folders.
"""

import argparse
import asyncio
import hashlib
import json
import os
import re
import statistics
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evals.audit.checks import code_disagreements, evidence_failures
from evals.audit.record import parse_record
from evals.audit.report import render_report
from evals.audit.rubric import (
    Rubric,
    RubricError,
    load_rubric,
    normalize_output,
    score_output,
    validate_output,
    verdict_names,
)
from evals.cache import DiskCache
from evals.config import (
    API_KEY_ENV_VAR,
    MODEL_ENV_VAR,
    Config,
    ConfigError,
    ModelPrice,
    load_config,
    model_from_env,
)
from judge.client import AnthropicJudge, JudgeResponse, request_hash

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_INCOMPLETE = 3

RESULTS_SCHEMA_VERSION = 1
# Offline size estimates only. The real count comes back with each response. Both
# numbers were set from a measured run on redacted chat exports and reference documents,
# which are dense in placeholders, numbers and table punctuation.
CHARS_PER_TOKEN = 2.6
ASSUMED_OUTPUT_TOKENS = 3600  # answer plus thinking, per record
# The shared prefix is long; the eval's default timeout is tuned for short cases.
DEFAULT_TIMEOUT_SECONDS = 600.0

_BLOCK_TAGS = re.compile(r"<(?=\s*/?\s*(?:record|reference_material|document)\b)", re.IGNORECASE)

Collected = dict[str, tuple[JudgeResponse | None, bool, Exception | None]]


class AuditError(Exception):
    """Bad command-line input: a missing folder, an unknown record id, unreadable labels."""


def neutralize(text: str) -> str:
    """Defang anything in `text` that looks like one of the request's own block tags, so a
    chat message cannot close its data block and have the rest read as instructions."""
    return _BLOCK_TAGS.sub("&lt;", text)


def render_reference(reference: dict[str, str]) -> str:
    documents = "\n".join(
        f'<document name="{name}">\n{neutralize(text.strip())}\n</document>'
        for name, text in reference.items()
    )
    return f"<reference_material>\n{documents}\n</reference_material>"


def build_request(
    model: str,
    rubric: Rubric,
    reference: dict[str, str],
    record_text: str,
    max_tokens: int,
    effort: str | None = None,
) -> dict[str, Any]:
    """Keyword arguments for `messages.create`.

    Everything every request shares (rubric prompt, then reference documents) comes first
    and ends with one cache breakpoint; only the record differs between requests. No
    sampling parameters are sent: repeatability comes from the disk cache.
    """
    system: list[dict[str, Any]] = [{"type": "text", "text": rubric.system_prompt}]
    if reference:
        system.append({"type": "text", "text": render_reference(reference)})
    system[-1]["cache_control"] = {"type": "ephemeral"}
    output_config: dict[str, Any] = {"format": {"type": "json_schema", "schema": rubric.schema}}
    if effort:
        output_config["effort"] = effort
    return {
        "model": model,
        "max_tokens": max_tokens,
        "system": system,
        "messages": [
            {"role": "user", "content": f"<record>\n{neutralize(record_text.strip())}\n</record>"}
        ],
        "output_config": output_config,
    }


# --- inputs -----------------------------------------------------------------------------


def load_records(folder: Path, only: list[str] | None, limit: int | None) -> dict[str, str]:
    paths = sorted(folder.glob("*.txt")) if folder.is_dir() else []
    if not paths:
        raise AuditError(f"no .txt records in {folder}")
    records = {path.stem: path.read_text(encoding="utf-8") for path in paths}
    if only:
        unknown = [record_id for record_id in only if record_id not in records]
        if unknown:
            raise AuditError(f"no such record: {', '.join(unknown)}")
        records = {record_id: records[record_id] for record_id in only}
    if limit:
        records = dict(list(records.items())[:limit])
    return records


def load_reference(paths: list[str]) -> dict[str, str]:
    """Each path is a text file or a folder of .txt files; the file stem names the document."""
    reference: dict[str, str] = {}
    for raw in paths:
        path = Path(raw)
        files = sorted(path.glob("*.txt")) if path.is_dir() else [path]
        if not files or not all(file.is_file() for file in files):
            raise AuditError(f"no reference text at {path}")
        for file in files:
            reference[file.stem] = file.read_text(encoding="utf-8")
    return reference


def load_labels(path: str | None) -> dict[str, dict[str, Any]]:
    """`{record id: {"human_total": number, "comment": text}}`; records without a number
    are treated as unlabelled."""
    if not path:
        return {}
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AuditError(f"cannot read labels {path}: {exc}") from exc
    return {
        record_id: {"human_total": float(label["human_total"]), "comment": label.get("comment")}
        for record_id, label in raw.items()
        if isinstance(label, dict) and isinstance(label.get("human_total"), int | float)
    }


# --- dry run ----------------------------------------------------------------------------


def _tokens(characters: int) -> int:
    return round(characters / CHARS_PER_TOKEN)


def estimate_cost(price: ModelPrice, prefix_tokens: int, record_tokens: list[int]) -> dict:
    """Rough cost of sending every record once, with and without the prompt cache."""
    count = len(record_tokens)
    output = count * ASSUMED_OUTPUT_TOKENS
    cached = price.cost(
        input_tokens=sum(record_tokens),
        output_tokens=output,
        cache_read_input_tokens=prefix_tokens * max(count - 1, 0),
        cache_creation_input_tokens=prefix_tokens if count else 0,
    )
    uncached = price.cost(sum(record_tokens) + prefix_tokens * count, output)
    return {"with_prompt_cache": cached, "without_prompt_cache": uncached}


def read_answer(rubric: Rubric, response: JudgeResponse) -> tuple[Any, list[str]]:
    """The judge's answer and what is wrong with it; it can be scored when nothing is."""
    try:
        output = json.loads(response.raw_text)
    except json.JSONDecodeError:
        return None, ["answer is not valid JSON"]
    errors = validate_output(output, rubric.schema)
    if errors:
        return output, errors
    normalized, errors = normalize_output(rubric, output)
    return (output if errors else normalized), errors


def saved_response(
    cache: DiskCache, rubric: Rubric, model: str, request: dict[str, Any], record_id: str
) -> JudgeResponse | None:
    """The saved response, unless it cannot be scored: reusing that one would leave the
    record without a score on every later run. It is checked with the current code, so an
    answer an older version rejected is picked up without a new call."""
    response = cache.get(model, request_hash(request), record_id)
    if response is None or read_answer(rubric, response)[1]:
        return None
    return response


def dry_run(
    rubric: Rubric,
    records: dict[str, str],
    reference: dict[str, str],
    config: Config,
    model: str | None,
    cache: DiskCache,
) -> str:
    runner = config.runner
    probe = build_request(model or "unset", rubric, reference, "", runner.max_tokens)
    prefix_chars = sum(len(block["text"]) for block in probe["system"])
    prefix_chars += len(json.dumps(rubric.schema))
    prefix_tokens = _tokens(prefix_chars)
    record_tokens = [_tokens(len(text)) for text in records.values()]
    documents = "document" if len(reference) == 1 else "documents"
    lines = [
        f"rubric            {rubric.name} ({len(rubric.points)} criteria)",
        f"records           {len(records)}",
        f"reference         {len(reference)} {documents}",
        f"shared prefix     ~{prefix_tokens:,} tokens (rubric, schema, reference)",
        f"per record        ~{round(statistics.fmean(record_tokens)):,} tokens on average, "
        f"largest ~{max(record_tokens):,}",
        f"model             {model or f'not set ({MODEL_ENV_VAR})'}",
    ]
    if model:
        waiting = 0
        for record_id, text in records.items():
            request = build_request(
                model, rubric, reference, text, runner.max_tokens, runner.effort
            )
            waiting += saved_response(cache, rubric, model, request, record_id) is None
        lines.append(f"to send           {waiting} (the other {len(records) - waiting} are cached)")
    priced = {model: config.price_for(model)} if model else dict(config.pricing)
    for name, price in priced.items():
        if price is None:
            lines.append(f"estimated cost    no [pricing] entry for {name!r} in eval.toml")
            continue
        cost = estimate_cost(price, prefix_tokens, record_tokens)
        lines.append(
            f"estimated cost    {name}: ${cost['with_prompt_cache']:.2f} for all records "
            f"(${cost['without_prompt_cache']:.2f} if the prompt cache is never hit)"
        )
    lines += [
        f"                  rough: assumes {CHARS_PER_TOKEN} characters per token and "
        f"{ASSUMED_OUTPUT_TOKENS:,} output tokens per record",
        "dry run: nothing was sent",
    ]
    return "\n".join(lines)


# --- running ----------------------------------------------------------------------------


async def collect_responses(
    requests: dict[str, dict[str, Any]],
    model: str,
    judge,
    cache: DiskCache,
    rubric: Rubric,
    concurrency: int,
    read_cache: bool,
) -> Collected:
    """A response for every record: (response, served from disk, error)."""
    results: Collected = {}
    pending: list[str] = []
    for record_id, request in requests.items():
        cached = saved_response(cache, rubric, model, request, record_id) if read_cache else None
        if cached is not None:
            results[record_id] = (cached, True, None)
        else:
            pending.append(record_id)

    async def one(record_id: str) -> None:
        request = requests[record_id]
        try:
            response = await judge(request)
        except Exception as exc:
            # One failed call must not sink the run; it is reported and never cached.
            results[record_id] = (None, False, exc)
            return
        cache.put(model, request_hash(request), record_id, response)
        results[record_id] = (response, False, None)

    if pending:
        # The first call writes the shared prefix to the prompt cache. Requests started
        # before it finishes could not read that entry and would each pay full price.
        await one(pending[0])
        semaphore = asyncio.Semaphore(concurrency)

        async def limited(record_id: str) -> None:
            async with semaphore:
                await one(record_id)

        await asyncio.gather(*(limited(record_id) for record_id in pending[1:]))
    return results


def build_record(
    record_id: str,
    text: str,
    response: JudgeResponse,
    cached: bool,
    rubric: Rubric,
    price: ModelPrice | None,
    label: dict[str, Any] | None,
) -> dict[str, Any]:
    usage = {
        "input_tokens": response.input_tokens,
        "output_tokens": response.output_tokens,
        "cache_read_input_tokens": response.cache_read_input_tokens,
        "cache_creation_input_tokens": response.cache_creation_input_tokens,
    }
    record: dict[str, Any] = {
        "id": record_id,
        "score": None,
        "output": None,
        "schema_errors": [],
        "evidence_failures": [],
        "code_disagreements": [],
        "label": label,
        "cached": cached,
        "stop_reason": response.stop_reason,
        "served_model": response.served_model,
        "latency_s": response.latency_s,
        "usage": usage,
        "cost_usd": price.cost(**usage) if price else None,
    }
    output, record["schema_errors"] = read_answer(rubric, response)
    if output is None:
        record["raw_text"] = response.raw_text
    record["output"] = output
    if record["schema_errors"]:
        return record
    score = score_output(rubric, output)
    record["score"] = {
        "total": score.total,
        "earned": score.earned,
        "possible": score.possible,
        "points": score.points,
        "excluded": score.excluded,
        "warnings": score.warnings,
    }
    record["evidence_failures"] = evidence_failures(output, text)
    record["code_disagreements"] = code_disagreements(rubric, output, parse_record(text))
    return record


def _mean(values: list[float]) -> float | None:
    return round(statistics.fmean(values), 2) if values else None


def label_summary(scored: list[dict]) -> dict[str, Any] | None:
    """Reviewers used their own form, so totals are not compared point for point: a chat
    is either perfect (100) or flagged, for the reviewer and for the judge."""
    labelled = [
        record for record in scored if record["label"] and record["score"]["total"] is not None
    ]
    if not labelled:
        return None
    cells: Counter = Counter()
    totals: dict[bool, list[float]] = {True: [], False: []}
    for record in labelled:
        human_perfect = record["label"]["human_total"] >= 100
        judge_perfect = record["score"]["total"] >= 100
        totals[human_perfect].append(record["score"]["total"])
        if human_perfect:
            cells["both_perfect" if judge_perfect else "judge_only_flagged"] += 1
        else:
            cells["human_only_flagged" if judge_perfect else "both_flagged"] += 1
    return {
        "labelled": len(labelled),
        "both_perfect": cells["both_perfect"],
        "both_flagged": cells["both_flagged"],
        "judge_only_flagged": cells["judge_only_flagged"],
        "human_only_flagged": cells["human_only_flagged"],
        "agreement": round((cells["both_perfect"] + cells["both_flagged"]) / len(labelled), 4),
        "mean_judge_total_when_human_perfect": _mean(totals[True]),
        "mean_judge_total_when_human_flagged": _mean(totals[False]),
    }


def summarize(records: list[dict], errors: list[dict], rubric: Rubric) -> dict[str, Any]:
    scored = [record for record in records if record["score"] is not None]
    totals = [record["score"]["total"] for record in scored if record["score"]["total"] is not None]
    verdicts = {
        name: dict(Counter(record["output"]["criteria"][name]["verdict"] for record in scored))
        for name in rubric.points
    }
    costs = [record["cost_usd"] for record in records]
    priced = bool(records) and all(cost is not None for cost in costs)
    clean = sum(not record["evidence_failures"] for record in scored)
    token_kinds = (
        "input_tokens",
        "output_tokens",
        "cache_read_input_tokens",
        "cache_creation_input_tokens",
    )
    return {
        "records": len(records) + len(errors),
        "valid": len(scored),
        "errors": len(errors),
        "mean_total": _mean(totals),
        "median_total": round(statistics.median(totals), 2) if totals else None,
        "perfect": sum(total >= 100 for total in totals),
        "verdicts": verdicts,
        "evidence_pass_rate": round(clean / len(scored), 4) if scored else None,
        "code_disagreements": sum(len(record["code_disagreements"]) for record in scored),
        "needs_human_review": sum(bool(record["score"]["excluded"]) for record in scored),
        "labels": label_summary(scored),
        "usage": {kind: sum(record["usage"][kind] for record in records) for kind in token_kinds},
        "cached_responses": sum(record["cached"] for record in records),
        # What the whole run costs when nothing comes from the disk cache.
        "cost_usd": sum(costs) if priced else None,
        # What this invocation spent: disk-cache hits made no API call.
        "cost_usd_this_run": (
            sum(record["cost_usd"] for record in records if not record["cached"])
            if priced
            else None
        ),
    }


def console_summary(result: dict[str, Any]) -> str:
    summary = result["summary"]
    usage = summary["usage"]
    lines = [
        f"rubric {result['run']['rubric']} on {result['run']['model']}",
        f"records           {summary['records']} "
        f"({summary['valid']} scored, {summary['errors']} failed, "
        f"{summary['cached_responses']} from the disk cache)",
        f"mean total        {summary['mean_total']} (median {summary['median_total']}, "
        f"{summary['perfect']} at 100)",
        f"quotes verified   {summary['evidence_pass_rate']}",
        f"code vs judge     {summary['code_disagreements']} disagreement(s)",
        f"human review      {summary['needs_human_review']} record(s) with a criterion "
        "the judge could not evaluate",
    ]
    labels = summary["labels"]
    if labels:
        lines.append(
            f"vs reviewers      {labels['agreement']:.0%} agree on perfect/flagged "
            f"({labels['labelled']} labelled; judge-only flags {labels['judge_only_flagged']}, "
            f"reviewer-only flags {labels['human_only_flagged']})"
        )
    lines.append(
        f"tokens            {usage['input_tokens']:,} in, {usage['output_tokens']:,} out, "
        f"{usage['cache_read_input_tokens']:,} read from the prompt cache, "
        f"{usage['cache_creation_input_tokens']:,} written to it"
    )
    if summary["cost_usd"] is not None:
        lines.append(
            f"cost              ${summary['cost_usd_this_run']:.2f} this run "
            f"(${summary['cost_usd']:.2f} without the disk cache)"
        )
    return "\n".join(lines)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m evals.audit",
        description="Audit redacted chat records with a rubric kept outside the repository.",
    )
    parser.add_argument("--rubric", required=True, help="rubric files without their extensions")
    parser.add_argument("--records", required=True, help="folder of redacted .txt records")
    parser.add_argument(
        "--reference",
        nargs="+",
        default=[],
        metavar="PATH",
        help="reference text sent with every record: files or folders of .txt files",
    )
    parser.add_argument("--labels", help="JSON file with the reviewers' totals and comments")
    parser.add_argument("--out", help="results folder (default: 'results' beside the records)")
    parser.add_argument("--config", default="eval.toml", help="path to eval.toml")
    parser.add_argument("--only", help="comma-separated record ids to run")
    parser.add_argument("--limit", type=int, help="only run the first N records")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="show what would be sent and a rough cost; send nothing",
    )
    parser.add_argument(
        "--no-cache", action="store_true", help="ignore cached responses and call the API again"
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"seconds to wait for one answer (default {DEFAULT_TIMEOUT_SECONDS:.0f})",
    )
    return parser


def main(argv: list[str] | None = None, judge=None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    only = [part.strip() for part in args.only.split(",") if part.strip()] if args.only else None

    try:
        config = load_config(args.config)
        rubric = load_rubric(args.rubric)
        records = load_records(Path(args.records), only, args.limit)
        reference = load_reference(args.reference)
        labels = load_labels(args.labels)
        out_dir = Path(args.out) if args.out else Path(args.records).resolve().parent / "results"
        # Answers quote the records, so the cache stays with the results, not in the repo.
        cache = DiskCache(out_dir / "cache")
        if args.dry_run:
            model = os.environ.get(MODEL_ENV_VAR, "").strip() or None
            print(dry_run(rubric, records, reference, config, model, cache))
            return EXIT_OK
        model = model_from_env()
    except (ConfigError, RubricError, AuditError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    if judge is None:
        if not os.environ.get(API_KEY_ENV_VAR):
            print(
                f"warning: {API_KEY_ENV_VAR} is not set; only cached records can be served.",
                file=sys.stderr,
            )
        judge = AnthropicJudge(config.runner.max_retries, args.timeout)
    price = config.price_for(model)
    if price is None:
        print(
            f"warning: no [pricing] entry for {model!r} in eval.toml; cost will be null.",
            file=sys.stderr,
        )

    requests = {
        record_id: build_request(
            model, rubric, reference, text, config.runner.max_tokens, config.runner.effort
        )
        for record_id, text in records.items()
    }
    started = datetime.now(UTC)
    responses = asyncio.run(
        collect_responses(
            requests, model, judge, cache, rubric, config.runner.concurrency, not args.no_cache
        )
    )

    scored_records: list[dict] = []
    errors: list[dict] = []
    for record_id, text in records.items():
        response, cached, error = responses[record_id]
        if response is None:
            errors.append({"id": record_id, "error": f"{type(error).__name__}: {error}"})
            continue
        scored_records.append(
            build_record(record_id, text, response, cached, rubric, price, labels.get(record_id))
        )

    result = {
        "schema_version": RESULTS_SCHEMA_VERSION,
        "run": {
            "rubric": rubric.name,
            "model": model,
            "effort": config.runner.effort,  # None: the model's own default
            "timestamp": started.isoformat(timespec="seconds"),
            "prompt_sha256": _sha256(rubric.system_prompt),
            "schema_sha256": _sha256(json.dumps(rubric.schema, sort_keys=True)),
            "reference": {name: _sha256(text) for name, text in reference.items()},
            "points": rubric.points,
            "verdict_names": verdict_names(rubric.schema),
            "limit": args.limit,
            "only": only,
        },
        "summary": summarize(scored_records, errors, rubric),
        "records": scored_records,
        "errors": errors,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{started:%Y%m%dT%H%M%SZ}_{rubric.name}"
    results_path = out_dir / f"{stem}.json"
    results_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    report_path = out_dir / f"{stem}.md"
    report_path.write_text(render_report(result), encoding="utf-8", newline="\n")
    print(console_summary(result))
    print(f"results: {results_path}")
    print(f"report:  {report_path}")
    incomplete = errors or result["summary"]["valid"] < len(scored_records)
    return EXIT_INCOMPLETE if incomplete else EXIT_OK
