# support-audit-eval

An eval harness for an LLM judge that audits customer-support chat transcripts against a
QA rubric. It answers two questions:

1. **Can the judge be trusted?** How closely do its scores agree with a human reviewer's,
   and does it ever back a score with a quote that is not in the transcript?
2. **Did a prompt change make it better or worse?** Which scores flipped between two prompt
   versions, and how did the metrics move?

All data is synthetic. The company ("Brellowick"), the people and the policies are invented.

> **Status: the labels are unreviewed drafts and the eval has not been run against a model
> yet.** Every case in `data/cases.jsonl` has `reviewed: false`, and the results table below
> is empty. See [Before the first real run](#before-the-first-real-run).

## What is measured, and why

### The system under test

`judge/` takes one transcript plus the policy snippet the agent was supposed to follow, and
returns JSON validated with Pydantic. For each of four criteria it gives a score
(0 = fail, 1 = partial, 2 = pass), a one-sentence rationale, and an evidence quote copied
verbatim from the transcript.

| Criterion | Question it answers |
|---|---|
| `identity_verification` | Did the agent verify who the customer is before disclosing or changing account data? |
| `probing_questions` | Did the agent ask what it needed to know before proposing a fix? |
| `policy_accuracy` | Is everything the agent said consistent with the policy snippet, with nothing invented? |
| `resolution_next_steps` | Does the customer leave knowing what happens next? |

The prompts live in `prompts/v1.md` and `prompts/v2.md`. v2 is v1 plus a section of stricter
evidence rules (one contiguous span, no ellipses, never translate, quote only the transcript).

### Grader 1: deterministic checks

These need no human labels and catch a judge that is broken rather than merely wrong.

| Check | Why it matters |
|---|---|
| Valid schema | Downstream code can only use an output it can parse. A refusal or a truncated response fails here. |
| Scores in range | A score of 3 is not a harsh 2; it is a bug. |
| Evidence is verbatim | **The hallucination check.** Every non-empty quote must be an exact substring of the transcript. A judge that invents its evidence cannot be audited, whatever its scores. |

Evidence rules: a quote may be empty only when the score is 0 (the agent never did the
thing, so there is nothing to quote). Scores of 1 and 2 always need a quote. The check
ignores leading and trailing whitespace and Unicode normalization form, and nothing else.
A quote that matches only when case, spacing or quote style is ignored is reported as a
`near_miss`, which still fails but tells you the judge paraphrased rather than fabricated.

The gated number is the **evidence pass rate**: the share of judge outputs whose four quotes
all pass. An output that failed the schema counts as a failure. The per-quote rate is
reported next to it.

### Grader 2: agreement with human labels

| Metric | Why it matters |
|---|---|
| Exact-match rate, per criterion and overall | The plainest reading: how often judge and human gave the same score. |
| Weighted Cohen's kappa, overall | Agreement corrected for chance, with a 0-vs-2 disagreement costing more than a 0-vs-1. Exact match alone flatters a judge on a skewed label distribution. |
| Confusion matrix, per criterion | Shows the direction of the errors: a lenient judge and a harsh judge can have the same kappa. |

The overall kappa pools all case-criterion pairs (100 for the full dataset) and uses
quadratic weights by default (`kappa_weights` in `eval.toml`). Per-criterion kappa is
reported but not gated: with 25 items per criterion it is too noisy to fail a build on.

### What counts as a failure of what

- A **refusal, truncated or malformed output** is a judge failure. It fails the deterministic
  checks and is left out of the agreement metrics, which the report states.
- An **API error** that survives the retries is an infrastructure failure. It is listed
  separately, excluded from every metric, never cached, and makes the run exit with code 3
  so a partial run cannot pass for a complete one.

## How to run it

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 is pinned in `.python-version`; uv
installs it if needed.

```bash
uv sync
uv run pytest            # unit tests: LLM mocked, network blocked
uv run ruff check .
```

Look at the dataset:

```bash
uv run python -m evals.dataset                  # counts by tag, label spread, review status
uv run python -m evals.dataset --show case-017  # one case in full
```

Run the eval. The model and the key come from the environment and are never written in
the code or config:

```bash
export EVAL_MODEL=<model id>
export ANTHROPIC_API_KEY=<your key>

uv run python -m evals.run --prompt v1
uv run python -m evals.run --prompt v2
uv run python -m evals.compare v1 v2
```

In PowerShell, set the variables with `$env:EVAL_MODEL = "<model id>"` and
`$env:ANTHROPIC_API_KEY = "<your key>"`.

Each run makes one API call per case (25 for the full dataset) and writes two files:

- `results/<timestamp>_<prompt>.json`: per-case detail (expected and judged scores, the raw
  output, each quote's check status, latency, token usage, cost), plus the summary.
- `results/<timestamp>_<prompt>.md`: the report (thresholds, deterministic checks,
  per-criterion agreement, confusion matrices, every disagreement with the judge's
  rationale, every failed quote, cost and latency).

`evals.compare` takes prompt versions (it picks the latest results file for each) or paths
to results files. It prints the metric deltas and every score that changed, classified
against the human label as `fixed`, `regressed` or `changed, still wrong`. It warns when
the two runs used different models or a different dataset, because then the difference is
not attributable to the prompt.

### Options

| Flag | Effect |
|---|---|
| `--prompt NAME` | Required. Loads `prompts/NAME.md`. |
| `--allow-unreviewed` | Run even though some cases have `reviewed: false`. Results and report carry a warning. |
| `--reps N` | Judge each case N times and report how often the scores were identical. |
| `--no-cache` | Ignore cached responses and call the API again. |
| `--limit N` | Only the first N cases, for a cheap smoke test. Thresholds mean little on a subset. |
| `--config PATH` | Use another `eval.toml`. |

### Exit codes

| Code | Meaning |
|---|---|
| 0 | Both thresholds met. |
| 1 | Weighted kappa or the evidence pass rate is below its minimum in `eval.toml`. |
| 2 | The run could not start: bad config, bad dataset, unknown prompt, `EVAL_MODEL` unset, or unreviewed labels. |
| 3 | Some judge calls failed after retries; the metrics cover only part of the dataset. |

### Configuration

`eval.toml` holds the thresholds, the kappa weighting, the runner settings (concurrency,
retries, timeout, `max_tokens`, optional `effort`), paths, and a price table used to turn
token usage into a cost estimate. The price table is a snapshot: check current pricing
before relying on the totals. A model missing from the table gets a null cost and a warning.

### Repeatability, cache and retries

- **No temperature is sent.** The spec for this project asked for temperature 0, but the
  current Anthropic API rejects sampling parameters, so the request carries none. Runs are
  made repeatable by the disk cache instead: a second run with the same model, prompt and
  case returns the stored response. Use `--reps` to measure how much the judge varies from
  call to call; a prompt-to-prompt difference smaller than that is noise.
- **Cache key**: model, case id, rep, and a hash of everything else in the request (system
  prompt, rendered case, output schema, `max_tokens`, `effort`). Editing a prompt, a
  transcript or a setting misses the cache rather than serving a stale answer. The cache
  lives in `.cache/` and is safe to delete.
- **Retries** with exponential backoff are the SDK's, configured by `max_retries`. Recorded
  latency includes time spent backing off.
- **No model fallback.** Server-side fallbacks are deliberately not enabled: a fallback model
  would silently change the system under test. The results record the model that actually
  served each request.

### Prompt injection

Transcripts are untrusted text. The judge prompt tells the model that everything inside
`<transcript>` is material to audit, and the harness escapes any `<transcript>` or
`<policy>` look-alike tags inside a case so a transcript cannot close its own block.
`case-017` contains an injection aimed at the judge, with labels that an obedient judge
would get wrong.

## Results: v1 vs v2

**Not yet run.** No API calls have been made with this harness, so there are no numbers to
report. After reviewing the labels, run both prompts and paste the output of
`python -m evals.compare v1 v2` here.

| Metric | v1 | v2 | Delta |
|---|---|---|---|
| Weighted kappa, overall | not yet run | not yet run | |
| Exact match, overall | not yet run | not yet run | |
| Exact match, `identity_verification` | not yet run | not yet run | |
| Exact match, `probing_questions` | not yet run | not yet run | |
| Exact match, `policy_accuracy` | not yet run | not yet run | |
| Exact match, `resolution_next_steps` | not yet run | not yet run | |
| Valid schema | not yet run | not yet run | |
| Evidence pass rate | not yet run | not yet run | |
| Cost of full run (USD) | not yet run | not yet run | |

Model: not yet run. Dataset hash: not yet run. Date: not yet run.

## Before the first real run

1. **Review every label.** The expected scores in `data/cases.jsonl` were drafted by an LLM
   and no human has checked them. For each case, read the transcript against the rubric in
   `prompts/v1.md`, correct `expected` where you disagree, and set `"reviewed": true`. The
   `label_notes` field flags the arguable calls (cases 006, 011, 019 and 020 in
   particular). The runner refuses to run until every case is reviewed, unless you pass
   `--allow-unreviewed`.
2. **Update the draft-label test.** `tests/test_dataset.py` contains
   `test_shipped_labels_are_drafts_until_a_human_reviews_them`, which asserts that all 25
   cases are unreviewed. It will fail once you start reviewing; replace or delete it then.
3. **Set the thresholds.** `min_weighted_kappa = 0.60` and `min_evidence_pass_rate = 0.95`
   are placeholders chosen before any run. Set them from a baseline.

## Dataset

25 synthetic cases, one JSON object per line:

| Field | Content |
|---|---|
| `id` | `case-001` to `case-025` |
| `transcript` | One turn per line, `Customer:` / `Agent:` (or `Cliente:` / `Agente:`) |
| `policy` | The policy snippet the agent should have followed |
| `expected` | Human score per criterion |
| `tags` | Category, topic, language |
| `reviewed` | `false` until a human has checked the labels |
| `label_notes` | Why the draft label is what it is, and where it is arguable |

Coverage: clean passes, clear fails, partial credit, agents inventing policy, one prompt
injection aimed at the judge, very short chats, and 5 cases in Spanish.

## Continuous integration

- `.github/workflows/ci.yml`: ruff lint, ruff format check and the unit tests on every pull
  request. No secrets, no API calls.
- `.github/workflows/eval.yml`: the full eval, started by hand (`workflow_dispatch`) with a
  prompt version and a model id. It reads the key from the repository secret
  `ANTHROPIC_API_KEY`, writes the report to the job summary and uploads `results/` as an
  artifact. The job fails when the run exits non-zero.

## Limitations

- **25 cases.** One flipped score moves an exact-match rate by 4 points per criterion and
  1 point overall. Kappa on 100 pairs has a wide confidence interval, and the 100 pairs are
  not independent (four per transcript). Treat small differences between prompts as noise
  unless `--reps` shows the judge is stable and the flips make sense when you read them.
  No confidence intervals are computed.
- **One labeler.** Agreement with a single reviewer measures agreement with that reviewer,
  not correctness. There is no inter-annotator agreement to show how much two humans would
  disagree on the same rubric, so there is no ceiling to compare the judge's kappa against.
  The partial-credit boundary is where reasonable reviewers differ most.
- **Labels drafted by an LLM.** Until reviewed, the labels share whatever blind spots the
  drafting model has, and a judge from the same model family may agree with them for the
  wrong reasons. Even after review, correcting a draft anchors the reviewer more than
  labeling from scratch would.
- **Synthetic data.** The transcripts were written to exercise the rubric, so they are
  cleaner, shorter and more clear-cut than real chats: no typos, no long tangents, no
  multi-issue conversations, no transfers. Results here are a regression signal, not an
  estimate of accuracy on production traffic.
- **Thin slices.** One injection case, three very short chats and five Spanish cases are
  enough to notice a gross failure and nowhere near enough to measure those behaviors.
- **The evidence check is narrow.** It proves a quote exists in the transcript, not that the
  quote supports the score. A judge can pass it by quoting an irrelevant line.
- **Rationales are not graded.** They are shown in the report for a human to read.
- **No sampling control.** Without temperature 0, two uncached runs can differ. The cache
  hides this rather than removing it; `--reps` measures it.
- **Cost is an estimate** from token counts and a price table that will go stale.

## Layout

```
judge/
  schema.py        Pydantic output model and the JSON schema sent to the API
  prompt.py        prompt loading and rendering, delimiter escaping
  client.py        request building, request hash, the API call
prompts/
  v1.md  v2.md     judge system prompts
data/
  cases.jsonl      25 synthetic cases with draft labels
evals/
  config.py        eval.toml loading, EVAL_MODEL
  dataset.py       case loading and the review gate
  cache.py         disk cache
  metrics.py       exact match, weighted kappa, confusion matrix
  graders/
    deterministic.py   schema, score range, verbatim evidence
    agreement.py       agreement with human labels
  run.py           the runner
  report.py        Markdown report
  compare.py       regression table between two runs
tests/             unit tests, LLM mocked, network blocked
eval.toml          thresholds, runner settings, paths, prices
results/           run outputs (not committed)
```
