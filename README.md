# support-audit-eval

An eval harness for an LLM judge that audits customer-support chat transcripts against a
QA rubric. It answers two questions:

1. **Can the judge be trusted?** How closely do its scores agree with a human reviewer's,
   and does it ever back a score with a quote that is not in the transcript?
2. **Did a prompt change make it better or worse?** Which scores flipped between two prompt
   versions, and how did the metrics move?

All data in this repository is synthetic. The company ("Brellowick"), the people and the policies are invented.

> **Status: working.** The synthetic eval runs end to end on a local machine, and the first
> results are [below](#results-v1-vs-v2). The tools for auditing real chats with a private
> rubric (redact, audit, label, compare) work too. The manual GitHub job has not been run
> yet. What is not settled is how far to trust the numbers: see
> [Label status](#label-status-and-thresholds) and [Limitations](#limitations). Use the
> judge as a first pass that a person checks, not as a replacement for a reviewer.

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

One run each on 2026-12-15, all 25 cases, default effort, dataset `0ec56d08faf0`:

| Metric | v1, `claude-opus-5-5` | v2, `claude-opus-5-5` | v2, `claude-haiku-5-5` |
|---|---|---|---|
| Weighted kappa, overall | 0.987 | 0.987 | 0.870 |
| Exact match, overall | 98% | 98% | 86% |
| Exact match, `identity_verification` | 100% | 100% | 96% |
| Exact match, `probing_questions` | 100% | 100% | 88% |
| Exact match, `policy_accuracy` | 100% | 100% | 68% |
| Exact match, `resolution_next_steps` | 92% | 92% | 92% |
| Valid schema | 100% | 100% | 100% |
| Evidence pass rate | 100% | 100% | 100% |
| Cost of full run (USD) | 0.57 | 0.60 | 0.02 |

How to read this:

- **The prompts tie on Opus.** v2's stricter evidence rules had nothing to fix, because v1
  already quoted every transcript word for word. This dataset cannot tell the two apart.
- **The model matters more than the prompt here.** On Haiku the same prompt marks correct
  agent answers down on `policy_accuracy`: 8 of 12 passes were scored lower than the label.
- **98% is not evidence of a 98% accurate judge.** An LLM drafted the labels and no score
  was changed in review, so part of the agreement may be one model agreeing with another.

## Label status and thresholds

- **Labels.** All 25 cases are marked `"reviewed": true`, and the review changed none of the
  drafted scores. The `label_notes` field flags the arguable calls (cases 006, 011, 019 and
  020 in particular); a second person checking those first would add the most. The runner
  refuses to run if any case is `"reviewed": false`, unless you pass `--allow-unreviewed`,
  and `test_shipped_labels_are_all_marked_reviewed` fails if one is added.
- **Thresholds.** `min_weighted_kappa = 0.60` and `min_evidence_pass_rate = 0.95` were
  chosen before any run and are still placeholders. The results above are far over the
  kappa minimum, so it would only catch a large regression. Repeat the baseline with
  `--reps` before raising it.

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
| `label_notes` | Why the label is what it is, and where it is arguable |

Coverage: clean passes, clear fails, partial credit, agents inventing policy, one prompt
injection aimed at the judge, very short chats, and 5 cases in Spanish.

## Working with real transcripts

`data/cases.jsonl` stays synthetic. Real material goes in `private/`, which git ignores
and a test (`test_private_material_is_ignored_and_never_tracked`) keeps out of the
repository. Nothing under `private/` is used by CI.

`tools/redact.py` prepares real chat exports on your own machine, before anything is sent
to a model:

```bash
uv run python -m tools.redact --config private/redaction.toml
```

It reads the extracted text of each chat and writes `private/redacted/chat-NNN.txt`. It
replaces, in order: the people the export names (speakers, "opened for", "assigned to",
work-note authors, and names given in self-introductions); emails, URLs, phone numbers,
record numbers, dates and long digit runs; the organisation's own terms listed in the
private config; and words its vocabulary does not know. Knowledge-article numbers and
times of day are kept because the QA rubric needs them. The command prints counts only.

Two private files come out of each run: `redaction_map.json` (real identifiers to
placeholders) and `redaction_review.txt` (every word removed by guesswork).

The last step is a heuristic, so **read the redacted chats before they leave the
machine**. Known gaps: a name that is also an ordinary word is only caught in the chat
where that person takes part; a name typed in lowercase that resembles a common word can
survive; street addresses are caught only in common US formats; job titles, locations
and third-party vendor names are kept unless listed in the private config; and rare
ordinary words are sometimes removed.

To keep a word that was removed by mistake, add it to `allow_words` under `[options]` in the
private config, spelled exactly as it appears in `redaction_review.txt`. **Look at each word
in its sentence first**: a first name can look like an ordinary word, and an allowed word is
kept in every chat.

### Reference documents

Scripts, article lists and routing tables that the judge needs can be redacted in the
same run. List them in the private config under neutral output names:

```toml
[reference]
output_dir = "reference_redacted"

[reference.files]
scripts = "source/scripts.docx"
service_matrix = "source/matrix.xlsx"

# Optional: replace what a pattern matches, in one file or (without `file`) in all.
[[reference.mask]]
file = "service_matrix"
pattern = '(?<=>)[^|>\n]+'
replacement = " [PERSON]"
```

`.docx`, `.xlsx` and `.txt` are read with the standard library. Reference text loses the
names found in the chats and in `extra_names`, emails, URLs, phone numbers, record numbers
and the organisation's terms. Dates, amounts and short numbers stay, because they are the
policy. Nothing is removed by guesswork here, so a person who appears only in a reference
document and is not in `extra_names` **is not caught**: `reference_review.txt` lists the
capitalised word pairs that could be such names, and it is short enough to read in full.

### Auditing real chats with your own rubric

`evals/audit` runs a rubric kept in `private/` over the redacted chats. A rubric is three
files with one base name:

| file | content |
| --- | --- |
| `<name>.md` | the judge prompt |
| `<name>.schema.json` | JSON schema of the answer: a `criteria` object with one entry per criterion, each with a `verdict`, `evidence` quotes and a `rationale` |
| `<name>.scoring.json` | points per criterion, the share of points each verdict earns, verdicts that leave a criterion out of the total, per-incident penalties, and which criteria code can check |

`criteria` may also be a list whose entries carry the criterion's `id`. Use that form for
a rubric with more than a handful of criteria: one nested object per criterion compiles to
a grammar the API can reject as too large (`400 The compiled grammar is too large`), while
a list has a single entry shape. Code then checks what the schema no longer can: one
verdict for every criterion (a repeated entry is accepted only if its verdict is the same),
and (`"verdicts"` in the scoring file) only the verdicts that criterion accepts. Findings that belong to one criterion, such as a list of misspellings,
can sit at the top level of the answer and be tied to it with `"attach"`.

A verdict listed under `"excluded_verdicts"` leaves its criterion out, and the total is
rescaled to the criteria that remain. `"min_evaluable_share"` (for example `0.5`) sets how
much of the rubric must remain for a record to get a total at all, so that a chat with no
transcript does not show 100 on the three criteria that could be judged.

Where one broad verdict varies between runs, `"derive"` works it out in code from fixed
questions the judge answers in an object of the schema. The first rule with a matching
answer decides, and the judge's own verdict is kept as `stated_verdict`:

```json
"derive": {"resolution": {
  "from": "resolution_checks",
  "rules": [
    {"verdict": "not_met", "when": {"routing": ["wrong"]}},
    {"verdict": "partly_met", "when": {"steps": ["incomplete"], "article": ["not_given"]}}
  ],
  "otherwise": "met"
}}
```

The judge reports verdicts and quotes; the points are computed in code. Three things are
checked without a model: every quote must be in the record word for word; an empty short
description or empty work notes must not be judged as present; and a wait of four minutes
or more between a customer message and the next typed reply must not be judged as on
time. Disagreements are listed in the report, where they point at a judge mistake or at
a rule the prompt states unclearly.

```bash
# What would be sent, and a rough cost. Sends nothing, needs no key.
uv run python -m evals.audit --rubric private/prompts/<name> --records private/redacted \
    --reference private/reference_redacted --dry-run

# One chat first, then all of them.
uv run python -m evals.audit --rubric private/prompts/<name> --records private/redacted \
    --reference private/reference_redacted --labels private/reference/human_scores.json \
    --only chat-001
```

`--labels` takes a JSON file of `{"chat-001": {"human_total": 92, "comment": "..."}}`.
Reviewer totals usually come from a different form than the rubric under test, so the
report compares only *perfect* (100) against *flagged*, and prints the reviewer's comment
next to the criteria the judge marked down. Other options: `--limit N`, `--no-cache`,
`--out DIR`, `--timeout SECONDS`.

The rubric prompt and the reference documents form a shared prefix marked for prompt
caching; the first request is sent alone so the others can read it. The console summary
shows how many tokens were read from the prompt cache: zero across a run of several
records means the prefix is not being cached and the run costs several times more.

Results, the report and the response cache are written to `private/results/` (beside the
records folder), not to `results/`. A saved answer that cannot be scored is sent again on the
next run instead of being reused. Exit codes: `0` done, `2` bad input, `3` at least one
record failed or returned an answer that does not fit the schema.

#### Labels per criterion

A reviewer's total cannot show *where* the judge and a person disagree. To get labels on
the rubric under test, write a blank sheet, have a reviewer fill it, and check it:

```
uv run python -m evals.audit.labels sheet --rubric private/prompts/my-rubric --ids chat-001,chat-002 --out private/labels/sheet.csv
uv run python -m evals.audit.labels check --rubric private/prompts/my-rubric --sheet private/labels/sheet.csv
```

The sheet is a CSV with one row per record and one column per criterion, plus a count
column beside any criterion scored per incident and a free `comment`. It opens in Excel
(`--delimiter ";"` where Excel expects semicolons). `check` accepts everyday spellings
(`yes`, `no`, `n/a`, `Partly met`), and lists every cell that is blank, is not a verdict,
or is a verdict that criterion does not accept; it exits `1` until the sheet is complete.
`sheet` refuses to overwrite an existing file unless `--force` is passed. Have the
reviewer score from the redacted records and before seeing the judge's report.

Then set the filled sheet beside one or more runs:

```
uv run python -m evals.audit.labels compare --rubric private/prompts/my-rubric --sheet private/labels/sheet.csv --results private/results/RUN_A.json private/results/RUN_B.json --out private/results/agreement.md
```

The report has, per criterion and per run, how many verdicts agree; whether the judge was
stricter or more lenient, taken from the points each side gave (so a different count of
incidents shows even when the verdicts agree); every disagreement with the reviewer's
comment; and both totals per record, the reviewer's computed by the same scoring table as
the judge's. Passing two runs of different prompt versions shows which one is closer to
the reviewer. Counts are reported as they are, without kappa: a sheet has tens of rows.
Rows that are not completely filled are left out and listed.

#### How far to trust the result

Totals can look stable while single verdicts move. Before acting on a difference between two
prompts, run the same prompt twice with `--no-cache` on some records and see how many
verdicts change by themselves. Judge a prompt on records that were not used to write it: one
tuned and tested on the same records shows how well it fits them, not how good it is. When
the reference documents do not cover a question, the judge should answer `not_evaluable` and
a person should decide.

## Continuous integration

- `.github/workflows/ci.yml`: ruff lint, ruff format check and the unit tests on every pull
  request. No secrets, no API calls.
- `.github/workflows/eval.yml`: the full eval, started by hand (`workflow_dispatch`) with a
  prompt version and a model id. It reads the key from the repository secret
  `ANTHROPIC_API_KEY`, writes the report to the job summary and uploads `results/` as an
  artifact. The job fails when the run exits non-zero. It has not been run yet: add the
  secret first.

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
- **Labels drafted by an LLM.** The labels may share the drafting model's blind spots, and a
  judge from the same model family may agree with them for the wrong reasons. They are
  marked reviewed, but the review changed no score, and correcting a draft anchors the
  reviewer more than labeling from scratch would.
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
  cases.jsonl      25 synthetic cases with labels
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
  audit/           audit real, redacted chats with a rubric kept in private/
    rubric.py        rubric files, answer validation, points
    record.py        header fields, turns and response gaps of one record
    checks.py        verbatim quotes, facts code can read off the record
    run.py           the command (python -m evals.audit), dry run
    labels.py        reviewer sheets: write, check, compare
    agreement.py     verdict agreement between a sheet and one or more runs
    report.py        Markdown report with the reviewer comparison
tools/
  redact.py        local redaction of real chats and reference documents
tests/             unit tests, LLM mocked, network blocked
eval.toml          thresholds, runner settings, paths, prices
results/           run outputs (not committed)
```
