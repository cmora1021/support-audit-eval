import json

import pytest

from evals.report import render_report
from evals.run import main
from judge.schema import CRITERIA
from tests.helpers import (
    EXPECTED,
    TEST_MODEL,
    FakeJudge,
    judge_json,
    make_project,
    perfect_outputs,
)


def run_and_load(tmp_path, monkeypatch, outputs, *extra, reviewed=True, **judge_options):
    """Run the eval in a throwaway project; return (result dict, report text)."""
    monkeypatch.setenv("EVAL_MODEL", TEST_MODEL)
    config_path = make_project(tmp_path, reviewed=reviewed)
    main(
        ["--prompt", "v1", "--config", str(config_path), *extra],
        judge=FakeJudge(outputs, **judge_options),
    )
    (json_path,) = (tmp_path / "results").glob("*_v1.json")
    (report_path,) = (tmp_path / "results").glob("*_v1.md")
    assert json_path.stem == report_path.stem
    result = json.loads(json_path.read_text(encoding="utf-8"))
    return result, report_path.read_text(encoding="utf-8")


def test_runner_writes_the_report_next_to_the_results(tmp_path, monkeypatch):
    result, report = run_and_load(tmp_path, monkeypatch, perfect_outputs())
    assert report == render_report(result)
    assert report.startswith("# Support-audit eval: prompt v1\n")


def test_clean_run_report(tmp_path, monkeypatch):
    _, report = run_and_load(tmp_path, monkeypatch, perfect_outputs())
    assert "**PASS**" in report
    assert f"`{TEST_MODEL}`" in report
    assert "| Weighted kappa (overall) | 1.000 | 0.60 | ok |" in report
    assert "| Evidence pass rate | 100.0% | 95.0% | ok |" in report
    assert "| Valid schema | 100.0% |" in report
    assert "None: every scored output matched the human labels." in report
    assert "None: every quote appears verbatim in its transcript." in report
    assert "$0.0160" in report
    for criterion in CRITERIA:
        assert f"`{criterion}`" in report
    # Sections that only appear when there is something to say.
    for absent in ("Unreviewed labels", "## Errors", "## Consistency", "could not be scored"):
        assert absent not in report


def test_confusion_matrix_is_rendered_per_criterion(tmp_path, monkeypatch):
    _, report = run_and_load(tmp_path, monkeypatch, perfect_outputs())
    assert "Rows are human labels, columns are judge scores." in report
    assert report.count("| human \\ judge | 0 | 1 | 2 |") == len(CRITERIA)
    # identity_verification labels in the test project: a=2, b=0, c=1, d=2.
    assert "| **0** | 1 | 0 | 0 |" in report
    assert "| **2** | 0 | 0 | 2 |" in report


def test_unreviewed_labels_get_a_banner(tmp_path, monkeypatch):
    _, report = run_and_load(
        tmp_path, monkeypatch, perfect_outputs(), "--allow-unreviewed", reviewed=False
    )
    assert "**Unreviewed labels.** 4 of 4 cases" in report
    assert "provisional" in report


def test_disagreements_are_listed_with_the_judges_rationale(tmp_path, monkeypatch):
    outputs = perfect_outputs()
    outputs["c"] = judge_json("c", scores=EXPECTED["c"] | {"policy_accuracy": 2})
    _, report = run_and_load(tmp_path, monkeypatch, outputs)
    assert "| c | 0 | `policy_accuracy` | 0 | 2 | Because of what the transcript shows. |" in report


def test_evidence_failures_are_listed_and_fail_the_run(tmp_path, monkeypatch):
    outputs = perfect_outputs()
    outputs["a"] = judge_json(
        "a",
        evidence={
            "policy_accuracy": "The agent | promised\n90 days.",
            "probing_questions": "can you confirm your NAME and email?",
        },
    )
    _, report = run_and_load(tmp_path, monkeypatch, outputs)
    assert "**FAIL: below threshold**" in report
    assert "| Evidence pass rate | 75.0% | 95.0% | BELOW |" in report
    # Pipes and newlines in a quote must not break the table.
    assert "| a | 0 | `policy_accuracy` | not_found | The agent \\| promised 90 days. |" in report
    assert "| a | 0 | `probing_questions` | near_miss |" in report


def test_unusable_output_and_stop_reason_are_reported(tmp_path, monkeypatch):
    outputs = perfect_outputs()
    outputs["b"] = '{"identity_verification": {"score": 2, "rationale": "cut'
    _, report = run_and_load(tmp_path, monkeypatch, outputs, stop_reason="max_tokens")
    assert "## Outputs that could not be scored" in report
    assert "| b | 0 | max_tokens |" in report
    assert "1 left out because they had no usable scores" in report
    assert "no_usable_output: 4" in report


def test_errors_make_the_report_incomplete(tmp_path, monkeypatch):
    outputs = perfect_outputs()
    outputs["d"] = RuntimeError("connection reset")
    _, report = run_and_load(tmp_path, monkeypatch, outputs)
    assert "**INCOMPLETE: some judge calls failed**" in report
    assert "**Incomplete.** 1 judge call(s) failed" in report
    assert "| d | 0 | RuntimeError: connection reset |" in report


def test_reps_add_a_consistency_section(tmp_path, monkeypatch):
    _, report = run_and_load(tmp_path, monkeypatch, perfect_outputs(), "--reps", "2")
    assert "## Consistency across reps" in report
    assert "16 of 16 case-criterion pairs (100.0%)" in report
    assert "4 x 2 rep(s)" in report


def test_limit_adds_a_partial_run_banner(tmp_path, monkeypatch):
    _, report = run_and_load(tmp_path, monkeypatch, perfect_outputs(), "--limit", "2")
    assert "**Partial run.** Limited to the first 2 of 4 cases." in report


def test_unpriced_model_reports_unknown_cost(tmp_path, monkeypatch):
    monkeypatch.setenv("EVAL_MODEL", "unlisted")
    config_path = make_project(tmp_path)
    main(["--prompt", "v1", "--config", str(config_path)], judge=FakeJudge(perfect_outputs()))
    (report_path,) = (tmp_path / "results").glob("*.md")
    assert "unknown (model not in pricing table)" in report_path.read_text(encoding="utf-8")


def test_report_handles_a_run_with_no_outputs_at_all(tmp_path, monkeypatch):
    outputs = dict.fromkeys(EXPECTED, RuntimeError("down"))
    result, report = run_and_load(tmp_path, monkeypatch, outputs)
    assert result["records"] == []
    assert "n/a" in report
    assert report.count("RuntimeError: down") == 4


@pytest.mark.parametrize("line", ["| Result |", "## Thresholds", "## Cost and latency"])
def test_report_always_has_its_core_sections(tmp_path, monkeypatch, line):
    _, report = run_and_load(tmp_path, monkeypatch, perfect_outputs())
    assert line in report
