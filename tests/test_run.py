import json

import pytest

from evals.run import (
    EXIT_BELOW_THRESHOLD,
    EXIT_INCOMPLETE,
    EXIT_OK,
    EXIT_USAGE,
    main,
)
from judge.schema import CRITERIA
from tests.helpers import (
    EXPECTED,
    TEST_MODEL,
    FakeJudge,
    judge_json,
    make_project,
    perfect_outputs,
)


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("EVAL_MODEL", TEST_MODEL)
    return make_project(tmp_path)


def run(config_path, judge, *extra, prompt="v1"):
    return main(["--prompt", prompt, "--config", str(config_path), *extra], judge=judge)


def load_result(config_path, prompt="v1") -> dict:
    (path,) = (config_path.parent / "results").glob(f"*_{prompt}.json")
    return json.loads(path.read_text(encoding="utf-8"))


# --- the review gate --------------------------------------------------------------------


def test_refuses_to_run_on_unreviewed_cases(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("EVAL_MODEL", TEST_MODEL)
    config_path = make_project(tmp_path, reviewed=False)
    judge = FakeJudge(perfect_outputs())

    assert run(config_path, judge) == EXIT_USAGE

    assert judge.calls == []
    assert not (tmp_path / "results").exists()
    error = capsys.readouterr().err
    assert "--allow-unreviewed" in error and "reviewed: false" in error


def test_allow_unreviewed_runs_and_flags_the_results(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("EVAL_MODEL", TEST_MODEL)
    config_path = make_project(tmp_path, reviewed=False)

    assert run(config_path, FakeJudge(perfect_outputs()), "--allow-unreviewed") == EXIT_OK

    assert load_result(config_path)["run"]["unreviewed_case_ids"] == ["a", "b", "c", "d"]
    assert "unreviewed draft labels" in capsys.readouterr().out


def test_reviewed_dataset_is_not_flagged(project):
    run(project, FakeJudge(perfect_outputs()))
    assert load_result(project)["run"]["unreviewed_case_ids"] == []


# --- configuration errors ---------------------------------------------------------------


def test_model_must_come_from_the_environment(project, monkeypatch, capsys):
    monkeypatch.delenv("EVAL_MODEL")
    assert run(project, FakeJudge(perfect_outputs())) == EXIT_USAGE
    assert "EVAL_MODEL" in capsys.readouterr().err


def test_unknown_prompt_version(project, capsys):
    assert run(project, FakeJudge(perfect_outputs()), prompt="v9") == EXIT_USAGE
    assert "v9" in capsys.readouterr().err


def test_missing_config(tmp_path, monkeypatch):
    monkeypatch.setenv("EVAL_MODEL", TEST_MODEL)
    assert run(tmp_path / "eval.toml", FakeJudge({})) == EXIT_USAGE


# --- results and thresholds -------------------------------------------------------------


def test_perfect_judge_passes_and_writes_results(project):
    judge = FakeJudge(perfect_outputs())

    assert run(project, judge) == EXIT_OK

    result = load_result(project)
    assert result["run"]["prompt_version"] == "v1"
    assert result["run"]["model"] == TEST_MODEL
    assert len(result["run"]["prompt_sha256"]) == 64
    assert len(result["run"]["dataset_sha256"]) == 64
    assert [record["case_id"] for record in result["records"]] == ["a", "b", "c", "d"]
    assert result["errors"] == []

    summary = result["summary"]
    assert summary["agreement"]["weighted_kappa"] == pytest.approx(1.0)
    assert summary["agreement"]["exact_match"] == 1.0
    assert summary["agreement"]["n_pairs"] == 16
    assert summary["deterministic"]["evidence_pass_rate"] == 1.0
    assert summary["deterministic"]["schema_valid_rate"] == 1.0
    assert summary["thresholds_passed"] is True
    assert summary["exit_code"] == EXIT_OK

    record = result["records"][2]
    assert record["expected"] == EXPECTED["c"]
    assert record["judged"] == EXPECTED["c"]
    assert record["deterministic"]["passed"] is True
    assert set(record["judge_output"]) == set(CRITERIA)
    assert record["latency_s"] == 0.5
    assert record["usage"] == {
        "input_tokens": 1000,
        "output_tokens": 200,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
    }


def test_request_sent_to_the_judge_uses_env_model_and_chosen_prompt(project):
    judge = FakeJudge(perfect_outputs())
    run(project, judge, prompt="v2")
    for request in judge.requests:
        assert request["model"] == TEST_MODEL
        assert "Stricter evidence rules" in request["system"]
        assert "temperature" not in request


def test_cost_comes_from_token_usage_and_the_price_table(project):
    run(project, FakeJudge(perfect_outputs()))
    result = load_result(project)
    # 1000 input at $2/M + 200 output at $10/M = $0.004 per call, 4 calls.
    assert result["records"][0]["cost_usd"] == pytest.approx(0.004)
    assert result["summary"]["usage"]["cost_usd"] == pytest.approx(0.016)
    assert result["summary"]["usage"]["cost_usd_this_run"] == pytest.approx(0.016)
    assert result["summary"]["usage"]["input_tokens"] == 4000


def test_unpriced_model_gets_null_cost_and_a_warning(project, monkeypatch, capsys):
    monkeypatch.setenv("EVAL_MODEL", "some-unlisted-model")
    assert run(project, FakeJudge(perfect_outputs())) == EXIT_OK
    result = load_result(project)
    assert result["records"][0]["cost_usd"] is None
    assert result["summary"]["usage"]["cost_usd"] is None
    assert "pricing" in capsys.readouterr().err


def test_hallucinated_evidence_fails_the_run(project):
    outputs = perfect_outputs()
    outputs["a"] = judge_json("a", evidence={"policy_accuracy": "The agent promised 90 days."})

    assert run(project, FakeJudge(outputs)) == EXIT_BELOW_THRESHOLD

    summary = load_result(project)["summary"]
    assert summary["deterministic"]["evidence_pass_rate"] == 0.75
    assert summary["deterministic"]["evidence_quote_pass_rate"] == pytest.approx(15 / 16)
    assert summary["deterministic"]["evidence_statuses"] == {"not_found": 1, "verbatim": 15}
    assert summary["thresholds"]["evidence_pass_rate"]["passed"] is False
    # Scores still agree with the labels, so kappa is fine.
    assert summary["thresholds"]["weighted_kappa"]["passed"] is True


def test_low_agreement_fails_the_run(project):
    all_twos = dict.fromkeys(CRITERIA, 2)
    outputs = {case_id: judge_json(case_id, scores=all_twos) for case_id in EXPECTED}

    assert run(project, FakeJudge(outputs)) == EXIT_BELOW_THRESHOLD

    summary = load_result(project)["summary"]
    assert summary["agreement"]["weighted_kappa"] == pytest.approx(0.0)
    assert summary["thresholds"]["weighted_kappa"]["passed"] is False
    assert summary["thresholds"]["evidence_pass_rate"]["passed"] is True


def test_refusal_is_a_judge_failure_not_an_infrastructure_error(project):
    outputs = perfect_outputs()
    outputs["b"] = ""  # a refusal comes back with no text

    assert run(project, FakeJudge(outputs, stop_reason="refusal")) == EXIT_BELOW_THRESHOLD

    result = load_result(project)
    assert result["errors"] == []
    record = result["records"][1]
    assert record["judged"] is None and record["judge_output"] is None
    assert record["deterministic"]["schema_valid"] is False
    assert record["stop_reason"] == "refusal"
    summary = result["summary"]
    assert summary["deterministic"]["schema_valid_rate"] == 0.75
    assert summary["deterministic"]["evidence_statuses"]["no_usable_output"] == 4
    # Agreement covers only the three outputs that could be scored.
    assert summary["agreement"]["n_outputs"] == 3
    assert summary["agreement"]["n_unscored_outputs"] == 1


# --- errors, cache, concurrency ---------------------------------------------------------


def test_failed_call_is_reported_and_makes_the_run_incomplete(project, capsys):
    outputs = perfect_outputs()
    outputs["b"] = RuntimeError("529 overloaded")

    assert run(project, FakeJudge(outputs)) == EXIT_INCOMPLETE

    result = load_result(project)
    assert result["errors"] == [
        {"case_id": "b", "rep": 0, "error_type": "RuntimeError", "message": "529 overloaded"}
    ]
    assert [record["case_id"] for record in result["records"]] == ["a", "c", "d"]
    assert result["summary"]["n_errors"] == 1
    assert "529 overloaded" in capsys.readouterr().out


def test_second_run_is_served_from_the_cache(project):
    first = FakeJudge(perfect_outputs())
    run(project, first)
    assert sorted(first.calls) == ["a", "b", "c", "d"]
    for earlier_result in (project.parent / "results").iterdir():
        earlier_result.unlink()

    second = FakeJudge(perfect_outputs())
    assert run(project, second) == EXIT_OK

    assert second.calls == []
    result = load_result(project)
    assert all(record["cached"] for record in result["records"])
    assert result["summary"]["usage"]["cached_responses"] == 4
    assert result["summary"]["usage"]["cost_usd"] == pytest.approx(0.016)
    assert result["summary"]["usage"]["cost_usd_this_run"] == 0


def test_failures_are_not_cached(project):
    outputs = perfect_outputs()
    outputs["b"] = RuntimeError("timeout")
    run(project, FakeJudge(outputs))

    retry = FakeJudge(perfect_outputs())
    run(project, retry)

    assert retry.calls == ["b"]


def test_cache_is_specific_to_prompt_version_and_model(project, monkeypatch):
    run(project, FakeJudge(perfect_outputs()))

    other_prompt = FakeJudge(perfect_outputs())
    run(project, other_prompt, prompt="v2")
    assert len(other_prompt.calls) == 4

    monkeypatch.setenv("EVAL_MODEL", "another-model")
    other_model = FakeJudge(perfect_outputs())
    run(project, other_model)
    assert len(other_model.calls) == 4


def test_no_cache_flag_calls_the_judge_again(project):
    run(project, FakeJudge(perfect_outputs()))
    again = FakeJudge(perfect_outputs())
    run(project, again, "--no-cache")
    assert len(again.calls) == 4


def test_concurrency_is_bounded(tmp_path, monkeypatch):
    monkeypatch.setenv("EVAL_MODEL", TEST_MODEL)
    config_path = make_project(tmp_path, concurrency=2)
    judge = FakeJudge(perfect_outputs(), delay=0.02)

    run(config_path, judge)

    assert judge.max_in_flight == 2


def test_limit_runs_only_the_first_cases(project):
    judge = FakeJudge(perfect_outputs())
    run(project, judge, "--limit", "2")
    result = load_result(project)
    assert sorted(judge.calls) == ["a", "b"]
    assert result["run"]["n_cases"] == 2
    assert result["run"]["dataset_size"] == 4
    assert result["run"]["limit"] == 2


# --- repeated samples -------------------------------------------------------------------


def test_reps_sample_each_case_several_times(project):
    judge = FakeJudge(perfect_outputs())

    assert run(project, judge, "--reps", "3") == EXIT_OK

    result = load_result(project)
    assert len(judge.calls) == 12
    assert [(r["case_id"], r["rep"]) for r in result["records"][:4]] == [
        ("a", 0),
        ("a", 1),
        ("a", 2),
        ("b", 0),
    ]
    assert result["summary"]["agreement"]["n_pairs"] == 48
    assert result["summary"]["consistency"] == {
        "n_cases": 4,
        "n_pairs": 16,
        "stable_pairs": 16,
        "stable_rate": 1.0,
    }


def test_reps_expose_an_unstable_judge(project):
    outputs = perfect_outputs()
    wobble = EXPECTED["c"] | {"policy_accuracy": 1}
    outputs["c"] = [judge_json("c"), judge_json("c", scores=wobble)]

    run(project, FakeJudge(outputs), "--reps", "2")

    consistency = load_result(project)["summary"]["consistency"]
    assert consistency["stable_pairs"] == 15
    assert consistency["stable_rate"] == pytest.approx(15 / 16)


def test_single_rep_reports_no_consistency(project):
    run(project, FakeJudge(perfect_outputs()))
    assert load_result(project)["summary"]["consistency"] is None
