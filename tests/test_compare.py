import json

import pytest

from evals import compare
from evals.compare import (
    FIXED,
    REGRESSED,
    STILL_WRONG,
    CompareError,
    classify_flip,
    evidence_flips,
    find_results,
    render_comparison,
    score_flips,
)
from evals.run import main as run_main
from tests.helpers import (
    EXPECTED,
    TEST_MODEL,
    FakeJudge,
    judge_json,
    make_project,
    perfect_outputs,
)


def run_prompt(config_path, prompt, outputs, *extra):
    run_main(["--prompt", prompt, "--config", str(config_path), *extra], judge=FakeJudge(outputs))
    # Names carry the time to the second: a second run may add a file or replace the first.
    path = max((config_path.parent / "results").glob(f"*_{prompt}.json"))
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("EVAL_MODEL", TEST_MODEL)
    return make_project(tmp_path)


def v1_outputs() -> dict[str, str]:
    """A weaker baseline: two wrong scores and one invented quote."""
    outputs = perfect_outputs()
    # Human labels for c: identity 1, probing 2, accuracy 0, resolution 1.
    outputs["c"] = judge_json(
        "c", scores=EXPECTED["c"] | {"policy_accuracy": 2, "resolution_next_steps": 2}
    )
    outputs["a"] = judge_json("a", evidence={"policy_accuracy": "Not in the transcript."})
    return outputs


def v2_outputs() -> dict[str, str]:
    """Fixes c's accuracy, moves c's resolution to another wrong score, breaks d."""
    outputs = perfect_outputs()
    outputs["c"] = judge_json("c", scores=EXPECTED["c"] | {"resolution_next_steps": 0})
    outputs["d"] = judge_json("d", scores=EXPECTED["d"] | {"probing_questions": 2})
    return outputs


# --- classify_flip ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("human", "before", "after", "expected"),
    [
        (0, 2, 0, FIXED),
        (1, 1, 2, REGRESSED),
        (1, 2, 0, STILL_WRONG),
        (2, None, 2, FIXED),  # v1 produced no usable output, v2 got it right
        (2, 2, None, REGRESSED),  # v2 stopped producing a usable output
        (2, None, 1, STILL_WRONG),
    ],
)
def test_classify_flip(human, before, after, expected):
    assert classify_flip(human, before, after) == expected


# --- flips ------------------------------------------------------------------------------


def test_score_flips_are_classified_against_the_human_label(project):
    baseline = run_prompt(project, "v1", v1_outputs())
    candidate = run_prompt(project, "v2", v2_outputs())

    flips = score_flips(baseline, candidate)

    assert [
        (f["case_id"], f["criterion"], f["before"], f["after"], f["change"]) for f in flips
    ] == [
        ("c", "policy_accuracy", 2, 0, FIXED),
        ("c", "resolution_next_steps", 2, 0, STILL_WRONG),
        ("d", "probing_questions", 1, 2, REGRESSED),
    ]
    assert flips[0]["human"] == 0


def test_no_flips_between_identical_runs(project):
    baseline = run_prompt(project, "v1", perfect_outputs())
    candidate = run_prompt(project, "v2", perfect_outputs())
    assert score_flips(baseline, candidate) == []
    assert evidence_flips(baseline, candidate) == []
    assert "No score flips" in render_comparison(baseline, candidate)


def test_unusable_output_shows_as_a_flip_to_no_score(project):
    baseline = run_prompt(project, "v1", perfect_outputs())
    outputs = perfect_outputs()
    outputs["b"] = "not json"
    candidate = run_prompt(project, "v2", outputs)

    flips = score_flips(baseline, candidate)

    assert len(flips) == 4
    assert {flip["case_id"] for flip in flips} == {"b"}
    assert all(flip["after"] is None and flip["change"] == REGRESSED for flip in flips)


def test_evidence_flips(project):
    baseline = run_prompt(project, "v1", v1_outputs())
    candidate = run_prompt(project, "v2", v2_outputs())
    assert evidence_flips(baseline, candidate) == [{"case_id": "a", "change": "now passes"}]
    assert evidence_flips(candidate, baseline) == [{"case_id": "a", "change": "now fails"}]


# --- rendering --------------------------------------------------------------------------


def test_comparison_shows_metric_deltas_and_the_flip_table(project):
    baseline = run_prompt(project, "v1", v1_outputs())
    candidate = run_prompt(project, "v2", v2_outputs())

    text = render_comparison(baseline, candidate, ("v1", "v2"))

    assert text.startswith("# Comparison: v1 -> v2\n")
    lines = [" ".join(line.split()) for line in text.splitlines()]
    # 14 of 16 scores matched in both runs; evidence went from 3 of 4 outputs to 4 of 4.
    assert "| Exact match, overall | 87.5% | 87.5% | +0.0 pts |" in lines
    assert "| Evidence pass rate | 75.0% | 100.0% | +25.0 pts |" in lines
    assert "| Exact match, policy_accuracy | 75.0% | 100.0% | +25.0 pts |" in lines
    assert "| Exact match, probing_questions | 100.0% | 75.0% | -25.0 pts |" in lines
    assert any(line.startswith("| Weighted kappa, overall |") for line in lines)
    assert "3 score(s) changed: 1 fixed, 1 regressed, 1 changed but still wrong." in lines
    assert "| c | policy_accuracy | 0 | 2 | 0 | fixed |" in lines
    assert "| d | probing_questions | 1 | 1 | 2 | regressed |" in lines
    assert "| a | now passes |" in lines
    assert "WARNING" not in text


def test_warns_when_models_differ(project, monkeypatch):
    baseline = run_prompt(project, "v1", perfect_outputs())
    monkeypatch.setenv("EVAL_MODEL", "another-model")
    candidate = run_prompt(project, "v2", perfect_outputs())
    text = render_comparison(baseline, candidate)
    assert "WARNING: different models (test-model vs another-model)" in text


def test_warns_when_the_dataset_changed(project):
    baseline = run_prompt(project, "v1", perfect_outputs())
    cases_path = project.parent / "data" / "cases.jsonl"
    cases_path.write_text(
        cases_path.read_text(encoding="utf-8").replace("Bye.", "Goodbye."), encoding="utf-8"
    )
    outputs = perfect_outputs()
    outputs["b"] = judge_json("b", evidence=dict.fromkeys(EXPECTED["b"], ""))
    candidate = run_prompt(project, "v2", outputs)
    assert "WARNING: the dataset changed between the runs" in render_comparison(baseline, candidate)


def test_warns_about_unreviewed_labels_errors_limits_and_reps(tmp_path, monkeypatch):
    monkeypatch.setenv("EVAL_MODEL", TEST_MODEL)
    config_path = make_project(tmp_path, reviewed=False)
    failing = perfect_outputs()
    failing["d"] = RuntimeError("down")
    baseline = run_prompt(config_path, "v1", failing, "--allow-unreviewed", "--limit", "3")
    candidate = run_prompt(
        config_path, "v2", perfect_outputs(), "--allow-unreviewed", "--reps", "2"
    )

    text = render_comparison(baseline, candidate, ("v1", "v2"))

    assert "WARNING: v1: 3 case(s) have unreviewed draft labels" in text
    assert "WARNING: v1: partial run (--limit 3)" in text
    assert "WARNING: v2: 2 reps; flips below use rep 0 only" in text
    failed = run_prompt(config_path, "v1", failing, "--allow-unreviewed", "--no-cache")
    assert "WARNING: v1: 1 judge call(s) failed" in render_comparison(
        failed, candidate, ("v1", "v2")
    )


# --- finding results and the command line -----------------------------------------------


def test_find_results_picks_the_latest_run_of_a_prompt(tmp_path):
    for name in ("20260101T000000Z_v1", "20260301T000000Z_v1", "20260201T000000Z_v1"):
        (tmp_path / f"{name}.json").write_text("{}", encoding="utf-8")
    (tmp_path / "20270101T000000Z_v2.json").write_text("{}", encoding="utf-8")
    assert find_results("v1", tmp_path).name == "20260301T000000Z_v1.json"


def test_find_results_accepts_an_explicit_path(tmp_path):
    path = tmp_path / "elsewhere.json"
    path.write_text("{}", encoding="utf-8")
    assert find_results(str(path), tmp_path / "results") == path


def test_find_results_explains_how_to_produce_missing_results(tmp_path):
    with pytest.raises(CompareError, match="python -m evals.run --prompt v7"):
        find_results("v7", tmp_path)


def test_command_line_prints_the_comparison(project, capsys):
    run_prompt(project, "v1", v1_outputs())
    run_prompt(project, "v2", v2_outputs())
    capsys.readouterr()

    assert compare.main(["v1", "v2", "--config", str(project)]) == 0

    out = capsys.readouterr().out
    assert "# Comparison: v1 -> v2" in out
    assert "_v1.json" in out and "_v2.json" in out
    assert "regressed" in out


def test_command_line_fails_cleanly_without_results(project, capsys):
    assert compare.main(["v1", "v2", "--config", str(project)]) == 2
    assert "no results for 'v1'" in capsys.readouterr().err


def test_command_line_rejects_a_file_that_is_not_a_results_file(project, capsys):
    run_prompt(project, "v1", perfect_outputs())
    bogus = project.parent / "bogus.json"
    bogus.write_text('{"hello": 1}', encoding="utf-8")
    assert compare.main(["v1", str(bogus), "--config", str(project)]) == 2
    assert "is not a results file" in capsys.readouterr().err
