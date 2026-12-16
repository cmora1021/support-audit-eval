"""Rubric files: loading, output validation and turning verdicts into points."""

import json

import pytest

from evals.audit.rubric import (
    RubricError,
    load_rubric,
    normalize_output,
    score_output,
    validate_output,
    verdict_names,
)
from tests.audit_helpers import (
    SCHEMA,
    SCORING,
    VERDICTS,
    good_output,
    make_list_rubric_files,
    make_rubric_files,
    slow_output,
    to_list_form,
    verdict,
)


@pytest.fixture
def rubric(tmp_path):
    return load_rubric(make_rubric_files(tmp_path))


def test_load_rubric_reads_the_three_files(rubric):
    assert rubric.name == "tiny-v1"
    assert rubric.system_prompt.startswith("You audit one chat.")
    assert rubric.schema == SCHEMA
    assert rubric.points["resolution"] == 40


def test_load_rubric_reports_a_missing_file(tmp_path):
    base = make_rubric_files(tmp_path)
    base.with_name("tiny-v1.scoring.json").unlink()
    with pytest.raises(RubricError, match="tiny-v1.scoring.json"):
        load_rubric(base)


def test_points_must_cover_exactly_the_schema_criteria(tmp_path):
    base = make_rubric_files(tmp_path)
    scoring_path = base.with_name("tiny-v1.scoring.json")
    scoring = json.loads(scoring_path.read_text(encoding="utf-8"))
    del scoring["points"]["greeting"]
    scoring_path.write_text(json.dumps(scoring), encoding="utf-8")
    with pytest.raises(RubricError, match="greeting"):
        load_rubric(base)


def test_a_well_formed_output_validates(rubric):
    assert validate_output(good_output(), rubric.schema) == []


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (lambda o: o["criteria"]["greeting"].update(verdict="great"), "greeting.verdict"),
        (lambda o: o["criteria"].pop("resolution"), "resolution"),
        (lambda o: o.update(extra=1), "extra"),
        (lambda o: o["criteria"]["greeting"].update(evidence="a quote"), "greeting.evidence"),
        (lambda o: o["criteria"]["response_time"]["gaps"].append({"minutes": "7"}), "gaps[0]"),
    ],
)
def test_validation_names_the_field_that_is_wrong(rubric, change, expected):
    output = good_output()
    change(output)
    errors = validate_output(output, rubric.schema)
    assert errors and any(expected in error for error in errors)


def test_all_met_scores_one_hundred(rubric):
    score = score_output(rubric, good_output())
    assert score.total == 100.0 and score.earned == 100.0 and score.possible == 100.0
    assert score.excluded == [] and score.warnings == []


def test_incidents_not_evaluable_and_not_met_are_scored_by_the_table(rubric):
    score = score_output(rubric, slow_output())
    assert score.points == {
        "greeting": 10.0,
        "resolution": None,  # not evaluable: left out
        "notes_present": 0.0,
        "clear_writing": 10.0,  # 20 - 2 incidents x 5
        "response_time": 0.0,
    }
    assert score.excluded == ["resolution"]
    assert score.earned == 20.0 and score.possible == 60.0
    assert score.total == pytest.approx(33.33, abs=0.01)


def test_partly_met_and_not_applicable_shares(rubric):
    output = good_output()
    output["criteria"]["resolution"] = verdict("partly_met", "I created a case for you")
    output["criteria"]["greeting"] = verdict("not_applicable")
    score = score_output(rubric, output)
    assert score.points["resolution"] == 20.0 and score.points["greeting"] == 10.0
    assert score.total == 80.0


def test_incident_penalty_never_goes_below_zero(rubric):
    output = good_output()
    incidents = [{"quote": f"w{n}", "kind": "slang"} for n in range(9)]
    output["criteria"]["clear_writing"] = verdict("not_met", incidents=incidents)
    assert score_output(rubric, output).points["clear_writing"] == 0.0


def test_a_verdict_that_contradicts_its_incident_list_is_flagged(rubric):
    output = good_output()
    output["criteria"]["clear_writing"] = verdict(
        "met", incidents=[{"quote": "pls", "kind": "slang"}]
    )
    score = score_output(rubric, output)
    assert score.points["clear_writing"] == 15.0  # the list decides the points
    assert any("clear_writing" in warning for warning in score.warnings)


def test_everything_not_evaluable_has_no_total(rubric):
    output = good_output()
    for name in output["criteria"]:
        output["criteria"][name]["verdict"] = "not_evaluable"
    score = score_output(rubric, output)
    assert score.total is None and score.possible == 0.0


# --- criteria as one list ---------------------------------------------------------------


@pytest.fixture
def flat(tmp_path):
    return load_rubric(make_list_rubric_files(tmp_path))


def test_a_list_rubric_takes_its_criteria_from_the_id_enum(flat):
    assert list(flat.points) == list(SCORING["points"])
    assert verdict_names(flat.schema) == VERDICTS


def test_a_list_answer_is_brought_into_the_same_form_as_a_nested_one(flat):
    answer = to_list_form(slow_output())
    assert validate_output(answer, flat.schema) == []
    normal, errors = normalize_output(flat, answer)
    assert errors == []
    assert normal["criteria"] == slow_output()["criteria"]
    assert score_output(flat, normal).total == pytest.approx(33.33, abs=0.01)


def test_a_nested_answer_passes_through_unchanged(rubric):
    normal, errors = normalize_output(rubric, good_output())
    assert errors == [] and normal == good_output()


def test_a_list_answer_must_name_every_criterion(flat):
    answer = to_list_form(good_output())
    answer["criteria"] = [entry for entry in answer["criteria"] if entry["id"] != "resolution"]
    _, errors = normalize_output(flat, answer)
    assert errors == ["$.criteria: resolution is missing"]


def test_a_criterion_repeated_with_another_verdict_is_an_error(flat):
    answer = to_list_form(good_output())
    first = answer["criteria"][0]
    other = "not_met" if first["verdict"] == "met" else "met"
    answer["criteria"].append({**first, "verdict": other})
    _, errors = normalize_output(flat, answer)
    assert errors == ["$.criteria: greeting appears more than once with different verdicts"]


def test_a_criterion_repeated_with_the_same_verdict_keeps_the_first_entry(flat):
    answer = to_list_form(good_output())
    expected, _ = normalize_output(flat, to_list_form(good_output()))
    answer["criteria"].append({**answer["criteria"][0], "rationale": "Said again."})
    normalized, errors = normalize_output(flat, answer)
    assert errors == []
    assert normalized["criteria"] == expected["criteria"]


def test_a_verdict_the_criterion_does_not_allow_is_an_error(flat):
    answer = to_list_form(good_output())
    next(e for e in answer["criteria"] if e["id"] == "notes_present")["verdict"] = "partly_met"
    _, errors = normalize_output(flat, answer)
    assert len(errors) == 1 and "notes_present.verdict" in errors[0]


# --- a chat that could mostly not be judged ---------------------------------------------


def rubric_with_minimum_share(tmp_path, share):
    base = make_rubric_files(tmp_path)
    scoring_path = base.with_name("tiny-v1.scoring.json")
    scoring = json.loads(scoring_path.read_text(encoding="utf-8"))
    scoring["min_evaluable_share"] = share
    scoring_path.write_text(json.dumps(scoring), encoding="utf-8")
    return load_rubric(base)


def test_no_total_when_too_few_points_could_be_evaluated(tmp_path):
    rubric = rubric_with_minimum_share(tmp_path, 0.5)
    output = good_output()
    for name in ("resolution", "clear_writing"):  # 60 of the 100 points
        output["criteria"][name]["verdict"] = "not_evaluable"
    score = score_output(rubric, output)
    assert score.total is None and score.earned == 40.0 and score.possible == 40.0
    assert any("40%" in warning for warning in score.warnings)


def test_a_total_is_still_given_at_or_above_the_minimum_share(tmp_path):
    rubric = rubric_with_minimum_share(tmp_path, 0.6)
    output = good_output()
    output["criteria"]["resolution"]["verdict"] = "not_evaluable"  # 60 points remain
    score = score_output(rubric, output)
    assert score.total == 100.0 and score.warnings == []
