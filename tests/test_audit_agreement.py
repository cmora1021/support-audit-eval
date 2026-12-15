"""The judge beside a reviewer's sheet, criterion by criterion. No network."""

import csv
import json
from dataclasses import asdict

import pytest

from evals.audit.agreement import compare, render_comparison
from evals.audit.labels import main, read_sheet, write_sheet
from evals.audit.rubric import load_rubric, score_output
from tests.audit_helpers import good_output, make_list_rubric_files, slow_output

# What the reviewer typed. Beside good_output() and slow_output() this gives, per criterion:
#   greeting       chat-002 differs, the judge is the more lenient one
#   resolution     chat-001 differs (judge more lenient); chat-002 the judge could not evaluate
#   notes_present  both agree
#   clear_writing  verdicts agree, but the judge counted more incidents in chat-002
#   response_time  both agree
REVIEWER = {
    "chat-001": {
        "greeting": "met",
        "resolution": "partly_met",
        "notes_present": "met",
        "clear_writing": "met",
        "response_time": "met",
        "comment": "Did not give the article",
    },
    "chat-002": {
        "greeting": "not_met",
        "resolution": "not_met",
        "notes_present": "not_met",
        "clear_writing": "not_met",
        "clear_writing_incidents": "1",
        "response_time": "not_met",
        "comment": "",
    },
    "chat-003": {
        "greeting": "met",
        "resolution": "met",
        "notes_present": "met",
        "clear_writing": "met",
        "response_time": "met",
    },
}


@pytest.fixture
def base(tmp_path):
    return make_list_rubric_files(tmp_path / "prompts")


@pytest.fixture
def rubric(base):
    return load_rubric(base)


@pytest.fixture
def sheet(rubric, tmp_path):
    path = tmp_path / "sheet.csv"
    write_sheet(rubric, list(REVIEWER), path)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        header, *rows = list(csv.reader(handle))
    for row in rows:
        for column, text in REVIEWER[row[0]].items():
            row[header.index(column)] = text
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerows([header, *rows])
    return path


def result_of(rubric, outputs: dict, name: str = "flat-v1", unscored: tuple = ()) -> dict:
    """A results file as the audit command writes it, reduced to what the comparison reads."""
    records = [
        {"id": record_id, "output": output, "score": asdict(score_output(rubric, output))}
        for record_id, output in outputs.items()
    ]
    records += [{"id": record_id, "output": None, "score": None} for record_id in unscored]
    return {"run": {"rubric": name, "points": rubric.points}, "records": records}


@pytest.fixture
def comparison(rubric, sheet):
    labels, _ = read_sheet(sheet, rubric)
    result = result_of(rubric, {"chat-001": good_output(), "chat-002": slow_output()})
    return compare(rubric, labels, result)


def test_agreement_is_counted_per_criterion_on_the_verdict(comparison):
    agree = {name: (row["agree"], row["compared"]) for name, row in comparison["criteria"].items()}
    assert agree == {
        "greeting": (1, 2),
        "resolution": (0, 2),
        "notes_present": (2, 2),
        "clear_writing": (2, 2),
        "response_time": (2, 2),
    }
    assert comparison["overall"] == {"agree": 7, "compared": 10}


def test_direction_comes_from_the_points_each_side_gave(comparison):
    criteria = comparison["criteria"]
    assert criteria["greeting"]["judge_more_lenient"] == 1
    assert criteria["greeting"]["judge_stricter"] == 0
    # Same verdict, more incidents counted by the judge: stricter, though the verdicts agree.
    assert criteria["clear_writing"]["judge_stricter"] == 1
    # A side that could not evaluate gave no points, so it is neither stricter nor lenient.
    assert criteria["resolution"]["judge_more_lenient"] == 1
    assert criteria["resolution"]["judge_stricter"] == 0
    assert criteria["resolution"]["not_evaluated"] == 1


def test_each_disagreement_names_the_record_and_both_verdicts(comparison):
    assert comparison["criteria"]["resolution"]["disagreements"] == [
        {"id": "chat-001", "reviewer": "partly_met", "judge": "met"},
        {"id": "chat-002", "reviewer": "not_met", "judge": "not_evaluable"},
    ]
    assert comparison["criteria"]["notes_present"]["disagreements"] == []


def test_totals_use_the_same_scoring_for_the_reviewer_as_for_the_judge(comparison):
    assert comparison["totals"] == [
        {"id": "chat-001", "reviewer": 80.0, "judge": 100.0},
        {"id": "chat-002", "reviewer": 15.0, "judge": 33.33},
    ]
    assert comparison["mean_reviewer_total"] == 47.5
    assert comparison["mean_judge_total"] == pytest.approx(66.665, abs=0.01)
    assert comparison["mean_absolute_difference"] == pytest.approx(19.165, abs=0.01)


def test_incident_counts_are_set_side_by_side(comparison):
    assert comparison["incidents"] == {
        "clear_writing": [
            {"id": "chat-001", "reviewer": 0, "judge": 0},
            {"id": "chat-002", "reviewer": 1, "judge": 2},
        ]
    }


def test_records_without_a_scored_answer_are_named_not_counted(rubric, sheet):
    labels, _ = read_sheet(sheet, rubric)
    result = result_of(rubric, {"chat-001": good_output()}, unscored=("chat-002",))
    found = compare(rubric, labels, result)
    assert found["compared"] == ["chat-001"]
    assert found["not_compared"] == {
        "chat-002": "the judge's answer was not scored",
        "chat-003": "not in this run",
    }
    assert found["overall"] == {"agree": 4, "compared": 5}


def test_report_puts_the_runs_side_by_side_and_lists_disagreements(rubric, sheet):
    labels, _ = read_sheet(sheet, rubric)
    first = result_of(rubric, {"chat-001": good_output(), "chat-002": slow_output()}, "flat-v1")
    lenient = slow_output()
    lenient["criteria"]["greeting"]["verdict"] = "not_met"
    second = result_of(rubric, {"chat-001": good_output(), "chat-002": lenient}, "flat-v2")
    comparisons = [compare(rubric, labels, first), compare(rubric, labels, second)]
    report = render_comparison(rubric, labels, comparisons, ["chat-009: not filled in"])
    assert "| Criterion | Points | flat-v1 | flat-v2 |" in report
    assert "| greeting | 10 | 1 of 2 | 2 of 2 |" in report
    assert "| All criteria | 100 | 7 of 10 (70%) | 8 of 10 (80%) |" in report
    assert "| chat-001 | resolution | partly_met | met | Did not give the article |" in report
    assert "chat-009: not filled in" in report
    assert "chat-003" in report and "not in this run" in report


# --- command line -----------------------------------------------------------------------


def test_compare_command_prints_and_writes_the_report(base, rubric, sheet, tmp_path, capsys):
    results = tmp_path / "run.json"
    outputs = {"chat-001": good_output(), "chat-002": slow_output()}
    results.write_text(json.dumps(result_of(rubric, outputs)), encoding="utf-8")
    out = tmp_path / "reports" / "agreement.md"
    arguments = ["compare", "--rubric", str(base), "--sheet", str(sheet)]
    arguments += ["--results", str(results), "--out", str(out)]
    assert main(arguments) == 0
    assert "| greeting | 10 | 1 of 2 |" in capsys.readouterr().out
    assert "| greeting | 10 | 1 of 2 |" in out.read_text(encoding="utf-8")


def test_compare_command_refuses_a_sheet_with_no_complete_row(base, rubric, tmp_path, capsys):
    blank = tmp_path / "blank.csv"
    write_sheet(rubric, ["chat-001"], blank)
    results = tmp_path / "run.json"
    results.write_text(json.dumps(result_of(rubric, {"chat-001": good_output()})), encoding="utf-8")
    arguments = ["compare", "--rubric", str(base), "--sheet", str(blank), "--results", str(results)]
    assert main(arguments) == 2
    assert "no complete row" in capsys.readouterr().err


def test_compare_command_reports_a_results_file_it_cannot_read(base, sheet, tmp_path, capsys):
    arguments = ["compare", "--rubric", str(base), "--sheet", str(sheet)]
    assert main([*arguments, "--results", str(tmp_path / "missing.json")]) == 2
    assert "missing.json" in capsys.readouterr().err
