"""The sheet a reviewer fills in, criterion by criterion, and the check of a filled sheet."""

import csv
import json

import pytest

from evals.audit.labels import main, read_sheet, sheet_columns, write_sheet
from evals.audit.rubric import load_rubric
from tests.audit_helpers import make_list_rubric_files


@pytest.fixture
def base(tmp_path):
    return make_list_rubric_files(tmp_path / "prompts")


@pytest.fixture
def rubric(base):
    return load_rubric(base)


def rows_of(path, delimiter=","):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.reader(handle, delimiter=delimiter))


def fill(path, values: dict[str, dict[str, str]], delimiter=",", encoding="utf-8-sig"):
    """Fill cells the way a reviewer would: {record id: {column: text}}."""
    header, *rows = rows_of(path)
    for row in rows:
        for column, text in values.get(row[0], {}).items():
            row[header.index(column)] = text
    with path.open("w", encoding=encoding, newline="") as handle:
        csv.writer(handle, delimiter=delimiter).writerows([header, *rows])


COMPLETE = {
    "greeting": "met",
    "resolution": "partly_met",
    "notes_present": "not_met",
    "clear_writing": "not_met",
    "clear_writing_incidents": "2",
    "response_time": "met",
}


def test_columns_follow_the_rubric_with_a_count_beside_per_incident_criteria(rubric):
    assert sheet_columns(rubric, ["source"]) == [
        "id",
        "source",
        "greeting",
        "resolution",
        "notes_present",
        "clear_writing",
        "clear_writing_incidents",
        "response_time",
        "comment",
    ]


def test_a_new_sheet_has_one_blank_row_per_record(rubric, tmp_path):
    path = tmp_path / "sheet.csv"
    write_sheet(rubric, ["chat-002", "chat-001"], path, {"chat-001": {"source": "A-17"}})
    header, first, second = rows_of(path)
    assert header[:3] == ["id", "source", "greeting"]
    assert first[:2] == ["chat-002", ""] and second[:2] == ["chat-001", "A-17"]
    assert set(first[2:]) == {""}
    # A byte-order mark, so that Excel reads accents in comments correctly.
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")


def test_a_filled_sheet_reads_back_as_verdicts_counts_and_comment(rubric, tmp_path):
    path = tmp_path / "sheet.csv"
    write_sheet(rubric, ["chat-001"], path)
    fill(path, {"chat-001": {**COMPLETE, "comment": "Wrong team; señal de prueba"}})
    labels, problems = read_sheet(path, rubric)
    assert problems == []
    assert labels == {
        "chat-001": {
            "verdicts": {
                "greeting": "met",
                "resolution": "partly_met",
                "notes_present": "not_met",
                "clear_writing": "not_met",
                "response_time": "met",
            },
            "incidents": {"clear_writing": 2},
            "comment": "Wrong team; señal de prueba",
        }
    }


def test_everyday_spellings_are_accepted(rubric, tmp_path):
    path = tmp_path / "sheet.csv"
    write_sheet(rubric, ["chat-001"], path)
    loose = {
        "greeting": " Yes ",
        "resolution": "Partly met",
        "notes_present": "NO",
        "clear_writing": "met",
        "clear_writing_incidents": "",  # blank means none when the criterion is met
        "response_time": "n/a",
    }
    fill(path, {"chat-001": loose})
    labels, problems = read_sheet(path, rubric)
    assert problems == []
    assert labels["chat-001"]["verdicts"] == {
        "greeting": "met",
        "resolution": "partly_met",
        "notes_present": "not_met",
        "clear_writing": "met",
        "response_time": "not_applicable",
    }
    assert labels["chat-001"]["incidents"] == {"clear_writing": 0}


def test_a_sheet_saved_by_excel_with_semicolons_and_no_mark_still_reads(rubric, tmp_path):
    path = tmp_path / "sheet.csv"
    write_sheet(rubric, ["chat-001"], path)
    fill(path, {"chat-001": COMPLETE}, delimiter=";", encoding="utf-8")
    labels, problems = read_sheet(path, rubric)
    assert problems == [] and labels["chat-001"]["verdicts"]["resolution"] == "partly_met"


def test_blank_unknown_and_disallowed_cells_are_reported_by_record_and_column(rubric, tmp_path):
    path = tmp_path / "sheet.csv"
    write_sheet(rubric, ["chat-001", "chat-002"], path)
    wrong = {
        **COMPLETE,
        "greeting": "",
        "resolution": "good",
        "notes_present": "partly_met",  # this criterion accepts only met / not_met
        "clear_writing_incidents": "a few",
    }
    fill(path, {"chat-001": wrong, "chat-002": COMPLETE})
    labels, problems = read_sheet(path, rubric)
    assert problems == [
        "chat-001 greeting: blank",
        "chat-001 resolution: 'good' is not a verdict",
        "chat-001 notes_present: 'partly_met' is not accepted here (met, not_met)",
        "chat-001 clear_writing_incidents: 'a few' is not a whole number",
    ]
    assert "chat-001" not in labels and "chat-002" in labels


def test_a_count_that_contradicts_its_verdict_is_reported(rubric, tmp_path):
    path = tmp_path / "sheet.csv"
    write_sheet(rubric, ["chat-001", "chat-002"], path)
    no_count = {**COMPLETE, "clear_writing_incidents": ""}
    met_with_count = {**COMPLETE, "clear_writing": "met", "clear_writing_incidents": "1"}
    fill(path, {"chat-001": no_count, "chat-002": met_with_count})
    labels, problems = read_sheet(path, rubric)
    assert labels == {} and problems == [
        "chat-001 clear_writing_incidents: blank, but clear_writing is not_met",
        "chat-002 clear_writing_incidents: 1, but clear_writing is met",
    ]


def test_a_missing_column_is_reported_once(rubric, tmp_path):
    path = tmp_path / "sheet.csv"
    path.write_text("id,greeting\nchat-001,met\n", encoding="utf-8")
    labels, problems = read_sheet(path, rubric)
    assert labels == {} and problems[0].startswith("missing column")
    assert "resolution" in problems[0]


# --- command line -----------------------------------------------------------------------


def test_sheet_command_writes_the_listed_records_and_extra_columns(base, tmp_path, capsys):
    columns = tmp_path / "columns.json"
    columns.write_text(json.dumps({"chat-001": {"source": "A-17"}}), encoding="utf-8")
    out = tmp_path / "labels" / "sheet.csv"
    arguments = ["sheet", "--rubric", str(base), "--ids", "chat-001, chat-002"]
    arguments += ["--columns", str(columns), "--out", str(out), "--delimiter", ";"]
    assert main(arguments) == 0
    header, first, second = rows_of(out, delimiter=";")
    assert header[1] == "source" and first[:2] == ["chat-001", "A-17"] and second[0] == "chat-002"
    assert "2 records" in capsys.readouterr().out


def test_sheet_command_never_overwrites_a_sheet_without_force(base, tmp_path, capsys):
    out = tmp_path / "sheet.csv"
    assert main(["sheet", "--rubric", str(base), "--ids", "chat-001", "--out", str(out)]) == 0
    fill(out, {"chat-001": COMPLETE})
    filled = out.read_bytes()
    assert main(["sheet", "--rubric", str(base), "--ids", "chat-001", "--out", str(out)]) == 2
    assert out.read_bytes() == filled
    assert "already exists" in capsys.readouterr().err
    forced = ["sheet", "--rubric", str(base), "--ids", "chat-001", "--out", str(out), "--force"]
    assert main(forced) == 0 and out.read_bytes() != filled


def test_check_command_passes_a_complete_sheet_and_lists_problems_otherwise(base, tmp_path, capsys):
    out = tmp_path / "sheet.csv"
    main(["sheet", "--rubric", str(base), "--ids", "chat-001,chat-002", "--out", str(out)])
    fill(out, {"chat-001": COMPLETE})
    assert main(["check", "--rubric", str(base), "--sheet", str(out)]) == 1
    printed = capsys.readouterr().out
    assert "1 of 2 records complete" in printed and "chat-002: not filled in" in printed
    assert "chat-002 greeting" not in printed  # one line for an untouched row, not six
    fill(out, {"chat-002": COMPLETE})
    assert main(["check", "--rubric", str(base), "--sheet", str(out)]) == 0
    assert "2 of 2 records complete" in capsys.readouterr().out
