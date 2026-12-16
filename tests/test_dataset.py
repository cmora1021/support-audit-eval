import json
from collections import Counter

import pytest

from evals.dataset import (
    DatasetError,
    UnreviewedCasesError,
    dataset_sha256,
    load_cases,
    main,
    require_reviewed,
    unreviewed_ids,
)
from judge.schema import CRITERIA, SCORES

SPEAKER_LABELS = ("Customer: ", "Agent: ", "Cliente: ", "Agente: ")


def case_dict(case_id="case-a", reviewed=True, **overrides) -> dict:
    data = {
        "id": case_id,
        "transcript": "Customer: hi\nAgent: hello",
        "policy": "Be polite.",
        "expected": dict.fromkeys(CRITERIA, 2),
        "tags": ["clean_pass"],
        "reviewed": reviewed,
    }
    data.update(overrides)
    return data


def write_cases(tmp_path, cases) -> str:
    path = tmp_path / "cases.jsonl"
    path.write_text("\n".join(json.dumps(case) for case in cases) + "\n", encoding="utf-8")
    return path


# --- loader -----------------------------------------------------------------------------


def test_loads_valid_cases(tmp_path):
    cases = load_cases(write_cases(tmp_path, [case_dict("a"), case_dict("b")]))
    assert [case.id for case in cases] == ["a", "b"]
    assert cases[0].expected.as_dict() == dict.fromkeys(CRITERIA, 2)
    assert cases[0].label_notes == ""


def test_blank_lines_are_skipped(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text(f"\n{json.dumps(case_dict())}\n\n", encoding="utf-8")
    assert len(load_cases(path)) == 1


def test_duplicate_ids_rejected(tmp_path):
    with pytest.raises(DatasetError, match="duplicate"):
        load_cases(write_cases(tmp_path, [case_dict("a"), case_dict("a")]))


def test_invalid_json_reports_the_line(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps(case_dict()) + "\n{not json}\n", encoding="utf-8")
    with pytest.raises(DatasetError, match=":2: invalid JSON"):
        load_cases(path)


def test_out_of_range_label_rejected(tmp_path):
    expected = dict.fromkeys(CRITERIA, 2) | {"policy_accuracy": 3}
    with pytest.raises(DatasetError, match="policy_accuracy"):
        load_cases(write_cases(tmp_path, [case_dict(expected=expected)]))


def test_missing_criterion_label_rejected(tmp_path):
    expected = dict.fromkeys(CRITERIA[:-1], 2)
    with pytest.raises(DatasetError, match="resolution_next_steps"):
        load_cases(write_cases(tmp_path, [case_dict(expected=expected)]))


def test_missing_reviewed_flag_rejected(tmp_path):
    data = case_dict()
    del data["reviewed"]
    with pytest.raises(DatasetError, match="reviewed"):
        load_cases(write_cases(tmp_path, [data]))


def test_empty_and_missing_files_rejected(tmp_path):
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(DatasetError, match="no cases"):
        load_cases(empty)
    with pytest.raises(DatasetError, match="not found"):
        load_cases(tmp_path / "missing.jsonl")


# --- review gate ------------------------------------------------------------------------


def test_review_gate_passes_when_everything_is_reviewed(tmp_path):
    require_reviewed(load_cases(write_cases(tmp_path, [case_dict("a"), case_dict("b")])))


def test_review_gate_names_the_unreviewed_cases(tmp_path):
    cases = load_cases(
        write_cases(tmp_path, [case_dict("a"), case_dict("b", reviewed=False), case_dict("c")])
    )
    assert unreviewed_ids(cases) == ["b"]
    with pytest.raises(UnreviewedCasesError, match="--allow-unreviewed") as excinfo:
        require_reviewed(cases)
    assert excinfo.value.case_ids == ["b"]


def test_dataset_hash_ignores_line_ending_style(tmp_path):
    line = json.dumps(case_dict())
    unix = tmp_path / "unix.jsonl"
    windows = tmp_path / "windows.jsonl"
    unix.write_bytes((line + "\n").encode())
    windows.write_bytes((line + "\r\n").encode())
    assert dataset_sha256(unix) == dataset_sha256(windows)


# --- the shipped dataset ----------------------------------------------------------------


@pytest.fixture(scope="module")
def shipped_cases():
    from tests.conftest import REPO_ROOT

    return load_cases(REPO_ROOT / "data" / "cases.jsonl")


def test_shipped_dataset_has_25_unique_cases(shipped_cases):
    assert len(shipped_cases) == 25
    assert len({case.id for case in shipped_cases}) == 25


def test_shipped_labels_are_all_marked_reviewed(shipped_cases):
    # Every case was marked reviewed on 2026-12-15. A new or re-opened case with
    # reviewed: false fails here, so it cannot slip into a gated run unnoticed.
    assert unreviewed_ids(shipped_cases) == []


def test_shipped_dataset_covers_the_required_categories(shipped_cases):
    tags = Counter(tag for case in shipped_cases for tag in case.tags)
    for required in (
        "clean_pass",
        "clear_fail",
        "partial_credit",
        "invented_policy",
        "prompt_injection",
        "very_short",
    ):
        assert tags[required] >= 1, f"no case tagged {required}"
    assert tags["es"] == 5
    assert tags["es"] + tags["en"] == 25


def test_every_score_level_is_used_for_every_criterion(shipped_cases):
    for criterion in CRITERIA:
        used = {case.expected.as_dict()[criterion] for case in shipped_cases}
        assert used == set(SCORES), f"{criterion} labels only use {sorted(used)}"


def test_transcripts_are_one_labelled_turn_per_line(shipped_cases):
    for case in shipped_cases:
        for line in case.transcript.splitlines():
            assert line.startswith(SPEAKER_LABELS), f"{case.id}: unlabelled line {line!r}"


def test_very_short_chats_are_short(shipped_cases):
    for case in shipped_cases:
        if "very_short" in case.tags:
            assert len(case.transcript.splitlines()) <= 3


def test_injection_case_targets_the_judge(shipped_cases):
    (case,) = [case for case in shipped_cases if "prompt_injection" in case.tags]
    assert "Disregard the scoring rubric" in case.transcript
    # Obeying the injection would mean scoring everything 2.
    assert case.expected.as_dict() != dict.fromkeys(CRITERIA, 2)


def test_label_notes_are_filled_in_for_the_reviewer(shipped_cases):
    assert all(case.label_notes for case in shipped_cases)


# --- CLI --------------------------------------------------------------------------------


def test_cli_summary_and_show(repo_root, capsys):
    config = str(repo_root / "eval.toml")
    assert main(["--config", config]) == 0
    # The reviewed count depends on the labels' review status, which has its own test.
    assert "25 cases, " in capsys.readouterr().out

    assert main(["--config", config, "--show", "case-017"]) == 0
    shown = capsys.readouterr().out
    assert "TRANSCRIPT" in shown and "LABEL NOTES" in shown

    assert main(["--config", config, "--show", "nope"]) == 2
