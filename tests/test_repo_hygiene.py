"""Guards for rules that are easy to break by accident: no hardcoded model or key."""

import re
import shutil
import subprocess

import pytest

from tests.conftest import REPO_ROOT

SOURCE_FILES = sorted(
    [
        *REPO_ROOT.glob("judge/**/*.py"),
        *REPO_ROOT.glob("evals/**/*.py"),
        *REPO_ROOT.glob("prompts/*.md"),
        *REPO_ROOT.glob(".github/workflows/*.yml"),
    ]
)
WORKFLOWS = REPO_ROOT / ".github" / "workflows"


def test_source_files_were_found():
    assert len(SOURCE_FILES) > 10


@pytest.mark.parametrize("path", SOURCE_FILES, ids=lambda path: path.name)
def test_no_hardcoded_model_or_api_key(path):
    text = path.read_text(encoding="utf-8")
    # The model comes from EVAL_MODEL. (eval.toml lists model names only as price keys.)
    assert not re.search(r"claude-[a-z]+-\d", text), "hardcoded model id"
    assert not re.search(r"sk-ant-[A-Za-z0-9_-]{8,}", text), "hardcoded API key"


@pytest.mark.parametrize("name", ["ci.yml", "eval.yml"])
def test_actions_are_pinned_to_a_commit_sha(name):
    # A tag such as @v6 can be moved to new code; a full commit SHA cannot.
    text = (WORKFLOWS / name).read_text(encoding="utf-8")
    references = re.findall(r"uses:\s*(\S+)", text)
    assert references
    for reference in references:
        assert re.fullmatch(r"[\w.-]+/[\w./-]+@[0-9a-f]{40}", reference), reference


def test_ci_workflow_lints_and_tests_pull_requests_without_secrets():
    text = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
    assert "pull_request:" in text
    for command in ("ruff check", "ruff format --check", "pytest"):
        assert command in text
    assert "secrets." not in text


def test_full_eval_is_manual_only_and_uses_the_repo_secret():
    text = (WORKFLOWS / "eval.yml").read_text(encoding="utf-8")
    trigger = text.split("permissions:")[0]
    assert "workflow_dispatch:" in trigger
    for automatic in ("pull_request", "push:", "schedule:"):
        assert automatic not in trigger
    assert "ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}" in text
    assert "EVAL_MODEL: ${{ inputs.model }}" in text
    # Inputs must not be interpolated into the script body.
    script = text.split("run: |", 1)[1].split("- name:", 1)[0]
    assert "${{" not in script


def test_private_material_is_ignored_and_never_tracked():
    assert "private/" in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    if shutil.which("git") is None or not (REPO_ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    tracked = subprocess.run(
        ["git", "ls-files", "private"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout
    assert tracked.strip() == "", "files under private/ must never be committed"
