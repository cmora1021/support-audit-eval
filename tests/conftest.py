"""Shared test setup: no network, no real credentials, no real model name."""

import socket
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _isolated_environment(monkeypatch):
    """Tests must never reach the API.

    Name resolution is blocked, so any attempt to open an outside connection fails
    loudly, and the env vars the runner reads are cleared so a developer's real key or
    model can't leak into a test.
    """

    def _blocked(*args, **kwargs):
        raise RuntimeError("network access is disabled in tests")

    monkeypatch.setattr(socket, "getaddrinfo", _blocked)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("EVAL_MODEL", raising=False)


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT
