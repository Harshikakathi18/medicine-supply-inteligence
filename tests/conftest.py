"""Shared pytest configuration and fixtures."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _clear_gemini_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep GEMINI_API_KEY empty in tests so python-dotenv never loads a live key."""
    monkeypatch.setenv("GEMINI_API_KEY", "")
