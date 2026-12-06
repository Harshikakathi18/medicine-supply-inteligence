import pytest


@pytest.fixture(autouse=True)
def _no_real_gemini_key(monkeypatch):
    """Tests must never use a real Gemini key or the network."""
    monkeypatch.setenv("GEMINI_API_KEY", "")
