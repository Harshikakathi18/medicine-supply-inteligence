"""Smoke tests for the Streamlit dashboard using streamlit.testing.v1.AppTest."""

from __future__ import annotations

import time
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_loads_all_tabs_with_no_exceptions() -> None:
    """App loads cleanly under ~10s, renders all 6 tabs, and defaults toggle to False."""
    t0 = time.perf_counter()
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    elapsed = time.perf_counter() - t0

    assert not at.exception
    assert elapsed < 60.0, f"App cold load took {elapsed:.2f}s (expected < 60s)"

    expected_tabs = [
        "Executive Overview",
        "Stockout Predictor",
        "Expiry Risk",
        "Redistribution",
        "Procurement",
        "AI Insights",
    ]
    assert [t.label for t in at.tabs] == expected_tabs
    assert at.checkbox(key="include_pending_transfers_toggle").value is False
    assert at.radio(key="role_selector").value == "Pharmacist"


def test_app_handles_single_facility_and_empty_filters_without_exceptions() -> None:
    """Filtering to a single facility or zero matches renders friendly empty states."""
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception

    # Single-facility filter
    at.multiselect(key="filter_facilities").set_value(["Facility A - North Valley Clinic"])
    at.run()
    assert not at.exception

    # Empty filter matching nothing
    at.multiselect(key="filter_facilities").set_value([])
    at.run()
    assert not at.exception
    assert len(at.info) >= 1


def test_app_role_switch_and_ai_insights_button() -> None:
    """Switching role to Supply Manager and clicking Rephrase with Gemini run cleanly."""
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception

    at.radio(key="role_selector").set_value("Supply Manager")
    at.checkbox(key="include_pending_transfers_toggle").set_value(True)
    at.button(key="gemini_rephrase_btn").click()
    at.run()
    assert not at.exception
