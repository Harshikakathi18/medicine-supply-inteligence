"""Smoke tests for the Streamlit dashboard using streamlit.testing.v1.AppTest."""

from __future__ import annotations

import time
from datetime import date
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from data.loader import compute_datasets_hash, validate_datasets

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_loads_all_tabs_with_no_exceptions() -> None:
    """App loads cleanly under ~10s, renders all 6 tabs, and defaults toggle to False."""
    import app  # Warm up module imports (plotly, statsmodels, pandas) before timing.

    _ = app
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    t0 = time.perf_counter()
    at.run()
    elapsed = time.perf_counter() - t0

    assert not at.exception
    assert elapsed < 10.0, f"App load took {elapsed:.2f}s (expected < 10s)"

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


def test_app_with_uploaded_single_facility_ample_data_in_session_state() -> None:
    """Uploaded-style single-facility ample dataset runs cleanly with friendly empty states."""
    raw = {
        "facilities": pd.DataFrame(
            [("U-FAC-1", "Uploaded Clinic", "Primary Clinic", "West", 19.076, 72.877)],
            columns=["facility_id", "facility_name", "facility_type", "region", "latitude", "longitude"],
        ),
        "medicines": pd.DataFrame(
            [("U-MED-1", "Uploaded Med", "Antibiotic", False, 5.0, "High", 7, 50)],
            columns=[
                "medicine_id",
                "medicine_name",
                "category",
                "cold_chain_required",
                "unit_cost_inr",
                "criticality",
                "supplier_lead_time_days",
                "min_order_qty",
            ],
        ),
        "inventory_batches": pd.DataFrame(
            [("U-BAT-1", "U-FAC-1", "U-MED-1", 500, "2026-10-01", "2027-10-01")],
            columns=[
                "batch_id",
                "facility_id",
                "medicine_id",
                "quantity_on_hand",
                "received_date",
                "expiry_date",
            ],
        ),
        "daily_consumption": pd.DataFrame(
            [
                {
                    "date": d.strftime("%Y-%m-%d"),
                    "facility_id": "U-FAC-1",
                    "medicine_id": "U-MED-1",
                    "units_dispensed": 2,
                }
                for d in pd.date_range("2026-10-01", periods=20, freq="D")
            ]
        ),
    }
    cleaned, errors, _ = validate_datasets(raw)
    assert errors == []

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.session_state["active_datasets"] = cleaned
    at.session_state["data_source"] = "Uploaded data"
    at.session_state["upload_errors"] = []
    at.session_state["upload_warnings"] = []
    at.session_state["ref_date_input"] = date(2026, 10, 21)
    at.session_state["last_uploaded_hash"] = compute_datasets_hash(cleaned)
    at.run()

    assert not at.exception
    assert any(
        "built-in sample data" in msg.value
        for msg in at.info
    )
    assert any(
        "No feasible transfer proposals" in msg.value or "No procurement recommendations" in msg.value
        for msg in at.info
    )
