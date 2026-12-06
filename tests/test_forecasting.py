"""Tests for demand forecasting and stockout prediction engine."""

from __future__ import annotations

import time
import warnings
from datetime import timedelta
from pathlib import Path

import pandas as pd

from data.generator import DEFAULT_REFERENCE_DATE, generate_all_data
from engine.forecasting import forecast_demand, predict_stockouts


def test_demo_fac_a_medicine_x_critical_4_day_stockout() -> None:
    """FAC-A's Medicine X (MED-01) must be Critical with ~4 days until stockout."""
    datasets = generate_all_data(output_dir=None, seed=42)
    ref = DEFAULT_REFERENCE_DATE

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        forecasts = forecast_demand(datasets["daily_consumption"], reference_date=ref, horizon_days=30)
        stockouts = predict_stockouts(
            forecasts_df=forecasts,
            inventory_df=datasets["inventory_batches"],
            medicines_df=datasets["medicines"],
            facilities_df=datasets["facilities"],
            reference_date=ref,
        )

    assert len(caught) == 0, f"Unexpected warnings emitted: {[str(w.message) for w in caught]}"

    row = stockouts[
        (stockouts["facility_id"] == "FAC-A") & (stockouts["medicine_id"] == "MED-01")
    ].iloc[0]

    assert row["usable_stock"] == 5
    assert row["risk_level"] == "Critical"
    assert 3.0 <= float(row["days_until_stockout"]) <= 5.0
    assert pd.notna(row["predicted_stockout_date"])
    assert isinstance(row["reason"], str) and len(row["reason"].strip()) > 0


def test_expired_batches_excluded_from_usable_stock() -> None:
    """Batches expiring on or before reference_date must be excluded from usable stock."""
    ref = pd.Timestamp("2026-12-06")
    facilities = pd.DataFrame(
        [("FAC-T", "Test Clinic", "Primary Clinic", "North", 28.5, 77.1, 1000)],
        columns=["facility_id", "facility_name", "facility_type", "region", "latitude", "longitude", "storage_capacity_units"],
    )
    medicines = pd.DataFrame(
        [("MED-T", "Test Med", "Antibiotic", False, "tablets", 10.0, "Critical", 7, 50, 365)],
        columns=["medicine_id", "medicine_name", "category", "cold_chain_required", "unit", "unit_cost_inr", "criticality", "supplier_lead_time_days", "min_order_qty", "shelf_life_days"],
    )
    inventory = pd.DataFrame(
        [
            ("B-EXP1", "FAC-T", "MED-T", "L1", 50, "2026-01-01", "2026-12-01"),
            ("B-EXP2", "FAC-T", "MED-T", "L2", 30, "2026-01-01", "2026-12-06"),
            ("B-OK", "FAC-T", "MED-T", "L3", 10, "2026-10-01", "2027-03-01"),
        ],
        columns=["batch_id", "facility_id", "medicine_id", "lot_number", "quantity_on_hand", "received_date", "expiry_date"],
    )
    consumption = pd.DataFrame(
        [
            {"date": (ref - timedelta(days=d)).strftime("%Y-%m-%d"), "facility_id": "FAC-T", "medicine_id": "MED-T", "units_dispensed": 2}
            for d in range(1, 20)
        ]
    )

    forecasts = forecast_demand(consumption, reference_date=ref, horizon_days=15)
    stockouts = predict_stockouts(forecasts, inventory, medicines, facilities, reference_date=ref)

    row = stockouts.iloc[0]
    assert row["usable_stock"] == 10
    assert row["days_until_stockout"] == 5.0
    assert row["risk_level"] == "Critical"
    assert "expired" in row["reason"].lower()


def test_rolling_mean_fallback_on_short_and_flat_series() -> None:
    """Short (<14 days) and flat (zero-variance) series use rolling_mean with no warnings."""
    ref = pd.Timestamp("2026-12-06")
    short_rows = [
        {"date": (ref - timedelta(days=d)).strftime("%Y-%m-%d"), "facility_id": "FAC-1", "medicine_id": "MED-SHORT", "units_dispensed": 4}
        for d in range(1, 8)
    ]
    flat_rows = [
        {"date": (ref - timedelta(days=d)).strftime("%Y-%m-%d"), "facility_id": "FAC-1", "medicine_id": "MED-FLAT", "units_dispensed": 3}
        for d in range(1, 45)
    ]
    consumption = pd.DataFrame(short_rows + flat_rows)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        forecasts = forecast_demand(consumption, reference_date=ref, horizon_days=10)

    assert len(caught) == 0, f"Unexpected warnings emitted: {[str(w.message) for w in caught]}"

    short_f = forecasts[forecasts["medicine_id"] == "MED-SHORT"]
    flat_f = forecasts[forecasts["medicine_id"] == "MED-FLAT"]

    assert (short_f["model_used"] == "rolling_mean").all()
    assert (flat_f["model_used"] == "rolling_mean").all()
    assert short_f["predicted_daily_demand"].iloc[0] == 4.0
    assert flat_f["predicted_daily_demand"].iloc[0] == 3.0


def test_mid_horizon_batch_expiry_accelerates_stockout() -> None:
    """Stock expiring mid-horizon cannot cover demand after its expiry date."""
    ref = pd.Timestamp("2026-12-06")
    facilities = pd.DataFrame(
        [("FAC-T", "Test Clinic", "Primary Clinic", "North", 28.5, 77.1, 1000)],
        columns=["facility_id", "facility_name", "facility_type", "region", "latitude", "longitude", "storage_capacity_units"],
    )
    medicines = pd.DataFrame(
        [("MED-T", "Test Med", "Antibiotic", False, "tablets", 10.0, "Critical", 7, 50, 365)],
        columns=["medicine_id", "medicine_name", "category", "cold_chain_required", "unit", "unit_cost_inr", "criticality", "supplier_lead_time_days", "min_order_qty", "shelf_life_days"],
    )
    # 100 units, but they expire in 3 days; demand is 2/day -> runs out on day 3.
    inventory = pd.DataFrame(
        [("B-SOON", "FAC-T", "MED-T", "L1", 100, "2026-01-01", "2026-12-09")],
        columns=["batch_id", "facility_id", "medicine_id", "lot_number", "quantity_on_hand", "received_date", "expiry_date"],
    )
    consumption = pd.DataFrame(
        [
            {"date": (ref - timedelta(days=d)).strftime("%Y-%m-%d"), "facility_id": "FAC-T", "medicine_id": "MED-T", "units_dispensed": 2}
            for d in range(1, 20)
        ]
    )

    forecasts = forecast_demand(consumption, reference_date=ref, horizon_days=15)
    stockouts = predict_stockouts(forecasts, inventory, medicines, facilities, reference_date=ref)

    row = stockouts.iloc[0]
    assert row["usable_stock"] == 100
    assert row["days_until_stockout"] == 3.0
    assert row["risk_level"] == "Critical"


def test_all_stockout_rows_have_reasons_and_inputs_unmutated() -> None:
    """Ensure pure functions do not mutate inputs and every row has a plain-English reason."""
    datasets = generate_all_data(output_dir=None, seed=42)
    cons_orig = datasets["daily_consumption"].copy()
    inv_orig = datasets["inventory_batches"].copy()

    forecasts = forecast_demand(datasets["daily_consumption"], reference_date=DEFAULT_REFERENCE_DATE, horizon_days=30)
    stockouts = predict_stockouts(
        forecasts_df=forecasts,
        inventory_df=datasets["inventory_batches"],
        medicines_df=datasets["medicines"],
        facilities_df=datasets["facilities"],
        reference_date=DEFAULT_REFERENCE_DATE,
    )

    pd.testing.assert_frame_equal(datasets["daily_consumption"], cons_orig)
    pd.testing.assert_frame_equal(datasets["inventory_batches"], inv_orig)
    assert len(stockouts) == 128
    assert stockouts["reason"].astype(str).str.strip().ne("").all()


def test_forecast_cold_start_under_5_seconds_and_cache_hit(tmp_path: Path) -> None:
    """Uncached forecast_demand completes in <5s and hash-keyed CSV cache returns identical output."""
    datasets = generate_all_data(output_dir=None, seed=42)
    cache_file = tmp_path / "forecasts_cache.csv"

    t0 = time.perf_counter()
    uncached = forecast_demand(
        datasets["daily_consumption"],
        reference_date=DEFAULT_REFERENCE_DATE,
        horizon_days=30,
        cache_path=cache_file,
    )
    cold_elapsed = time.perf_counter() - t0
    assert cold_elapsed < 5.0, f"Uncached forecast took {cold_elapsed:.2f}s (expected < 5s)"
    assert cache_file.exists()

    t1 = time.perf_counter()
    cached = forecast_demand(
        datasets["daily_consumption"],
        reference_date=DEFAULT_REFERENCE_DATE,
        horizon_days=30,
        cache_path=cache_file,
    )
    cached_elapsed = time.perf_counter() - t1
    assert cached_elapsed < 0.5, f"Cached forecast took {cached_elapsed:.2f}s (expected < 0.5s)"
    pd.testing.assert_frame_equal(uncached, cached)
