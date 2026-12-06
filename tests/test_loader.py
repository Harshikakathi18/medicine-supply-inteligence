"""Tests for CSV upload validation, defaults, error messages, and engine compatibility."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from data.generator import DEFAULT_REFERENCE_DATE, generate_all_data
from data.loader import (
    MAX_UPLOAD_BYTES,
    compute_datasets_hash,
    load_uploaded_csvs,
    validate_datasets,
)
from engine.expiry import flag_expiring_batches
from engine.forecasting import forecast_demand, predict_stockouts
from engine.procurement import generate_procurement_recommendations
from engine.transfers import propose_transfers_with_gaps


def _valid_minimal_datasets() -> dict[str, pd.DataFrame]:
    """Return a clean minimal 2-facility, 1-medicine dataset."""
    facilities = pd.DataFrame(
        [
            ("F1", "Facility One", "Primary Clinic", "North", 28.7, 77.1),
            ("F2", "Facility Two", "Regional Hub", "North", 28.5, 77.3),
        ],
        columns=["facility_id", "facility_name", "facility_type", "region", "latitude", "longitude"],
    )
    medicines = pd.DataFrame(
        [("M1", "Amoxicillin 500mg", "Antibiotic", "no", 4.5, "Critical", 7, 50)],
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
    )
    inventory = pd.DataFrame(
        [
            ("B1", "F1", "M1", 5, "2026-11-01", "2027-02-01"),
            ("B2", "F2", "M1", 100, "2026-11-01", "2026-12-26"),
        ],
        columns=[
            "batch_id",
            "facility_id",
            "medicine_id",
            "quantity_on_hand",
            "received_date",
            "expiry_date",
        ],
    )
    dates = pd.date_range("2026-11-20", periods=16, freq="D")
    cons_rows = [
        {"date": d.strftime("%Y-%m-%d"), "facility_id": fid, "medicine_id": "M1", "units_dispensed": 2}
        for fid in ("F1", "F2")
        for d in dates
    ]
    consumption = pd.DataFrame(cons_rows)
    return {
        "facilities": facilities,
        "medicines": medicines,
        "inventory_batches": inventory,
        "daily_consumption": consumption,
    }


def test_valid_upload_fills_optional_defaults_and_runs_all_engines() -> None:
    """Minimal CSVs without optional columns validate cleanly and run through all engines."""
    raw = _valid_minimal_datasets()
    cleaned, errors, warnings = validate_datasets(raw)

    assert errors == []
    # pending_orders omitted -> warning emitted and empty table created.
    assert any("pending_orders.csv" in w for w in warnings)
    assert cleaned["pending_orders"].empty
    assert list(cleaned["pending_orders"].columns) == [
        "order_id",
        "facility_id",
        "medicine_id",
        "quantity_ordered",
        "expected_arrival_date",
        "status",
    ]
    assert int(cleaned["facilities"]["storage_capacity_units"].iloc[0]) == 10000
    assert str(cleaned["medicines"]["unit"].iloc[0]) == "units"
    assert int(cleaned["medicines"]["shelf_life_days"].iloc[0]) == 365
    assert bool(cleaned["medicines"]["cold_chain_required"].iloc[0]) is False
    assert str(cleaned["inventory_batches"]["lot_number"].iloc[0]) == "LOT-B1"

    ref = pd.Timestamp("2026-12-06")
    forecasts = forecast_demand(cleaned["daily_consumption"], reference_date=ref, horizon_days=20)
    stockouts = predict_stockouts(
        forecasts, cleaned["inventory_batches"], cleaned["medicines"], cleaned["facilities"], ref
    )
    expiry = flag_expiring_batches(
        cleaned["inventory_batches"], forecasts, cleaned["medicines"], cleaned["facilities"], ref
    )
    transfers, gaps = propose_transfers_with_gaps(
        stockouts, expiry, cleaned["facilities"], cleaned["medicines"], ref
    )
    procurement = generate_procurement_recommendations(
        stockouts, cleaned["medicines"], cleaned["pending_orders"], transfers, ref, unmet_gaps_df=gaps
    )
    assert not stockouts.empty
    assert not expiry.empty
    assert not procurement.empty


def test_sample_csvs_round_trip_with_zero_errors(tmp_path: Path) -> None:
    """Save generated sample CSVs to disk, reload them, and validate with zero errors."""
    generate_all_data(output_dir=tmp_path, seed=42)
    reloaded = {
        name: pd.read_csv(tmp_path / f"{name}.csv")
        for name in (
            "facilities",
            "medicines",
            "inventory_batches",
            "daily_consumption",
            "pending_orders",
        )
    }
    cleaned, errors, warnings = validate_datasets(reloaded)
    assert errors == []
    assert warnings == []
    assert len(cleaned["facilities"]) == 8
    assert len(cleaned["medicines"]) == 16


def test_validation_errors_report_file_row_and_fix() -> None:
    """Cover missing column, bad date, negative qty, unknown facility, expiry<received, dup batch."""
    # 1. Missing required column
    missing_col = _valid_minimal_datasets()
    missing_col["facilities"] = missing_col["facilities"].drop(columns=["region"])
    _, errs, _ = validate_datasets(missing_col)
    assert any("facilities.csv" in e and "region" in e for e in errs)

    # 2. Bad date
    bad_date = _valid_minimal_datasets()
    bad_date["daily_consumption"].loc[0, "date"] = "not-a-date"
    _, errs, _ = validate_datasets(bad_date)
    assert any("daily_consumption.csv row 1" in e and "YYYY-MM-DD" in e for e in errs)

    # 3. Negative quantity
    neg_qty = _valid_minimal_datasets()
    neg_qty["inventory_batches"].loc[1, "quantity_on_hand"] = -10
    _, errs, _ = validate_datasets(neg_qty)
    assert any("inventory_batches.csv row 2" in e and "negative" in e for e in errs)

    # 4. Unknown facility_id
    unk_fac = _valid_minimal_datasets()
    unk_fac["inventory_batches"].loc[0, "facility_id"] = "F-UNKNOWN"
    _, errs, _ = validate_datasets(unk_fac)
    assert any("inventory_batches.csv row 1" in e and "F-UNKNOWN" in e for e in errs)

    # 5. Expiry before received date
    exp_before = _valid_minimal_datasets()
    exp_before["inventory_batches"].loc[0, "expiry_date"] = "2026-10-01"
    _, errs, _ = validate_datasets(exp_before)
    assert any("inventory_batches.csv row 1" in e and "before received_date" in e for e in errs)

    # 6. Duplicate batch_id
    dup_batch = _valid_minimal_datasets()
    dup_batch["inventory_batches"].loc[1, "batch_id"] = "B1"
    _, errs, _ = validate_datasets(dup_batch)
    assert any("inventory_batches.csv row 2" in e and "duplicate batch_id" in e for e in errs)

    # 7. Invalid cold_chain_required & lat/lon bounds
    bad_geo = _valid_minimal_datasets()
    bad_geo["facilities"].loc[0, "latitude"] = 123.0
    bad_geo["medicines"].loc[0, "cold_chain_required"] = "maybe"
    _, errs, _ = validate_datasets(bad_geo)
    assert any("facilities.csv row 1" in e and "latitude" in e for e in errs)
    assert any("medicines.csv row 1" in e and "cold_chain_required" in e for e in errs)


def test_short_history_emits_warning_only_and_upload_size_cap() -> None:
    """Pairs with <14 days emit rolling-mean warning without blocking; >20MB upload is rejected."""
    short = _valid_minimal_datasets()
    short["daily_consumption"] = short["daily_consumption"].head(10)
    cleaned, errors, warnings = validate_datasets(short)
    assert errors == []
    assert not cleaned["daily_consumption"].empty
    assert any("rolling-mean fallback" in w for w in warnings)

    class FakeUpload(io.BytesIO):
        pass

    big_file = FakeUpload(b"a" * (MAX_UPLOAD_BYTES + 1))
    _, errs, _ = load_uploaded_csvs({"facilities": big_file})
    assert any("20 MB size limit" in e for e in errs)

    # Hash changes when dataset contents change.
    h1 = compute_datasets_hash(cleaned)
    modified = {k: v.copy() for k, v in cleaned.items()}
    modified["inventory_batches"].loc[0, "quantity_on_hand"] = 99
    assert compute_datasets_hash(modified) != h1
    assert DEFAULT_REFERENCE_DATE == pd.Timestamp("2026-12-06")
