"""Tests for FEFO batch expiry risk flagging and waste projection."""

from __future__ import annotations

from datetime import timedelta

import pandas as pd

from data.generator import DEFAULT_REFERENCE_DATE, generate_all_data
from engine.expiry import TIER_ACTIONS, flag_expiring_batches
from engine.forecasting import forecast_demand
from engine.formatting import format_inr


def _make_master_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    facilities = pd.DataFrame(
        [("FAC-T", "Test Facility", "District Hospital", "North", 28.5, 77.1, 5000)],
        columns=[
            "facility_id",
            "facility_name",
            "facility_type",
            "region",
            "latitude",
            "longitude",
            "storage_capacity_units",
        ],
    )
    medicines = pd.DataFrame(
        [("MED-T", "Test Medicine", "Antibiotic", False, "tablets", 25.0, "Critical", 7, 50, 365)],
        columns=[
            "medicine_id",
            "medicine_name",
            "category",
            "cold_chain_required",
            "unit",
            "unit_cost_inr",
            "criticality",
            "supplier_lead_time_days",
            "min_order_qty",
            "shelf_life_days",
        ],
    )
    return facilities, medicines


def test_format_inr_indian_digit_grouping() -> None:
    """Verify INR formatting uses Indian numbering system grouping and rupee symbol."""
    assert format_inr(338550) == "₹3,38,550"
    assert format_inr(1234567) == "₹12,34,567"
    assert format_inr(166.5) == "₹166.50"
    assert format_inr(850) == "₹850"
    assert format_inr(0) == "₹0"
    assert format_inr(-45000) == "-₹45,000"


def test_expiry_tier_boundaries_and_recommended_actions() -> None:
    """Verify exact day boundaries (<=0, 1-30 incl. 30, 31-60 incl. 60, 61-90, >90) and actions."""
    ref = pd.Timestamp("2026-12-06")
    facilities, medicines = _make_master_tables()

    # Create one batch at each boundary: -2, 0, 1, 30, 31, 60, 61, 90, 91 days.
    day_offsets = [
        ("B-EXP-NEG", -2, "Expired"),
        ("B-EXP-ZERO", 0, "Expired"),
        ("B-CRIT-1", 1, "Critical"),
        ("B-CRIT-30", 30, "Critical"),
        ("B-WARN-31", 31, "Warning"),
        ("B-WARN-60", 60, "Warning"),
        ("B-WATCH-61", 61, "Watch"),
        ("B-WATCH-90", 90, "Watch"),
        ("B-HLTH-91", 91, "Healthy"),
    ]
    inventory = pd.DataFrame(
        [
            (
                bid,
                "FAC-T",
                "MED-T",
                f"LOT-{idx}",
                20,
                "2026-01-01",
                (ref + timedelta(days=offset)).strftime("%Y-%m-%d"),
            )
            for idx, (bid, offset, _) in enumerate(day_offsets)
        ],
        columns=[
            "batch_id",
            "facility_id",
            "medicine_id",
            "lot_number",
            "quantity_on_hand",
            "received_date",
            "expiry_date",
        ],
    )
    forecasts = pd.DataFrame(
        [
            {
                "facility_id": "FAC-T",
                "medicine_id": "MED-T",
                "forecast_date": ref.strftime("%Y-%m-%d"),
                "predicted_daily_demand": 1.0,
                "demand_std": 0.0,
                "model_used": "rolling_mean",
            }
        ]
    )

    flagged = flag_expiring_batches(inventory, forecasts, medicines, facilities, reference_date=ref)
    by_id = flagged.set_index("batch_id")

    for bid, offset, expected_tier in day_offsets:
        row = by_id.loc[bid]
        assert row["days_to_expiry"] == offset
        assert row["expiry_tier"] == expected_tier
        assert row["recommended_action"] == TIER_ACTIONS[expected_tier]
        assert isinstance(row["reason"], str) and len(row["reason"].strip()) > 0

    # Expired batches report written_off_value_inr (20 * ₹25 = ₹500) and value_at_risk_inr = 0.
    assert by_id.loc["B-EXP-NEG", "projected_usage_before_expiry"] == 0.0
    assert by_id.loc["B-EXP-NEG", "projected_waste_units"] == 20.0
    assert by_id.loc["B-EXP-NEG", "value_at_risk_inr"] == 0.0
    assert by_id.loc["B-EXP-NEG", "written_off_value_inr"] == 500.0
    assert by_id.loc["B-EXP-ZERO", "projected_waste_units"] == 20.0
    assert by_id.loc["B-EXP-ZERO", "value_at_risk_inr"] == 0.0
    assert by_id.loc["B-EXP-ZERO", "written_off_value_inr"] == 500.0
    # Within-shelf-life Critical batch with waste reports value_at_risk_inr > 0 and written_off = 0.
    assert by_id.loc["B-CRIT-1", "value_at_risk_inr"] > 0.0
    assert by_id.loc["B-CRIT-1", "written_off_value_inr"] == 0.0
    assert "₹" in by_id.loc["B-EXP-NEG", "reason"]


def test_fefo_demand_allocation_across_multiple_batches() -> None:
    """FEFO allocates demand to soonest-expiring batch first without double-counting days."""
    ref = pd.Timestamp("2026-12-06")
    facilities, medicines = _make_master_tables()

    # Batch 1: 45 units expiring in 20 days -> at 1/day, 20 used, 25 wasted, cursor=20.
    # Batch 2: 30 units expiring in 48 days -> window 28 days (20->48), 28 used, 2 wasted, cursor=48.
    # Batch 3: 25 units expiring in 180 days -> window 132 days, all 25 used, 0 wasted.
    inventory = pd.DataFrame(
        [
            ("B-1", "FAC-T", "MED-T", "L1", 45, "2026-06-01", (ref + timedelta(days=20)).strftime("%Y-%m-%d")),
            ("B-2", "FAC-T", "MED-T", "L2", 30, "2026-08-01", (ref + timedelta(days=48)).strftime("%Y-%m-%d")),
            ("B-3", "FAC-T", "MED-T", "L3", 25, "2026-10-01", (ref + timedelta(days=180)).strftime("%Y-%m-%d")),
        ],
        columns=["batch_id", "facility_id", "medicine_id", "lot_number", "quantity_on_hand", "received_date", "expiry_date"],
    )
    forecasts = pd.DataFrame(
        [
            {
                "facility_id": "FAC-T",
                "medicine_id": "MED-T",
                "forecast_date": ref.strftime("%Y-%m-%d"),
                "predicted_daily_demand": 1.0,
                "demand_std": 0.0,
                "model_used": "rolling_mean",
            }
        ]
    )

    flagged = flag_expiring_batches(inventory, forecasts, medicines, facilities, reference_date=ref)
    by_id = flagged.set_index("batch_id")

    assert by_id.loc["B-1", "projected_usage_before_expiry"] == 20.0
    assert by_id.loc["B-1", "projected_waste_units"] == 25.0
    assert by_id.loc["B-2", "projected_usage_before_expiry"] == 28.0
    assert by_id.loc["B-2", "projected_waste_units"] == 2.0
    assert by_id.loc["B-3", "projected_usage_before_expiry"] == 25.0
    assert by_id.loc["B-3", "projected_waste_units"] == 0.0


def test_demo_fac_b_medicine_x_soonest_batch_has_projected_waste() -> None:
    """Confirm FAC-B's soonest-expiring Medicine X batch (BAT-DEMO-BX1) has projected waste > 0."""
    datasets = generate_all_data(output_dir=None, seed=42)
    ref = DEFAULT_REFERENCE_DATE
    forecasts = forecast_demand(datasets["daily_consumption"], reference_date=ref, horizon_days=30)

    inv_orig = datasets["inventory_batches"].copy()
    flagged = flag_expiring_batches(
        inventory_df=datasets["inventory_batches"],
        forecasts_df=forecasts,
        medicines_df=datasets["medicines"],
        facilities_df=datasets["facilities"],
        reference_date=ref,
    )

    # Pure function check: inputs not mutated.
    pd.testing.assert_frame_equal(datasets["inventory_batches"], inv_orig)

    bx1 = flagged[flagged["batch_id"] == "BAT-DEMO-BX1"].iloc[0]
    assert bx1["facility_id"] == "FAC-B"
    assert bx1["medicine_id"] == "MED-01"
    assert bx1["expiry_tier"] == "Critical"
    assert bx1["projected_waste_units"] > 0
    assert bx1["value_at_risk_inr"] > 0
    assert bx1["written_off_value_inr"] == 0.0
    assert "₹" in bx1["reason"]
    assert (flagged["projected_waste_units"] >= 0).all()
    assert (flagged["projected_waste_units"] <= flagged["quantity_on_hand"]).all()
    assert flagged["reason"].astype(str).str.strip().ne("").all()
