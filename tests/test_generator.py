"""Tests for simulated data generation and the DEMO SCENARIO."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pandas as pd

from data.generator import DEFAULT_REFERENCE_DATE, generate_all_data


def test_generated_shapes_and_schemas(tmp_path: Path) -> None:
    """Verify 8 facilities in 3 regions, 16 medicines with cold-chain, and CSV output."""
    datasets = generate_all_data(output_dir=tmp_path, seed=42)

    facilities = datasets["facilities"]
    medicines = datasets["medicines"]
    inventory = datasets["inventory_batches"]
    consumption = datasets["daily_consumption"]
    pending = datasets["pending_orders"]

    assert len(facilities) == 8
    assert facilities["region"].nunique() == 3
    assert len(medicines) == 16
    assert "unit_cost_inr" in medicines.columns
    assert "unit_cost" not in medicines.columns
    assert int(medicines["cold_chain_required"].sum()) >= 3

    # Verify realistic Indian pricing spread (tablets a few INR; insulin/vaccines hundreds-thousands)
    assert medicines["unit_cost_inr"].min() >= 1.0
    assert medicines["unit_cost_inr"].max() >= 1000.0

    # Verify no more than ~5% of generated batches are already expired
    expired_count = (pd.to_datetime(inventory["expiry_date"]) <= DEFAULT_REFERENCE_DATE).sum()
    assert expired_count / len(inventory) <= 0.05

    assert (inventory["quantity_on_hand"] >= 0).all()
    assert (consumption["units_dispensed"] >= 0).all()
    assert len(consumption) == 8 * 16 * 90
    assert set(pending.columns) == {
        "order_id",
        "facility_id",
        "medicine_id",
        "quantity_ordered",
        "expected_arrival_date",
        "status",
    }

    for name in datasets:
        assert (tmp_path / f"{name}.csv").exists()


def test_deterministic_seed_reproducibility() -> None:
    """Verify repeated calls with the same seed produce identical DataFrames."""
    first = generate_all_data(output_dir=None, seed=42)
    second = generate_all_data(output_dir=None, seed=42)

    for key in first:
        pd.testing.assert_frame_equal(first[key], second[key])


def test_demo_scenario_xyz_stock_and_expiry() -> None:
    """Verify exact DEMO SCENARIO stock (X=5/100/20, Y=80/10/15, Z=20/15/120) and expiry."""
    datasets = generate_all_data(output_dir=None, seed=42)
    inventory = datasets["inventory_batches"]
    consumption = datasets["daily_consumption"]

    totals = (
        inventory.groupby(["medicine_id", "facility_id"])["quantity_on_hand"]
        .sum()
        .to_dict()
    )

    # Medicine X (MED-01): 5 / 100 / 20 across A / B / C
    assert totals[("MED-01", "FAC-A")] == 5
    assert totals[("MED-01", "FAC-B")] == 100
    assert totals[("MED-01", "FAC-C")] == 20

    # Medicine Y (MED-02): 80 / 10 / 15 across A / B / C
    assert totals[("MED-02", "FAC-A")] == 80
    assert totals[("MED-02", "FAC-B")] == 10
    assert totals[("MED-02", "FAC-C")] == 15

    # Medicine Z (MED-03): 20 / 15 / 120 across A / B / C
    assert totals[("MED-03", "FAC-A")] == 20
    assert totals[("MED-03", "FAC-B")] == 15
    assert totals[("MED-03", "FAC-C")] == 120

    # Facility A consumption of Medicine X is ~1.25 units/day -> ~4-day stockout
    fac_a_x_demand = consumption[
        (consumption["facility_id"] == "FAC-A") & (consumption["medicine_id"] == "MED-01")
    ]["units_dispensed"].mean()
    assert 1.2 <= fac_a_x_demand <= 1.3
    approx_days = totals[("MED-01", "FAC-A")] / fac_a_x_demand
    assert 3.5 <= approx_days <= 4.5

    # Facility B holds a Medicine X batch that expires before B can consume all of it
    fac_b_x_demand = consumption[
        (consumption["facility_id"] == "FAC-B") & (consumption["medicine_id"] == "MED-01")
    ]["units_dispensed"].mean()
    b_x_batches = inventory[
        (inventory["facility_id"] == "FAC-B") & (inventory["medicine_id"] == "MED-01")
    ].copy()
    b_x_batches["days_to_expiry"] = (
        pd.to_datetime(b_x_batches["expiry_date"]) - DEFAULT_REFERENCE_DATE
    ).dt.days
    soonest = b_x_batches.sort_values("days_to_expiry").iloc[0]
    assert soonest["quantity_on_hand"] > fac_b_x_demand * soonest["days_to_expiry"]
    assert soonest["expiry_date"] > (DEFAULT_REFERENCE_DATE + timedelta(days=14)).strftime("%Y-%m-%d")
