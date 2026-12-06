"""Unit and scenario tests for transit-time-, distance-, cold-chain-, and expiry-aware transfers."""

from __future__ import annotations

import math
from datetime import timedelta

import pandas as pd

from data.generator import DEFAULT_REFERENCE_DATE, generate_all_data
from engine.expiry import flag_expiring_batches
from engine.forecasting import forecast_demand, predict_stockouts
from engine.transfers import (
    EXPIRY_RESCUE,
    SHORTAGE_COVER,
    propose_transfers,
    propose_transfers_with_gaps,
)


def _make_facilities(
    src_lat: float = 28.5355,
    src_lon: float = 77.3910,
    dst_lat: float = 28.7041,
    dst_lon: float = 77.1025,
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            ("FAC-SRC", "Source Hub", "Regional Hub", "North", src_lat, src_lon, 10000),
            ("FAC-DST", "Dest Clinic", "Primary Clinic", "North", dst_lat, dst_lon, 5000),
        ],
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


def _make_medicines(cold_chain: bool = False) -> pd.DataFrame:
    return pd.DataFrame(
        [
            (
                "MED-T",
                "Test Med",
                "Cold-Chain" if cold_chain else "Antibiotic",
                cold_chain,
                "vials" if cold_chain else "tablets",
                100.0 if cold_chain else 10.0,
                "Critical",
                10,
                50,
                180,
            )
        ],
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


def _make_stockout_and_expiry(
    ref: pd.Timestamp,
    src_qty: int = 100,
    src_demand: float = 1.0,
    src_days_exp: int = 40,
    src_risk: str = "Low",
    dst_qty: int = 10,
    dst_demand: float = 2.0,
    dst_days_out: float = 5.0,
    dst_risk: str = "Critical",
    cold_chain: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    stockouts = pd.DataFrame(
        [
            {
                "facility_id": "FAC-SRC",
                "facility_name": "Source Hub",
                "region": "North",
                "facility_type": "Regional Hub",
                "medicine_id": "MED-T",
                "medicine_name": "Test Med",
                "category": "Cold-Chain" if cold_chain else "Antibiotic",
                "criticality": "Critical",
                "usable_stock": src_qty,
                "avg_daily_demand": src_demand,
                "demand_std": 0.2,
                "days_of_supply": src_qty / max(0.1, src_demand),
                "days_until_stockout": src_qty / max(0.1, src_demand),
                "predicted_stockout_date": None,
                "risk_level": src_risk,
                "reason": "Source stock.",
            },
            {
                "facility_id": "FAC-DST",
                "facility_name": "Dest Clinic",
                "region": "North",
                "facility_type": "Primary Clinic",
                "medicine_id": "MED-T",
                "medicine_name": "Test Med",
                "category": "Cold-Chain" if cold_chain else "Antibiotic",
                "criticality": "Critical",
                "usable_stock": dst_qty,
                "avg_daily_demand": dst_demand,
                "demand_std": 0.2,
                "days_of_supply": dst_days_out,
                "days_until_stockout": dst_days_out,
                "predicted_stockout_date": (ref + timedelta(days=round(dst_days_out))).strftime(
                    "%Y-%m-%d"
                ),
                "risk_level": dst_risk,
                "reason": "Destination shortage.",
            },
        ]
    )
    used_before_exp = min(float(src_qty), src_demand * src_days_exp)
    waste_units = max(0.0, float(src_qty) - used_before_exp)
    expiry = pd.DataFrame(
        [
            {
                "batch_id": "BAT-SRC-1",
                "facility_id": "FAC-SRC",
                "facility_name": "Source Hub",
                "medicine_id": "MED-T",
                "medicine_name": "Test Med",
                "lot_number": "L1",
                "quantity_on_hand": src_qty,
                "expiry_date": (ref + timedelta(days=src_days_exp)).strftime("%Y-%m-%d"),
                "days_to_expiry": src_days_exp,
                "avg_daily_demand": src_demand,
                "projected_usage_before_expiry": used_before_exp,
                "projected_waste_units": waste_units,
                "value_at_risk_inr": waste_units * (100.0 if cold_chain else 10.0),
                "written_off_value_inr": 0.0,
                "expiry_tier": "Critical" if src_days_exp <= 30 else "Warning",
                "recommended_action": "Propose Redistribution Transfer",
                "reason": "Batch expiry status.",
            }
        ]
    )
    return stockouts, expiry


def test_end_to_end_demo_fac_b_sends_medicine_x_to_fac_a() -> None:
    """End-to-end: FAC-B sends Medicine X to FAC-A using BAT-DEMO-BX1 first, capped by consumption."""
    datasets = generate_all_data(output_dir=None, seed=42)
    ref = DEFAULT_REFERENCE_DATE
    forecasts = forecast_demand(datasets["daily_consumption"], reference_date=ref, horizon_days=30)
    stockouts = predict_stockouts(
        forecasts,
        datasets["inventory_batches"],
        datasets["medicines"],
        datasets["facilities"],
        reference_date=ref,
    )
    expiry = flag_expiring_batches(
        datasets["inventory_batches"],
        forecasts,
        datasets["medicines"],
        datasets["facilities"],
        reference_date=ref,
    )

    proposals = propose_transfers(
        stockout_risk_df=stockouts,
        expiry_risk_df=expiry,
        facilities_df=datasets["facilities"],
        medicines_df=datasets["medicines"],
        reference_date=ref,
    )

    b_to_a = proposals[
        (proposals["source_facility_id"] == "FAC-B")
        & (proposals["dest_facility_id"] == "FAC-A")
        & (proposals["medicine_id"] == "MED-01")
    ]
    assert not b_to_a.empty
    first = b_to_a.iloc[0]
    assert first["batch_id"] == "BAT-DEMO-BX1"
    assert first["transfer_type"] == EXPIRY_RESCUE

    fac_a_row = stockouts[
        (stockouts["facility_id"] == "FAC-A") & (stockouts["medicine_id"] == "MED-01")
    ].iloc[0]
    remaining_after_transit = int(first["days_to_expiry"]) - int(first["estimated_transit_days"])
    max_consumable = math.floor(remaining_after_transit * float(fac_a_row["avg_daily_demand"]))

    assert int(first["proposed_qty"]) == max_consumable
    assert pd.Timestamp(first["estimated_arrival_date"]) < pd.Timestamp(
        fac_a_row["predicted_stockout_date"]
    )
    assert float(first["estimated_waste_prevented_value_inr"]) > 0
    assert first["status"] == "Pending approval"
    assert "₹" in str(first["reason"])


def test_transfer_beyond_max_distance_rejected() -> None:
    """Transfers exceeding max_distance_km must be rejected."""
    ref = pd.Timestamp("2026-12-06")
    facilities = _make_facilities(src_lat=19.0760, src_lon=72.8777, dst_lat=28.7041, dst_lon=77.1025)
    medicines = _make_medicines(cold_chain=False)
    stockouts, expiry = _make_stockout_and_expiry(ref, dst_days_out=20.0, dst_risk="Medium")

    proposals = propose_transfers(
        stockouts, expiry, facilities, medicines, reference_date=ref, max_distance_km=250.0
    )
    assert proposals.empty


def test_transfer_arriving_after_stockout_rejected() -> None:
    """Transfers arriving on or after the destination's stockout date must be rejected."""
    ref = pd.Timestamp("2026-12-06")
    facilities = _make_facilities(src_lat=27.1767, src_lon=78.0081, dst_lat=28.7041, dst_lon=77.1025)
    medicines = _make_medicines(cold_chain=False)
    stockouts, expiry = _make_stockout_and_expiry(ref, dst_days_out=2.0)

    proposals = propose_transfers(
        stockouts, expiry, facilities, medicines, reference_date=ref, max_distance_km=250.0
    )
    assert proposals.empty


def test_cold_chain_beyond_short_distance_rejected() -> None:
    """Cold-chain items beyond cold_chain_max_distance_km (120 km) are rejected."""
    ref = pd.Timestamp("2026-12-06")
    facilities = _make_facilities(src_lat=27.1767, src_lon=78.0081, dst_lat=28.7041, dst_lon=77.1025)
    stockouts_cc, expiry_cc = _make_stockout_and_expiry(ref, dst_days_out=10.0, cold_chain=True)
    stockouts_std, expiry_std = _make_stockout_and_expiry(ref, dst_days_out=10.0, cold_chain=False)

    cc_proposals = propose_transfers(
        stockouts_cc,
        expiry_cc,
        facilities,
        _make_medicines(cold_chain=True),
        reference_date=ref,
        max_distance_km=250.0,
        cold_chain_max_distance_km=120.0,
    )
    std_proposals = propose_transfers(
        stockouts_std,
        expiry_std,
        facilities,
        _make_medicines(cold_chain=False),
        reference_date=ref,
        max_distance_km=250.0,
        cold_chain_max_distance_km=120.0,
    )
    assert cc_proposals.empty
    assert not std_proposals.empty


def test_batch_with_insufficient_shelf_life_after_transit_rejected() -> None:
    """Batches with < min_remaining_shelf_life_days after transit must be rejected."""
    ref = pd.Timestamp("2026-12-06")
    facilities = _make_facilities()
    medicines = _make_medicines(cold_chain=False)
    stockouts, expiry = _make_stockout_and_expiry(ref, src_days_exp=14, dst_days_out=8.0)

    proposals = propose_transfers(
        stockouts,
        expiry,
        facilities,
        medicines,
        reference_date=ref,
        min_remaining_shelf_life_days=14,
    )
    assert proposals.empty


def test_source_cover_rules_for_expiry_rescue_and_shortage_cover() -> None:
    """Expiry rescue keeps >=21d cover; Shortage cover keeps >=30d and skips Critical/High donors."""
    ref = pd.Timestamp("2026-12-06")
    facilities = _make_facilities()
    medicines = _make_medicines(cold_chain=False)

    # Case 1: Shortage cover (long expiry 200d -> 0 waste) keeps 30 * 2 = 60 units at source -> max 20.
    stockouts_sc, expiry_sc = _make_stockout_and_expiry(
        ref, src_qty=80, src_demand=2.0, src_days_exp=200, dst_qty=5, dst_demand=2.0, dst_days_out=5.0
    )
    props_sc = propose_transfers(stockouts_sc, expiry_sc, facilities, medicines, reference_date=ref)
    assert len(props_sc) == 1
    assert props_sc.iloc[0]["transfer_type"] == SHORTAGE_COVER
    assert int(props_sc.iloc[0]["proposed_qty"]) == 20
    assert 80 - int(props_sc.iloc[0]["proposed_qty"]) >= 30 * 2.0

    # Case 2: Critical/High donor is blocked from shipping Shortage cover.
    stockouts_crit_donor, expiry_crit_donor = _make_stockout_and_expiry(
        ref,
        src_qty=80,
        src_demand=2.0,
        src_days_exp=200,
        src_risk="High",
        dst_qty=5,
        dst_demand=2.0,
        dst_days_out=5.0,
    )
    assert propose_transfers(
        stockouts_crit_donor, expiry_crit_donor, facilities, medicines, reference_date=ref
    ).empty

    # Case 3: Medium destination (>14d) cannot pull Shortage cover (only Expiry rescue).
    stockouts_med_dest, expiry_med_dest = _make_stockout_and_expiry(
        ref,
        src_qty=100,
        src_demand=1.0,
        src_days_exp=200,
        dst_qty=40,
        dst_demand=2.0,
        dst_days_out=20.0,
        dst_risk="Medium",
    )
    assert propose_transfers(
        stockouts_med_dest, expiry_med_dest, facilities, medicines, reference_date=ref
    ).empty


def test_even_trip_splitting_shared_transfer_id_and_proportional_waste() -> None:
    """51 units split evenly (26 + 25) under cap 50, sharing transfer_id and splitting waste INR."""
    ref = pd.Timestamp("2026-12-06")
    facilities = _make_facilities()
    medicines = _make_medicines(cold_chain=False)

    # Source has 100 units expiring in 30d at 1/day (70 waste). Dest needs 30*2 - 9 = 51 units,
    # consumable over 29d * 2 = 58 -> alloc = 51 -> split evenly as [26, 25].
    stockouts, expiry = _make_stockout_and_expiry(
        ref, src_qty=100, src_demand=1.0, src_days_exp=30, dst_qty=9, dst_demand=2.0, dst_days_out=4.5
    )

    proposals, gaps = propose_transfers_with_gaps(
        stockouts,
        expiry,
        facilities,
        medicines,
        reference_date=ref,
        max_units_per_trip=50,
    )
    assert len(proposals) == 2
    assert list(proposals["proposed_qty"]) == [26, 25]
    assert list(proposals["trip_no"]) == [1, 2]
    assert (proposals["trips_total"] == 2).all()
    assert proposals["transfer_id"].nunique() == 1
    assert proposals["proposal_id"].nunique() == 2
    assert (proposals["transfer_type"] == EXPIRY_RESCUE).all()
    assert list(proposals["estimated_waste_prevented_value_inr"]) == [260.0, 250.0]
    assert gaps.empty


def test_no_batch_allocated_twice_and_status_pending_with_reasons() -> None:
    """No batch exceeds quantity_on_hand across destinations; every row is Pending approval."""
    datasets = generate_all_data(output_dir=None, seed=42)
    ref = DEFAULT_REFERENCE_DATE
    forecasts = forecast_demand(datasets["daily_consumption"], reference_date=ref, horizon_days=30)
    stockouts = predict_stockouts(
        forecasts,
        datasets["inventory_batches"],
        datasets["medicines"],
        datasets["facilities"],
        reference_date=ref,
    )
    expiry = flag_expiring_batches(
        datasets["inventory_batches"],
        forecasts,
        datasets["medicines"],
        datasets["facilities"],
        reference_date=ref,
    )

    stock_orig = stockouts.copy()
    expiry_orig = expiry.copy()
    proposals = propose_transfers(
        stockouts, expiry, datasets["facilities"], datasets["medicines"], reference_date=ref
    )

    pd.testing.assert_frame_equal(stockouts, stock_orig)
    pd.testing.assert_frame_equal(expiry, expiry_orig)
    assert not proposals.empty
    assert (proposals["status"] == "Pending approval").all()
    assert proposals["reason"].astype(str).str.strip().ne("").all()

    allocated_by_batch = proposals.groupby("batch_id")["proposed_qty"].sum()
    batch_on_hand = expiry.set_index("batch_id")["quantity_on_hand"]
    for batch_id, total_alloc in allocated_by_batch.items():
        assert int(total_alloc) <= int(batch_on_hand.loc[batch_id])
