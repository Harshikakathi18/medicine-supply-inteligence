"""Unit tests for the procurement recommendation engine."""

from __future__ import annotations

import math
from datetime import timedelta

import pandas as pd

from engine.procurement import (
    FULFILMENT_ORDER_GAP,
    FULFILMENT_TRANSFER_COVERED,
    generate_procurement_recommendations,
)


def _make_medicines(
    lead_time: int = 10,
    moq: int = 100,
    unit_cost_inr: float = 10.0,
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            (
                "MED-T",
                "Test Med",
                "Antibiotic",
                False,
                "tablets",
                unit_cost_inr,
                "Critical",
                lead_time,
                moq,
                365,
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


def _make_stockout_row(
    ref: pd.Timestamp,
    usable_stock: int = 10,
    avg_daily: float = 4.0,
    demand_std: float = 1.0,
    days_out: float = 2.5,
    risk_level: str = "Critical",
) -> pd.DataFrame:
    stockout_date = (
        (ref + timedelta(days=round(days_out))).strftime("%Y-%m-%d")
        if days_out <= 30
        else None
    )
    return pd.DataFrame(
        [
            {
                "facility_id": "FAC-T",
                "facility_name": "Test Clinic",
                "region": "North",
                "facility_type": "Primary Clinic",
                "medicine_id": "MED-T",
                "medicine_name": "Test Med",
                "category": "Antibiotic",
                "criticality": "Critical",
                "usable_stock": usable_stock,
                "avg_daily_demand": avg_daily,
                "demand_std": demand_std,
                "days_of_supply": days_out,
                "days_until_stockout": days_out,
                "predicted_stockout_date": stockout_date,
                "risk_level": risk_level,
                "reason": "Test stockout.",
            }
        ]
    )


def test_reorder_point_safety_stock_and_moq_multiple_rounding() -> None:
    """Verify exact safety_stock, reorder_point, and MOQ-multiple rounding."""
    ref = pd.Timestamp("2026-12-06")
    medicines = _make_medicines(lead_time=9, moq=100, unit_cost_inr=12.5)
    stockouts = _make_stockout_row(
        ref, usable_stock=20, avg_daily=4.0, demand_std=2.0, days_out=5.0, risk_level="Critical"
    )
    empty_po = pd.DataFrame(
        columns=["order_id", "facility_id", "medicine_id", "quantity_ordered", "expected_arrival_date", "status"]
    )
    empty_trf = pd.DataFrame()

    recs = generate_procurement_recommendations(
        stockout_risk_df=stockouts,
        medicines_df=medicines,
        pending_orders_df=empty_po,
        transfer_proposals_df=empty_trf,
        reference_date=ref,
        service_level_z=1.65,
        target_cover_days=45,
    )

    assert len(recs) == 1
    row = recs.iloc[0]

    expected_ss = round(1.65 * 2.0 * math.sqrt(9), 1)
    expected_rop = round(4.0 * 9 + expected_ss, 1)
    assert row["safety_stock"] == expected_ss
    assert row["reorder_point"] == expected_rop

    # Target = 4.0 * (45 + 9) + 9.9 = 225.9; raw = 225.9 - 20 = 205.9 -> ceil/100 * 100 = 300.
    assert row["recommended_order_qty"] == 300
    assert row["recommended_order_qty"] % 100 == 0
    assert row["estimated_cost_inr"] == 300 * 12.5


def test_open_purchase_orders_reduce_recommended_quantity() -> None:
    """Open inbound POs arriving within planning window must reduce order quantity."""
    ref = pd.Timestamp("2026-12-06")
    medicines = _make_medicines(lead_time=9, moq=50, unit_cost_inr=10.0)
    stockouts = _make_stockout_row(
        ref, usable_stock=10, avg_daily=4.0, demand_std=1.0, days_out=2.5, risk_level="Critical"
    )
    empty_po = pd.DataFrame(
        columns=["order_id", "facility_id", "medicine_id", "quantity_ordered", "expected_arrival_date", "status"]
    )
    po_small = pd.DataFrame(
        [("PO-1", "FAC-T", "MED-T", 25, "2026-12-10", "In Transit")],
        columns=["order_id", "facility_id", "medicine_id", "quantity_ordered", "expected_arrival_date", "status"],
    )
    po_large = pd.DataFrame(
        [("PO-2", "FAC-T", "MED-T", 250, "2026-12-10", "In Transit")],
        columns=["order_id", "facility_id", "medicine_id", "quantity_ordered", "expected_arrival_date", "status"],
    )

    recs_no_po = generate_procurement_recommendations(
        stockouts, medicines, empty_po, pd.DataFrame(), reference_date=ref
    )
    recs_small_po = generate_procurement_recommendations(
        stockouts, medicines, po_small, pd.DataFrame(), reference_date=ref
    )
    recs_large_po = generate_procurement_recommendations(
        stockouts, medicines, po_large, pd.DataFrame(), reference_date=ref
    )

    assert int(recs_small_po.iloc[0]["inbound_po_qty"]) == 25
    assert int(recs_small_po.iloc[0]["recommended_order_qty"]) < int(
        recs_no_po.iloc[0]["recommended_order_qty"]
    )
    assert recs_large_po.empty


def test_pending_transfer_toggle_default_off() -> None:
    """Pending transfers are ignored by default and reduce order qty when toggle is True."""
    ref = pd.Timestamp("2026-12-06")
    medicines = _make_medicines(lead_time=10, moq=50, unit_cost_inr=10.0)
    stockouts = _make_stockout_row(
        ref, usable_stock=10, avg_daily=4.0, demand_std=1.0, days_out=2.5, risk_level="Critical"
    )
    empty_po = pd.DataFrame(
        columns=["order_id", "facility_id", "medicine_id", "quantity_ordered", "expected_arrival_date", "status"]
    )
    # Use 30 units (net position 40 <= reorder_point ~45.2) so an order is still needed
    # when toggle is True, just smaller; and 250 units to eliminate the order.
    transfers_partial = pd.DataFrame(
        [
            {
                "proposal_id": "TRF-0001",
                "dest_facility_id": "FAC-T",
                "medicine_id": "MED-T",
                "proposed_qty": 30,
                "status": "Pending approval",
            }
        ]
    )
    transfers_full = pd.DataFrame(
        [
            {
                "proposal_id": "TRF-0002",
                "dest_facility_id": "FAC-T",
                "medicine_id": "MED-T",
                "proposed_qty": 250,
                "status": "Pending approval",
            }
        ]
    )

    recs_off = generate_procurement_recommendations(
        stockouts, medicines, empty_po, transfers_partial, reference_date=ref
    )
    recs_on = generate_procurement_recommendations(
        stockouts,
        medicines,
        empty_po,
        transfers_partial,
        reference_date=ref,
        include_pending_transfers=True,
    )
    recs_full_on = generate_procurement_recommendations(
        stockouts,
        medicines,
        empty_po,
        transfers_full,
        reference_date=ref,
        include_pending_transfers=True,
    )

    assert int(recs_off.iloc[0]["pending_transfer_in_qty"]) == 30
    assert int(recs_on.iloc[0]["recommended_order_qty"]) < int(
        recs_off.iloc[0]["recommended_order_qty"]
    )
    assert recs_full_on.empty


def test_gap_pairs_marked_order_now_and_transfer_covered_marked_no_order() -> None:
    """Unmet gap pairs become 'Order now' with raised urgency; covered pairs get qty 0."""
    ref = pd.Timestamp("2026-12-06")
    medicines = _make_medicines(lead_time=5, moq=50, unit_cost_inr=10.0)
    stockouts = pd.DataFrame(
        [
            # Pair 1: Medium risk with unmet gap -> urgency raised from Planned to This week.
            {
                "facility_id": "FAC-GAP",
                "facility_name": "Gap Clinic",
                "region": "North",
                "facility_type": "Primary Clinic",
                "medicine_id": "MED-T",
                "medicine_name": "Test Med",
                "category": "Antibiotic",
                "criticality": "Critical",
                "usable_stock": 20,
                "avg_daily_demand": 1.0,
                "demand_std": 0.2,
                "days_of_supply": 20.0,
                "days_until_stockout": 20.0,
                "predicted_stockout_date": (ref + timedelta(days=20)).strftime("%Y-%m-%d"),
                "risk_level": "Medium",
                "reason": "Shortage.",
            },
            # Pair 2: Critical risk fully covered by transfer (not in unmet_gaps_df) -> qty 0.
            {
                "facility_id": "FAC-COV",
                "facility_name": "Covered Clinic",
                "region": "North",
                "facility_type": "Primary Clinic",
                "medicine_id": "MED-T",
                "medicine_name": "Test Med",
                "category": "Antibiotic",
                "criticality": "Critical",
                "usable_stock": 5,
                "avg_daily_demand": 1.0,
                "demand_std": 0.2,
                "days_of_supply": 5.0,
                "days_until_stockout": 5.0,
                "predicted_stockout_date": (ref + timedelta(days=5)).strftime("%Y-%m-%d"),
                "risk_level": "Critical",
                "reason": "Shortage.",
            },
        ]
    )
    empty_po = pd.DataFrame(
        columns=["order_id", "facility_id", "medicine_id", "quantity_ordered", "expected_arrival_date", "status"]
    )
    transfers = pd.DataFrame(
        [
            {
                "proposal_id": "TRF-0001",
                "dest_facility_id": "FAC-COV",
                "medicine_id": "MED-T",
                "proposed_qty": 25,
                "status": "Pending approval",
            }
        ]
    )
    gaps = pd.DataFrame(
        [{"facility_id": "FAC-GAP", "medicine_id": "MED-T", "unmet_deficit_units": 10}]
    )

    recs = generate_procurement_recommendations(
        stockouts, medicines, empty_po, transfers, reference_date=ref, unmet_gaps_df=gaps
    ).set_index("facility_id")

    assert recs.loc["FAC-GAP", "fulfilment_path"] == FULFILMENT_ORDER_GAP
    assert recs.loc["FAC-GAP", "urgency"] == "This week"
    assert int(recs_off := recs.loc["FAC-GAP", "recommended_order_qty"]) > 0
    assert recs_off % 50 == 0

    assert recs.loc["FAC-COV", "fulfilment_path"] == FULFILMENT_TRANSFER_COVERED
    assert int(recs.loc["FAC-COV", "recommended_order_qty"]) == 0
    assert float(recs.loc["FAC-COV", "estimated_cost_inr"]) == 0.0


def test_late_order_flag_and_gap_days() -> None:
    """If lead time > days_until_stockout, set expected_gap_days and warning in reason."""
    ref = pd.Timestamp("2026-12-06")
    medicines = _make_medicines(lead_time=10, moq=50, unit_cost_inr=20.0)
    stockouts = _make_stockout_row(
        ref, usable_stock=8, avg_daily=2.0, demand_std=0.5, days_out=4.0, risk_level="Critical"
    )
    empty_po = pd.DataFrame(
        columns=["order_id", "facility_id", "medicine_id", "quantity_ordered", "expected_arrival_date", "status"]
    )

    recs = generate_procurement_recommendations(
        stockouts, medicines, empty_po, pd.DataFrame(), reference_date=ref
    )
    row = recs.iloc[0]

    assert bool(row["late_order_flag"]) is True
    assert float(row["expected_gap_days"]) == 6.0
    assert (
        "Order will arrive after stockout: bridge with a transfer or an expedited order"
        in str(row["reason"])
    )


def test_no_recommendation_when_stock_is_ample_and_inputs_unmutated() -> None:
    """Ample stock (> reorder_point, Low risk) generates no recommendation and leaves inputs intact."""
    ref = pd.Timestamp("2026-12-06")
    medicines = _make_medicines(lead_time=7, moq=50, unit_cost_inr=10.0)
    stockouts = _make_stockout_row(
        ref, usable_stock=500, avg_daily=2.0, demand_std=0.5, days_out=250.0, risk_level="Low"
    )
    empty_po = pd.DataFrame(
        columns=["order_id", "facility_id", "medicine_id", "quantity_ordered", "expected_arrival_date", "status"]
    )
    empty_trf = pd.DataFrame()

    stock_orig = stockouts.copy()
    med_orig = medicines.copy()
    recs = generate_procurement_recommendations(
        stockouts, medicines, empty_po, empty_trf, reference_date=ref
    )

    pd.testing.assert_frame_equal(stockouts, stock_orig)
    pd.testing.assert_frame_equal(medicines, med_orig)
    assert recs.empty
