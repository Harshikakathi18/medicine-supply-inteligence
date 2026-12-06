"""Unit tests for the procurement recommendation engine."""

from __future__ import annotations

import math
from datetime import timedelta

import pandas as pd

from engine.procurement import (
    FULFILMENT_MEDIUM_NOT_APPLICABLE,
    FULFILMENT_ORDER_GAP,
    FULFILMENT_TRANSFER_BACKUP,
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
    assert row["recommended_order_qty"] == 300
    assert row["headline_order_qty"] == 300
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
    """recommended_order_qty ignores pending transfers; toggle switches headline_order_qty."""
    ref = pd.Timestamp("2026-12-06")
    medicines = _make_medicines(lead_time=10, moq=50, unit_cost_inr=10.0)
    stockouts = _make_stockout_row(
        ref, usable_stock=10, avg_daily=4.0, demand_std=1.0, days_out=2.5, risk_level="Critical"
    )
    empty_po = pd.DataFrame(
        columns=["order_id", "facility_id", "medicine_id", "quantity_ordered", "expected_arrival_date", "status"]
    )
    transfers = pd.DataFrame(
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

    recs_off = generate_procurement_recommendations(
        stockouts, medicines, empty_po, transfers, reference_date=ref
    )
    recs_on = generate_procurement_recommendations(
        stockouts,
        medicines,
        empty_po,
        transfers,
        reference_date=ref,
        include_pending_transfers=True,
    )

    row_off = recs_off.iloc[0]
    row_on = recs_on.iloc[0]
    assert int(row_off["recommended_order_qty"]) == int(row_on["recommended_order_qty"])
    assert int(row_off["order_qty_if_transfers_approved"]) < int(row_off["recommended_order_qty"])
    assert int(row_off["headline_order_qty"]) == int(row_off["recommended_order_qty"])
    assert int(row_on["headline_order_qty"]) == int(row_on["order_qty_if_transfers_approved"])


def test_fulfilment_paths_for_gap_medium_and_transfer_covered_pairs() -> None:
    """Verify all 3 fulfilment paths and that transfer-covered pairs never show 0 backup order."""
    ref = pd.Timestamp("2026-12-06")
    medicines = _make_medicines(lead_time=10, moq=50, unit_cost_inr=10.0)
    stockouts = pd.DataFrame(
        [
            # 1. Critical gap pair -> Order now: no transfer feasible
            {
                "facility_id": "FAC-GAP",
                "facility_name": "Gap Clinic",
                "region": "North",
                "facility_type": "Primary Clinic",
                "medicine_id": "MED-T",
                "medicine_name": "Test Med",
                "category": "Antibiotic",
                "criticality": "Critical",
                "usable_stock": 4,
                "avg_daily_demand": 1.0,
                "demand_std": 0.2,
                "days_of_supply": 4.0,
                "days_until_stockout": 4.0,
                "predicted_stockout_date": (ref + timedelta(days=4)).strftime("%Y-%m-%d"),
                "risk_level": "Critical",
                "reason": "Shortage.",
            },
            # 2. Medium risk with no transfer -> Order: transfer not applicable (Medium risk)
            {
                "facility_id": "FAC-MED",
                "facility_name": "Medium Clinic",
                "region": "North",
                "facility_type": "Primary Clinic",
                "medicine_id": "MED-T",
                "medicine_name": "Test Med",
                "category": "Antibiotic",
                "criticality": "Critical",
                "usable_stock": 20,
                "avg_daily_demand": 2.5,
                "demand_std": 0.3,
                "days_of_supply": 8.0,
                "days_until_stockout": 16.0,
                "predicted_stockout_date": (ref + timedelta(days=16)).strftime("%Y-%m-%d"),
                "risk_level": "Medium",
                "reason": "Medium risk.",
            },
            # 3. Critical risk fully covered by transfer -> Transfer proposed: backup order shown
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
        [
            {"facility_id": "FAC-GAP", "medicine_id": "MED-T", "unmet_deficit_units": 26},
            {"facility_id": "FAC-MED", "medicine_id": "MED-T", "unmet_deficit_units": 55},
        ]
    )

    recs = generate_procurement_recommendations(
        stockouts, medicines, empty_po, transfers, reference_date=ref, unmet_gaps_df=gaps
    ).set_index("facility_id")

    assert recs.loc["FAC-GAP", "fulfilment_path"] == FULFILMENT_ORDER_GAP
    assert int(recs.loc["FAC-GAP", "recommended_order_qty"]) > 0

    assert recs.loc["FAC-MED", "fulfilment_path"] == FULFILMENT_MEDIUM_NOT_APPLICABLE
    assert int(recs.loc["FAC-MED", "recommended_order_qty"]) > 0

    assert recs.loc["FAC-COV", "fulfilment_path"] == FULFILMENT_TRANSFER_BACKUP
    assert int(recs.loc["FAC-COV", "recommended_order_qty"]) > 0
    assert int(recs.loc["FAC-COV", "headline_order_qty"]) == int(
        recs.loc["FAC-COV", "recommended_order_qty"]
    )
    assert int(recs.loc["FAC-COV", "order_qty_if_transfers_approved"]) == 0


def test_late_order_flag_and_high_value_order_review_note() -> None:
    """Verify late-order flag warning and >10% high-value review flag in reason."""
    ref = pd.Timestamp("2026-12-06")
    medicines = pd.DataFrame(
        [
            ("MED-EXP", "Expensive Med", "Cold-Chain", True, "vials", 1000.0, "Critical", 10, 50, 180),
            ("MED-CHP", "Cheap Med", "Analgesic", False, "tablets", 1.0, "High", 5, 50, 365),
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
    stockouts = pd.DataFrame(
        [
            {
                "facility_id": "FAC-1",
                "facility_name": "Clinic 1",
                "region": "North",
                "facility_type": "Primary Clinic",
                "medicine_id": "MED-EXP",
                "medicine_name": "Expensive Med",
                "category": "Cold-Chain",
                "criticality": "Critical",
                "usable_stock": 8,
                "avg_daily_demand": 2.0,
                "demand_std": 0.5,
                "days_of_supply": 4.0,
                "days_until_stockout": 4.0,
                "predicted_stockout_date": (ref + timedelta(days=4)).strftime("%Y-%m-%d"),
                "risk_level": "Critical",
                "reason": "Shortage.",
            },
            {
                "facility_id": "FAC-1",
                "facility_name": "Clinic 1",
                "region": "North",
                "facility_type": "Primary Clinic",
                "medicine_id": "MED-CHP",
                "medicine_name": "Cheap Med",
                "category": "Analgesic",
                "criticality": "High",
                "usable_stock": 5,
                "avg_daily_demand": 2.0,
                "demand_std": 0.5,
                "days_of_supply": 2.5,
                "days_until_stockout": 2.5,
                "predicted_stockout_date": (ref + timedelta(days=3)).strftime("%Y-%m-%d"),
                "risk_level": "Critical",
                "reason": "Shortage.",
            },
        ]
    )
    empty_po = pd.DataFrame(
        columns=["order_id", "facility_id", "medicine_id", "quantity_ordered", "expected_arrival_date", "status"]
    )

    recs = generate_procurement_recommendations(
        stockouts, medicines, empty_po, pd.DataFrame(), reference_date=ref
    ).set_index("medicine_id")

    exp_row = recs.loc["MED-EXP"]
    assert bool(exp_row["late_order_flag"]) is True
    assert float(exp_row["expected_gap_days"]) == 6.0
    assert (
        "Order will arrive after stockout: bridge with a transfer or an expedited order"
        in str(exp_row["reason"])
    )
    assert bool(exp_row["high_value_flag"]) is True
    assert "High-value order: review before approving" in str(exp_row["reason"])

    chp_row = recs.loc["MED-CHP"]
    assert bool(chp_row["high_value_flag"]) is False
    assert "High-value order: review before approving" not in str(chp_row["reason"])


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
