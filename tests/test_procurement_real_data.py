"""Real-data invariant tests for the procurement recommendation engine."""

from __future__ import annotations

import pandas as pd

from data.generator import DEFAULT_REFERENCE_DATE, load_data
from engine.expiry import flag_expiring_batches
from engine.forecasting import forecast_demand, predict_stockouts
from engine.procurement import (
    FULFILMENT_MEDIUM_NOT_APPLICABLE,
    FULFILMENT_ORDER_GAP,
    FULFILMENT_TRANSFER_BACKUP,
    generate_procurement_recommendations,
)
from engine.transfers import propose_transfers_with_gaps


def test_real_data_procurement_invariants() -> None:
    """Verify non-negative quantities, valid order_by_date, exact INR math, and reasons."""
    datasets = load_data()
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
    transfers, gaps = propose_transfers_with_gaps(
        stockouts,
        expiry,
        datasets["facilities"],
        datasets["medicines"],
        reference_date=ref,
    )

    recs = generate_procurement_recommendations(
        stockout_risk_df=stockouts,
        medicines_df=datasets["medicines"],
        pending_orders_df=datasets["pending_orders"],
        transfer_proposals_df=transfers,
        reference_date=ref,
        unmet_gaps_df=gaps,
        include_pending_transfers=False,
    )

    assert not recs.empty
    assert (recs["recommended_order_qty"] >= 0).all()
    assert (recs["order_qty_if_transfers_approved"] >= 0).all()
    assert (recs["order_qty_if_transfers_approved"] <= recs["recommended_order_qty"]).all()
    assert (pd.to_datetime(recs["order_by_date"]) >= ref).all()
    assert set(recs["urgency"]).issubset({"Immediate", "This week", "Planned"})
    assert recs["reason"].astype(str).str.strip().ne("").all()

    unit_cost_map = datasets["medicines"].set_index("medicine_id")["unit_cost_inr"].to_dict()
    for _, row in recs.iterrows():
        qty = int(row["headline_order_qty"])
        expected_cost = round(qty * float(unit_cost_map[str(row["medicine_id"])]), 2)
        assert float(row["estimated_cost_inr"]) == expected_cost
        if qty > 0:
            assert "₹" in str(row["reason"])
            assert qty % int(row["min_order_qty"]) == 0

    # Transfer-covered pairs never show 0 recommended_order_qty by default.
    covered = recs[recs["fulfilment_path"] == FULFILMENT_TRANSFER_BACKUP]
    assert not covered.empty
    assert (covered["recommended_order_qty"] > 0).all()
    assert (recs["fulfilment_path"] == FULFILMENT_ORDER_GAP).any()
    assert (recs["fulfilment_path"] == FULFILMENT_MEDIUM_NOT_APPLICABLE).any()
