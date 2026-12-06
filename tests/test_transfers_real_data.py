"""Real-data invariant tests across the full generated dataset pipeline."""

from __future__ import annotations

import pandas as pd

from data.generator import DEFAULT_REFERENCE_DATE, load_data
from engine.expiry import flag_expiring_batches
from engine.forecasting import forecast_demand, predict_stockouts
from engine.transfers import EXPIRY_RESCUE, SHORTAGE_COVER, propose_transfers_with_gaps


def test_real_data_transfer_invariants() -> None:
    """Run full pipeline on generated CSVs and verify all safety, cover, and gate invariants."""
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
    proposals, gaps = propose_transfers_with_gaps(
        stockouts,
        expiry,
        datasets["facilities"],
        datasets["medicines"],
        reference_date=ref,
    )

    assert not proposals.empty

    # 1. No batch is over-allocated.
    batch_on_hand = expiry.set_index("batch_id")["quantity_on_hand"]
    for batch_id, alloc in proposals.groupby("batch_id")["proposed_qty"].sum().items():
        assert int(alloc) <= int(batch_on_hand.loc[batch_id])

    # 2. Every donor keeps >= required cover after all transfers (30d if any Shortage cover, else 21d).
    stock_idx = stockouts.set_index(["facility_id", "medicine_id"])
    for (src_fac, med_id), grp in proposals.groupby(["source_facility_id", "medicine_id"]):
        total_shipped = int(grp["proposed_qty"].sum())
        usable = int(stock_idx.loc[(src_fac, med_id), "usable_stock"])
        demand = float(stock_idx.loc[(src_fac, med_id), "avg_daily_demand"])
        has_shortage_cover = bool((grp["transfer_type"] == SHORTAGE_COVER).any())
        required_days = 30 if has_shortage_cover else 21
        assert usable - total_shipped >= required_days * demand - 1e-6

    # 3. No donor is Critical or High for the medicine it ships (except Expiry rescue units).
    shortage_cover_rows = proposals[proposals["transfer_type"] == SHORTAGE_COVER]
    for _, row in shortage_cover_rows.iterrows():
        src_risk = str(
            stock_idx.loc[(row["source_facility_id"], row["medicine_id"]), "risk_level"]
        )
        assert src_risk not in {"Critical", "High"}

    # 4. Every cold-chain row is <= 120 km.
    cold_rows = proposals[proposals["cold_chain_required"]]
    assert (cold_rows["distance_km"] <= 120.0).all()

    # 5. Every arrival date is on or before (strictly before) destination's predicted stockout date.
    for _, row in proposals.iterrows():
        dest_stockout = stock_idx.loc[
            (row["dest_facility_id"], row["medicine_id"]), "predicted_stockout_date"
        ]
        assert pd.notna(dest_stockout)
        assert pd.Timestamp(row["estimated_arrival_date"]) <= pd.Timestamp(dest_stockout)

    # 6. Every row is Pending approval with a non-empty reason.
    assert (proposals["status"] == "Pending approval").all()
    assert proposals["reason"].astype(str).str.strip().ne("").all()
    assert set(proposals["transfer_type"]).issubset({EXPIRY_RESCUE, SHORTAGE_COVER})

    # 7. Balanced trip splitting check per transfer_id.
    for _, grp in proposals.groupby("transfer_id"):
        assert (grp["trips_total"] == len(grp)).all()
        assert list(grp["trip_no"].sort_values()) == list(range(1, len(grp) + 1))
        assert grp["proposed_qty"].max() - grp["proposed_qty"].min() <= 1

    # 8. Unmet gaps include plain-English reasons.
    if not gaps.empty:
        assert (gaps["unmet_deficit_units"] > 0).all()
        assert gaps["reason"].astype(str).str.strip().ne("").all()
