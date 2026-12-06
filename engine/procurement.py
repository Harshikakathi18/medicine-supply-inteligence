"""Lead-time- and safety-stock-driven procurement recommendation engine.

Pure, typed functions over DataFrames that compute safety stock, reorder points,
MOQ-rounded order quantities, order deadlines, late-order bridging alerts, and
fulfilment path classification ("Order now: no transfer feasible",
"Transfer proposed", or "Order now: routine reorder").
"""

from __future__ import annotations

import math
from datetime import timedelta

import pandas as pd

from engine.formatting import format_inr

FULFILMENT_ORDER_GAP = "Order now: no transfer feasible"
FULFILMENT_TRANSFER_COVERED = "Transfer proposed"
FULFILMENT_ROUTINE_REORDER = "Order now: routine reorder"

URGENCY_RANK: dict[str, int] = {
    "Immediate": 0,
    "This week": 1,
    "Planned": 2,
}


def _raise_urgency(urgency: str) -> str:
    """Escalate urgency by one tier when no transfer can cover a shortage."""
    if urgency == "Planned":
        return "This week"
    return "Immediate"


def _determine_urgency(
    order_by_dt: pd.Timestamp,
    ref_ts: pd.Timestamp,
    risk_level: str,
    late_order_flag: bool,
    has_unmet_gap: bool,
    recommended_qty: int,
) -> str:
    """Classify order urgency into Immediate, This week, or Planned."""
    if recommended_qty <= 0:
        return "Planned"

    days_to_order = (order_by_dt - ref_ts).days
    if late_order_flag or risk_level == "Critical" or days_to_order <= 2:
        urgency = "Immediate"
    elif risk_level == "High" or days_to_order <= 7:
        urgency = "This week"
    else:
        urgency = "Planned"

    if has_unmet_gap:
        urgency = _raise_urgency(urgency)
    return urgency


def _build_procurement_reason(
    facility_name: str,
    medicine_name: str,
    usable_stock: int,
    inbound_po_qty: int,
    pending_transfer_in_qty: int,
    include_pending_transfers: bool,
    avg_daily_demand: float,
    lead_time_days: int,
    safety_stock: float,
    reorder_point: float,
    recommended_qty: int,
    estimated_cost_inr: float,
    order_by_str: str,
    fulfilment_path: str,
    late_order_flag: bool,
) -> str:
    """Construct a plain-English explanation with real numbers and INR formatting."""
    if fulfilment_path == FULFILMENT_TRANSFER_COVERED and recommended_qty == 0:
        return (
            f"Proposed inbound transfers ({pending_transfer_in_qty} units) fully cover "
            f"{facility_name}'s {medicine_name} shortage (usable stock {usable_stock}, "
            f"demand {avg_daily_demand:.2f}/day); no new purchase order recommended."
        )

    transfer_note = (
        f", {pending_transfer_in_qty} pending transfer units counted"
        if include_pending_transfers and pending_transfer_in_qty > 0
        else ""
    )
    po_note = f", {inbound_po_qty} inbound PO units" if inbound_po_qty > 0 else ""
    late_note = (
        " Order will arrive after stockout: bridge with a transfer or an expedited order."
        if late_order_flag
        else ""
    )
    gap_prefix = (
        "No transfer fully resolves this shortage. "
        if fulfilment_path == FULFILMENT_ORDER_GAP
        else ""
    )
    return (
        f"{gap_prefix}{facility_name} holds {usable_stock} usable units of {medicine_name}"
        f"{po_note}{transfer_note} against a reorder point of {reorder_point:.1f} units "
        f"(safety stock {safety_stock:.1f}, {lead_time_days}d supplier lead time, "
        f"{avg_daily_demand:.2f}/day demand). Order {recommended_qty} units "
        f"({format_inr(estimated_cost_inr)}) by {order_by_str}.{late_note}"
    )


def generate_procurement_recommendations(
    stockout_risk_df: pd.DataFrame,
    medicines_df: pd.DataFrame,
    pending_orders_df: pd.DataFrame,
    transfer_proposals_df: pd.DataFrame,
    reference_date: pd.Timestamp,
    unmet_gaps_df: pd.DataFrame | None = None,
    include_pending_transfers: bool = False,
    service_level_z: float = 1.65,
    target_cover_days: int = 45,
) -> pd.DataFrame:
    """Generate supplier procurement recommendations using demand, stock, and lead times.

    Args:
        stockout_risk_df: Output of `predict_stockouts`.
        medicines_df: Medicine catalog with lead times, MOQ, and `unit_cost_inr`.
        pending_orders_df: Open purchase orders with `expected_arrival_date`.
        transfer_proposals_df: Output of `propose_transfers` / `propose_transfers_with_gaps`.
        reference_date: Snapshot date representing "today".
        unmet_gaps_df: Optional unmet shortage table from `propose_transfers_with_gaps`.
        include_pending_transfers: If False (default), unapproved transfers are ignored
            in net inventory position; if True, they count as inbound stock.
        service_level_z: Normal z-score for safety stock (1.65 ~ 95% service level).
        target_cover_days: Target days of supply beyond supplier lead time.

    Returns:
        DataFrame of procurement recommendations and transfer-covered statuses.
    """
    columns = [
        "facility_id",
        "facility_name",
        "medicine_id",
        "medicine_name",
        "criticality",
        "risk_level",
        "usable_stock",
        "inbound_po_qty",
        "pending_transfer_in_qty",
        "avg_daily_demand",
        "days_until_stockout",
        "supplier_lead_time_days",
        "min_order_qty",
        "safety_stock",
        "reorder_point",
        "recommended_order_qty",
        "estimated_cost_inr",
        "order_by_date",
        "expected_gap_days",
        "late_order_flag",
        "urgency",
        "fulfilment_path",
        "reason",
    ]
    if stockout_risk_df.empty or medicines_df.empty:
        return pd.DataFrame(columns=columns)

    ref_ts = pd.Timestamp(reference_date).normalize()
    med_lookup = medicines_df.set_index("medicine_id").to_dict(orient="index")

    # Aggregate open POs arriving within each medicine's planning horizon.
    po_by_pair: dict[tuple[str, str], int] = {}
    if not pending_orders_df.empty:
        po_df = pending_orders_df.copy()
        po_df["arrival_dt"] = pd.to_datetime(po_df["expected_arrival_date"]).dt.normalize()
        for _, po in po_df.iterrows():
            med_id = str(po["medicine_id"])
            lead_days = int(med_lookup.get(med_id, {}).get("supplier_lead_time_days", 14))
            cutoff = ref_ts + timedelta(days=target_cover_days + lead_days)
            if pd.Timestamp(po["arrival_dt"]) <= cutoff:
                key = (str(po["facility_id"]), med_id)
                po_by_pair[key] = po_by_pair.get(key, 0) + int(po["quantity_ordered"])

    # Aggregate inbound transfer proposal units (excluding Rejected proposals).
    pending_trf_by_pair: dict[tuple[str, str], int] = {}
    approved_trf_by_pair: dict[tuple[str, str], int] = {}
    if not transfer_proposals_df.empty:
        for _, trf in transfer_proposals_df.iterrows():
            status = str(trf.get("status", "Pending approval"))
            if status == "Rejected":
                continue
            key = (str(trf["dest_facility_id"]), str(trf["medicine_id"]))
            qty = int(trf["proposed_qty"])
            if status == "Approved":
                approved_trf_by_pair[key] = approved_trf_by_pair.get(key, 0) + qty
            else:
                pending_trf_by_pair[key] = pending_trf_by_pair.get(key, 0) + qty

    gap_pairs: set[tuple[str, str]] = set()
    if unmet_gaps_df is not None and not unmet_gaps_df.empty:
        gap_pairs = set(zip(unmet_gaps_df["facility_id"], unmet_gaps_df["medicine_id"]))

    rows: list[dict[str, object]] = []
    for _, row in stockout_risk_df.iterrows():
        fac_id = str(row["facility_id"])
        med_id = str(row["medicine_id"])
        key = (fac_id, med_id)
        med_info = med_lookup.get(med_id)
        if med_info is None:
            continue

        avg_daily = max(0.0, float(row["avg_daily_demand"]))
        demand_std = max(0.0, float(row["demand_std"]))
        usable_stock = int(row["usable_stock"])
        days_out = float(row["days_until_stockout"])
        risk_level = str(row["risk_level"])

        lead_time = max(1, int(med_info["supplier_lead_time_days"]))
        moq = max(1, int(med_info["min_order_qty"]))
        unit_cost_inr = float(med_info["unit_cost_inr"])

        safety_stock = round(service_level_z * demand_std * math.sqrt(lead_time), 1)
        reorder_point = round((avg_daily * lead_time) + safety_stock, 1)

        inbound_po = po_by_pair.get(key, 0)
        pending_trf = pending_trf_by_pair.get(key, 0)
        approved_trf = approved_trf_by_pair.get(key, 0)
        counted_trf = approved_trf + (pending_trf if include_pending_transfers else 0)
        net_position = usable_stock + inbound_po + counted_trf

        is_shortage = risk_level in {"Critical", "High", "Medium"}
        has_unmet_gap = key in gap_pairs
        fully_covered_by_transfer = (
            unmet_gaps_df is not None
            and is_shortage
            and not has_unmet_gap
            and (pending_trf + approved_trf) > 0
        )

        # Skip pairs with ample stock unless a transfer is covering an active shortage.
        if net_position > reorder_point and not has_unmet_gap and not fully_covered_by_transfer:
            continue

        if fully_covered_by_transfer:
            recommended_qty = 0
            fulfilment_path = FULFILMENT_TRANSFER_COVERED
            expected_gap_days = 0.0
            late_order_flag = False
        else:
            target_stock = (avg_daily * (target_cover_days + lead_time)) + safety_stock
            raw_qty = max(0.0, target_stock - net_position)
            if raw_qty <= 0.0 and not has_unmet_gap:
                continue
            if raw_qty <= 0.0:
                recommended_qty = 0
            else:
                recommended_qty = math.ceil(raw_qty / moq) * moq

            fulfilment_path = (
                FULFILMENT_ORDER_GAP if has_unmet_gap else FULFILMENT_ROUTINE_REORDER
            )
            if recommended_qty > 0 and float(lead_time) > days_out:
                late_order_flag = True
                expected_gap_days = round(float(lead_time) - days_out, 1)
            else:
                late_order_flag = False
                expected_gap_days = 0.0

        stockout_str = row["predicted_stockout_date"]
        if stockout_str is not None and pd.notna(stockout_str):
            stockout_dt = pd.Timestamp(stockout_str).normalize()
        else:
            est_days = min(3650, round(days_out))
            stockout_dt = ref_ts + timedelta(days=est_days)

        order_by_dt = max(ref_ts, stockout_dt - timedelta(days=lead_time))
        order_by_str = order_by_dt.strftime("%Y-%m-%d")
        estimated_cost_inr = round(recommended_qty * unit_cost_inr, 2)

        urgency = _determine_urgency(
            order_by_dt=order_by_dt,
            ref_ts=ref_ts,
            risk_level=risk_level,
            late_order_flag=late_order_flag,
            has_unmet_gap=has_unmet_gap,
            recommended_qty=recommended_qty,
        )

        reason = _build_procurement_reason(
            facility_name=str(row["facility_name"]),
            medicine_name=str(row["medicine_name"]),
            usable_stock=usable_stock,
            inbound_po_qty=inbound_po,
            pending_transfer_in_qty=pending_trf + approved_trf,
            include_pending_transfers=include_pending_transfers,
            avg_daily_demand=avg_daily,
            lead_time_days=lead_time,
            safety_stock=safety_stock,
            reorder_point=reorder_point,
            recommended_qty=recommended_qty,
            estimated_cost_inr=estimated_cost_inr,
            order_by_str=order_by_str,
            fulfilment_path=fulfilment_path,
            late_order_flag=late_order_flag,
        )

        rows.append(
            {
                "facility_id": fac_id,
                "facility_name": str(row["facility_name"]),
                "medicine_id": med_id,
                "medicine_name": str(row["medicine_name"]),
                "criticality": str(row["criticality"]),
                "risk_level": risk_level,
                "usable_stock": usable_stock,
                "inbound_po_qty": inbound_po,
                "pending_transfer_in_qty": pending_trf + approved_trf,
                "avg_daily_demand": round(avg_daily, 2),
                "days_until_stockout": round(days_out, 1),
                "supplier_lead_time_days": lead_time,
                "min_order_qty": moq,
                "safety_stock": safety_stock,
                "reorder_point": reorder_point,
                "recommended_order_qty": recommended_qty,
                "estimated_cost_inr": estimated_cost_inr,
                "order_by_date": order_by_str,
                "expected_gap_days": expected_gap_days,
                "late_order_flag": late_order_flag,
                "urgency": urgency,
                "fulfilment_path": fulfilment_path,
                "reason": reason,
            }
        )

    result = pd.DataFrame(rows, columns=columns)
    if not result.empty:
        result["_urg_rank"] = result["urgency"].map(lambda u: URGENCY_RANK.get(str(u), 9))
        result = (
            result.sort_values(
                by=["_urg_rank", "days_until_stockout", "estimated_cost_inr"],
                ascending=[True, True, False],
            )
            .drop(columns=["_urg_rank"])
            .reset_index(drop=True)
        )
    return result
