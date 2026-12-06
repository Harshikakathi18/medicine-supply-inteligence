"""Lead-time- and safety-stock-driven procurement recommendation engine.

Pure, typed functions over DataFrames that compute safety stock, reorder points,
MOQ-rounded order quantities (both backup without unapproved transfers and
transfer-adjusted `order_qty_if_transfers_approved`), order deadlines, late-order
bridging alerts, high-value order reviews, and fulfilment path classification.
"""

from __future__ import annotations

import math
from datetime import timedelta

import pandas as pd

from engine.formatting import format_inr

FULFILMENT_ORDER_GAP = "Order now: no transfer feasible"
FULFILMENT_MEDIUM_NOT_APPLICABLE = "Order: transfer not applicable (Medium risk)"
FULFILMENT_TRANSFER_BACKUP = "Transfer proposed: backup order shown"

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
    escalate_for_gap: bool,
    headline_qty: int,
) -> str:
    """Classify order urgency into Immediate, This week, or Planned."""
    if headline_qty <= 0:
        return "Planned"

    days_to_order = (order_by_dt - ref_ts).days
    if late_order_flag or risk_level == "Critical" or days_to_order <= 2:
        urgency = "Immediate"
    elif risk_level == "High" or days_to_order <= 7:
        urgency = "This week"
    else:
        urgency = "Planned"

    if escalate_for_gap:
        urgency = _raise_urgency(urgency)
    return urgency


def _moq_round_up(raw_qty: float, moq: int) -> int:
    """Round a positive order quantity up to the nearest multiple of MOQ."""
    if raw_qty <= 0.0:
        return 0
    return math.ceil(raw_qty / moq) * moq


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
    recommended_order_qty: int,
    order_qty_if_transfers_approved: int,
    headline_order_qty: int,
    estimated_cost_inr: float,
    order_by_str: str,
    fulfilment_path: str,
    late_order_flag: bool,
    high_value_flag: bool,
) -> str:
    """Construct a plain-English explanation with real numbers and INR formatting."""
    po_note = f", {inbound_po_qty} inbound PO units" if inbound_po_qty > 0 else ""

    if fulfilment_path == FULFILMENT_TRANSFER_BACKUP:
        if include_pending_transfers:
            path_note = (
                f"Pending transfers ({pending_transfer_in_qty} units) are assumed approved, "
                f"reducing headline order from backup {recommended_order_qty} to "
                f"{headline_order_qty} units ({format_inr(estimated_cost_inr)})."
            )
        else:
            path_note = (
                f"Pending transfers ({pending_transfer_in_qty} units) cover this shortage once approved "
                f"(reducing order to {order_qty_if_transfers_approved} units); staging backup PO of "
                f"{recommended_order_qty} units ({format_inr(estimated_cost_inr)}) by {order_by_str}."
            )
    elif fulfilment_path == FULFILMENT_MEDIUM_NOT_APPLICABLE:
        path_note = (
            f"Transfer not applicable for Medium risk (>14d cover). Order {headline_order_qty} units "
            f"({format_inr(estimated_cost_inr)}) by {order_by_str}."
        )
    else:
        trf_note = (
            f" ({pending_transfer_in_qty} pending transfer units reduce order to {order_qty_if_transfers_approved} if approved)"
            if pending_transfer_in_qty > 0
            else ""
        )
        path_note = (
            f"No transfer fully resolves this shortage{trf_note}. Order {headline_order_qty} units "
            f"({format_inr(estimated_cost_inr)}) by {order_by_str}."
        )

    late_note = (
        " Order will arrive after stockout: bridge with a transfer or an expedited order."
        if late_order_flag
        else ""
    )
    high_val_note = (
        " High-value order: review before approving."
        if high_value_flag
        else ""
    )
    return (
        f"{facility_name} holds {usable_stock} usable units of {medicine_name}{po_note} "
        f"against a reorder point of {reorder_point:.1f} units (safety stock {safety_stock:.1f}, "
        f"{lead_time_days}d lead time, {avg_daily_demand:.2f}/day demand). "
        f"{path_note}{late_note}{high_val_note}"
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

    `recommended_order_qty` is always computed assuming NO unapproved transfers.
    `order_qty_if_transfers_approved` gives the reduced quantity if pending transfers
    are approved. `include_pending_transfers` selects which value drives
    `headline_order_qty` and `estimated_cost_inr`.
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
        "order_qty_if_transfers_approved",
        "headline_order_qty",
        "estimated_cost_inr",
        "order_by_date",
        "expected_gap_days",
        "late_order_flag",
        "high_value_flag",
        "urgency",
        "fulfilment_path",
        "reason",
    ]
    if stockout_risk_df.empty or medicines_df.empty:
        return pd.DataFrame(columns=columns)

    ref_ts = pd.Timestamp(reference_date).normalize()
    med_lookup = medicines_df.set_index("medicine_id").to_dict(orient="index")

    # Aggregate open POs arriving within planning window.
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

    # Aggregate inbound transfer proposals (excluding Rejected).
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

    gap_lookup: dict[tuple[str, str], dict[str, object]] = {}
    if unmet_gaps_df is not None and not unmet_gaps_df.empty:
        for _, g in unmet_gaps_df.iterrows():
            gap_lookup[(str(g["facility_id"]), str(g["medicine_id"]))] = g.to_dict()

    draft_rows: list[dict[str, object]] = []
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

        net_no_unapproved = usable_stock + inbound_po + approved_trf
        net_with_pending = net_no_unapproved + pending_trf

        is_shortage = risk_level in {"Critical", "High", "Medium"}
        gap_info = gap_lookup.get(key)
        has_unmet_gap = gap_info is not None
        fully_covered_by_transfer = (
            unmet_gaps_df is not None
            and is_shortage
            and not has_unmet_gap
            and (pending_trf + approved_trf) > 0
        )

        # Skip ample-stock pairs that are not below reorder point and not active transfer targets.
        if net_no_unapproved > reorder_point and not has_unmet_gap and not fully_covered_by_transfer:
            continue

        target_stock = (avg_daily * (target_cover_days + lead_time)) + safety_stock
        raw_qty_no_trf = max(0.0, target_stock - net_no_unapproved)
        recommended_order_qty = _moq_round_up(raw_qty_no_trf, moq)

        # If pending transfers cover above reorder point, no transfer-adjusted PO is needed.
        if net_with_pending > reorder_point:
            order_qty_if_transfers_approved = 0
        else:
            raw_qty_with_trf = max(0.0, target_stock - net_with_pending)
            order_qty_if_transfers_approved = _moq_round_up(raw_qty_with_trf, moq)

        headline_qty = (
            order_qty_if_transfers_approved if include_pending_transfers else recommended_order_qty
        )

        # Classify fulfilment path cleanly into the 3 explicit categories.
        if fully_covered_by_transfer:
            fulfilment_path = FULFILMENT_TRANSFER_BACKUP
            escalate_gap = False
        elif risk_level == "Medium" and (pending_trf + approved_trf) == 0:
            fulfilment_path = FULFILMENT_MEDIUM_NOT_APPLICABLE
            escalate_gap = False
        else:
            fulfilment_path = FULFILMENT_ORDER_GAP
            escalate_gap = has_unmet_gap

        if headline_qty == 0 and recommended_order_qty == 0 and not fully_covered_by_transfer:
            continue

        if headline_qty > 0 and float(lead_time) > days_out:
            late_order_flag = True
            expected_gap_days = round(float(lead_time) - days_out, 1)
        else:
            late_order_flag = False
            expected_gap_days = 0.0

        stockout_str = row["predicted_stockout_date"]
        if stockout_str is not None and pd.notna(stockout_str):
            stockout_dt = pd.Timestamp(stockout_str).normalize()
        else:
            stockout_dt = ref_ts + timedelta(days=min(3650, round(days_out)))

        order_by_dt = max(ref_ts, stockout_dt - timedelta(days=lead_time))
        order_by_str = order_by_dt.strftime("%Y-%m-%d")
        estimated_cost_inr = round(headline_qty * unit_cost_inr, 2)

        urgency = _determine_urgency(
            order_by_dt=order_by_dt,
            ref_ts=ref_ts,
            risk_level=risk_level,
            late_order_flag=late_order_flag,
            escalate_for_gap=escalate_gap,
            headline_qty=headline_qty,
        )

        draft_rows.append(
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
                "recommended_order_qty": recommended_order_qty,
                "order_qty_if_transfers_approved": order_qty_if_transfers_approved,
                "headline_order_qty": headline_qty,
                "estimated_cost_inr": estimated_cost_inr,
                "order_by_date": order_by_str,
                "expected_gap_days": expected_gap_days,
                "late_order_flag": late_order_flag,
                "high_value_flag": False,
                "urgency": urgency,
                "fulfilment_path": fulfilment_path,
                "reason": "",
            }
        )

    total_cost_inr = sum(float(r["estimated_cost_inr"]) for r in draft_rows)
    for r in draft_rows:
        high_value = total_cost_inr > 0.0 and float(r["estimated_cost_inr"]) > 0.10 * total_cost_inr
        r["high_value_flag"] = high_value
        r["reason"] = _build_procurement_reason(
            facility_name=str(r["facility_name"]),
            medicine_name=str(r["medicine_name"]),
            usable_stock=int(r["usable_stock"]),
            inbound_po_qty=int(r["inbound_po_qty"]),
            pending_transfer_in_qty=int(r["pending_transfer_in_qty"]),
            include_pending_transfers=include_pending_transfers,
            avg_daily_demand=float(r["avg_daily_demand"]),
            lead_time_days=int(r["supplier_lead_time_days"]),
            safety_stock=float(r["safety_stock"]),
            reorder_point=float(r["reorder_point"]),
            recommended_order_qty=int(r["recommended_order_qty"]),
            order_qty_if_transfers_approved=int(r["order_qty_if_transfers_approved"]),
            headline_order_qty=int(r["headline_order_qty"]),
            estimated_cost_inr=float(r["estimated_cost_inr"]),
            order_by_str=str(r["order_by_date"]),
            fulfilment_path=str(r["fulfilment_path"]),
            late_order_flag=bool(r["late_order_flag"]),
            high_value_flag=high_value,
        )

    result = pd.DataFrame(draft_rows, columns=columns)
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
