"""Batch expiry risk flagging and FEFO waste estimation engine.

Pure, typed functions over DataFrames that allocate forecasted demand across
batches in First-Expired, First-Out (FEFO) order to estimate projected waste,
assign expiry risk tiers, separate already-expired write-offs from preventable
expiry risk, and recommend concrete plain-English actions.
"""

from __future__ import annotations

import pandas as pd

from engine.formatting import format_inr

TIER_ACTIONS: dict[str, str] = {
    "Expired": "Quarantine & Dispose",
    "Critical": "Urgent Redistribution / FEFO Priority",
    "Warning": "Propose Redistribution Transfer",
    "Watch": "Monitor & Enforce FEFO",
    "Healthy": "No Action",
}


def _classify_expiry_tier(
    days_to_expiry: int,
    critical_days: int,
    warning_days: int,
    watch_days: int,
) -> str:
    """Assign an expiry risk tier based on inclusive day thresholds."""
    if days_to_expiry <= 0:
        return "Expired"
    if days_to_expiry <= critical_days:
        return "Critical"
    if days_to_expiry <= warning_days:
        return "Warning"
    if days_to_expiry <= watch_days:
        return "Watch"
    return "Healthy"


def _build_expiry_reason(
    batch_id: str,
    facility_name: str,
    medicine_name: str,
    quantity_on_hand: int,
    days_to_expiry: int,
    expiry_date_str: str,
    avg_daily_demand: float,
    projected_usage: float,
    projected_waste: float,
    value_at_risk_inr: float,
    written_off_value_inr: float,
    expiry_tier: str,
    recommended_action: str,
) -> str:
    """Build a plain-English explanation for a batch expiry assessment."""
    if expiry_tier == "Expired":
        return (
            f"Batch {batch_id} of {medicine_name} at {facility_name} ({quantity_on_hand} units) "
            f"expired on {expiry_date_str} ({abs(days_to_expiry)} days ago), representing "
            f"{format_inr(written_off_value_inr)} in written-off / quarantine value. "
            f"Action: {recommended_action}."
        )
    if projected_waste > 0:
        return (
            f"Batch {batch_id} of {medicine_name} at {facility_name} ({quantity_on_hand} units) "
            f"expires in {days_to_expiry} days ({expiry_date_str}). Under FEFO at "
            f"{avg_daily_demand:.2f} units/day, ~{projected_usage:.1f} units will be used locally, "
            f"leaving ~{projected_waste:.1f} units ({format_inr(value_at_risk_inr)}) at risk of waste. "
            f"Action: {recommended_action}."
        )
    return (
        f"Batch {batch_id} of {medicine_name} at {facility_name} ({quantity_on_hand} units) "
        f"expires in {days_to_expiry} days ({expiry_date_str}) and is projected to be fully "
        f"consumed under FEFO at {avg_daily_demand:.2f} units/day (0 waste). "
        f"Action: {recommended_action}."
    )


def flag_expiring_batches(
    inventory_df: pd.DataFrame,
    forecasts_df: pd.DataFrame,
    medicines_df: pd.DataFrame,
    facilities_df: pd.DataFrame,
    reference_date: pd.Timestamp,
    critical_days: int = 30,
    warning_days: int = 60,
    watch_days: int = 90,
) -> pd.DataFrame:
    """Flag batches nearing expiry and estimate FEFO-adjusted waste and actions.

    Note:
        `value_at_risk_inr` tracks preventable loss on batches still within shelf
        life (`days_to_expiry > 0`). Already-expired batches (`days_to_expiry <= 0`)
        report `value_at_risk_inr = 0.0` and populate `written_off_value_inr`.
    """
    columns = [
        "batch_id",
        "facility_id",
        "facility_name",
        "medicine_id",
        "medicine_name",
        "lot_number",
        "quantity_on_hand",
        "expiry_date",
        "days_to_expiry",
        "avg_daily_demand",
        "projected_usage_before_expiry",
        "projected_waste_units",
        "value_at_risk_inr",
        "written_off_value_inr",
        "expiry_tier",
        "recommended_action",
        "reason",
    ]
    if inventory_df.empty:
        return pd.DataFrame(columns=columns)

    ref_ts = pd.Timestamp(reference_date).normalize()
    inv = inventory_df.copy()
    inv["expiry_dt"] = pd.to_datetime(inv["expiry_date"]).dt.normalize()
    inv["days_to_expiry"] = (inv["expiry_dt"] - ref_ts).dt.days

    if forecasts_df.empty:
        demand_map: dict[tuple[str, str], float] = {}
    else:
        demand_map = (
            forecasts_df.groupby(["facility_id", "medicine_id"])["predicted_daily_demand"]
            .mean()
            .to_dict()
        )

    fac_lookup = facilities_df.set_index("facility_id").to_dict(orient="index")
    med_lookup = medicines_df.set_index("medicine_id").to_dict(orient="index")

    rows: list[dict[str, object]] = []
    for (fac_id, med_id), group in inv.groupby(["facility_id", "medicine_id"], sort=False):
        fac_name = str(fac_lookup.get(fac_id, {}).get("facility_name", fac_id))
        med_info = med_lookup.get(med_id, {})
        med_name = str(med_info.get("medicine_name", med_id))
        unit_cost_inr = float(med_info.get("unit_cost_inr", 0.0))
        avg_daily = max(0.0, float(demand_map.get((fac_id, med_id), 0.0)))

        # Process soonest-expiring batches first so FEFO demand allocation never
        # double-counts dispensing days across sequential batches.
        ordered = group.sort_values(by=["days_to_expiry", "batch_id"], ascending=[True, True])
        t_cursor = 0.0

        for _, batch in ordered.iterrows():
            qty = int(batch["quantity_on_hand"])
            days_left = int(batch["days_to_expiry"])
            exp_str = pd.Timestamp(batch["expiry_dt"]).strftime("%Y-%m-%d")
            tier = _classify_expiry_tier(days_left, critical_days, warning_days, watch_days)
            action = TIER_ACTIONS[tier]

            if qty <= 0:
                projected_usage = 0.0
                projected_waste = 0.0
            elif days_left <= 0:
                # Already expired: cannot be dispensed.
                projected_usage = 0.0
                projected_waste = float(qty)
            elif avg_daily <= 1e-9 or float(days_left) <= t_cursor:
                projected_usage = 0.0
                projected_waste = float(qty)
            else:
                window_days = float(days_left) - t_cursor
                max_consumable = window_days * avg_daily
                projected_usage = min(float(qty), max(0.0, max_consumable))
                projected_waste = max(0.0, float(qty) - projected_usage)
                t_cursor += projected_usage / avg_daily

            projected_usage_r = round(projected_usage, 1)
            projected_waste_r = round(projected_waste, 1)
            total_loss_inr = round(projected_waste_r * unit_cost_inr, 2)

            if tier == "Expired":
                value_at_risk_inr = 0.0
                written_off_value_inr = total_loss_inr
            else:
                value_at_risk_inr = total_loss_inr
                written_off_value_inr = 0.0

            reason = _build_expiry_reason(
                batch_id=str(batch["batch_id"]),
                facility_name=fac_name,
                medicine_name=med_name,
                quantity_on_hand=qty,
                days_to_expiry=days_left,
                expiry_date_str=exp_str,
                avg_daily_demand=avg_daily,
                projected_usage=projected_usage_r,
                projected_waste=projected_waste_r,
                value_at_risk_inr=value_at_risk_inr,
                written_off_value_inr=written_off_value_inr,
                expiry_tier=tier,
                recommended_action=action,
            )

            rows.append(
                {
                    "batch_id": str(batch["batch_id"]),
                    "facility_id": str(fac_id),
                    "facility_name": fac_name,
                    "medicine_id": str(med_id),
                    "medicine_name": med_name,
                    "lot_number": str(batch["lot_number"]),
                    "quantity_on_hand": qty,
                    "expiry_date": exp_str,
                    "days_to_expiry": days_left,
                    "avg_daily_demand": round(avg_daily, 2),
                    "projected_usage_before_expiry": projected_usage_r,
                    "projected_waste_units": projected_waste_r,
                    "value_at_risk_inr": value_at_risk_inr,
                    "written_off_value_inr": written_off_value_inr,
                    "expiry_tier": tier,
                    "recommended_action": action,
                    "reason": reason,
                }
            )

    result = pd.DataFrame(rows, columns=columns)
    if not result.empty:
        result = result.sort_values(
            by=["value_at_risk_inr", "written_off_value_inr", "days_to_expiry"],
            ascending=[False, False, True],
        ).reset_index(drop=True)
    return result
