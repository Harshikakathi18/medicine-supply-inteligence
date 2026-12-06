"""Transit-time-, distance-, cold-chain-, and expiry-aware transfer proposal engine.

Pure, typed functions over DataFrames that match surplus inventory batches to
predicted shortages using a greedy priority ranking. Supports:
- "Expiry rescue" (from projected waste; donor keeps >=21 days cover)
- "Shortage cover" (for Critical/High <=14d destinations; donor is not Critical/High
  and keeps >=30 days cover)
- Balanced multi-trip splitting with shared `transfer_id`
- Unmet shortage gap diagnostics with plain-English reasons

All outputs are strictly proposals with status="Pending approval".
"""

from __future__ import annotations

import math
from datetime import timedelta

import pandas as pd

from engine.formatting import format_inr

EARTH_RADIUS_KM = 6371.0
EXPIRY_RESCUE = "Expiry rescue"
SHORTAGE_COVER = "Shortage cover"


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two coordinates."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return EARTH_RADIUS_KM * c


def _split_evenly(total_qty: int, max_units_per_trip: int) -> list[int]:
    """Split total_qty into the fewest trips as evenly as possible (no tiny tail)."""
    cap = max(1, int(max_units_per_trip))
    n_trips = math.ceil(total_qty / cap)
    base, rem = divmod(total_qty, n_trips)
    return [base + (1 if idx < rem else 0) for idx in range(n_trips)]


def _build_transfer_reason(
    transfer_type: str,
    medicine_name: str,
    batch_id: str,
    source_name: str,
    dest_name: str,
    proposed_qty: int,
    trip_no: int,
    trips_total: int,
    distance_km: float,
    transit_days: int,
    arrival_str: str,
    dest_days_until_stockout: float,
    days_to_expiry: int,
    waste_prevented_inr: float,
    cold_chain_required: bool,
) -> str:
    """Build a plain-English explanation for a transfer proposal row."""
    trip_note = f" (trip {trip_no} of {trips_total})" if trips_total > 1 else ""
    cold_note = " Cold-chain transport required." if cold_chain_required else ""
    if transfer_type == EXPIRY_RESCUE:
        purpose_note = (
            f" Rescues expiring stock worth {format_inr(waste_prevented_inr)} at {source_name}."
        )
    else:
        purpose_note = f" Rebalances surplus stock from {source_name} (30d+ cover retained)."
    return (
        f"[{transfer_type}] Propose transferring {proposed_qty} units{trip_note} of "
        f"{medicine_name} (batch {batch_id}, {days_to_expiry} days to expiry) from "
        f"{source_name} to {dest_name} ({distance_km:.1f} km, ~{transit_days}d transit, "
        f"arriving {arrival_str}) before {dest_name} stocks out in "
        f"{dest_days_until_stockout:.1f} days.{purpose_note}{cold_note}"
    )


def _diagnose_gap_reason(
    dest_fac: str,
    dest_name: str,
    med_id: str,
    med_name: str,
    dest_days_out: float,
    usable_stock: int,
    target_deficit: int,
    covered_qty: int,
    unmet_qty: int,
    stockout_risk_df: pd.DataFrame,
    expiry_risk_df: pd.DataFrame,
    facilities_df: pd.DataFrame,
    medicines_df: pd.DataFrame,
    donor_allocated_to: dict[tuple[str, str], list[tuple[str, int]]],
    max_distance_km: float,
    cold_chain_max_distance_km: float,
    min_remaining_shelf_life_days: int,
    avg_transit_speed_km_per_day: float,
) -> str:
    """Explain in plain English why a shortage was uncovered or only partially covered."""
    if usable_stock <= 0 or dest_days_out <= 0.0:
        return (
            f"{dest_name} already has 0 usable units of {med_name} (immediate stockout). "
            f"Any inter-facility transfer takes at least 1 day and arrives after stockout; "
            f"emergency procurement or local sourcing is required for {unmet_qty} units."
        )

    if covered_qty > 0:
        return (
            f"Transfers cover {covered_qty} of {target_deficit} needed units of {med_name} "
            f"at {dest_name} ({dest_days_out:.1f} days to stockout), leaving {unmet_qty} units "
            f"unmet because nearby donor surplus above required cover or batch expiry limits were exhausted."
        )

    fac_lookup = facilities_df.set_index("facility_id").to_dict(orient="index")
    med_info = medicines_df.set_index("medicine_id").to_dict(orient="index").get(med_id, {})
    cold_chain = bool(med_info.get("cold_chain_required", False))
    eff_max_dist = (
        min(max_distance_km, cold_chain_max_distance_km) if cold_chain else max_distance_km
    )
    dest_coords = fac_lookup.get(dest_fac, {})

    med_stocks = stockout_risk_df[
        (stockout_risk_df["medicine_id"] == med_id) & (stockout_risk_df["facility_id"] != dest_fac)
    ]
    med_batches = expiry_risk_df[
        (expiry_risk_df["medicine_id"] == med_id) & (expiry_risk_df["facility_id"] != dest_fac)
    ]

    candidate_notes: list[tuple[float, str]] = []
    for _, src in med_stocks.iterrows():
        src_fac = str(src["facility_id"])
        if src_fac not in fac_lookup or not dest_coords:
            continue

        dist = haversine_km(
            float(fac_lookup[src_fac]["latitude"]),
            float(fac_lookup[src_fac]["longitude"]),
            float(dest_coords["latitude"]),
            float(dest_coords["longitude"]),
        )
        transit = max(1, math.ceil(dist / max(1.0, avg_transit_speed_km_per_day)))
        src_usable = int(src["usable_stock"])
        src_demand = float(src["avg_daily_demand"])
        src_risk = str(src["risk_level"])

        has_waste = bool(
            (
                (med_batches["facility_id"] == src_fac)
                & (med_batches["projected_waste_units"] > 0)
                & (med_batches["days_to_expiry"] > min_remaining_shelf_life_days)
            ).any()
        )
        allocs = donor_allocated_to.get((src_fac, med_id), [])

        if dist > eff_max_dist:
            if cold_chain:
                blocker = f"beyond {cold_chain_max_distance_km:.0f} km cold-chain cap"
            else:
                blocker = f"beyond {max_distance_km:.0f} km range"
        elif float(transit) >= dest_days_out:
            blocker = f"beyond {dest_days_out:.1f}d stockout window ({transit}d transit)"
        elif allocs:
            top_dest = allocs[0][0]
            blocker = f"allocated to a more urgent destination: {top_dest}"
        elif src_risk in {"Critical", "High"} and not has_waste:
            blocker = f"donor is {src_risk}"
        elif src_usable - math.ceil(30 * src_demand) <= 0 and not (
            has_waste and src_usable - math.ceil(21 * src_demand) > 0
        ):
            blocker = "donor cover exhausted"
        else:
            blocker = "donor cover exhausted"

        candidate_notes.append((dist, f"{src_fac} ({dist:.0f} km): {blocker}"))

    if not candidate_notes:
        return (
            f"No candidate donor facilities exist for {med_name} to cover {dest_name}'s "
            f"{unmet_qty}-unit deficit."
        )
    candidate_notes.sort(key=lambda item: item[0])
    detail = "; ".join(note for _, note in candidate_notes)
    return (
        f"No transfer feasible for {med_name} at {dest_name} ({dest_days_out:.1f}d to stockout, "
        f"{unmet_qty} units needed): {detail}."
    )


def propose_transfers_with_gaps(
    stockout_risk_df: pd.DataFrame,
    expiry_risk_df: pd.DataFrame,
    facilities_df: pd.DataFrame,
    medicines_df: pd.DataFrame,
    reference_date: pd.Timestamp,
    max_distance_km: float = 250.0,
    cold_chain_max_distance_km: float = 120.0,
    max_units_per_trip: int = 50,
    min_expiry_rescue_cover_days: int = 21,
    min_shortage_cover_days: int = 30,
    min_remaining_shelf_life_days: int = 14,
    avg_transit_speed_km_per_day: float = 120.0,
    min_transfer_units: int = 5,
    target_dest_cover_days: int = 30,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate transfer proposals and report shortages not fully fixed by transfers.

    Returns:
        Tuple of (proposals_df, unmet_gaps_df).
    """
    proposal_cols = [
        "proposal_id",
        "transfer_id",
        "trip_no",
        "trips_total",
        "transfer_type",
        "medicine_id",
        "medicine_name",
        "cold_chain_required",
        "batch_id",
        "batch_expiry_date",
        "days_to_expiry",
        "source_facility_id",
        "source_facility_name",
        "dest_facility_id",
        "dest_facility_name",
        "distance_km",
        "estimated_transit_days",
        "estimated_arrival_date",
        "proposed_qty",
        "dest_days_until_stockout",
        "estimated_waste_prevented_value_inr",
        "priority_score",
        "status",
        "reason",
    ]
    gap_cols = [
        "facility_id",
        "facility_name",
        "medicine_id",
        "medicine_name",
        "criticality",
        "risk_level",
        "usable_stock",
        "avg_daily_demand",
        "days_until_stockout",
        "predicted_stockout_date",
        "target_deficit_units",
        "covered_by_transfers_units",
        "unmet_deficit_units",
        "coverage_status",
        "reason",
    ]

    if stockout_risk_df.empty or expiry_risk_df.empty:
        return pd.DataFrame(columns=proposal_cols), pd.DataFrame(columns=gap_cols)

    ref_ts = pd.Timestamp(reference_date).normalize()
    fac_lookup = facilities_df.set_index("facility_id").to_dict(orient="index")
    med_lookup = medicines_df.set_index("medicine_id").to_dict(orient="index")
    stock_lookup = stockout_risk_df.set_index(["facility_id", "medicine_id"]).to_dict(orient="index")

    # Track all at-risk pairs for gap reporting, and feasible transfer destinations.
    all_shortages: dict[tuple[str, str], dict[str, object]] = {}
    dest_deficits: dict[tuple[str, str], int] = {}

    for _, row in stockout_risk_df.iterrows():
        risk = str(row["risk_level"])
        if risk not in {"Critical", "High", "Medium"}:
            continue

        avg_daily = float(row["avg_daily_demand"])
        usable = int(row["usable_stock"])
        deficit = max(0, math.ceil(target_dest_cover_days * avg_daily - usable))
        if deficit <= 0 or avg_daily <= 1e-9:
            continue

        key = (str(row["facility_id"]), str(row["medicine_id"]))
        stockout_str = row["predicted_stockout_date"]
        stockout_dt = (
            pd.Timestamp(stockout_str).normalize()
            if stockout_str is not None and pd.notna(stockout_str)
            else None
        )
        all_shortages[key] = {
            "facility_id": str(row["facility_id"]),
            "facility_name": str(row["facility_name"]),
            "medicine_id": str(row["medicine_id"]),
            "medicine_name": str(row["medicine_name"]),
            "criticality": str(row["criticality"]),
            "risk_level": risk,
            "usable_stock": usable,
            "avg_daily_demand": avg_daily,
            "days_until_stockout": float(row["days_until_stockout"]),
            "predicted_stockout_date": stockout_str,
            "stockout_dt": stockout_dt,
            "target_deficit_units": deficit,
        }
        if stockout_dt is not None and stockout_dt > ref_ts and deficit >= min_transfer_units:
            dest_deficits[key] = deficit

    # Track cumulative exports per donor (fac_id, med_id) against both cover rules:
    # - Expiry rescue requires keeping >= 21d cover (max_export_21).
    # - Shortage cover requires keeping >= 30d cover (max_export_30) and donor not Critical/High.
    donor_usable: dict[tuple[str, str], int] = {}
    donor_demand: dict[tuple[str, str], float] = {}
    donor_risk: dict[tuple[str, str], str] = {}
    donor_exported: dict[tuple[str, str], int] = {}
    donor_max_21: dict[tuple[str, str], int] = {}
    donor_max_30: dict[tuple[str, str], int] = {}

    for (fac_id, med_id), info in stock_lookup.items():
        key = (str(fac_id), str(med_id))
        usable = int(info["usable_stock"])
        demand = float(info["avg_daily_demand"])
        donor_usable[key] = usable
        donor_demand[key] = demand
        donor_risk[key] = str(info["risk_level"])
        donor_exported[key] = 0
        donor_max_21[key] = max(0, math.floor(usable - min_expiry_rescue_cover_days * demand))
        donor_max_30[key] = max(0, math.floor(usable - min_shortage_cover_days * demand))

    # Mutable per-batch remaining quantity and remaining projected waste units.
    batch_remaining: dict[str, int] = {}
    batch_waste_remaining: dict[str, int] = {}
    eligible_batches: list[dict[str, object]] = []

    for _, b in expiry_risk_df.iterrows():
        days_left = int(b["days_to_expiry"])
        qty = int(b["quantity_on_hand"])
        fac_id = str(b["facility_id"])
        med_id = str(b["medicine_id"])
        if days_left <= min_remaining_shelf_life_days or qty < min_transfer_units:
            continue
        if donor_max_21.get((fac_id, med_id), 0) < min_transfer_units:
            continue

        batch_id = str(b["batch_id"])
        waste_int = max(0, min(qty, math.floor(float(b["projected_waste_units"]))))
        batch_remaining[batch_id] = qty
        batch_waste_remaining[batch_id] = waste_int
        eligible_batches.append(
            {
                "batch_id": batch_id,
                "facility_id": fac_id,
                "facility_name": str(b["facility_name"]),
                "medicine_id": med_id,
                "expiry_date": str(b["expiry_date"]),
                "days_to_expiry": days_left,
                "waste_int": waste_int,
            }
        )

    dests_by_med: dict[str, list[str]] = {}
    for d_fac, d_med in dest_deficits:
        dests_by_med.setdefault(d_med, []).append(d_fac)

    # Build candidate transfer modes: Expiry rescue first (higher priority), then Shortage cover.
    candidates: list[dict[str, object]] = []
    for batch in eligible_batches:
        src_fac = str(batch["facility_id"])
        med_id = str(batch["medicine_id"])
        dest_facs = dests_by_med.get(med_id, [])
        if not dest_facs or src_fac not in fac_lookup:
            continue

        med_info = med_lookup.get(med_id, {})
        med_name = str(med_info.get("medicine_name", med_id))
        cold_chain = bool(med_info.get("cold_chain_required", False))
        unit_cost_inr = float(med_info.get("unit_cost_inr", 0.0))
        eff_max_dist = (
            min(max_distance_km, cold_chain_max_distance_km) if cold_chain else max_distance_km
        )

        src_coords = fac_lookup[src_fac]
        days_left = int(batch["days_to_expiry"])
        src_key = (src_fac, med_id)
        src_risk = donor_risk.get(src_key, "Low")
        can_expiry_rescue = int(batch["waste_int"]) >= min_transfer_units
        can_shortage_cover = (
            src_risk not in {"Critical", "High"}
            and donor_max_30.get(src_key, 0) >= min_transfer_units
        )

        if not (can_expiry_rescue or can_shortage_cover):
            continue

        for dest_fac in dest_facs:
            if dest_fac == src_fac or dest_fac not in fac_lookup:
                continue

            dest_coords = fac_lookup[dest_fac]
            dist_km = haversine_km(
                float(src_coords["latitude"]),
                float(src_coords["longitude"]),
                float(dest_coords["latitude"]),
                float(dest_coords["longitude"]),
            )
            if dist_km > eff_max_dist:
                continue

            transit_days = max(1, math.ceil(dist_km / max(1.0, avg_transit_speed_km_per_day)))
            remaining_after_transit = days_left - transit_days
            if remaining_after_transit < min_remaining_shelf_life_days:
                continue

            d_info = all_shortages[(dest_fac, med_id)]
            arrival_dt = ref_ts + timedelta(days=transit_days)
            stockout_dt = pd.Timestamp(d_info["stockout_dt"]).normalize()
            # Gate: arrival must be before the destination's predicted stockout date.
            if arrival_dt >= stockout_dt:
                continue

            dest_daily = float(d_info["avg_daily_demand"])
            dest_consumable_cap = math.floor(remaining_after_transit * dest_daily)
            if dest_consumable_cap < min_transfer_units:
                continue

            dest_days_out = float(d_info["days_until_stockout"])
            dest_risk = str(d_info["risk_level"])
            urgency_score = 45.0 * max(0.0, 1.0 - dest_days_out / 30.0)
            fefo_score = 10.0 * max(0.0, 1.0 - min(days_left, 180) / 180.0)
            proximity_score = 20.0 * max(0.0, 1.0 - dist_km / max(1.0, eff_max_dist))

            common = {
                "medicine_id": med_id,
                "medicine_name": med_name,
                "cold_chain_required": cold_chain,
                "unit_cost_inr": unit_cost_inr,
                "batch_id": str(batch["batch_id"]),
                "batch_expiry_date": str(batch["expiry_date"]),
                "days_to_expiry": days_left,
                "source_facility_id": src_fac,
                "source_facility_name": str(batch["facility_name"]),
                "dest_facility_id": dest_fac,
                "dest_facility_name": str(d_info["facility_name"]),
                "distance_km": round(dist_km, 1),
                "estimated_transit_days": transit_days,
                "estimated_arrival_date": arrival_dt.strftime("%Y-%m-%d"),
                "dest_days_until_stockout": round(dest_days_out, 1),
                "dest_consumable_cap": dest_consumable_cap,
            }

            if can_expiry_rescue:
                candidates.append(
                    {
                        **common,
                        "transfer_type": EXPIRY_RESCUE,
                        "priority_score": round(urgency_score + 25.0 + fefo_score + proximity_score, 2),
                    }
                )

            # Shortage cover is restricted to Critical/High destinations (<= 14 days).
            if can_shortage_cover and (dest_risk in {"Critical", "High"} or dest_days_out <= 14.0):
                candidates.append(
                    {
                        **common,
                        "transfer_type": SHORTAGE_COVER,
                        "priority_score": round(urgency_score + fefo_score + proximity_score, 2),
                    }
                )

    candidates.sort(
        key=lambda c: (
            -float(c["priority_score"]),
            0 if c["transfer_type"] == EXPIRY_RESCUE else 1,
            int(c["days_to_expiry"]),
            float(c["distance_km"]),
            str(c["batch_id"]),
        )
    )

    proposals: list[dict[str, object]] = []
    covered_by_dest: dict[tuple[str, str], int] = {}
    donor_allocated_to: dict[tuple[str, str], list[tuple[str, int]]] = {}
    transfer_counter = 1

    for cand in candidates:
        med_id = str(cand["medicine_id"])
        src_fac = str(cand["source_facility_id"])
        dest_fac = str(cand["dest_facility_id"])
        batch_id = str(cand["batch_id"])
        t_type = str(cand["transfer_type"])

        dest_need = dest_deficits.get((dest_fac, med_id), 0)
        bat_avail = batch_remaining.get(batch_id, 0)
        cap_before_expiry = int(cand["dest_consumable_cap"])
        src_key = (src_fac, med_id)

        if t_type == EXPIRY_RESCUE:
            src_avail = max(0, donor_max_21[src_key] - donor_exported[src_key])
            type_cap = batch_waste_remaining.get(batch_id, 0)
        else:
            src_avail = max(0, donor_max_30[src_key] - donor_exported[src_key])
            type_cap = bat_avail

        alloc = min(dest_need, src_avail, bat_avail, cap_before_expiry, type_cap)
        if alloc < min_transfer_units:
            continue

        # Deduct from shared pools to prevent double allocation and protect donor cover.
        dest_deficits[(dest_fac, med_id)] -= alloc
        donor_exported[src_key] += alloc
        batch_remaining[batch_id] -= alloc
        covered_by_dest[(dest_fac, med_id)] = covered_by_dest.get((dest_fac, med_id), 0) + alloc
        donor_allocated_to.setdefault(src_key, []).append((dest_fac, alloc))

        if t_type == EXPIRY_RESCUE:
            batch_waste_remaining[batch_id] -= alloc
            total_waste_inr = round(alloc * float(cand["unit_cost_inr"]), 2)
        else:
            total_waste_inr = 0.0

        trip_qtys = _split_evenly(alloc, max_units_per_trip=max_units_per_trip)
        trips_total = len(trip_qtys)
        transfer_id = f"TRF-{transfer_counter:04d}"
        transfer_counter += 1

        # Spread waste-prevented INR proportionally to trip quantity, reconciling final trip.
        allocated_inr = 0.0
        for trip_no, trip_qty in enumerate(trip_qtys, start=1):
            if total_waste_inr <= 0.0:
                trip_waste_inr = 0.0
            elif trip_no < trips_total:
                trip_waste_inr = round(total_waste_inr * (trip_qty / alloc), 2)
                allocated_inr += trip_waste_inr
            else:
                trip_waste_inr = round(total_waste_inr - allocated_inr, 2)

            proposal_id = f"{transfer_id}-T{trip_no}" if trips_total > 1 else transfer_id
            reason = _build_transfer_reason(
                transfer_type=t_type,
                medicine_name=str(cand["medicine_name"]),
                batch_id=batch_id,
                source_name=str(cand["source_facility_name"]),
                dest_name=str(cand["dest_facility_name"]),
                proposed_qty=trip_qty,
                trip_no=trip_no,
                trips_total=trips_total,
                distance_km=float(cand["distance_km"]),
                transit_days=int(cand["estimated_transit_days"]),
                arrival_str=str(cand["estimated_arrival_date"]),
                dest_days_until_stockout=float(cand["dest_days_until_stockout"]),
                days_to_expiry=int(cand["days_to_expiry"]),
                waste_prevented_inr=trip_waste_inr,
                cold_chain_required=bool(cand["cold_chain_required"]),
            )

            proposals.append(
                {
                    "proposal_id": proposal_id,
                    "transfer_id": transfer_id,
                    "trip_no": trip_no,
                    "trips_total": trips_total,
                    "transfer_type": t_type,
                    "medicine_id": med_id,
                    "medicine_name": str(cand["medicine_name"]),
                    "cold_chain_required": bool(cand["cold_chain_required"]),
                    "batch_id": batch_id,
                    "batch_expiry_date": str(cand["batch_expiry_date"]),
                    "days_to_expiry": int(cand["days_to_expiry"]),
                    "source_facility_id": src_fac,
                    "source_facility_name": str(cand["source_facility_name"]),
                    "dest_facility_id": dest_fac,
                    "dest_facility_name": str(cand["dest_facility_name"]),
                    "distance_km": float(cand["distance_km"]),
                    "estimated_transit_days": int(cand["estimated_transit_days"]),
                    "estimated_arrival_date": str(cand["estimated_arrival_date"]),
                    "proposed_qty": trip_qty,
                    "dest_days_until_stockout": float(cand["dest_days_until_stockout"]),
                    "estimated_waste_prevented_value_inr": trip_waste_inr,
                    "priority_score": float(cand["priority_score"]),
                    "status": "Pending approval",
                    "reason": reason,
                }
            )

    gap_rows: list[dict[str, object]] = []
    for key, info in all_shortages.items():
        target_def = int(info["target_deficit_units"])
        covered = covered_by_dest.get(key, 0)
        unmet = max(0, target_def - covered)
        if unmet <= 0:
            continue

        fac_id, med_id = key
        reason = _diagnose_gap_reason(
            dest_fac=fac_id,
            dest_name=str(info["facility_name"]),
            med_id=med_id,
            med_name=str(info["medicine_name"]),
            dest_days_out=float(info["days_until_stockout"]),
            usable_stock=int(info["usable_stock"]),
            target_deficit=target_def,
            covered_qty=covered,
            unmet_qty=unmet,
            stockout_risk_df=stockout_risk_df,
            expiry_risk_df=expiry_risk_df,
            facilities_df=facilities_df,
            medicines_df=medicines_df,
            donor_allocated_to=donor_allocated_to,
            max_distance_km=max_distance_km,
            cold_chain_max_distance_km=cold_chain_max_distance_km,
            min_remaining_shelf_life_days=min_remaining_shelf_life_days,
            avg_transit_speed_km_per_day=avg_transit_speed_km_per_day,
        )
        gap_rows.append(
            {
                "facility_id": fac_id,
                "facility_name": str(info["facility_name"]),
                "medicine_id": med_id,
                "medicine_name": str(info["medicine_name"]),
                "criticality": str(info["criticality"]),
                "risk_level": str(info["risk_level"]),
                "usable_stock": int(info["usable_stock"]),
                "avg_daily_demand": round(float(info["avg_daily_demand"]), 2),
                "days_until_stockout": float(info["days_until_stockout"]),
                "predicted_stockout_date": info["predicted_stockout_date"],
                "target_deficit_units": target_def,
                "covered_by_transfers_units": covered,
                "unmet_deficit_units": unmet,
                "coverage_status": "Uncovered" if covered == 0 else "Partially Covered",
                "reason": reason,
            }
        )

    gaps_df = pd.DataFrame(gap_rows, columns=gap_cols)
    if not gaps_df.empty:
        gaps_df = gaps_df.sort_values(
            by=["days_until_stockout", "unmet_deficit_units"],
            ascending=[True, False],
        ).reset_index(drop=True)

    return pd.DataFrame(proposals, columns=proposal_cols), gaps_df


def propose_transfers(
    stockout_risk_df: pd.DataFrame,
    expiry_risk_df: pd.DataFrame,
    facilities_df: pd.DataFrame,
    medicines_df: pd.DataFrame,
    reference_date: pd.Timestamp,
    max_distance_km: float = 250.0,
    cold_chain_max_distance_km: float = 120.0,
    max_units_per_trip: int = 50,
    min_expiry_rescue_cover_days: int = 21,
    min_shortage_cover_days: int = 30,
    min_remaining_shelf_life_days: int = 14,
    avg_transit_speed_km_per_day: float = 120.0,
    min_transfer_units: int = 5,
    target_dest_cover_days: int = 30,
) -> pd.DataFrame:
    """Return redistribution transfer proposals DataFrame."""
    proposals_df, _ = propose_transfers_with_gaps(
        stockout_risk_df=stockout_risk_df,
        expiry_risk_df=expiry_risk_df,
        facilities_df=facilities_df,
        medicines_df=medicines_df,
        reference_date=reference_date,
        max_distance_km=max_distance_km,
        cold_chain_max_distance_km=cold_chain_max_distance_km,
        max_units_per_trip=max_units_per_trip,
        min_expiry_rescue_cover_days=min_expiry_rescue_cover_days,
        min_shortage_cover_days=min_shortage_cover_days,
        min_remaining_shelf_life_days=min_remaining_shelf_life_days,
        avg_transit_speed_km_per_day=avg_transit_speed_km_per_day,
        min_transfer_units=min_transfer_units,
        target_dest_cover_days=target_dest_cover_days,
    )
    return proposals_df
