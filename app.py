"""Streamlit dashboard for the AI Medicine Supply Intelligence Platform."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from data.generator import DEFAULT_REFERENCE_DATE, generate_all_data, load_data
from engine.expiry import flag_expiring_batches
from engine.explainer import build_ai_insight, build_demo_story, rephrase_with_gemini
from engine.forecasting import forecast_demand, predict_stockouts
from engine.formatting import format_inr
from engine.procurement import generate_procurement_recommendations
from engine.transfers import propose_transfers_with_gaps

st.set_page_config(
    page_title="Medicine Supply Intelligence",
    page_icon="💊",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_datasets_cached() -> dict[str, pd.DataFrame]:
    """Load simulated CSV datasets with Streamlit caching."""
    return load_data()


@st.cache_data(show_spinner=False)
def run_forecasts_cached(
    consumption_df: pd.DataFrame,
    ref_date_str: str,
    horizon_days: int,
) -> pd.DataFrame:
    """Run demand forecasting with Streamlit caching."""
    return forecast_demand(
        consumption_df=consumption_df,
        reference_date=pd.Timestamp(ref_date_str),
        horizon_days=horizon_days,
    )


@st.cache_data(show_spinner=False)
def run_supply_pipeline_cached(
    ref_date_str: str,
    horizon_days: int,
    max_distance_km: float,
) -> dict[str, pd.DataFrame]:
    """Run forecasting, expiry, and transfer gap engines with caching."""
    datasets = load_datasets_cached()
    ref_ts = pd.Timestamp(ref_date_str)
    forecasts_df = run_forecasts_cached(
        datasets["daily_consumption"],
        ref_date_str=ref_date_str,
        horizon_days=horizon_days,
    )
    stockouts_df = predict_stockouts(
        forecasts_df=forecasts_df,
        inventory_df=datasets["inventory_batches"],
        medicines_df=datasets["medicines"],
        facilities_df=datasets["facilities"],
        reference_date=ref_ts,
    )
    expiry_df = flag_expiring_batches(
        inventory_df=datasets["inventory_batches"],
        forecasts_df=forecasts_df,
        medicines_df=datasets["medicines"],
        facilities_df=datasets["facilities"],
        reference_date=ref_ts,
    )
    transfers_df, gaps_df = propose_transfers_with_gaps(
        stockout_risk_df=stockouts_df,
        expiry_risk_df=expiry_df,
        facilities_df=datasets["facilities"],
        medicines_df=datasets["medicines"],
        reference_date=ref_ts,
        max_distance_km=max_distance_km,
    )
    return {
        "forecasts": forecasts_df,
        "stockouts": stockouts_df,
        "expiry": expiry_df,
        "transfers": transfers_df,
        "gaps": gaps_df,
    }


def _apply_session_transfer_statuses(
    transfers_df: pd.DataFrame,
    decisions: dict[str, str],
) -> pd.DataFrame:
    """Apply session-state approval decisions onto transfer proposals without mutating inventory."""
    if transfers_df.empty:
        return transfers_df.copy()
    updated = transfers_df.copy()
    updated["status"] = updated["transfer_id"].map(
        lambda tid: decisions.get(str(tid), "Pending approval")
    )
    return updated


def _filter_pair_df(
    df: pd.DataFrame,
    selected_fac_ids: set[str],
    selected_med_ids: set[str],
    fac_col: str = "facility_id",
    med_col: str = "medicine_id",
) -> pd.DataFrame:
    """Filter any facility-medicine DataFrame to the active sidebar selection."""
    if df.empty:
        return df.copy()
    mask = df[fac_col].isin(selected_fac_ids) & df[med_col].isin(selected_med_ids)
    return df[mask].copy()


def _group_transfers_by_id(transfers_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate multi-trip rows into one summary row per transfer_id."""
    if transfers_df.empty:
        return pd.DataFrame()
    grouped_rows: list[dict[str, Any]] = []
    for tid, grp in transfers_df.groupby("transfer_id", sort=False):
        ordered = grp.sort_values("trip_no")
        first = ordered.iloc[0]
        trip_qtys = [str(int(q)) for q in ordered["proposed_qty"]]
        trip_split = " + ".join(trip_qtys) if len(trip_qtys) > 1 else trip_qtys[0]
        grouped_rows.append(
            {
                "transfer_id": str(tid),
                "transfer_type": str(first["transfer_type"]),
                "medicine_id": str(first["medicine_id"]),
                "medicine_name": str(first["medicine_name"]),
                "cold_chain_required": bool(first["cold_chain_required"]),
                "batch_id": str(first["batch_id"]),
                "batch_expiry_date": str(first["batch_expiry_date"]),
                "source_facility_id": str(first["source_facility_id"]),
                "source_facility_name": str(first["source_facility_name"]),
                "dest_facility_id": str(first["dest_facility_id"]),
                "dest_facility_name": str(first["dest_facility_name"]),
                "distance_km": float(first["distance_km"]),
                "estimated_transit_days": int(first["estimated_transit_days"]),
                "estimated_arrival_date": str(first["estimated_arrival_date"]),
                "trips_total": int(first["trips_total"]),
                "total_qty": int(ordered["proposed_qty"].sum()),
                "trip_split": trip_split,
                "dest_days_until_stockout": float(first["dest_days_until_stockout"]),
                "waste_prevented_inr": round(
                    float(ordered["estimated_waste_prevented_value_inr"].sum()), 2
                ),
                "status": str(first["status"]),
                "reason": str(first["reason"]),
            }
        )
    return pd.DataFrame(grouped_rows)


def _render_overview_tab(
    stockouts_f: pd.DataFrame,
    expiry_f: pd.DataFrame,
    grouped_trf_f: pd.DataFrame,
    procurement_f: pd.DataFrame,
    all_stockouts: pd.DataFrame,
    all_expiry: pd.DataFrame,
    all_transfers: pd.DataFrame,
    all_procurement: pd.DataFrame,
) -> None:
    """Render Executive Overview KPIs, Demo Scenario walkthrough, heatmap, and top actions."""
    with st.expander("Demo Scenario: Medicine X Walkthrough (FAC-B -> FAC-A)", expanded=False):
        for step in build_demo_story(
            all_stockouts, all_expiry, all_transfers, all_procurement
        ):
            st.markdown(f"**Step {step['step']} — {step['title']}:** {step['summary']}")

    if stockouts_f.empty and expiry_f.empty:
        st.info("No matching records for the current filters. Adjust sidebar filters to view results.")
        return

    crit_high_count = int(stockouts_f["risk_level"].isin(["Critical", "High"]).sum())
    preventable_risk_inr = float(expiry_f["value_at_risk_inr"].sum()) if not expiry_f.empty else 0.0
    written_off_inr = float(expiry_f["written_off_value_inr"].sum()) if not expiry_f.empty else 0.0

    pending_trf = (
        grouped_trf_f[grouped_trf_f["status"] == "Pending approval"]
        if not grouped_trf_f.empty
        else pd.DataFrame()
    )
    pending_trf_count = len(pending_trf)
    pending_trf_units = int(pending_trf["total_qty"].sum()) if not pending_trf.empty else 0
    rescued_waste_inr = float(grouped_trf_f["waste_prevented_inr"].sum()) if not grouped_trf_f.empty else 0.0

    total_po_cost_inr = float(procurement_f["estimated_cost_inr"].sum()) if not procurement_f.empty else 0.0
    urgent_po_count = (
        int((procurement_f["urgency"] == "Immediate").sum()) if not procurement_f.empty else 0
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Critical & High Stockouts",
        f"{crit_high_count}",
        delta=f"{int((stockouts_f['risk_level'] == 'Critical').sum())} Critical (<=7d)",
        delta_color="inverse",
    )
    c2.metric(
        "Value at Expiry Risk (In Shelf Life)",
        format_inr(preventable_risk_inr),
        delta=f"Written-off / Quarantine: {format_inr(written_off_inr)}",
        delta_color="off",
    )
    c3.metric(
        "Pending Transfer Proposals",
        f"{pending_trf_count} ({pending_trf_units} units)",
        delta=f"Rescues {format_inr(rescued_waste_inr)} waste",
    )
    c4.metric(
        "Headline Procurement Cost",
        format_inr(total_po_cost_inr),
        delta=f"{urgent_po_count} Immediate orders",
        delta_color="off",
    )

    col_left, col_right = st.columns([1.25, 1.0])
    with col_left:
        st.subheader("Stockout Runway Heatmap (Min Days Until Stockout)")
        if not stockouts_f.empty:
            heat = stockouts_f.pivot_table(
                index="facility_name",
                columns="category",
                values="days_until_stockout",
                aggfunc="min",
            )
            fig = px.imshow(
                heat.round(1),
                text_auto=True,
                aspect="auto",
                color_continuous_scale="RdYlGn",
                zmin=0,
                zmax=35,
                labels={"color": "Days"},
            )
            fig.update_layout(margin={"l": 10, "r": 10, "t": 20, "b": 10}, height=380)
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("No stockout pairs match the active filters.")

    with col_right:
        st.subheader("Top 5 Priority Actions")
        if not stockouts_f.empty:
            top5 = stockouts_f.sort_values("days_until_stockout").head(5)
            for _, row in top5.iterrows():
                badge = "🔴" if row["risk_level"] == "Critical" else "🟠" if row["risk_level"] == "High" else "🟡"
                st.markdown(
                    f"{badge} **{row['facility_name']} — {row['medicine_name']}** "
                    f"(`{row['risk_level']}`, `{row['days_until_stockout']:.1f}d`)  \n"
                    f"{row['reason']}"
                )
        else:
            st.info("No priority alerts for the current filters.")


def _render_stockout_tab(
    stockouts_f: pd.DataFrame,
    forecasts_df: pd.DataFrame,
    consumption_df: pd.DataFrame,
    inventory_df: pd.DataFrame,
    ref_ts: pd.Timestamp,
) -> None:
    """Render Stockout Predictor table, forecast assumptions, and drill-down chart."""
    if stockouts_f.empty:
        st.info("No stockout predictions match the current filters.")
        return

    model_map = (
        forecasts_df.groupby(["facility_id", "medicine_id"])["model_used"].first().to_dict()
        if not forecasts_df.empty
        else {}
    )
    table_df = stockouts_f.copy()
    table_df["forecast_confidence"] = [
        (
            f"{model_map.get((r['facility_id'], r['medicine_id']), 'rolling_mean')} "
            f"(std={r['demand_std']:.2f}, 90d history)"
        )
        for _, r in table_df.iterrows()
    ]

    display_cols = [
        "facility_name",
        "medicine_name",
        "risk_level",
        "usable_stock",
        "avg_daily_demand",
        "days_until_stockout",
        "predicted_stockout_date",
        "forecast_confidence",
        "reason",
    ]
    st.dataframe(table_df[display_cols], width="stretch", hide_index=True)

    st.subheader("Demand Forecast & Projected Depletion Drill-Down")
    pair_options = [
        (str(r["facility_id"]), str(r["medicine_id"]), f"{r['facility_name']} | {r['medicine_name']} ({r['risk_level']})")
        for _, r in table_df.iterrows()
    ]
    selected_idx = st.selectbox(
        "Select Facility & Medicine",
        options=list(range(len(pair_options))),
        format_func=lambda idx: pair_options[idx][2],
        key="stockout_drilldown_select",
    )
    fac_id, med_id, _ = pair_options[selected_idx]
    pair_row = table_df[(table_df["facility_id"] == fac_id) & (table_df["medicine_id"] == med_id)].iloc[0]

    hist = consumption_df[
        (consumption_df["facility_id"] == fac_id) & (consumption_df["medicine_id"] == med_id)
    ].copy()
    hist["date"] = pd.to_datetime(hist["date"])
    hist = hist[hist["date"] < ref_ts].sort_values("date")

    fcast = forecasts_df[
        (forecasts_df["facility_id"] == fac_id) & (forecasts_df["medicine_id"] == med_id)
    ].copy()
    fcast["forecast_date"] = pd.to_datetime(fcast["forecast_date"])
    fcast = fcast.sort_values("forecast_date")

    # Simulate projected usable stock along the forecast horizon.
    inv_pair = inventory_df[
        (inventory_df["facility_id"] == fac_id) & (inventory_df["medicine_id"] == med_id)
    ].copy()
    inv_pair["expiry_dt"] = pd.to_datetime(inv_pair["expiry_date"])
    queue = [
        [r["expiry_dt"], float(r["quantity_on_hand"])]
        for _, r in inv_pair[inv_pair["expiry_dt"] > ref_ts].sort_values("expiry_dt").iterrows()
    ]
    proj_dates: list[pd.Timestamp] = []
    proj_stock: list[float] = []
    for _, fr in fcast.iterrows():
        f_dt = pd.Timestamp(fr["forecast_date"])
        queue = [b for b in queue if b[0] > f_dt and b[1] > 1e-9]
        need = float(fr["predicted_daily_demand"])
        for b in queue:
            if need <= 1e-9:
                break
            take = min(b[1], need)
            b[1] -= take
            need -= take
        proj_dates.append(f_dt)
        proj_stock.append(round(sum(b[1] for b in queue), 1))

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    if not hist.empty:
        fig.add_trace(
            go.Scatter(
                x=hist["date"],
                y=hist["units_dispensed"],
                name="Historical Dispensed",
                mode="lines",
                line={"color": "#64748b", "width": 1.5},
            ),
            secondary_y=False,
        )
    if not fcast.empty:
        fig.add_trace(
            go.Scatter(
                x=fcast["forecast_date"],
                y=fcast["predicted_daily_demand"],
                name="Forecasted Daily Demand",
                mode="lines",
                line={"color": "#2563eb", "width": 2.5},
            ),
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(
                x=proj_dates,
                y=proj_stock,
                name="Projected Usable Stock",
                mode="lines",
                line={"color": "#dc2626", "width": 2.5, "dash": "dash"},
            ),
            secondary_y=True,
        )

    stockout_str = pair_row["predicted_stockout_date"]
    if stockout_str is not None and pd.notna(stockout_str):
        stockout_ms = int(pd.Timestamp(stockout_str).timestamp() * 1000)
        fig.add_vline(
            x=stockout_ms,
            line_dash="dot",
            line_color="#b91c1c",
            annotation_text=f"Stockout ({stockout_str})",
        )

    fig.update_yaxes(title_text="Daily Units", secondary_y=False)
    fig.update_yaxes(title_text="Projected Stock (Units)", secondary_y=True)
    fig.update_layout(
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        height=400,
        legend={"orientation": "h", "y": 1.12},
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Assumptions: {pair_row['forecast_confidence']} | Usable stock: {pair_row['usable_stock']} units")


def _render_expiry_tab(expiry_f: pd.DataFrame) -> None:
    """Render Expiry Risk KPIs, expiry bucket chart, and batch table."""
    if expiry_f.empty:
        st.info("No inventory batches match the current filters.")
        return

    preventable_inr = float(expiry_f["value_at_risk_inr"].sum())
    written_off_inr = float(expiry_f["written_off_value_inr"].sum())
    at_risk_batches = int((expiry_f["value_at_risk_inr"] > 0).sum())
    expired_batches = int((expiry_f["expiry_tier"] == "Expired").sum())

    m1, m2, m3 = st.columns(3)
    m1.metric("Value at Expiry Risk (Within Shelf Life)", format_inr(preventable_inr, decimals=2))
    m2.metric("Written-off / Quarantine Value (Expired)", format_inr(written_off_inr, decimals=2))
    m3.metric("Batches Flagged (Risk / Expired)", f"{at_risk_batches} at risk / {expired_batches} expired")

    tier_order = ["Expired", "Critical", "Warning", "Watch", "Healthy"]
    summary = (
        expiry_f.groupby("expiry_tier", as_index=False)
        .agg(
            batches=("batch_id", "count"),
            waste_units=("projected_waste_units", "sum"),
            value_at_risk_inr=("value_at_risk_inr", "sum"),
            written_off_value_inr=("written_off_value_inr", "sum"),
        )
    )
    summary["expiry_tier"] = pd.Categorical(summary["expiry_tier"], categories=tier_order, ordered=True)
    summary = summary.sort_values("expiry_tier")

    fig = px.bar(
        summary,
        x="expiry_tier",
        y=["value_at_risk_inr", "written_off_value_inr"],
        barmode="group",
        labels={"value": "INR", "expiry_tier": "Expiry Tier", "variable": "Metric"},
        title="Preventable Value at Risk vs. Already-Expired Write-Off Value (INR)",
    )
    fig.update_layout(margin={"l": 10, "r": 10, "t": 40, "b": 10}, height=320)
    st.plotly_chart(fig, width="stretch")

    view = expiry_f.copy()
    view["value_at_risk"] = view["value_at_risk_inr"].map(lambda v: format_inr(float(v), decimals=2))
    view["written_off_value"] = view["written_off_value_inr"].map(lambda v: format_inr(float(v), decimals=2))
    cols = [
        "batch_id",
        "facility_name",
        "medicine_name",
        "quantity_on_hand",
        "expiry_date",
        "days_to_expiry",
        "projected_waste_units",
        "value_at_risk",
        "written_off_value",
        "expiry_tier",
        "recommended_action",
        "reason",
    ]
    st.dataframe(view[cols], width="stretch", hide_index=True)


def _render_redistribution_tab(
    transfers_f: pd.DataFrame,
    grouped_trf_f: pd.DataFrame,
    gaps_f: pd.DataFrame,
    facilities_df: pd.DataFrame,
    role: str,
) -> None:
    """Render regional map (no Mapbox token), grouped proposals, approvals, CSV export, and gaps."""
    st.subheader("Inter-Facility Transfer Network (No Mapbox Token Required)")
    fac_map = facilities_df.set_index("facility_id").to_dict(orient="index")

    fig = go.Figure()
    if not grouped_trf_f.empty:
        for t_type, color in [("Expiry rescue", "#16a34a"), ("Shortage cover", "#2563eb")]:
            sub = grouped_trf_f[grouped_trf_f["transfer_type"] == t_type]
            lats: list[float | None] = []
            lons: list[float | None] = []
            for _, row in sub.iterrows():
                src = fac_map.get(str(row["source_facility_id"]))
                dst = fac_map.get(str(row["dest_facility_id"]))
                if src and dst:
                    lats.extend([float(src["latitude"]), float(dst["latitude"]), None])
                    lons.extend([float(src["longitude"]), float(dst["longitude"]), None])
            if lats:
                fig.add_trace(
                    go.Scattergeo(
                        lat=lats,
                        lon=lons,
                        mode="lines",
                        line={"width": 2, "color": color},
                        name=t_type,
                        hoverinfo="skip",
                    )
                )

    fig.add_trace(
        go.Scattergeo(
            lat=facilities_df["latitude"],
            lon=facilities_df["longitude"],
            text=facilities_df["facility_name"] + " (" + facilities_df["region"] + ")",
            mode="markers+text",
            textposition="top center",
            marker={"size": 10, "color": "#0f172a"},
            name="Facilities",
        )
    )
    fig.update_geos(
        scope="asia",
        center={"lat": 27.8, "lon": 76.5},
        lataxis_range=[25.0, 30.2],
        lonaxis_range=[73.5, 79.5],
        showland=True,
        landcolor="#f1f5f9",
        showcountries=True,
        countrycolor="#cbd5e1",
    )
    fig.update_layout(margin={"l": 10, "r": 10, "t": 10, "b": 10}, height=360)
    st.plotly_chart(fig, width="stretch")

    if grouped_trf_f.empty:
        st.info("No transfer proposals match the current filters.")
    else:
        is_manager = role == "Supply Manager"
        if not is_manager:
            st.info("Read-only view (Pharmacist). Switch sidebar role to **Supply Manager** to approve or reject proposals.")

        summary_view = grouped_trf_f.copy()
        summary_view["waste_prevented"] = summary_view["waste_prevented_inr"].map(
            lambda v: format_inr(float(v), decimals=2)
        )
        summary_cols = [
            "transfer_id",
            "transfer_type",
            "medicine_name",
            "batch_id",
            "source_facility_name",
            "dest_facility_name",
            "total_qty",
            "trips_total",
            "trip_split",
            "distance_km",
            "estimated_transit_days",
            "estimated_arrival_date",
            "waste_prevented",
            "status",
        ]
        st.dataframe(summary_view[summary_cols], width="stretch", hide_index=True)

        st.subheader("Proposal Review Queue (One Row per Transfer ID)")
        decisions: dict[str, str] = st.session_state.setdefault("transfer_decisions", {})
        for _, row in grouped_trf_f.iterrows():
            tid = str(row["transfer_id"])
            c_info, c_app, c_rej = st.columns([5.0, 1.0, 1.0])
            c_info.markdown(
                f"**{tid}** (`{row['status']}` | `{row['transfer_type']}`) — "
                f"**{row['medicine_name']}** (`{row['total_qty']}` units in `{row['trips_total']}` trip(s): `{row['trip_split']}`)  \n"
                f"{row['source_facility_name']} → {row['dest_facility_name']} "
                f"(`{row['distance_km']:.1f} km`, `{row['estimated_transit_days']}d` transit, arrives `{row['estimated_arrival_date']}`)  \n"
                f"*{row['reason']}*"
            )
            if c_app.button("Approve", key=f"approve_{tid}", disabled=not is_manager):
                decisions[tid] = "Approved"
                st.rerun()
            if c_rej.button("Reject", key=f"reject_{tid}", disabled=not is_manager):
                decisions[tid] = "Rejected"
                st.rerun()

        approved_rows = transfers_f[transfers_f["status"] == "Approved"]
        st.download_button(
            "Download Approved Transfers CSV",
            data=approved_rows.to_csv(index=False).encode("utf-8"),
            file_name="approved_transfers.csv",
            mime="text/csv",
            disabled=approved_rows.empty,
        )

    with st.expander(f"Unmet Shortage Gaps ({len(gaps_f)})", expanded=False):
        if gaps_f.empty:
            st.success("All active shortages are fully covered by feasible transfers.")
        else:
            st.dataframe(
                gaps_f[
                    [
                        "facility_name",
                        "medicine_name",
                        "risk_level",
                        "days_until_stockout",
                        "unmet_deficit_units",
                        "coverage_status",
                        "reason",
                    ]
                ],
                width="stretch",
                hide_index=True,
            )


def _render_procurement_tab(
    procurement_f: pd.DataFrame,
    include_pending_transfers: bool,
) -> None:
    """Render Procurement cost chart, toggle-aware PO table, and CSV export."""
    if procurement_f.empty:
        st.info("No procurement recommendations match the current filters.")
        return

    mode_label = (
        "Including pending transfers (`order_qty_if_transfers_approved` active)"
        if include_pending_transfers
        else "Backup orders shown assuming unapproved transfers are NOT approved"
    )
    st.caption(f"Planning Mode: {mode_label}")

    cost_by_urg = procurement_f.groupby("urgency", as_index=False)["estimated_cost_inr"].sum()
    fig = px.bar(
        cost_by_urg,
        x="urgency",
        y="estimated_cost_inr",
        color="urgency",
        labels={"estimated_cost_inr": "Estimated Cost (INR)", "urgency": "Urgency"},
        title="Recommended Procurement Spend by Urgency (INR)",
    )
    fig.update_layout(margin={"l": 10, "r": 10, "t": 40, "b": 10}, height=300, showlegend=False)
    st.plotly_chart(fig, width="stretch")

    view = procurement_f.copy()
    view["estimated_cost"] = view["estimated_cost_inr"].map(lambda v: format_inr(float(v), decimals=2))
    cols = [
        "facility_name",
        "medicine_name",
        "urgency",
        "fulfilment_path",
        "usable_stock",
        "inbound_po_qty",
        "pending_transfer_in_qty",
        "recommended_order_qty",
        "order_qty_if_transfers_approved",
        "headline_order_qty",
        "estimated_cost",
        "order_by_date",
        "late_order_flag",
        "high_value_flag",
        "reason",
    ]
    st.dataframe(view[cols], width="stretch", hide_index=True)

    st.download_button(
        "Download Procurement Plan CSV",
        data=procurement_f.to_csv(index=False).encode("utf-8"),
        file_name="procurement_recommendations.csv",
        mime="text/csv",
    )


def _render_ai_insights_tab(
    stockouts_f: pd.DataFrame,
    expiry_f: pd.DataFrame,
    transfers_df: pd.DataFrame,
    procurement_df: pd.DataFrame,
    facilities_df: pd.DataFrame,
    medicines_df: pd.DataFrame,
    forecasts_df: pd.DataFrame,
) -> None:
    """Render AI Insights picker with deterministic narrative and on-click Gemini rephrasing."""
    if stockouts_f.empty:
        st.info("No facility-medicine pairs match the current filters.")
        return

    pairs = [
        (str(r["facility_id"]), str(r["medicine_id"]), f"{r['facility_name']} | {r['medicine_name']} ({r['risk_level']})")
        for _, r in stockouts_f.sort_values("days_until_stockout").iterrows()
    ]
    idx = st.selectbox(
        "Select Facility & Medicine to Explain",
        options=list(range(len(pairs))),
        format_func=lambda i: pairs[i][2],
        key="ai_insights_pair_select",
    )
    fac_id, med_id, _ = pairs[idx]

    insight = build_ai_insight(
        facility_id=fac_id,
        medicine_id=med_id,
        stockout_risk_df=stockouts_f,
        expiry_risk_df=expiry_f,
        transfer_proposals_df=transfers_df,
        procurement_df=procurement_df,
        facilities_df=facilities_df,
        medicines_df=medicines_df,
        forecasts_df=forecasts_df,
        use_gemini=False,
    )

    gemini_cache: dict[tuple[str, str], dict[str, str]] = st.session_state.setdefault(
        "gemini_insights", {}
    )
    if st.button("Rephrase with Gemini", key="gemini_rephrase_btn"):
        facts = {"facility_id": fac_id, "medicine_id": med_id}
        gemini_cache[(fac_id, med_id)] = {
            "why": rephrase_with_gemini(facts, insight["why"]),
            "action_to_reduce_risk": rephrase_with_gemini(facts, insight["action_to_reduce_risk"]),
        }

    active_why = gemini_cache.get((fac_id, med_id), {}).get("why", insight["why"])
    active_action = gemini_cache.get((fac_id, med_id), {}).get(
        "action_to_reduce_risk", insight["action_to_reduce_risk"]
    )

    st.markdown("### Why This Risk Occurs")
    st.write(active_why)

    st.markdown("### Who Is Affected")
    st.write(insight["who_affected"])

    st.markdown("### Action to Reduce Risk")
    st.write(active_action)

    st.markdown("### Forecast Confidence & Assumptions")
    st.info(insight["confidence_and_assumptions"])


def main() -> None:
    """Render sidebar controls and wire all 6 dashboard tabs."""
    st.title("AI Medicine Supply Intelligence Platform")
    st.caption("Last-mile stockout forecasting, FEFO expiry rescue, transit-aware transfers, and INR procurement planning.")

    datasets = load_datasets_cached()
    facilities_df = datasets["facilities"]
    medicines_df = datasets["medicines"]
    consumption_df = datasets["daily_consumption"]
    inventory_df = datasets["inventory_batches"]
    pending_orders_df = datasets["pending_orders"]

    with st.sidebar:
        st.header("Controls & Filters")
        role = st.radio(
            "User Role",
            options=["Pharmacist", "Supply Manager"],
            index=0,
            key="role_selector",
        )
        ref_date_val: date = st.date_input(
            "Reference Date",
            value=DEFAULT_REFERENCE_DATE.date(),
            min_value=DEFAULT_REFERENCE_DATE.date() - timedelta(days=30),
            max_value=DEFAULT_REFERENCE_DATE.date() + timedelta(days=30),
            key="ref_date_input",
        )
        horizon_days = st.slider(
            "Forecast Horizon (days)",
            min_value=14,
            max_value=60,
            value=30,
            step=1,
            key="horizon_days_slider",
        )
        max_distance_km = st.slider(
            "Max Transfer Distance (km)",
            min_value=50,
            max_value=500,
            value=250,
            step=10,
            key="max_distance_slider",
        )
        include_pending_transfers = st.checkbox(
            "Assume pending transfers are approved",
            value=False,
            key="include_pending_transfers_toggle",
        )

        st.divider()
        all_regions = sorted(facilities_df["region"].unique().tolist())
        selected_regions = st.multiselect(
            "Region",
            options=all_regions,
            default=all_regions,
            key="filter_regions",
        )
        region_facs = facilities_df[facilities_df["region"].isin(selected_regions)]
        fac_options = region_facs["facility_name"].tolist()
        selected_fac_names = st.multiselect(
            "Facility",
            options=fac_options,
            default=fac_options,
            key="filter_facilities",
        )

        all_categories = sorted(medicines_df["category"].unique().tolist())
        selected_categories = st.multiselect(
            "Medicine Category",
            options=all_categories,
            default=all_categories,
            key="filter_categories",
        )
        all_criticalities = ["Critical", "High", "Standard"]
        selected_criticalities = st.multiselect(
            "Criticality",
            options=all_criticalities,
            default=all_criticalities,
            key="filter_criticalities",
        )

        st.divider()
        if st.button("Regenerate data", key="regenerate_data_btn"):
            generate_all_data()
            st.cache_data.clear()
            st.session_state["transfer_decisions"] = {}
            st.session_state["gemini_insights"] = {}
            st.rerun()

    ref_date_str = ref_date_val.strftime("%Y-%m-%d")
    ref_ts = pd.Timestamp(ref_date_str)

    pipeline = run_supply_pipeline_cached(
        ref_date_str=ref_date_str,
        horizon_days=horizon_days,
        max_distance_km=float(max_distance_km),
    )

    decisions: dict[str, str] = st.session_state.setdefault("transfer_decisions", {})
    transfers_with_status = _apply_session_transfer_statuses(pipeline["transfers"], decisions)
    procurement_df = generate_procurement_recommendations(
        stockout_risk_df=pipeline["stockouts"],
        medicines_df=medicines_df,
        pending_orders_df=pending_orders_df,
        transfer_proposals_df=transfers_with_status,
        reference_date=ref_ts,
        unmet_gaps_df=pipeline["gaps"],
        include_pending_transfers=include_pending_transfers,
    )

    selected_fac_ids = set(
        facilities_df[facilities_df["facility_name"].isin(selected_fac_names)]["facility_id"]
    )
    selected_med_ids = set(
        medicines_df[
            medicines_df["category"].isin(selected_categories)
            & medicines_df["criticality"].isin(selected_criticalities)
        ]["medicine_id"]
    )

    stockouts_f = _filter_pair_df(pipeline["stockouts"], selected_fac_ids, selected_med_ids)
    expiry_f = _filter_pair_df(pipeline["expiry"], selected_fac_ids, selected_med_ids)
    gaps_f = _filter_pair_df(pipeline["gaps"], selected_fac_ids, selected_med_ids)
    procurement_f = _filter_pair_df(procurement_df, selected_fac_ids, selected_med_ids)

    if transfers_with_status.empty:
        transfers_f = transfers_with_status.copy()
    else:
        trf_mask = (
            transfers_with_status["dest_facility_id"].isin(selected_fac_ids)
            | transfers_with_status["source_facility_id"].isin(selected_fac_ids)
        ) & transfers_with_status["medicine_id"].isin(selected_med_ids)
        transfers_f = transfers_with_status[trf_mask].copy()
    grouped_trf_f = _group_transfers_by_id(transfers_f)

    tab_overview, tab_stockout, tab_expiry, tab_transfers, tab_procurement, tab_ai = st.tabs(
        [
            "Executive Overview",
            "Stockout Predictor",
            "Expiry Risk",
            "Redistribution",
            "Procurement",
            "AI Insights",
        ]
    )

    with tab_overview:
        _render_overview_tab(
            stockouts_f=stockouts_f,
            expiry_f=expiry_f,
            grouped_trf_f=grouped_trf_f,
            procurement_f=procurement_f,
            all_stockouts=pipeline["stockouts"],
            all_expiry=pipeline["expiry"],
            all_transfers=transfers_with_status,
            all_procurement=procurement_df,
        )

    with tab_stockout:
        _render_stockout_tab(
            stockouts_f=stockouts_f,
            forecasts_df=pipeline["forecasts"],
            consumption_df=consumption_df,
            inventory_df=inventory_df,
            ref_ts=ref_ts,
        )

    with tab_expiry:
        _render_expiry_tab(expiry_f=expiry_f)

    with tab_transfers:
        _render_redistribution_tab(
            transfers_f=transfers_f,
            grouped_trf_f=grouped_trf_f,
            gaps_f=gaps_f,
            facilities_df=facilities_df,
            role=role,
        )

    with tab_procurement:
        _render_procurement_tab(
            procurement_f=procurement_f,
            include_pending_transfers=include_pending_transfers,
        )

    with tab_ai:
        _render_ai_insights_tab(
            stockouts_f=stockouts_f,
            expiry_f=expiry_f,
            transfers_df=transfers_with_status,
            procurement_df=procurement_df,
            facilities_df=facilities_df,
            medicines_df=medicines_df,
            forecasts_df=pipeline["forecasts"],
        )


if __name__ == "__main__":
    main()
