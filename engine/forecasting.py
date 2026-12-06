"""Demand forecasting and stockout prediction engine.

Pure, typed functions over DataFrames using statsmodels Holt-Winters exponential
smoothing with a deterministic rolling-mean fallback for short or flat series.
"""

from __future__ import annotations

import hashlib
import warnings
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning, ValueWarning
from statsmodels.tsa.holtwinters import ExponentialSmoothing

DEFAULT_HORIZON_DAYS = 30
MIN_HOLTWINTERS_DAYS = 14
MIN_SEASONAL_DAYS = 28
ROLLING_WINDOW_DAYS = 14
LOW_VOLUME_THRESHOLD = 2.0
FORECAST_ALGO_VERSION = "v2-damped-lowvol2"
DEFAULT_CACHE_PATH = Path(__file__).resolve().parent.parent / "data" / "forecasts_cache.csv"


def _fit_series_forecast(
    series: np.ndarray,
    horizon_days: int,
) -> tuple[np.ndarray, float, str]:
    """Forecast daily demand for a single facility-medicine time series.

    Low-volume (<2 units/day), short (<14 days), or flat series use the 14-day
    rolling mean to prevent discrete count noise from causing trend drift.
    Higher-volume series use damped-trend Holt-Winters exponential smoothing.

    Returns:
        Tuple of (daily_forecast_array, demand_std, model_used).
    """
    values = np.asarray(series, dtype=float)
    if len(values) == 0:
        return np.zeros(horizon_days, dtype=float), 0.0, "rolling_mean"

    recent = values[-min(len(values), ROLLING_WINDOW_DAYS) :]
    recent_mean = float(np.mean(recent))
    demand_std = float(np.std(recent, ddof=0))

    # Short, flat, or low-volume (<2 units/day) discrete series use rolling mean.
    if (
        len(values) < MIN_HOLTWINTERS_DAYS
        or float(np.std(values)) < 1e-9
        or recent_mean < LOW_VOLUME_THRESHOLD
    ):
        forecast = np.full(horizon_days, max(0.0, recent_mean), dtype=float)
        return forecast, demand_std, "rolling_mean"

    use_seasonal = len(values) >= MIN_SEASONAL_DAYS and recent_mean > 0.0
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.simplefilter("ignore", ValueWarning)
            warnings.simplefilter("ignore", RuntimeWarning)
            warnings.simplefilter("ignore", UserWarning)

            model = ExponentialSmoothing(
                values,
                trend="add",
                damped_trend=True,
                seasonal="add" if use_seasonal else None,
                seasonal_periods=7 if use_seasonal else None,
                initialization_method="heuristic",
            )
            # use_brute=False avoids an expensive 10x10x10 grid search per series.
            fit = model.fit(optimized=True, use_brute=False, remove_bias=False)
            raw_forecast = np.asarray(fit.forecast(horizon_days), dtype=float)

        if not np.all(np.isfinite(raw_forecast)):
            raise ValueError("Non-finite Holt-Winters forecast")

        # Guard against unstable trend extrapolation blowing up or going negative.
        clipped = np.clip(raw_forecast, 0.0, max(recent_mean * 3.0, recent_mean + 5.0))
        model_name = "holt_winters_seasonal" if use_seasonal else "holt_winters_trend"
        return clipped, demand_std, model_name
    except (ValueError, np.linalg.LinAlgError, RuntimeError):
        forecast = np.full(horizon_days, max(0.0, recent_mean), dtype=float)
        return forecast, demand_std, "rolling_mean"


def _compute_forecast_cache_key(
    consumption_df: pd.DataFrame,
    reference_date: pd.Timestamp,
    horizon_days: int,
) -> str:
    """Compute deterministic SHA-256 key for consumption inputs, horizon, and model version."""
    h = hashlib.sha256()
    h.update(FORECAST_ALGO_VERSION.encode())
    h.update(pd.Timestamp(reference_date).normalize().strftime("%Y-%m-%d").encode())
    h.update(f"|{horizon_days}|".encode())
    row_hashes = pd.util.hash_pandas_object(consumption_df, index=False).to_numpy()
    h.update(row_hashes.tobytes())
    return h.hexdigest()


def forecast_demand(
    consumption_df: pd.DataFrame,
    reference_date: pd.Timestamp,
    horizon_days: int = DEFAULT_HORIZON_DAYS,
    cache_path: Path | str | None = DEFAULT_CACHE_PATH,
) -> pd.DataFrame:
    """Forecast daily demand over horizon_days for every facility-medicine pair.

    Args:
        consumption_df: Daily historical dispensing with columns
            ['date', 'facility_id', 'medicine_id', 'units_dispensed'].
        reference_date: First day of the forecast horizon.
        horizon_days: Number of forward days to forecast.
        cache_path: Optional CSV cache path keyed on input data hash. Small synthetic
            DataFrames (<500 rows) bypass the default global cache path so unit tests
            remain isolated unless an explicit cache_path is supplied.

    Returns:
        DataFrame with columns ['facility_id', 'medicine_id', 'forecast_date',
        'predicted_daily_demand', 'demand_std', 'model_used'].
    """
    ref_ts = pd.Timestamp(reference_date).normalize()
    forecast_dates = [ref_ts + timedelta(days=offset) for offset in range(horizon_days)]

    if consumption_df.empty or horizon_days <= 0:
        return pd.DataFrame(
            columns=[
                "facility_id",
                "medicine_id",
                "forecast_date",
                "predicted_daily_demand",
                "demand_std",
                "model_used",
            ]
        )

    resolved_cache: Path | None = None
    cache_key = ""
    if cache_path is not None:
        candidate = Path(cache_path)
        if candidate != DEFAULT_CACHE_PATH or len(consumption_df) >= 500:
            resolved_cache = candidate
            cache_key = _compute_forecast_cache_key(consumption_df, ref_ts, horizon_days)
            hash_file = resolved_cache.with_suffix(".hash")
            if (
                resolved_cache.exists()
                and hash_file.exists()
                and hash_file.read_text(encoding="utf-8").strip() == cache_key
            ):
                return pd.read_csv(resolved_cache)

    df = consumption_df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df[df["date"] < ref_ts]
    if df.empty:
        return pd.DataFrame(
            columns=[
                "facility_id",
                "medicine_id",
                "forecast_date",
                "predicted_daily_demand",
                "demand_std",
                "model_used",
            ]
        )

    # Pivot once onto a contiguous daily grid instead of calling date_range/reindex per pair.
    min_date = df["date"].min()
    max_date = ref_ts - timedelta(days=1)
    full_idx = pd.date_range(start=min_date, end=max_date, freq="D")
    pivoted = (
        df.groupby(["date", "facility_id", "medicine_id"])["units_dispensed"]
        .sum()
        .unstack(["facility_id", "medicine_id"])
        .reindex(full_idx)
    )
    forecast_date_strs = [dt.strftime("%Y-%m-%d") for dt in forecast_dates]

    records: list[dict[str, object]] = []
    for fac_id, med_id in sorted(pivoted.columns):
        col = pivoted[(fac_id, med_id)]
        first_valid = col.first_valid_index()
        if first_valid is None:
            continue
        series_vals = col.loc[first_valid:].fillna(0.0).to_numpy(dtype=float)

        preds, std_val, model_used = _fit_series_forecast(series_vals, horizon_days=horizon_days)
        rounded_std = round(float(std_val), 4)
        for dt_str, pred in zip(forecast_date_strs, preds, strict=False):
            records.append(
                {
                    "facility_id": fac_id,
                    "medicine_id": med_id,
                    "forecast_date": dt_str,
                    "predicted_daily_demand": round(float(pred), 4),
                    "demand_std": rounded_std,
                    "model_used": model_used,
                }
            )

    result = pd.DataFrame(records)
    if resolved_cache is not None and not result.empty:
        resolved_cache.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(resolved_cache, index=False)
        resolved_cache.with_suffix(".hash").write_text(cache_key, encoding="utf-8")

    return result


def _assign_risk_level(days_until_stockout: float, horizon_days: int) -> str:
    """Map days until stockout to a standardized risk tier."""
    if days_until_stockout <= 7.0:
        return "Critical"
    if days_until_stockout <= 14.0:
        return "High"
    if days_until_stockout <= float(horizon_days):
        return "Medium"
    return "Low"


def _build_stockout_reason(
    facility_name: str,
    medicine_name: str,
    usable_stock: int,
    avg_daily_demand: float,
    days_until_stockout: float,
    predicted_stockout_date: pd.Timestamp | None,
    risk_level: str,
    expired_units: int,
) -> str:
    """Construct a plain-English explanation for a facility-medicine stockout assessment."""
    expired_note = (
        f" ({expired_units} expired units excluded from usable stock)"
        if expired_units > 0
        else ""
    )
    if usable_stock <= 0:
        return (
            f"{facility_name} has 0 usable units of {medicine_name}{expired_note} "
            f"against a forecasted demand of {avg_daily_demand:.2f} units/day, "
            f"resulting in an immediate stockout ({risk_level} risk)."
        )
    if avg_daily_demand <= 0.0:
        return (
            f"{facility_name} holds {usable_stock} usable units of {medicine_name}{expired_note} "
            f"with ~0.00 projected daily demand, so no stockout is expected ({risk_level} risk)."
        )
    if predicted_stockout_date is not None and pd.notna(predicted_stockout_date):
        date_str = pd.Timestamp(predicted_stockout_date).strftime("%Y-%m-%d")
        return (
            f"{facility_name} has {usable_stock} usable units of {medicine_name}{expired_note} "
            f"and consumes ~{avg_daily_demand:.2f} units/day, projecting stockout in "
            f"{days_until_stockout:.1f} days on {date_str} ({risk_level} risk)."
        )
    return (
        f"{facility_name} holds {usable_stock} usable units of {medicine_name}{expired_note}, "
        f"covering ~{days_until_stockout:.1f} days at {avg_daily_demand:.2f} units/day "
        f"(beyond forecast horizon; {risk_level} risk)."
    )


def _simulate_fefo_stockout(
    batches: list[tuple[pd.Timestamp, float]],
    daily_forecasts: list[tuple[pd.Timestamp, float]],
    reference_date: pd.Timestamp,
) -> tuple[float, pd.Timestamp | None]:
    """Walk forward day-by-day in FEFO order so mid-horizon expiries cannot cover later days."""
    # Active mutable copy of (expiry_date, remaining_qty) sorted soonest-expiring first.
    queue = [[exp_dt, float(qty)] for exp_dt, qty in sorted(batches, key=lambda x: x[0]) if qty > 0]
    total_initial = sum(item[1] for item in queue)
    if total_initial <= 0.0:
        return 0.0, reference_date

    for step_idx, (f_date, demand) in enumerate(daily_forecasts, start=1):
        # Drop any batch that expires on or before this forecast date.
        queue = [item for item in queue if item[0] > f_date and item[1] > 1e-9]
        available_today = sum(item[1] for item in queue)

        if available_today <= 1e-9:
            days_out = float(step_idx - 1)
            return round(days_out, 1), reference_date + timedelta(days=round(days_out))

        if demand <= 0.0:
            continue

        if available_today < demand - 1e-9:
            # Partial day coverage before stock reaches zero.
            fraction = available_today / demand
            days_out = float(step_idx - 1) + fraction
            return round(days_out, 1), reference_date + timedelta(days=round(days_out))

        # Consume today's demand in FEFO order.
        need = demand
        for item in queue:
            if need <= 1e-9:
                break
            take = min(item[1], need)
            item[1] -= take
            need -= take

        remaining_after = sum(item[1] for item in queue)
        if remaining_after <= 1e-6:
            days_out = float(step_idx)
            return round(days_out, 1), reference_date + timedelta(days=step_idx)

    # Survived entire horizon: estimate remaining runway from surviving usable stock.
    avg_demand = float(np.mean([d for _, d in daily_forecasts])) if daily_forecasts else 0.0
    remaining_usable = sum(item[1] for item in queue)
    horizon_len = len(daily_forecasts)
    if avg_demand <= 1e-9:
        return 999.0, None
    extra_days = remaining_usable / avg_demand
    return round(float(horizon_len) + extra_days, 1), None


def predict_stockouts(
    forecasts_df: pd.DataFrame,
    inventory_df: pd.DataFrame,
    medicines_df: pd.DataFrame,
    facilities_df: pd.DataFrame,
    reference_date: pd.Timestamp,
) -> pd.DataFrame:
    """Predict stockout timing and risk level for every facility-medicine pair.

    Excludes expired batches (expiry_date <= reference_date) from usable stock and
    simulates FEFO depletion across the forecast horizon.
    """
    ref_ts = pd.Timestamp(reference_date).normalize()

    inv = inventory_df.copy()
    inv["expiry_date"] = pd.to_datetime(inv["expiry_date"]).dt.normalize()
    inv["usable"] = inv["expiry_date"] > ref_ts

    fcast = forecasts_df.copy()
    if not fcast.empty:
        fcast["forecast_date"] = pd.to_datetime(fcast["forecast_date"]).dt.normalize()

    fac_lookup = facilities_df.set_index("facility_id").to_dict(orient="index")
    med_lookup = medicines_df.set_index("medicine_id").to_dict(orient="index")

    # Build complete set of pairs present in forecasts or inventory.
    fcast_pairs = (
        set(zip(fcast["facility_id"], fcast["medicine_id"], strict=False)) if not fcast.empty else set()
    )
    inv_pairs = set(zip(inv["facility_id"], inv["medicine_id"], strict=False)) if not inv.empty else set()
    all_pairs = sorted(fcast_pairs | inv_pairs)

    inv_grouped = {
        key: grp for key, grp in inv.groupby(["facility_id", "medicine_id"], sort=False)
    }
    fcast_grouped = (
        {key: grp.sort_values("forecast_date") for key, grp in fcast.groupby(["facility_id", "medicine_id"], sort=False)}
        if not fcast.empty
        else {}
    )

    rows: list[dict[str, object]] = []
    for fac_id, med_id in all_pairs:
        fac_info = fac_lookup.get(fac_id, {})
        med_info = med_lookup.get(med_id, {})
        fac_name = str(fac_info.get("facility_name", fac_id))
        med_name = str(med_info.get("medicine_name", med_id))

        pair_inv = inv_grouped.get((fac_id, med_id))
        if pair_inv is not None:
            usable_batches_df = pair_inv[pair_inv["usable"]]
            usable_stock = int(usable_batches_df["quantity_on_hand"].sum())
            expired_units = int(pair_inv.loc[~pair_inv["usable"], "quantity_on_hand"].sum())
            batches = [
                (pd.Timestamp(r["expiry_date"]), float(r["quantity_on_hand"]))
                for _, r in usable_batches_df.iterrows()
            ]
        else:
            usable_stock = 0
            expired_units = 0
            batches = []

        pair_fcast = fcast_grouped.get((fac_id, med_id))
        if pair_fcast is not None and not pair_fcast.empty:
            daily_forecasts = [
                (pd.Timestamp(r["forecast_date"]), float(r["predicted_daily_demand"]))
                for _, r in pair_fcast.iterrows()
            ]
            avg_daily = float(pair_fcast["predicted_daily_demand"].mean())
            demand_std = float(pair_fcast["demand_std"].iloc[0])
            horizon_days = len(daily_forecasts)
        else:
            daily_forecasts = []
            avg_daily = 0.0
            demand_std = 0.0
            horizon_days = DEFAULT_HORIZON_DAYS

        days_of_supply = round(usable_stock / avg_daily, 1) if avg_daily > 1e-9 else 999.0
        days_until_stockout, stockout_dt = _simulate_fefo_stockout(
            batches=batches,
            daily_forecasts=daily_forecasts,
            reference_date=ref_ts,
        )
        risk_level = _assign_risk_level(days_until_stockout, horizon_days=horizon_days)
        reason = _build_stockout_reason(
            facility_name=fac_name,
            medicine_name=med_name,
            usable_stock=usable_stock,
            avg_daily_demand=avg_daily,
            days_until_stockout=days_until_stockout,
            predicted_stockout_date=stockout_dt,
            risk_level=risk_level,
            expired_units=expired_units,
        )

        rows.append(
            {
                "facility_id": fac_id,
                "facility_name": fac_name,
                "region": str(fac_info.get("region", "")),
                "facility_type": str(fac_info.get("facility_type", "")),
                "medicine_id": med_id,
                "medicine_name": med_name,
                "category": str(med_info.get("category", "")),
                "criticality": str(med_info.get("criticality", "Standard")),
                "usable_stock": usable_stock,
                "avg_daily_demand": round(avg_daily, 2),
                "demand_std": round(demand_std, 2),
                "days_of_supply": days_of_supply,
                "days_until_stockout": days_until_stockout,
                "predicted_stockout_date": (
                    stockout_dt.strftime("%Y-%m-%d") if stockout_dt is not None else None
                ),
                "risk_level": risk_level,
                "reason": reason,
            }
        )

    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.sort_values(
            by=["days_until_stockout", "usable_stock"],
            ascending=[True, True],
        ).reset_index(drop=True)
    return result
