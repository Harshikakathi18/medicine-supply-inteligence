"""CSV upload validation and dataset normalization for Medicine Supply Intelligence.

All uploaded files are processed strictly in memory for the current session and are
never written to the repository's `data/` directory.
"""

from __future__ import annotations

import hashlib
import io
from typing import Any

import pandas as pd

MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB per file
MAX_ROWS_PER_FILE = 500_000  # rows per uploaded CSV
MAX_COLUMNS_PER_FILE = 60  # columns per uploaded CSV

REQUIRED_COLUMNS: dict[str, list[str]] = {
    "facilities": [
        "facility_id",
        "facility_name",
        "facility_type",
        "region",
        "latitude",
        "longitude",
    ],
    "medicines": [
        "medicine_id",
        "medicine_name",
        "category",
        "cold_chain_required",
        "unit_cost_inr",
        "criticality",
        "supplier_lead_time_days",
        "min_order_qty",
    ],
    "inventory_batches": [
        "batch_id",
        "facility_id",
        "medicine_id",
        "quantity_on_hand",
        "received_date",
        "expiry_date",
    ],
    "daily_consumption": [
        "date",
        "facility_id",
        "medicine_id",
        "units_dispensed",
    ],
    "pending_orders": [
        "order_id",
        "facility_id",
        "medicine_id",
        "quantity_ordered",
        "expected_arrival_date",
    ],
}

PENDING_ORDERS_COLUMNS = [
    "order_id",
    "facility_id",
    "medicine_id",
    "quantity_ordered",
    "expected_arrival_date",
    "status",
]


def _parse_bool_value(val: Any) -> bool | None:
    """Parse boolean-like strings/numbers (true/false/yes/no/1/0)."""
    if pd.isna(val):
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)) and val in (0, 1):
        return bool(int(val))
    text = str(val).strip().lower()
    if text in {"true", "yes", "1", "y"}:
        return True
    if text in {"false", "no", "0", "n"}:
        return False
    return None


def _row_num(idx: int) -> int:
    """Convert 0-based DataFrame row index to 1-based data row number."""
    return idx + 1


def compute_datasets_hash(datasets: dict[str, pd.DataFrame]) -> str:
    """Compute a deterministic SHA-256 digest over all dataset tables."""
    h = hashlib.sha256()
    for name in (
        "facilities",
        "medicines",
        "inventory_batches",
        "daily_consumption",
        "pending_orders",
    ):
        df = datasets.get(name)
        h.update(f"|{name}|".encode())
        if df is None or df.empty:
            h.update(b"EMPTY")
            continue
        h.update(",".join(map(str, df.columns)).encode())
        row_hashes = pd.util.hash_pandas_object(df, index=False).to_numpy()
        h.update(row_hashes.tobytes())
    return h.hexdigest()


def _validate_facilities(
    raw_df: pd.DataFrame | None,
) -> tuple[pd.DataFrame, list[str]]:
    """Validate and clean the facilities table."""
    errors: list[str] = []
    file_label = "facilities.csv"
    if raw_df is None:
        return pd.DataFrame(), [
            f"{file_label} is required. Upload a CSV with columns: {', '.join(REQUIRED_COLUMNS['facilities'])}."
        ]

    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS["facilities"] if c not in df.columns]
    if missing:
        return pd.DataFrame(), [
            f"{file_label}: missing required column(s) {', '.join(missing)}. Add them to the CSV header."
        ]
    if df.empty:
        return pd.DataFrame(), [
            f"{file_label}: file has 0 rows. Add at least one facility row."
        ]

    if "storage_capacity_units" not in df.columns:
        df["storage_capacity_units"] = 10000

    seen_ids: set[str] = set()
    cleaned_rows: list[dict[str, Any]] = []
    for pos, (_, row) in enumerate(df.iterrows()):
        rnum = _row_num(pos)
        fac_id = "" if pd.isna(row["facility_id"]) else str(row["facility_id"]).strip()
        if not fac_id:
            errors.append(
                f"{file_label} row {rnum}: facility_id is blank. Provide a non-empty unique facility ID."
            )
            continue
        if fac_id in seen_ids:
            errors.append(
                f"{file_label} row {rnum}: duplicate facility_id '{fac_id}'. Make each facility_id unique."
            )
            continue
        seen_ids.add(fac_id)

        fac_name = "" if pd.isna(row["facility_name"]) else str(row["facility_name"]).strip()
        fac_type = "" if pd.isna(row["facility_type"]) else str(row["facility_type"]).strip()
        region = "" if pd.isna(row["region"]) else str(row["region"]).strip()
        if not fac_name or not fac_type or not region:
            errors.append(
                f"{file_label} row {rnum}: facility_name, facility_type, and region must be non-empty."
            )
            continue

        lat = pd.to_numeric(row["latitude"], errors="coerce")
        lon = pd.to_numeric(row["longitude"], errors="coerce")
        if pd.isna(lat) or not (-90.0 <= float(lat) <= 90.0):
            errors.append(
                f"{file_label} row {rnum}: invalid latitude '{row['latitude']}'. Use a decimal between -90 and 90."
            )
            continue
        if pd.isna(lon) or not (-180.0 <= float(lon) <= 180.0):
            errors.append(
                f"{file_label} row {rnum}: invalid longitude '{row['longitude']}'. Use a decimal between -180 and 180."
            )
            continue

        cap_raw = row["storage_capacity_units"]
        if pd.isna(cap_raw):
            cap_val = 10000
        else:
            cap_num = pd.to_numeric(cap_raw, errors="coerce")
            if pd.isna(cap_num) or float(cap_num) < 0:
                errors.append(
                    f"{file_label} row {rnum}: storage_capacity_units '{cap_raw}' must be a non-negative integer."
                )
                continue
            cap_val = round(float(cap_num))

        cleaned_rows.append(
            {
                "facility_id": fac_id,
                "facility_name": fac_name,
                "facility_type": fac_type,
                "region": region,
                "latitude": float(lat),
                "longitude": float(lon),
                "storage_capacity_units": cap_val,
            }
        )

    return pd.DataFrame(cleaned_rows), errors


def _validate_medicines(
    raw_df: pd.DataFrame | None,
) -> tuple[pd.DataFrame, list[str]]:
    """Validate and clean the medicines catalog table."""
    errors: list[str] = []
    file_label = "medicines.csv"
    if raw_df is None:
        return pd.DataFrame(), [
            f"{file_label} is required. Upload a CSV with columns: {', '.join(REQUIRED_COLUMNS['medicines'])}."
        ]

    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS["medicines"] if c not in df.columns]
    if missing:
        return pd.DataFrame(), [
            f"{file_label}: missing required column(s) {', '.join(missing)}. Add them to the CSV header."
        ]
    if df.empty:
        return pd.DataFrame(), [
            f"{file_label}: file has 0 rows. Add at least one medicine row."
        ]

    if "unit" not in df.columns:
        df["unit"] = "units"
    if "shelf_life_days" not in df.columns:
        df["shelf_life_days"] = 365

    seen_ids: set[str] = set()
    cleaned_rows: list[dict[str, Any]] = []
    for pos, (_, row) in enumerate(df.iterrows()):
        rnum = _row_num(pos)
        med_id = "" if pd.isna(row["medicine_id"]) else str(row["medicine_id"]).strip()
        if not med_id:
            errors.append(
                f"{file_label} row {rnum}: medicine_id is blank. Provide a non-empty unique medicine ID."
            )
            continue
        if med_id in seen_ids:
            errors.append(
                f"{file_label} row {rnum}: duplicate medicine_id '{med_id}'. Make each medicine_id unique."
            )
            continue
        seen_ids.add(med_id)

        med_name = "" if pd.isna(row["medicine_name"]) else str(row["medicine_name"]).strip()
        category = "" if pd.isna(row["category"]) else str(row["category"]).strip()
        criticality = "" if pd.isna(row["criticality"]) else str(row["criticality"]).strip()
        if not med_name or not category or not criticality:
            errors.append(
                f"{file_label} row {rnum}: medicine_name, category, and criticality must be non-empty."
            )
            continue

        cold_bool = _parse_bool_value(row["cold_chain_required"])
        if cold_bool is None:
            errors.append(
                f"{file_label} row {rnum}: invalid cold_chain_required '{row['cold_chain_required']}'. Use true/false, yes/no, or 1/0."
            )
            continue

        cost_val = pd.to_numeric(row["unit_cost_inr"], errors="coerce")
        if pd.isna(cost_val) or float(cost_val) < 0:
            errors.append(
                f"{file_label} row {rnum}: unit_cost_inr '{row['unit_cost_inr']}' must be a non-negative number."
            )
            continue

        lead_val = pd.to_numeric(row["supplier_lead_time_days"], errors="coerce")
        if pd.isna(lead_val) or float(lead_val) < 1:
            errors.append(
                f"{file_label} row {rnum}: supplier_lead_time_days '{row['supplier_lead_time_days']}' must be an integer >= 1."
            )
            continue

        moq_val = pd.to_numeric(row["min_order_qty"], errors="coerce")
        if pd.isna(moq_val) or float(moq_val) < 1:
            errors.append(
                f"{file_label} row {rnum}: min_order_qty '{row['min_order_qty']}' must be an integer >= 1."
            )
            continue

        unit_str = "units" if pd.isna(row["unit"]) or not str(row["unit"]).strip() else str(row["unit"]).strip()
        shelf_raw = row["shelf_life_days"]
        if pd.isna(shelf_raw):
            shelf_val = 365
        else:
            shelf_num = pd.to_numeric(shelf_raw, errors="coerce")
            if pd.isna(shelf_num) or float(shelf_num) < 1:
                errors.append(
                    f"{file_label} row {rnum}: shelf_life_days '{shelf_raw}' must be an integer >= 1."
                )
                continue
            shelf_val = round(float(shelf_num))

        cleaned_rows.append(
            {
                "medicine_id": med_id,
                "medicine_name": med_name,
                "category": category,
                "cold_chain_required": cold_bool,
                "unit": unit_str,
                "unit_cost_inr": float(cost_val),
                "criticality": criticality,
                "supplier_lead_time_days": round(float(lead_val)),
                "min_order_qty": round(float(moq_val)),
                "shelf_life_days": shelf_val,
            }
        )

    return pd.DataFrame(cleaned_rows), errors


def _validate_inventory(
    raw_df: pd.DataFrame | None,
    valid_fac_ids: set[str],
    valid_med_ids: set[str],
) -> tuple[pd.DataFrame, list[str]]:
    """Validate and clean batch inventory against facility and medicine IDs."""
    errors: list[str] = []
    file_label = "inventory_batches.csv"
    if raw_df is None:
        return pd.DataFrame(), [
            f"{file_label} is required. Upload a CSV with columns: {', '.join(REQUIRED_COLUMNS['inventory_batches'])}."
        ]

    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS["inventory_batches"] if c not in df.columns]
    if missing:
        return pd.DataFrame(), [
            f"{file_label}: missing required column(s) {', '.join(missing)}. Add them to the CSV header."
        ]
    if df.empty:
        return pd.DataFrame(), [
            f"{file_label}: file has 0 rows. Add at least one inventory batch row."
        ]

    if "lot_number" not in df.columns:
        df["lot_number"] = None

    seen_batches: set[str] = set()
    cleaned_rows: list[dict[str, Any]] = []
    for pos, (_, row) in enumerate(df.iterrows()):
        rnum = _row_num(pos)
        batch_id = "" if pd.isna(row["batch_id"]) else str(row["batch_id"]).strip()
        if not batch_id:
            errors.append(
                f"{file_label} row {rnum}: batch_id is blank. Provide a unique batch ID."
            )
            continue
        if batch_id in seen_batches:
            errors.append(
                f"{file_label} row {rnum}: duplicate batch_id '{batch_id}'. Make each batch_id unique."
            )
            continue
        seen_batches.add(batch_id)

        fac_id = "" if pd.isna(row["facility_id"]) else str(row["facility_id"]).strip()
        med_id = "" if pd.isna(row["medicine_id"]) else str(row["medicine_id"]).strip()
        if fac_id not in valid_fac_ids:
            errors.append(
                f"{file_label} row {rnum}: unknown facility_id '{fac_id}'. Add it to facilities.csv or correct the ID."
            )
            continue
        if med_id not in valid_med_ids:
            errors.append(
                f"{file_label} row {rnum}: unknown medicine_id '{med_id}'. Add it to medicines.csv or correct the ID."
            )
            continue

        qty_val = pd.to_numeric(row["quantity_on_hand"], errors="coerce")
        if pd.isna(qty_val) or float(qty_val) < 0:
            errors.append(
                f"{file_label} row {rnum}: quantity_on_hand '{row['quantity_on_hand']}' cannot be negative or non-numeric."
            )
            continue

        rec_dt = pd.to_datetime(row["received_date"], errors="coerce")
        if pd.isna(rec_dt):
            errors.append(
                f"{file_label} row {rnum}: invalid received_date '{row['received_date']}'. Use YYYY-MM-DD format."
            )
            continue

        exp_dt = pd.to_datetime(row["expiry_date"], errors="coerce")
        if pd.isna(exp_dt):
            errors.append(
                f"{file_label} row {rnum}: invalid expiry_date '{row['expiry_date']}'. Use YYYY-MM-DD format."
            )
            continue

        if pd.Timestamp(exp_dt).normalize() < pd.Timestamp(rec_dt).normalize():
            errors.append(
                f"{file_label} row {rnum}: expiry_date ({exp_dt.strftime('%Y-%m-%d')}) is before received_date ({rec_dt.strftime('%Y-%m-%d')}) for batch '{batch_id}'. Fix the dates so expiry_date >= received_date."
            )
            continue

        lot_raw = row["lot_number"]
        lot_num = (
            f"LOT-{batch_id}"
            if pd.isna(lot_raw) or not str(lot_raw).strip()
            else str(lot_raw).strip()
        )
        cleaned_rows.append(
            {
                "batch_id": batch_id,
                "facility_id": fac_id,
                "medicine_id": med_id,
                "lot_number": lot_num,
                "quantity_on_hand": round(float(qty_val)),
                "received_date": pd.Timestamp(rec_dt).strftime("%Y-%m-%d"),
                "expiry_date": pd.Timestamp(exp_dt).strftime("%Y-%m-%d"),
            }
        )

    return pd.DataFrame(cleaned_rows), errors


def _validate_consumption(
    raw_df: pd.DataFrame | None,
    valid_fac_ids: set[str],
    valid_med_ids: set[str],
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Validate daily dispensing history and emit warnings for short histories (<14 days)."""
    errors: list[str] = []
    warnings: list[str] = []
    file_label = "daily_consumption.csv"
    if raw_df is None:
        return pd.DataFrame(), [
            f"{file_label} is required. Upload a CSV with columns: {', '.join(REQUIRED_COLUMNS['daily_consumption'])}."
        ], warnings

    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS["daily_consumption"] if c not in df.columns]
    if missing:
        return pd.DataFrame(), [
            f"{file_label}: missing required column(s) {', '.join(missing)}. Add them to the CSV header."
        ], warnings
    if df.empty:
        return pd.DataFrame(), [
            f"{file_label}: file has 0 rows. Add daily consumption history rows."
        ], warnings

    cleaned_rows: list[dict[str, Any]] = []
    for pos, (_, row) in enumerate(df.iterrows()):
        rnum = _row_num(pos)
        dt_val = pd.to_datetime(row["date"], errors="coerce")
        if pd.isna(dt_val):
            errors.append(
                f"{file_label} row {rnum}: invalid date '{row['date']}'. Use YYYY-MM-DD format."
            )
            continue

        fac_id = "" if pd.isna(row["facility_id"]) else str(row["facility_id"]).strip()
        med_id = "" if pd.isna(row["medicine_id"]) else str(row["medicine_id"]).strip()
        if fac_id not in valid_fac_ids:
            errors.append(
                f"{file_label} row {rnum}: unknown facility_id '{fac_id}'. Add it to facilities.csv or correct the ID."
            )
            continue
        if med_id not in valid_med_ids:
            errors.append(
                f"{file_label} row {rnum}: unknown medicine_id '{med_id}'. Add it to medicines.csv or correct the ID."
            )
            continue

        units_val = pd.to_numeric(row["units_dispensed"], errors="coerce")
        if pd.isna(units_val) or float(units_val) < 0:
            errors.append(
                f"{file_label} row {rnum}: units_dispensed '{row['units_dispensed']}' cannot be negative or non-numeric."
            )
            continue

        cleaned_rows.append(
            {
                "date": pd.Timestamp(dt_val).strftime("%Y-%m-%d"),
                "facility_id": fac_id,
                "medicine_id": med_id,
                "units_dispensed": round(float(units_val)),
            }
        )

    cleaned_df = pd.DataFrame(cleaned_rows)
    if not cleaned_df.empty:
        counts = cleaned_df.groupby(["facility_id", "medicine_id"])["date"].nunique()
        short_pairs = [
            f"{fac}/{med} ({days}d)"
            for (fac, med), days in counts.items()
            if int(days) < 14
        ]
        if short_pairs:
            preview = ", ".join(short_pairs[:5])
            extra = f" (+{len(short_pairs) - 5} more)" if len(short_pairs) > 5 else ""
            warnings.append(
                f"{file_label}: {len(short_pairs)} facility-medicine pair(s) have fewer than 14 days "
                f"of history ({preview}{extra}); rolling-mean fallback will be used."
            )

    return cleaned_df, errors, warnings


def _validate_pending_orders(
    raw_df: pd.DataFrame | None,
    valid_fac_ids: set[str],
    valid_med_ids: set[str],
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Validate optional pending_orders table, defaulting to empty if omitted."""
    errors: list[str] = []
    warnings: list[str] = []
    file_label = "pending_orders.csv"
    if raw_df is None:
        warnings.append(
            f"{file_label} not provided; assuming 0 open inbound purchase orders."
        )
        return pd.DataFrame(columns=PENDING_ORDERS_COLUMNS), errors, warnings

    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS["pending_orders"] if c not in df.columns]
    if missing:
        return pd.DataFrame(columns=PENDING_ORDERS_COLUMNS), [
            f"{file_label}: missing required column(s) {', '.join(missing)}. Add them to the CSV header."
        ], warnings
    if df.empty:
        return pd.DataFrame(columns=PENDING_ORDERS_COLUMNS), errors, warnings

    if "status" not in df.columns:
        df["status"] = "Confirmed"

    seen_orders: set[str] = set()
    cleaned_rows: list[dict[str, Any]] = []
    for pos, (_, row) in enumerate(df.iterrows()):
        rnum = _row_num(pos)
        order_id = "" if pd.isna(row["order_id"]) else str(row["order_id"]).strip()
        if not order_id:
            errors.append(
                f"{file_label} row {rnum}: order_id is blank. Provide a unique order ID."
            )
            continue
        if order_id in seen_orders:
            errors.append(
                f"{file_label} row {rnum}: duplicate order_id '{order_id}'. Make each order_id unique."
            )
            continue
        seen_orders.add(order_id)

        fac_id = "" if pd.isna(row["facility_id"]) else str(row["facility_id"]).strip()
        med_id = "" if pd.isna(row["medicine_id"]) else str(row["medicine_id"]).strip()
        if fac_id not in valid_fac_ids:
            errors.append(
                f"{file_label} row {rnum}: unknown facility_id '{fac_id}'. Add it to facilities.csv or correct the ID."
            )
            continue
        if med_id not in valid_med_ids:
            errors.append(
                f"{file_label} row {rnum}: unknown medicine_id '{med_id}'. Add it to medicines.csv or correct the ID."
            )
            continue

        qty_val = pd.to_numeric(row["quantity_ordered"], errors="coerce")
        if pd.isna(qty_val) or float(qty_val) <= 0:
            errors.append(
                f"{file_label} row {rnum}: quantity_ordered '{row['quantity_ordered']}' must be greater than 0."
            )
            continue

        arr_dt = pd.to_datetime(row["expected_arrival_date"], errors="coerce")
        if pd.isna(arr_dt):
            errors.append(
                f"{file_label} row {rnum}: invalid expected_arrival_date '{row['expected_arrival_date']}'. Use YYYY-MM-DD format."
            )
            continue

        status_raw = row["status"]
        status_str = (
            "Confirmed"
            if pd.isna(status_raw) or not str(status_raw).strip()
            else str(status_raw).strip()
        )
        cleaned_rows.append(
            {
                "order_id": order_id,
                "facility_id": fac_id,
                "medicine_id": med_id,
                "quantity_ordered": round(float(qty_val)),
                "expected_arrival_date": pd.Timestamp(arr_dt).strftime("%Y-%m-%d"),
                "status": status_str,
            }
        )

    return pd.DataFrame(cleaned_rows, columns=PENDING_ORDERS_COLUMNS), errors, warnings


def validate_datasets(
    datasets: dict[str, pd.DataFrame],
) -> tuple[dict[str, pd.DataFrame], list[str], list[str]]:
    """Validate and normalize uploaded or loaded supply-chain CSV DataFrames.

    Returns:
        Tuple of (cleaned_datasets, errors, warnings). Errors block running the
        analytics pipeline; warnings allow running with informational notices.
    """
    errors: list[str] = []
    warnings: list[str] = []

    fac_clean, fac_err = _validate_facilities(datasets.get("facilities"))
    med_clean, med_err = _validate_medicines(datasets.get("medicines"))
    errors.extend(fac_err)
    errors.extend(med_err)

    valid_fac_ids = set(fac_clean["facility_id"]) if not fac_clean.empty else set()
    valid_med_ids = set(med_clean["medicine_id"]) if not med_clean.empty else set()

    # If master tables failed completely, avoid cascading noisy foreign-key errors.
    if fac_err or med_err:
        return {}, errors, warnings

    inv_clean, inv_err = _validate_inventory(
        datasets.get("inventory_batches"), valid_fac_ids, valid_med_ids
    )
    cons_clean, cons_err, cons_warn = _validate_consumption(
        datasets.get("daily_consumption"), valid_fac_ids, valid_med_ids
    )
    po_clean, po_err, po_warn = _validate_pending_orders(
        datasets.get("pending_orders"), valid_fac_ids, valid_med_ids
    )

    errors.extend(inv_err)
    errors.extend(cons_err)
    errors.extend(po_err)
    warnings.extend(cons_warn)
    warnings.extend(po_warn)

    if errors:
        return {}, errors, warnings

    cleaned = {
        "facilities": fac_clean,
        "medicines": med_clean,
        "inventory_batches": inv_clean,
        "daily_consumption": cons_clean,
        "pending_orders": po_clean,
    }
    return cleaned, errors, warnings


def load_uploaded_csvs(
    uploaded_files: dict[str, Any],
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> tuple[dict[str, pd.DataFrame], list[str], list[str]]:
    """Read Streamlit UploadedFile objects in memory, enforce size cap, and validate."""
    raw_datasets: dict[str, pd.DataFrame] = {}
    parse_errors: list[str] = []

    for key in (
        "facilities",
        "medicines",
        "inventory_batches",
        "daily_consumption",
        "pending_orders",
    ):
        file_obj = uploaded_files.get(key)
        if file_obj is None:
            continue
        raw_bytes = file_obj.getvalue()
        if len(raw_bytes) > max_bytes:
            mb_limit = max_bytes // (1024 * 1024)
            parse_errors.append(
                f"{key}.csv exceeds the {mb_limit} MB size limit ({len(raw_bytes) / (1024 * 1024):.1f} MB). Trim the CSV before uploading."
            )
            continue
        try:
            frame = pd.read_csv(io.BytesIO(raw_bytes))
            if len(frame) > MAX_ROWS_PER_FILE:
                parse_errors.append(
                    f"{key}.csv has {len(frame):,} rows, above the {MAX_ROWS_PER_FILE:,} row limit. "
                    "Upload a smaller extract (for example, the last 90 days)."
                )
                continue
            if frame.shape[1] > MAX_COLUMNS_PER_FILE:
                parse_errors.append(
                    f"{key}.csv has {frame.shape[1]} columns, above the {MAX_COLUMNS_PER_FILE} column limit. "
                    "Remove unneeded columns and retry."
                )
                continue
            raw_datasets[key] = frame
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
            parse_errors.append(
                f"{key}.csv could not be parsed as UTF-8 CSV ({exc}). Export as standard UTF-8 CSV and retry."
            )

    if parse_errors:
        return {}, parse_errors, []

    return validate_datasets(raw_datasets)
