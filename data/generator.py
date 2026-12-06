"""Deterministic simulated dataset generator for medicine supply intelligence.

Generates 8 facilities across 3 regions, 16 essential medicines (including cold-chain),
90 days of daily consumption history, batch-level inventory with expiry dates, and
open supplier purchase orders.

Explicitly embeds the hackathon DEMO SCENARIO across Facilities A, B, and C for
Medicines X, Y, and Z:
- Medicine X stock (A / B / C): 5 / 100 / 20, with A consuming ~1.25 units/day (~4-day
  stockout) and B holding soon-expiring batches that expire before B can consume them.
- Medicine Y stock (A / B / C): 80 / 10 / 15.
- Medicine Z stock (A / B / C): 20 / 15 / 120.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_SEED = 42
DEFAULT_REFERENCE_DATE = pd.Timestamp("2026-12-06")
DEFAULT_HISTORY_DAYS = 90
DEFAULT_DATA_DIR = Path(__file__).resolve().parent


def _build_facilities() -> pd.DataFrame:
    """Return master table of 8 facilities distributed across 3 regions."""
    rows = [
        # Facilities A, B, C are in nearby coordinates so rapid transfers are feasible.
        ("FAC-A", "Facility A - North Valley Clinic", "Primary Clinic", "North", 28.7041, 77.1025, 3500),
        ("FAC-B", "Facility B - Metro Central Hub", "Regional Hub", "North", 28.5355, 77.3910, 18000),
        ("FAC-C", "Facility C - Heartland District Hospital", "District Hospital", "Central", 28.4595, 77.0266, 11000),
        ("FAC-04", "Northridge District Hospital", "District Hospital", "North", 28.9845, 77.7064, 9500),
        ("FAC-05", "Central East Health Center", "Primary Clinic", "Central", 28.6692, 77.4538, 4000),
        ("FAC-06", "Central Regional Depot", "Regional Hub", "Central", 27.1767, 78.0081, 16000),
        ("FAC-07", "South Ridge District Hospital", "District Hospital", "South", 26.9124, 75.7873, 10500),
        ("FAC-08", "South Plains Rural Clinic", "Primary Clinic", "South", 26.4499, 74.6399, 3200),
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "facility_id",
            "facility_name",
            "facility_type",
            "region",
            "latitude",
            "longitude",
            "storage_capacity_units",
        ],
    )


def _build_medicines() -> pd.DataFrame:
    """Return catalog of 16 real essential medicines, including cold-chain items."""
    rows = [
        # First 3 items anchor the DEMO SCENARIO (Medicines X, Y, Z).
        # Prices are realistic Indian procurement prices in INR per unit.
        ("MED-01", "Amoxicillin 500mg (Medicine X)", "Antibiotic", False, "tablets", 4.50, "Critical", 10, 100, 365),
        ("MED-02", "Paracetamol 500mg (Medicine Y)", "Analgesic", False, "tablets", 1.20, "High", 7, 200, 540),
        ("MED-03", "Oral Rehydration Salts (Medicine Z)", "Emergency", False, "sachets", 8.00, "Critical", 8, 150, 730),
        # Additional 13 essential medicines (including 4 cold-chain items).
        ("MED-04", "Insulin Glargine 100IU/mL", "Cold-Chain", True, "vials", 850.00, "Critical", 14, 25, 180),
        ("MED-05", "Oxytocin 10IU/mL", "Cold-Chain", True, "vials", 42.00, "Critical", 12, 40, 180),
        ("MED-06", "Pentavalent Vaccine (DTP-HepB-Hib)", "Cold-Chain", True, "doses", 320.00, "Critical", 15, 50, 150),
        ("MED-07", "Epinephrine 1mg/mL", "Emergency", False, "vials", 65.00, "Critical", 9, 30, 365),
        ("MED-08", "Azithromycin 250mg", "Antibiotic", False, "tablets", 11.50, "High", 10, 80, 365),
        ("MED-09", "Ceftriaxone 1g IV", "Antibiotic", False, "vials", 58.00, "Critical", 11, 50, 365),
        ("MED-10", "Metformin 500mg", "Chronic Care", False, "tablets", 1.80, "High", 7, 200, 730),
        ("MED-11", "Amlodipine 5mg", "Chronic Care", False, "tablets", 1.50, "High", 7, 200, 730),
        ("MED-12", "Salbutamol Inhaler 100mcg", "Chronic Care", False, "inhalers", 145.00, "High", 10, 40, 540),
        ("MED-13", "Artemether-Lumefantrine 20/120mg", "Emergency", False, "tablets", 14.00, "Critical", 12, 100, 365),
        ("MED-14", "Ibuprofen 400mg", "Analgesic", False, "tablets", 2.00, "Standard", 6, 250, 730),
        ("MED-15", "Rifampicin-Isoniazid 150/75mg", "Antibiotic", False, "tablets", 6.50, "High", 14, 120, 365),
        ("MED-16", "Rotavirus Oral Vaccine", "Cold-Chain", True, "doses", 1150.00, "High", 16, 50, 120),
    ]
    return pd.DataFrame(
        rows,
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


def _demo_daily_rate(facility_id: str, medicine_id: str) -> float | None:
    """Return pinned daily consumption rates for the DEMO SCENARIO pairs."""
    # DEMO SCENARIO rates:
    # - FAC-A uses ~1.25 units/day of Medicine X -> 5 units = ~4 days until stockout.
    # - FAC-B uses ~1.0 unit/day of Medicine X -> part of its 100 units expires before use.
    pinned: dict[tuple[str, str], float] = {
        ("FAC-A", "MED-01"): 1.25,
        ("FAC-B", "MED-01"): 1.0,
        ("FAC-C", "MED-01"): 1.5,
        ("FAC-A", "MED-02"): 1.0,
        ("FAC-B", "MED-02"): 3.0,
        ("FAC-C", "MED-02"): 1.5,
        ("FAC-A", "MED-03"): 2.5,
        ("FAC-B", "MED-03"): 2.5,
        ("FAC-C", "MED-03"): 1.5,
    }
    return pinned.get((facility_id, medicine_id))


def _generate_consumption_history(
    facilities_df: pd.DataFrame,
    medicines_df: pd.DataFrame,
    reference_date: pd.Timestamp,
    history_days: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate 90 days of daily consumption across all 8 x 16 facility-medicine pairs."""
    start_date = reference_date - timedelta(days=history_days)
    dates = pd.date_range(start=start_date, periods=history_days, freq="D")

    type_multiplier = {
        "Regional Hub": 1.6,
        "District Hospital": 1.25,
        "Primary Clinic": 0.75,
    }

    records: list[dict[str, object]] = []
    for _, fac in facilities_df.iterrows():
        fac_id = str(fac["facility_id"])
        fac_mult = type_multiplier[str(fac["facility_type"])]

        for _, med in medicines_df.iterrows():
            med_id = str(med["medicine_id"])
            pinned_rate = _demo_daily_rate(fac_id, med_id)

            if fac_id == "FAC-A" and med_id == "MED-01":
                # Deterministic repeating [1, 1, 1, 2] cycle so average is ~1.25/day.
                pattern = [1, 1, 1, 2]
                for idx, dt in enumerate(dates):
                    records.append(
                        {
                            "date": dt.strftime("%Y-%m-%d"),
                            "facility_id": fac_id,
                            "medicine_id": med_id,
                            "units_dispensed": pattern[idx % 4],
                        }
                    )
                continue

            base_rate = pinned_rate if pinned_rate is not None else float(rng.uniform(1.2, 6.5) * fac_mult)
            trend_slope = 0.0 if pinned_rate is not None else float(rng.uniform(-0.004, 0.012))

            for idx, dt in enumerate(dates):
                weekday_factor = 0.85 if dt.day_of_week >= 5 else 1.05
                if pinned_rate is not None:
                    expected = max(0.1, base_rate)
                else:
                    expected = max(0.2, (base_rate + trend_slope * idx) * weekday_factor)
                units = int(rng.poisson(lam=expected))
                records.append(
                    {
                        "date": dt.strftime("%Y-%m-%d"),
                        "facility_id": fac_id,
                        "medicine_id": med_id,
                        "units_dispensed": units,
                    }
                )

    return pd.DataFrame(records)


def _demo_batches(reference_date: pd.Timestamp) -> list[dict[str, object]]:
    """Build exact DEMO SCENARIO batches for Facilities A/B/C and Medicines X/Y/Z."""
    # DEMO SCENARIO:
    # Medicine X (MED-01): A=5, B=100, C=20
    # Medicine Y (MED-02): A=80, B=10, C=15
    # Medicine Z (MED-03): A=20, B=15, C=120
    specs = [
        # Medicine X
        ("BAT-DEMO-AX1", "FAC-A", "MED-01", "LOT-X-101", 5, -30, 90),
        # B holds 100 units of X across 3 batches; 45 units expire in 20 days while B's Poisson
        # demand (90d mean ~0.84/day, 14d rolling-mean forecast ~0.71/day) uses ~14.3 units before
        # expiry, leaving ~30.7 units projected to expire unused unless transferred (soonest-expiring first).
        ("BAT-DEMO-BX1", "FAC-B", "MED-01", "LOT-X-201", 45, -180, 20),
        ("BAT-DEMO-BX2", "FAC-B", "MED-01", "LOT-X-202", 30, -120, 48),
        ("BAT-DEMO-BX3", "FAC-B", "MED-01", "LOT-X-203", 25, -20, 180),
        ("BAT-DEMO-CX1", "FAC-C", "MED-01", "LOT-X-301", 20, -45, 110),
        # Medicine Y
        ("BAT-DEMO-AY1", "FAC-A", "MED-02", "LOT-Y-101", 35, -160, 25),
        ("BAT-DEMO-AY2", "FAC-A", "MED-02", "LOT-Y-102", 45, -30, 150),
        ("BAT-DEMO-BY1", "FAC-B", "MED-02", "LOT-Y-201", 10, -25, 95),
        ("BAT-DEMO-CY1", "FAC-C", "MED-02", "LOT-Y-301", 15, -35, 120),
        # Medicine Z
        ("BAT-DEMO-AZ1", "FAC-A", "MED-03", "LOT-Z-101", 20, -40, 100),
        ("BAT-DEMO-BZ1", "FAC-B", "MED-03", "LOT-Z-201", 15, -30, 90),
        ("BAT-DEMO-CZ1", "FAC-C", "MED-03", "LOT-Z-301", 50, -190, 26),
        ("BAT-DEMO-CZ2", "FAC-C", "MED-03", "LOT-Z-302", 70, -25, 200),
    ]

    batches: list[dict[str, object]] = []
    for batch_id, fac_id, med_id, lot, qty, rec_offset, exp_offset in specs:
        batches.append(
            {
                "batch_id": batch_id,
                "facility_id": fac_id,
                "medicine_id": med_id,
                "lot_number": lot,
                "quantity_on_hand": qty,
                "received_date": (reference_date + timedelta(days=rec_offset)).strftime("%Y-%m-%d"),
                "expiry_date": (reference_date + timedelta(days=exp_offset)).strftime("%Y-%m-%d"),
            }
        )
    return batches


def _generate_inventory_batches(
    facilities_df: pd.DataFrame,
    medicines_df: pd.DataFrame,
    consumption_df: pd.DataFrame,
    reference_date: pd.Timestamp,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate batch-level inventory including DEMO SCENARIO and varied risk profiles."""
    demo_pairs = {
        ("FAC-A", "MED-01"),
        ("FAC-B", "MED-01"),
        ("FAC-C", "MED-01"),
        ("FAC-A", "MED-02"),
        ("FAC-B", "MED-02"),
        ("FAC-C", "MED-02"),
        ("FAC-A", "MED-03"),
        ("FAC-B", "MED-03"),
        ("FAC-C", "MED-03"),
    }

    mean_demand = (
        consumption_df.groupby(["facility_id", "medicine_id"])["units_dispensed"]
        .mean()
        .to_dict()
    )

    batches = _demo_batches(reference_date)
    batch_counter = 1
    expired_count = 0
    max_expired_batches = 10  # Keep already-expired batches <= ~5% of total batches

    for _, fac in facilities_df.iterrows():
        fac_id = str(fac["facility_id"])
        for _, med in medicines_df.iterrows():
            med_id = str(med["medicine_id"])
            if (fac_id, med_id) in demo_pairs:
                continue

            avg_daily = float(mean_demand[(fac_id, med_id)])
            shelf_life = int(med["shelf_life_days"])

            # Assign diverse cover profiles so risk_level stays realistic:
            # ~10-15% Critical, ~15-20% High, ~20-25% Medium, rest Low.
            roll = float(rng.random())
            if roll < 0.10:
                # Imminent shortage (2.5 to 6.5 days of stock)
                cover_days = float(rng.uniform(2.5, 6.5))
            elif roll < 0.27:
                # Moderate shortage (8.5 to 13.5 days of stock)
                cover_days = float(rng.uniform(8.5, 13.5))
            elif roll < 0.50:
                # Medium horizon risk (16 to 28 days of stock)
                cover_days = float(rng.uniform(16.0, 28.0))
            elif roll < 0.78:
                # Healthy stock (35 to 55 days of stock)
                cover_days = float(rng.uniform(35.0, 55.0))
            else:
                # Overstock / surplus (55 to 95 days of stock)
                cover_days = float(rng.uniform(55.0, 95.0))

            total_qty = max(1, round(avg_daily * cover_days))
            n_batches = 2 if total_qty >= 40 else 1
            split_qtys = [total_qty] if n_batches == 1 else [total_qty // 2, total_qty - total_qty // 2]

            for b_idx, qty in enumerate(split_qtys):
                if b_idx == 0 and cover_days > 55 and rng.random() < 0.50:
                    # Near-expiry surplus batch (18 to 55 days remaining)
                    exp_offset = int(rng.integers(18, 56))
                elif (
                    expired_count < max_expired_batches
                    and b_idx == 0
                    and n_batches == 2
                    and cover_days > 35
                    and rng.random() < 0.12
                ):
                    # Occasional expired batch on well-stocked pairs so usable stock stays intact
                    exp_offset = int(rng.integers(-10, 0))
                    expired_count += 1
                else:
                    exp_offset = int(rng.integers(max(45, shelf_life // 4), max(90, shelf_life)))

                rec_offset = -int(rng.integers(15, 120))
                batches.append(
                    {
                        "batch_id": f"BAT-{batch_counter:04d}",
                        "facility_id": fac_id,
                        "medicine_id": med_id,
                        "lot_number": f"LOT-{med_id.split('-')[1]}-{batch_counter:03d}",
                        "quantity_on_hand": int(qty),
                        "received_date": (reference_date + timedelta(days=rec_offset)).strftime("%Y-%m-%d"),
                        "expiry_date": (reference_date + timedelta(days=exp_offset)).strftime("%Y-%m-%d"),
                    }
                )
                batch_counter += 1

    return pd.DataFrame(batches)


def _generate_pending_orders(
    facilities_df: pd.DataFrame,
    medicines_df: pd.DataFrame,
    inventory_df: pd.DataFrame,
    consumption_df: pd.DataFrame,
    reference_date: pd.Timestamp,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate realistic open purchase orders (excluding FAC-A/MED-01 demo shortage)."""
    stock_by_pair = (
        inventory_df.groupby(["facility_id", "medicine_id"])["quantity_on_hand"]
        .sum()
        .to_dict()
    )
    demand_by_pair = (
        consumption_df.groupby(["facility_id", "medicine_id"])["units_dispensed"]
        .mean()
        .to_dict()
    )
    med_lookup = medicines_df.set_index("medicine_id").to_dict(orient="index")

    orders: list[dict[str, object]] = []
    order_counter = 1001

    for _, fac in facilities_df.iterrows():
        fac_id = str(fac["facility_id"])
        for med_id, med_info in med_lookup.items():
            # Keep DEMO SCENARIO shortage pairs clean of inbound POs so transfer + PO need is clear.
            if fac_id in {"FAC-A", "FAC-B", "FAC-C"} and med_id in {"MED-01", "MED-02", "MED-03"}:
                continue

            stock = float(stock_by_pair.get((fac_id, med_id), 0))
            avg_daily = max(0.1, float(demand_by_pair.get((fac_id, med_id), 1.0)))
            days_cover = stock / avg_daily

            if days_cover < 12 and rng.random() < 0.35:
                lead = int(med_info["supplier_lead_time_days"])
                moq = int(med_info["min_order_qty"])
                arrival_offset = int(rng.integers(2, max(4, lead)))
                qty = max(moq, int(round(avg_daily * 30 / 10.0) * 10))
                orders.append(
                    {
                        "order_id": f"PO-{order_counter}",
                        "facility_id": fac_id,
                        "medicine_id": med_id,
                        "quantity_ordered": qty,
                        "expected_arrival_date": (reference_date + timedelta(days=arrival_offset)).strftime("%Y-%m-%d"),
                        "status": "In Transit" if arrival_offset <= 5 else "Confirmed",
                    }
                )
                order_counter += 1

    return pd.DataFrame(
        orders,
        columns=[
            "order_id",
            "facility_id",
            "medicine_id",
            "quantity_ordered",
            "expected_arrival_date",
            "status",
        ],
    )


def generate_all_data(
    output_dir: Path | str | None = DEFAULT_DATA_DIR,
    seed: int = DEFAULT_SEED,
    reference_date: pd.Timestamp = DEFAULT_REFERENCE_DATE,
    history_days: int = DEFAULT_HISTORY_DAYS,
) -> dict[str, pd.DataFrame]:
    """Generate all simulated datasets and optionally write CSV files to output_dir.

    Args:
        output_dir: Directory where CSV files are saved. Pass None to skip writing to disk.
        seed: Random seed for reproducible data generation.
        reference_date: Snapshot date representing "today" for inventory & forecasts.
        history_days: Number of historical consumption days before reference_date.

    Returns:
        Dictionary mapping dataset names to generated DataFrames.
    """
    rng = np.random.default_rng(seed)

    facilities_df = _build_facilities()
    medicines_df = _build_medicines()
    consumption_df = _generate_consumption_history(
        facilities_df=facilities_df,
        medicines_df=medicines_df,
        reference_date=reference_date,
        history_days=history_days,
        rng=rng,
    )
    inventory_df = _generate_inventory_batches(
        facilities_df=facilities_df,
        medicines_df=medicines_df,
        consumption_df=consumption_df,
        reference_date=reference_date,
        rng=rng,
    )
    pending_orders_df = _generate_pending_orders(
        facilities_df=facilities_df,
        medicines_df=medicines_df,
        inventory_df=inventory_df,
        consumption_df=consumption_df,
        reference_date=reference_date,
        rng=rng,
    )

    datasets = {
        "facilities": facilities_df,
        "medicines": medicines_df,
        "inventory_batches": inventory_df,
        "daily_consumption": consumption_df,
        "pending_orders": pending_orders_df,
    }

    if output_dir is not None:
        target = Path(output_dir)
        target.mkdir(parents=True, exist_ok=True)
        for name, df in datasets.items():
            df.to_csv(target / f"{name}.csv", index=False)

    return datasets


def load_data(data_dir: Path | str = DEFAULT_DATA_DIR) -> dict[str, pd.DataFrame]:
    """Load generated CSV files from data_dir, generating them if missing."""
    target = Path(data_dir)
    names = [
        "facilities",
        "medicines",
        "inventory_batches",
        "daily_consumption",
        "pending_orders",
    ]
    if not all((target / f"{name}.csv").exists() for name in names):
        return generate_all_data(output_dir=target)

    return {name: pd.read_csv(target / f"{name}.csv") for name in names}


if __name__ == "__main__":
    generated = generate_all_data()
    for table_name, table_df in generated.items():
        print(f"Generated {table_name}.csv: {len(table_df)} rows")
