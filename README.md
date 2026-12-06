# AI Medicine Supply Intelligence Platform

AI-powered last-mile healthcare supply chain dashboard built for the **PromptWars x Technical Community University** hackathon.

## Core Capabilities
1. **Stockout Forecasting (`engine/forecasting.py`)**: Uses `statsmodels` damped Holt-Winters exponential smoothing (with 14-day rolling-mean fallback for short, flat, or `< 2`/day low-volume series) and FEFO batch depletion to predict stockout dates across all facility–medicine pairs.
2. **Expiry Risk Monitoring (`engine/expiry.py`)**: Allocates forecasted demand in FEFO order across batches, separates preventable `value_at_risk_inr` (batches within shelf life) from already-expired `written_off_value_inr`, and recommends concrete actions.
3. **Transit-Aware Redistribution (`engine/transfers.py`)**: Proposes `"Expiry rescue"` (`>= 21d` donor cover) and `"Shortage cover"` (`>= 30d` donor cover, non-Critical/High donors) transfers respecting Haversine range, `120 km` cold-chain cap, transit arrival before stockout, shelf life after transit, and balanced multi-trip splitting. Proposals always start as `"Pending approval"` and never auto-execute.
4. **Lead-Time Procurement (`engine/procurement.py`)**: Computes safety stock, reorder points, MOQ-rounded backup order quantities alongside transfer-adjusted quantities (`order_qty_if_transfers_approved`), late-order bridging flags, and high-value order alerts in INR.
5. **Plain-English Explanations & Gemini Rephrasing (`engine/explainer.py`)**: Deterministic number-backed reasons for every recommendation, a structured **AI Insights** breakdown, a 4-step **Demo Scenario** walkthrough, and optional on-click Gemini rephrasing via `GEMINI_API_KEY` with strict number/date verification.
6. **Real-Data CSV Upload (`data/loader.py`)**: Upload your own `facilities.csv`, `medicines.csv`, `inventory_batches.csv`, `daily_consumption.csv`, and optional `pending_orders.csv` (up to 20 MB per file). Uploaded CSVs are validated and processed strictly in memory for the current session and are never saved to `data/`.

## Setup & Running

```powershell
# Activate virtual environment
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Optional: configure GEMINI_API_KEY in .env (copy .env.example)
copy .env.example .env

# Run linter and test suite
ruff check app.py data engine tests
python -m pytest -W error -q

# Launch the Streamlit dashboard
streamlit run app.py
```

## Real-Data Upload Notes
- Download ready-to-fill templates directly from **Download Sample CSV Templates** in the sidebar.
- For uploaded data, the default **Reference Date** automatically sets to the day after the latest `daily_consumption.csv` date (adjustable in the sidebar).
- Upload validation reports file name, row number, and plain-English fixes for any schema, date, numeric, duplicate, or foreign-key errors; previous valid data stays active if an upload has errors.
