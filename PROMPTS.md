# Prompt Log

Record of user prompts to Antigravity and what each produced.

| Step | Prompt Summary | Outcome |
| :--- | :--- | :--- |
| 0 | Requested implementation plan (folder structure, schema, module I/O, Streamlit layout) following `AGENTS.md` without writing code yet. | Created `implementation_plan.md` artifact. |
| 1 | Approved plan with review revisions (8 facilities/3 regions, 16 medicines with cold-chain, X/Y/Z `DEMO SCENARIO`, Gemini via `GEMINI_API_KEY`, transit-time gate, AI Insights panel, procurement toggle, `<10s` load caching, prompt log) and requested building Step 1 (Generator) first. | Updated `implementation_plan.md`; created `requirements.txt`, `.env.example`, `data/generator.py`, generated CSVs, and verified `tests/test_generator.py`. |
| 2 | Build Step 2 (`engine/forecasting.py` and `tests/test_forecasting.py`), verify `FAC-A` Medicine X is Critical at ~4 days, exclude expired batches, test rolling-mean fallback, suppress warnings, tune non-demo risk distribution, and optimize `forecast_demand` cold-start under 5s. | Forecasting built; A's X is Critical at 3.9 days; 8 tests pass. |
| 3 | Build Step 3 (`engine/expiry.py` and `tests/test_expiry.py`) with FEFO allocation, boundary tests (incl. 30 & 60 days), `BAT-DEMO-BX1` waste check, and top 10 batches by value at risk. | Built `engine/expiry.py` and `tests/test_expiry.py`; verified FEFO waste and tier boundaries. |
| 3b | Switch currency to INR (`unit_cost_inr`, `value_at_risk_inr`, `format_inr()`), separate `written_off_value_inr` for already-expired stock, keep expired batches `<= 5%`, and align `FAC-B` `MED-01` comment with 37 waste units. | Added `engine/formatting.py` (`format_inr`), updated `data/generator.py` with realistic INR prices, separated `value_at_risk_inr` vs `written_off_value_inr`, and verified all tests. |
| 3c | Fix `FAC-B` `MED-01` forecast drift (`damped_trend=True` + 14d rolling-mean fallback `< 2` units/day), restore `< 5s` uncached forecast test, update `implementation_plan.md` (Section 2, 3.3, 4), and verify with `pytest`, `ruff`, and USD/old-column grep. | Fixed low-volume drift (`FAC-B` `MED-01` = `0.71/day`, `BAT-DEMO-BX1` waste = `30.7`), uncached forecast `< 5s`, `implementation_plan.md` updated, and `pytest`/`ruff` clean. |
