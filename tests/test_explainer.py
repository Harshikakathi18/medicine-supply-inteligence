"""Tests for plain-English explainers, AI Insights, Demo Story, and Gemini guardrails."""

from __future__ import annotations

import socket
import time
from types import SimpleNamespace

from data.generator import DEFAULT_REFERENCE_DATE, load_data
from engine.expiry import flag_expiring_batches
from engine.explainer import (
    build_ai_insight,
    build_demo_story,
    explain_expiry,
    explain_procurement,
    explain_stockout,
    explain_transfer,
    rephrase_with_gemini,
)
from engine.forecasting import forecast_demand, predict_stockouts
from engine.procurement import generate_procurement_recommendations
from engine.transfers import propose_transfers_with_gaps


def test_deterministic_row_explainers_non_empty_with_numbers_and_inr() -> None:
    """All 4 row-level explainers return non-empty strings containing real numbers & INR."""
    s_txt = explain_stockout(
        {
            "facility_name": "Facility A",
            "medicine_name": "Medicine X",
            "usable_stock": 5,
            "avg_daily_demand": 1.21,
            "days_until_stockout": 4.1,
            "predicted_stockout_date": "2026-12-10",
            "risk_level": "Critical",
        }
    )
    e_txt = explain_expiry(
        {
            "batch_id": "BAT-DEMO-BX1",
            "facility_name": "Facility B",
            "medicine_name": "Medicine X",
            "quantity_on_hand": 45,
            "days_to_expiry": 20,
            "expiry_date": "2026-12-26",
            "expiry_tier": "Critical",
            "recommended_action": "Urgent Redistribution / FEFO Priority",
            "projected_waste_units": 30.7,
            "value_at_risk_inr": 138.15,
            "written_off_value_inr": 0.0,
        }
    )
    t_txt = explain_transfer(
        {
            "transfer_type": "Expiry rescue",
            "medicine_name": "Medicine X",
            "batch_id": "BAT-DEMO-BX1",
            "source_facility_name": "Facility B",
            "dest_facility_name": "Facility A",
            "proposed_qty": 22,
            "distance_km": 33.8,
            "estimated_transit_days": 1,
            "estimated_arrival_date": "2026-12-07",
            "dest_days_until_stockout": 4.1,
            "estimated_waste_prevented_value_inr": 99.0,
            "status": "Pending approval",
        }
    )
    p_txt = explain_procurement(
        {
            "facility_name": "Facility A",
            "medicine_name": "Medicine X",
            "usable_stock": 5,
            "reorder_point": 17.1,
            "supplier_lead_time_days": 10,
            "headline_order_qty": 100,
            "estimated_cost_inr": 450.0,
            "order_by_date": "2026-12-06",
            "urgency": "Immediate",
            "fulfilment_path": "Transfer proposed: backup order shown",
        }
    )

    for txt in (s_txt, e_txt, t_txt, p_txt):
        assert isinstance(txt, str) and len(txt.strip()) > 20
        assert any(ch.isdigit() for ch in txt)

    assert "₹138.15" in e_txt
    assert "₹99" in t_txt
    assert "₹450" in p_txt


def test_gemini_number_preservation_guard_and_fallbacks(monkeypatch) -> None:
    """Guard rejects altered numbers/dates; fallback triggers on no key, error, and timeout."""
    draft = (
        "Facility A holds 5 units of Medicine X and stocks out on 2026-12-10; "
        "order 100 units (₹450) or transfer 22 units."
    )
    facts = {"usable_stock": 5, "order_qty": 100, "cost_inr": 450}

    # 1. Missing GEMINI_API_KEY falls back cleanly with no network call.
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert rephrase_with_gemini(facts, draft) == draft

    # 2. Mock client returning valid rewrite with identical numbers & dates succeeds.
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")

    class GoodClient:
        class models:
            @staticmethod
            def generate_content(model: str, contents: str) -> SimpleNamespace:
                _ = (model, contents)
                return SimpleNamespace(
                    text="Facility A currently has 5 units of Medicine X and faces stockout on 2026-12-10. Transfer 22 units or order 100 units (₹450)."
                )

    good_out = rephrase_with_gemini(facts, draft, client=GoodClient())
    assert "Facility A currently has 5 units" in good_out

    # 3. Mock client altering a number (100 -> 150) is rejected by guard -> falls back to draft.
    class BadNumberClient:
        class models:
            @staticmethod
            def generate_content(model: str, contents: str) -> SimpleNamespace:
                _ = (model, contents)
                return SimpleNamespace(
                    text="Facility A holds 5 units of Medicine X and stocks out on 2026-12-10; order 150 units (₹450) or transfer 22 units."
                )

    assert rephrase_with_gemini(facts, draft, client=BadNumberClient()) == draft

    # 4. Mock client changing a date is rejected -> falls back to draft.
    class BadDateClient:
        class models:
            @staticmethod
            def generate_content(model: str, contents: str) -> SimpleNamespace:
                _ = (model, contents)
                return SimpleNamespace(
                    text="Facility A holds 5 units of Medicine X and stocks out on 2026-12-12; order 100 units (₹450) or transfer 22 units."
                )

    assert rephrase_with_gemini(facts, draft, client=BadDateClient()) == draft

    # 5. Mock client raising an error falls back cleanly.
    class ErrorClient:
        class models:
            @staticmethod
            def generate_content(model: str, contents: str) -> SimpleNamespace:
                _ = (model, contents)
                raise RuntimeError("Simulated API outage")

    assert rephrase_with_gemini(facts, draft, client=ErrorClient()) == draft

    # 6. Mock client exceeding timeout falls back cleanly.
    class SlowClient:
        class models:
            @staticmethod
            def generate_content(model: str, contents: str) -> SimpleNamespace:
                _ = (model, contents)
                time.sleep(0.3)
                return SimpleNamespace(text=draft)

    assert rephrase_with_gemini(facts, draft, timeout_seconds=0.05, client=SlowClient()) == draft


def test_ai_insight_and_demo_story_on_real_data() -> None:
    """AI Insight names facility/type/region/criticality/category and demo story has all facts."""
    datasets = load_data()
    ref = DEFAULT_REFERENCE_DATE
    forecasts = forecast_demand(datasets["daily_consumption"], reference_date=ref, horizon_days=30)
    stockouts = predict_stockouts(
        forecasts,
        datasets["inventory_batches"],
        datasets["medicines"],
        datasets["facilities"],
        reference_date=ref,
    )
    expiry = flag_expiring_batches(
        datasets["inventory_batches"],
        forecasts,
        datasets["medicines"],
        datasets["facilities"],
        reference_date=ref,
    )
    transfers, gaps = propose_transfers_with_gaps(
        stockouts, expiry, datasets["facilities"], datasets["medicines"], reference_date=ref
    )
    procurement = generate_procurement_recommendations(
        stockouts,
        datasets["medicines"],
        datasets["pending_orders"],
        transfers,
        reference_date=ref,
        unmet_gaps_df=gaps,
    )

    insight_ax = build_ai_insight(
        "FAC-A",
        "MED-01",
        stockouts,
        expiry,
        transfers,
        procurement,
        datasets["facilities"],
        datasets["medicines"],
        forecasts,
    )
    assert set(insight_ax.keys()) == {
        "why",
        "who_affected",
        "action_to_reduce_risk",
        "confidence_and_assumptions",
    }
    assert "Primary Clinic" in insight_ax["who_affected"]
    assert "North" in insight_ax["who_affected"]
    assert "Critical" in insight_ax["who_affected"]
    assert "Antibiotic" in insight_ax["who_affected"]
    assert "TRF-0002" in insight_ax["action_to_reduce_risk"]

    story = build_demo_story(stockouts, expiry, transfers, procurement)
    joined_story = " ".join(item["summary"] for item in story)
    assert len(story) == 4
    assert "4.1 days" in joined_story
    assert "BAT-DEMO-BX1" in joined_story
    assert "Pending approval" in joined_story


def test_no_socket_connection_during_explainer_and_procurement(monkeypatch) -> None:
    """Fail immediately if any network socket connection is attempted in explainer or procurement."""

    def _forbid_socket(*_args, **_kwargs) -> None:
        raise AssertionError("Unexpected network socket connection attempted during tests")

    monkeypatch.setattr(socket.socket, "connect", _forbid_socket)
    monkeypatch.setattr(socket, "create_connection", _forbid_socket)

    datasets = load_data()
    ref = DEFAULT_REFERENCE_DATE
    forecasts = forecast_demand(datasets["daily_consumption"], reference_date=ref, horizon_days=30)
    stockouts = predict_stockouts(
        forecasts,
        datasets["inventory_batches"],
        datasets["medicines"],
        datasets["facilities"],
        reference_date=ref,
    )
    expiry = flag_expiring_batches(
        datasets["inventory_batches"],
        forecasts,
        datasets["medicines"],
        datasets["facilities"],
        reference_date=ref,
    )
    transfers, gaps = propose_transfers_with_gaps(
        stockouts, expiry, datasets["facilities"], datasets["medicines"], reference_date=ref
    )
    procurement = generate_procurement_recommendations(
        stockouts,
        datasets["medicines"],
        datasets["pending_orders"],
        transfers,
        reference_date=ref,
        unmet_gaps_df=gaps,
    )
    assert not procurement.empty

    insight = build_ai_insight(
        "FAC-A",
        "MED-01",
        stockouts,
        expiry,
        transfers,
        procurement,
        datasets["facilities"],
        datasets["medicines"],
        forecasts,
        use_gemini=True,
    )
    assert insight["why"]
    draft = "Facility A holds 5 units on 2026-12-10."
    assert rephrase_with_gemini({"usable_stock": 5}, draft) == draft
    assert build_demo_story(stockouts, expiry, transfers, procurement)
