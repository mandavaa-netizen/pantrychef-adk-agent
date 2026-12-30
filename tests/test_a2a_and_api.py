"""Tests for A2A protocol server (AgentCard discovery) and FastAPI REST API + HITL /v1/confirm."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from pantrychef_agent.a2a_server import create_a2a_app
from pantrychef_agent.api_server import create_api_app
from pantrychef_agent.app_factory import build_runtime
from pantrychef_agent.config import PantryChefSettings


def test_fastapi_rest_endpoints_and_hitl_confirm_flow(tmp_path: Path) -> None:
    settings = PantryChefSettings(
        app_name="pantrychef_api_test",
        model_name="synthetic",
        session_backend="memory",
        memory_file=tmp_path / "api_mem.json",
        otel_exporter="none",
    )
    rt = build_runtime(settings=settings)
    api = create_api_app(settings=settings, runtime=rt)

    with TestClient(api) as client:
        health = client.get("/healthz")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        ready = client.get("/readyz")
        assert ready.status_code == 200
        ready_body = ready.json()
        assert ready_body["ready"] is True
        assert ready_body["hitl_resumable"] is True
        assert set(ready_body["model_tiers"].keys()) == {"fast", "standard", "reasoning"}

        # Step 1: Request meal plan -> pauses at HITL checkout confirmation stop
        chat = client.post(
            "/v1/chat",
            json={
                "user_id": "api_chef",
                "message": "Generate a 2-day meal plan and grocery list.",
                "weekly_budget_usd": 25.0,
                "allergies": ["peanuts"],
            },
        )
        assert chat.status_code == 200
        body = chat.json()
        assert body["plan_approved"] is True
        assert body["refinement_iterations"] >= 2
        assert body["awaiting_human_confirmation"] is True
        assert body["pending_confirmation"] is not None
        assert len(body["model_routing_log"]) >= 4

        # Step 2: Approve via POST /v1/confirm -> resumes and completes synthetic order
        conf = body["pending_confirmation"]
        confirm_resp = client.post(
            "/v1/confirm",
            json={
                "user_id": "api_chef",
                "session_id": body["session_id"],
                "invocation_id": conf["invocation_id"],
                "confirmation_call_id": conf["confirmation_call_id"],
                "confirmed": True,
                "reviewer": "api_human_approver",
                "note": "Approved over REST",
            },
        )
        assert confirm_resp.status_code == 200
        resumed = confirm_resp.json()
        assert resumed["awaiting_human_confirmation"] is False
        assert resumed["hitl_status"] == "approved"
        assert resumed["synthetic_order_receipt"]["order_id"].startswith("SYNTH-ORD-")

        metrics = client.get("/v1/metrics")
        assert metrics.status_code == 200
        m_body = metrics.json()
        assert m_body["counts"]["runs"] >= 2
        assert m_body["counts"]["hitl_pauses"] >= 1
        assert m_body["counts"]["hitl_approvals"] >= 1
        assert len(m_body["model_calls_by_tier"]) >= 2


def test_a2a_agent_card_discovery(tmp_path: Path) -> None:
    settings = PantryChefSettings(
        app_name="pantrychef_a2a_test",
        model_name="synthetic",
        session_backend="memory",
        memory_file=tmp_path / "a2a_mem.json",
        otel_exporter="none",
        public_url="http://localhost:8081",
    )
    rt = build_runtime(settings=settings)
    a2a_app = create_a2a_app(settings=settings, runtime=rt)

    with TestClient(a2a_app) as client:
        resp = client.get("/.well-known/agent-card.json")
        assert resp.status_code == 200
        card = resp.json()
        assert card["name"] == "pantrychef_concierge"
        assert "skills" in card and len(card["skills"]) >= 1
