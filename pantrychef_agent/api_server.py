"""FastAPI REST & OpenAPI interface for PantryChef ADK Agent.

Provides typed HTTP endpoints, liveness/readiness health checks, OpenAPI docs
(`/docs`), runtime telemetry metrics (`/v1/metrics`), multi-turn session chat
(`/v1/chat`), and explicit Human-in-the-Loop approval/rejection resumption
(`/v1/confirm`) backed by ADK's resumable Runner.
"""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

from pantrychef_agent.app_factory import PantryChefRuntime, build_runtime
from pantrychef_agent.config import PantryChefSettings, get_settings


class ChatRequest(BaseModel):
    """Typed REST payload for sending a message to PantryChef."""

    user_id: str = Field(default="demo_chef", min_length=1, max_length=64)
    session_id: str | None = Field(default=None, max_length=128)
    message: str = Field(..., min_length=1, max_length=2000)
    weekly_budget_usd: float | None = Field(default=None, gt=0, le=5000)
    allergies: list[str] | None = None
    dietary_preferences: list[str] | None = None


class ConfirmRequest(BaseModel):
    """Typed REST payload to approve or reject a paused ADK HITL confirmation stop."""

    user_id: str = Field(..., min_length=1, max_length=64)
    session_id: str = Field(..., min_length=1, max_length=128)
    invocation_id: str = Field(..., min_length=1, max_length=128)
    confirmation_call_id: str = Field(..., min_length=1, max_length=128)
    confirmed: bool
    reviewer: str = Field(default="human_reviewer", min_length=1, max_length=64)
    note: str = Field(default="", max_length=500)
    max_spend_usd: float | None = Field(default=None, gt=0, le=5000)


class ChatResponse(BaseModel):
    """Structured REST response including execution trace, routing, and HITL state."""

    session_id: str
    user_id: str
    response: str
    agents_visited: list[str]
    tools_called: list[str]
    refinement_iterations: int
    plan_approved: bool
    saved_artifacts: list[dict[str, Any]]
    guardrail_block_reason: str | None = None
    awaiting_human_confirmation: bool = False
    pending_confirmation: dict[str, Any] | None = None
    hitl_status: str | None = None
    synthetic_order_receipt: dict[str, Any] | None = None
    model_routing_log: list[dict[str, Any]] = Field(default_factory=list)


def _to_chat_response(turn: dict[str, Any]) -> ChatResponse:
    return ChatResponse(
        session_id=turn["session_id"],
        user_id=turn["user_id"],
        response=turn["response"],
        agents_visited=turn["agents_visited"],
        tools_called=turn["tools_called"],
        refinement_iterations=turn["refinement_iterations"],
        plan_approved=turn["plan_approved"],
        saved_artifacts=turn["saved_artifacts"],
        guardrail_block_reason=turn["guardrail_block_reason"],
        awaiting_human_confirmation=bool(turn.get("awaiting_human_confirmation", False)),
        pending_confirmation=turn.get("pending_confirmation"),
        hitl_status=turn.get("hitl_status"),
        synthetic_order_receipt=turn.get("synthetic_order_receipt"),
        model_routing_log=list(turn.get("model_routing_log", [])),
    )


def create_api_app(
    *,
    settings: PantryChefSettings | None = None,
    runtime: PantryChefRuntime | None = None,
) -> FastAPI:
    """Create the FastAPI application bound to a PantryChefRuntime."""
    cfg = settings or get_settings()
    rt = runtime or build_runtime(settings=cfg)

    api = FastAPI(
        title="PantryChef ADK Concierge API",
        description=(
            "Strictly synthetic multi-agent meal planning, strategic model routing, "
            "human-in-the-loop checkout confirmation, and grocery optimization service "
            "powered by Google ADK."
        ),
        version="0.2.0",
    )
    api.state.runtime = rt

    @api.get("/healthz", tags=["ops"])
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "service": cfg.otel_service_name, "mode": "synthetic"}

    @api.get("/readyz", tags=["ops"])
    async def readyz() -> dict[str, Any]:
        return {
            "ready": True,
            "app_name": cfg.app_name,
            "session_backend": cfg.session_backend,
            "model_tiers": {
                "fast": rt.router.tiers.fast,
                "standard": rt.router.tiers.standard,
                "reasoning": rt.router.tiers.reasoning,
            },
            "hitl_resumable": True,
        }

    @api.get("/v1/metrics", tags=["observability"])
    async def get_metrics() -> dict[str, Any]:
        return rt.observability_plugin.get_metrics_snapshot()

    @api.post("/v1/chat", response_model=ChatResponse, tags=["agent"])
    async def post_chat(req: ChatRequest) -> ChatResponse:
        session_id = req.session_id or f"sess_{uuid.uuid4().hex[:12]}"
        initial_state: dict[str, Any] = {}
        profile_override: dict[str, Any] = {}
        if req.weekly_budget_usd is not None:
            profile_override["weekly_budget_usd"] = req.weekly_budget_usd
        if req.allergies is not None:
            profile_override["allergies"] = req.allergies
        if req.dietary_preferences is not None:
            profile_override["dietary_preferences"] = req.dietary_preferences
        if profile_override:
            initial_state["user:profile"] = {
                "household_size": 2,
                "weekly_budget_usd": 60.0,
                "daily_calorie_target": 2000,
                "min_daily_protein_g": 75,
                "dietary_preferences": [],
                "allergies": [],
                "disliked_ingredients": [],
                **profile_override,
            }

        turn = await rt.chat(
            user_id=req.user_id,
            session_id=session_id,
            message=req.message,
            initial_state=initial_state,
        )
        return _to_chat_response(turn)

    @api.post("/v1/confirm", response_model=ChatResponse, tags=["hitl"])
    async def post_confirm(req: ConfirmRequest) -> ChatResponse:
        """Resume a paused HITL execution stop with explicit human approval or rejection."""
        payload: dict[str, Any] = {"reviewer": req.reviewer}
        if req.note:
            payload["note" if req.confirmed else "reason"] = req.note
        if req.max_spend_usd is not None:
            payload["max_spend_usd"] = req.max_spend_usd

        turn = await rt.resume_confirmation(
            user_id=req.user_id,
            session_id=req.session_id,
            invocation_id=req.invocation_id,
            confirmation_call_id=req.confirmation_call_id,
            confirmed=req.confirmed,
            payload=payload,
        )
        return _to_chat_response(turn)

    return api


api_app = create_api_app()
