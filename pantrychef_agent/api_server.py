"""FastAPI REST & OpenAPI interface for PantryChef ADK Agent.

Provides typed HTTP endpoints, liveness/readiness health checks, OpenAPI docs
(`/docs`), runtime telemetry metrics (`/v1/metrics`), and multi-turn session
chat (`/v1/chat`) backed by ADK Runner.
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


class ChatResponse(BaseModel):
    """Structured REST response including execution trace metadata."""

    session_id: str
    user_id: str
    response: str
    agents_visited: list[str]
    tools_called: list[str]
    refinement_iterations: int
    plan_approved: bool
    saved_artifacts: list[dict[str, Any]]
    guardrail_block_reason: str | None = None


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
            "Strictly synthetic multi-agent meal planning, pantry FIFO waste reduction, "
            "and multi-store grocery optimization service powered by Google ADK."
        ),
        version="0.1.0",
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
            "model": cfg.model_name,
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
        )

    return api


api_app = create_api_app()
