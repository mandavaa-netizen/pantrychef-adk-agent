"""Dedicated tests for StrategicModelRouter and native ADK HITL execution stops."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest
from google.adk.agents import LlmAgent
from google.adk.tools.tool_confirmation import ToolConfirmation

from pantrychef_agent.agent import create_root_agent
from pantrychef_agent.app_factory import PantryChefRuntime
from pantrychef_agent.config import PantryChefSettings
from pantrychef_agent.model_router import StrategicModelRouter
from pantrychef_agent.tools.hitl_tools import (
    place_synthetic_grocery_order,
    request_budget_override_approval,
)


@dataclass
class HitlToolContextDouble:
    """Minimal ToolContext double supporting ADK `request_confirmation` & `tool_confirmation`."""

    state: dict[str, Any] = field(default_factory=dict)
    tool_confirmation: ToolConfirmation | None = None
    requested_confirmation: dict[str, Any] | None = None

    def request_confirmation(self, *, hint: str | None = None, payload: Any | None = None) -> None:
        self.requested_confirmation = {"hint": hint, "payload": payload}


def _collect_llm_agents(agent: Any) -> dict[str, LlmAgent]:
    found: dict[str, LlmAgent] = {}
    if isinstance(agent, LlmAgent):
        found[agent.name] = agent
    for sub in getattr(agent, "sub_agents", []) or []:
        found.update(_collect_llm_agents(sub))
    return found


def test_static_role_based_model_routing_assigns_distinct_tiers_and_instances() -> None:
    # Live Gemini mode: distinct Gemini tier strings
    live_root = create_root_agent(settings=PantryChefSettings(model_name="gemini-2.5-flash"))
    live_agents = _collect_llm_agents(live_root)
    assert live_agents["recipe_scout_agent"].model == "gemini-2.5-flash-lite"
    assert live_agents["store_deals_agent"].model == "gemini-2.5-flash-lite"
    assert live_agents["checkout_summary_agent"].model == "gemini-2.5-flash-lite"
    assert live_agents["pantrychef_concierge"].model == "gemini-2.5-flash"
    assert live_agents["plan_auditor_agent"].model == "gemini-2.5-flash"
    assert live_agents["meal_plan_drafter_agent"].model == "gemini-2.5-pro"

    # Synthetic offline mode: distinct BaseLlm instances per agent & distinct tier model IDs
    synth_root = create_root_agent(model="synthetic")
    synth_agents = _collect_llm_agents(synth_root)
    assert (
        synth_agents["recipe_scout_agent"].model
        is not synth_agents["meal_plan_drafter_agent"].model
    )
    assert synth_agents["recipe_scout_agent"].model.model == "synthetic-fast-lite-v1"
    assert synth_agents["pantrychef_concierge"].model.model == "synthetic-standard-flash-v1"
    assert synth_agents["meal_plan_drafter_agent"].model.model == "synthetic-reasoning-pro-v1"


def test_dynamic_model_routing_escalation_and_downgrade_decisions() -> None:
    router = StrategicModelRouter(settings=PantryChefSettings(model_name="gemini-2.5-flash"))

    # Escalates plan_auditor_agent from standard -> reasoning on refinement retry
    retry_decision = router.decide(
        agent_name="plan_auditor_agent",
        state={"refinement_iteration": 1},
        user_text="Audit revised draft.",
    )
    assert retry_decision.effective_tier == "reasoning"
    assert retry_decision.selected_model == "gemini-2.5-pro"
    assert retry_decision.escalated is True

    # Escalates recipe_scout_agent from fast -> reasoning on high constraint density
    dense_decision = router.decide(
        agent_name="recipe_scout_agent",
        state={
            "user:profile": {
                "allergies": ["peanuts", "soy"],
                "dietary_preferences": ["vegan"],
                "weekly_budget_usd": 30.0,
            }
        },
        user_text="Find recipes.",
    )
    assert dense_decision.effective_tier == "reasoning"
    assert dense_decision.escalated is True

    # Downgrades coordinator from standard -> fast on simple pantry read
    simple_decision = router.decide(
        agent_name="pantrychef_concierge",
        state={},
        user_text="Show what expiring items are in my pantry.",
    )
    assert simple_decision.effective_tier == "fast"
    assert simple_decision.selected_model == "gemini-2.5-flash-lite"
    assert simple_decision.downgraded is True


def test_hitl_checkout_tool_pauses_approves_rejects_and_enforces_reviewer_cap() -> None:
    # Blocked before audit passes
    unready_ctx = HitlToolContextDouble(state={})
    blocked = place_synthetic_grocery_order(unready_ctx)  # type: ignore[arg-type]
    assert blocked["status"] == "blocked"

    base_state = {
        "latest_audit": {"passed": True, "budget_limit_usd": 25.0},
        "approved_recipe_ids": ["rec_002", "rec_003", "rec_005"],
        "optimized_grocery_cart": {
            "stores": {"SynthMart": [{"ingredient": "broccoli"}]},
            "total_optimized_usd": 21.41,
            "estimated_promo_savings_usd": 3.04,
        },
    }

    # First call pauses via ADK request_confirmation
    pause_ctx = HitlToolContextDouble(state=dict(base_state))
    paused = place_synthetic_grocery_order(pause_ctx)  # type: ignore[arg-type]
    assert paused["status"] == "pending_confirmation"
    assert pause_ctx.requested_confirmation is not None
    assert pause_ctx.state["hitl:status"] == "awaiting_confirmation"

    # Resume with confirmed=True issues synthetic receipt
    approve_ctx = HitlToolContextDouble(
        state=dict(base_state),
        tool_confirmation=ToolConfirmation(
            confirmed=True, payload={"reviewer": "alex_demo", "note": "Ship it"}
        ),
    )
    approved = place_synthetic_grocery_order(approve_ctx)  # type: ignore[arg-type]
    assert approved["status"] == "ok"
    assert approved["data"]["receipt"]["order_id"].startswith("SYNTH-ORD-")
    assert approve_ctx.state["hitl:status"] == "approved"

    # Resume with confirmed=True but reviewer max_spend_usd cap lower than cart cancels safely
    cap_ctx = HitlToolContextDouble(
        state=dict(base_state),
        tool_confirmation=ToolConfirmation(
            confirmed=True, payload={"reviewer": "alex_demo", "max_spend_usd": 15.0}
        ),
    )
    capped = place_synthetic_grocery_order(cap_ctx)  # type: ignore[arg-type]
    assert capped["status"] == "cancelled"
    assert cap_ctx.state["hitl:status"] == "rejected"

    # Resume with confirmed=False cancels cleanly
    reject_ctx = HitlToolContextDouble(
        state=dict(base_state),
        tool_confirmation=ToolConfirmation(confirmed=False, payload={"reason": "Too expensive"}),
    )
    rejected = place_synthetic_grocery_order(reject_ctx)  # type: ignore[arg-type]
    assert rejected["status"] == "cancelled"
    assert reject_ctx.state["synthetic_order_receipt"] is None


def test_hitl_budget_override_tool_pauses_and_respects_decision() -> None:
    ctx_pause = HitlToolContextDouble(state={"user:profile": {"weekly_budget_usd": 40.0}})
    paused = request_budget_override_approval(ctx_pause, proposed_budget_usd=150.0)  # type: ignore[arg-type]
    assert paused["status"] == "pending_confirmation"
    assert ctx_pause.requested_confirmation is not None

    ctx_reject = HitlToolContextDouble(
        state={"user:profile": {"weekly_budget_usd": 40.0}},
        tool_confirmation=ToolConfirmation(confirmed=False),
    )
    rejected = request_budget_override_approval(ctx_reject, proposed_budget_usd=150.0)  # type: ignore[arg-type]
    assert rejected["status"] == "cancelled"
    assert ctx_reject.state["user:profile"]["weekly_budget_usd"] == 40.0

    ctx_approve = HitlToolContextDouble(
        state={"user:profile": {"weekly_budget_usd": 40.0}},
        tool_confirmation=ToolConfirmation(confirmed=True),
    )
    approved = request_budget_override_approval(ctx_approve, proposed_budget_usd=150.0)  # type: ignore[arg-type]
    assert approved["status"] == "ok"
    assert ctx_approve.state["user:profile"]["weekly_budget_usd"] == 150.0


@pytest.mark.integration
@pytest.mark.asyncio
async def test_e2e_hitl_budget_override_pause_and_reject(
    synthetic_runtime: PantryChefRuntime,
) -> None:
    paused = await synthetic_runtime.chat(
        user_id="hitl_budget_chef",
        session_id="hitl_budget_sess",
        message="Please override budget and raise my budget to $180 for a party.",
    )
    assert paused["awaiting_human_confirmation"] is True
    assert (
        paused["pending_confirmation"]["original_tool_name"] == "request_budget_override_approval"
    )

    conf = paused["pending_confirmation"]
    resumed = await synthetic_runtime.resume_confirmation(
        user_id="hitl_budget_chef",
        session_id="hitl_budget_sess",
        invocation_id=conf["invocation_id"],
        confirmation_call_id=conf["confirmation_call_id"],
        confirmed=False,
        payload={"reason": "Keep normal budget"},
    )
    assert resumed["awaiting_human_confirmation"] is False
    assert resumed["hitl_status"] == "rejected"
    assert "cancelled" in resumed["response"].lower()
