"""End-to-end ADK Runner orchestration tests (Sequential + Parallel + Loop + Routing + HITL + Memory)."""

from __future__ import annotations

import pytest

from pantrychef_agent.app_factory import PantryChefRuntime


@pytest.mark.integration
@pytest.mark.asyncio
async def test_multi_agent_pipeline_refines_routes_pauses_at_hitl_and_resumes(
    synthetic_runtime: PantryChefRuntime,
) -> None:
    paused_turn = await synthetic_runtime.chat(
        user_id="e2e_chef",
        session_id="e2e_budget_loop",
        message="Generate a 2-day meal plan and grocery list using expiring pantry items.",
        initial_state={
            "user:profile": {
                "household_size": 2,
                "weekly_budget_usd": 25.0,
                "daily_calorie_target": 1800,
                "min_daily_protein_g": 65,
                "dietary_preferences": [],
                "allergies": ["peanuts"],
                "disliked_ingredients": [],
            }
        },
    )

    # All workflow stages executed up to the explicit HITL checkout stop
    for expected_agent in (
        "pantrychef_concierge",
        "pantry_context_enricher",
        "recipe_scout_agent",
        "store_deals_agent",
        "meal_plan_drafter_agent",
        "plan_auditor_agent",
        "checkout_summary_agent",
    ):
        assert expected_agent in paused_turn["agents_visited"]

    # Budget cap forced Iteration 1 audit failure, then passed & escalated on Iteration 2
    assert paused_turn["refinement_iterations"] >= 2
    assert paused_turn["plan_approved"] is True
    assert paused_turn["latest_audit"]["passed"] is True
    assert paused_turn["latest_audit"]["budget_compliant"] is True
    assert paused_turn["latest_audit"]["allergen_violations"] == []

    # Strategic model routing used multiple tiers AND escalated dynamically
    routing_log = paused_turn["model_routing_log"]
    tiers_used = {entry["effective_tier"] for entry in routing_log}
    assert {"fast", "reasoning"}.issubset(tiers_used)
    assert any(entry["escalated"] for entry in routing_log)

    # Explicit HITL execution stop paused before order placement
    assert paused_turn["awaiting_human_confirmation"] is True
    conf = paused_turn["pending_confirmation"]
    assert conf is not None
    assert conf["original_tool_name"] == "place_synthetic_grocery_order"
    assert paused_turn["synthetic_order_receipt"] is None

    # Artifacts were already saved prior to checkout stop
    assert len(paused_turn["saved_artifacts"]) == 2
    md_artifact = await synthetic_runtime.artifact_service.load_artifact(
        app_name=synthetic_runtime.settings.app_name,
        user_id="e2e_chef",
        session_id="e2e_budget_loop",
        filename="meal_plan_summary.md",
    )
    assert md_artifact is not None
    assert md_artifact.inline_data is not None
    assert b"PantryChef 2-Day Optimized Meal Plan" in md_artifact.inline_data.data

    # Resume with explicit human approval -> completes checkout with synthetic receipt
    resumed = await synthetic_runtime.resume_confirmation(
        user_id="e2e_chef",
        session_id="e2e_budget_loop",
        invocation_id=conf["invocation_id"],
        confirmation_call_id=conf["confirmation_call_id"],
        confirmed=True,
        payload={"reviewer": "e2e_human", "note": "Looks tasty"},
    )
    assert resumed["awaiting_human_confirmation"] is False
    assert resumed["hitl_status"] == "approved"
    assert resumed["synthetic_order_receipt"] is not None
    assert resumed["synthetic_order_receipt"]["order_id"].startswith("SYNTH-ORD-")
    assert "SYNTH-ORD-" in resumed["response"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_cross_session_memory_persistence_and_recall(
    synthetic_runtime: PantryChefRuntime,
) -> None:
    turn_1 = await synthetic_runtime.chat(
        user_id="memory_chef",
        session_id="sess_memory_1",
        message="My weekly budget is $28 and I am allergic to peanuts and dairy.",
    )
    assert "peanuts" in turn_1["response"].lower()

    turn_2 = await synthetic_runtime.chat(
        user_id="memory_chef",
        session_id="sess_memory_2",
        message="What do you remember about my allergies and budget from my previous session?",
    )
    assert "recall_user_memories" in turn_2["tools_called"]
    assert "peanuts" in turn_2["response"].lower()
    assert "dairy" in turn_2["response"].lower()
