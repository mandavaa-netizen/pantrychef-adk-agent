"""Unit tests for PantryChef tools: pantry, recipe, grocery, audit, profile, artifacts."""

from __future__ import annotations

from typing import Any

import pytest
from google.adk.memory.memory_entry import MemoryEntry
from google.genai import types

from pantrychef_agent.tools import (
    add_or_update_pantry_item,
    approve_meal_plan,
    audit_meal_plan,
    consume_pantry_item,
    get_pantry_inventory,
    get_recipe_details,
    get_weekly_store_deals,
    optimize_grocery_cart,
    recall_user_memories,
    save_meal_plan_artifact,
    scan_expiring_items,
    search_recipes,
    update_user_profile,
)
from tests.conftest import FakeToolContext


def test_pantry_crud_and_fifo_expiry(fake_tool_context: FakeToolContext) -> None:
    inv = get_pantry_inventory(fake_tool_context)  # type: ignore[arg-type]
    assert inv["status"] == "ok"
    assert inv["data"]["item_count"] >= 8
    # Sorted ascending by days_until_expiry
    days = [item["days_until_expiry"] for item in inv["data"]["items"]]
    assert days == sorted(days)

    # Filter invalid category
    bad = get_pantry_inventory(fake_tool_context, category="electronics")  # type: ignore[arg-type]
    assert bad["status"] == "error"

    # Scan expiring items
    exp = scan_expiring_items(fake_tool_context, within_days=3)  # type: ignore[arg-type]
    assert exp["status"] == "ok"
    assert "baby spinach" in fake_tool_context.state["expiring_items"]

    # Add & update idempotently
    added = add_or_update_pantry_item(
        fake_tool_context,  # type: ignore[arg-type]
        ingredient="avocado",
        quantity=3.0,
        unit="unit",
        category="produce",
        days_until_expiry=2,
    )
    assert added["status"] == "ok"
    assert added["data"]["action"] == "added"

    updated = add_or_update_pantry_item(
        fake_tool_context,  # type: ignore[arg-type]
        ingredient="avocado",
        quantity=4.0,
        unit="unit",
        category="produce",
        days_until_expiry=2,
    )
    assert updated["data"]["action"] == "updated"

    # Consume partial & then deplete
    dec = consume_pantry_item(fake_tool_context, ingredient="avocado", quantity=1.5)  # type: ignore[arg-type]
    assert dec["data"]["action"] == "decremented"
    assert dec["data"]["item"]["quantity"] == 2.5

    dep = consume_pantry_item(fake_tool_context, ingredient="avocado", quantity=5.0)  # type: ignore[arg-type]
    assert dep["data"]["action"] == "depleted"

    missing = consume_pantry_item(fake_tool_context, ingredient="truffle_unicorn", quantity=1.0)  # type: ignore[arg-type]
    assert missing["status"] == "error"


def test_pantry_validation_errors(fake_tool_context: FakeToolContext) -> None:
    assert scan_expiring_items(fake_tool_context, within_days=-1)["status"] == "error"  # type: ignore[arg-type]
    assert add_or_update_pantry_item(fake_tool_context, "", 1, "unit")["status"] == "error"  # type: ignore[arg-type]
    assert add_or_update_pantry_item(fake_tool_context, "apple", 0, "unit")["status"] == "error"  # type: ignore[arg-type]
    assert (
        add_or_update_pantry_item(fake_tool_context, "apple", 1, "unit", days_until_expiry=-2)[
            "status"
        ]
        == "error"
    )  # type: ignore[arg-type]
    assert (
        add_or_update_pantry_item(fake_tool_context, "apple", 1, "unit", category="invalid")[
            "status"
        ]
        == "error"
    )  # type: ignore[arg-type]
    assert consume_pantry_item(fake_tool_context, "apple", 0)["status"] == "error"  # type: ignore[arg-type]


def test_recipe_search_enforces_allergens_and_expiring_priority(
    fake_tool_context: FakeToolContext,
) -> None:
    update_user_profile(
        fake_tool_context,  # type: ignore[arg-type]
        allergies=["peanuts", "dairy", "soy"],
        dietary_preferences=["vegan"],
    )
    scan_expiring_items(fake_tool_context, within_days=3)  # type: ignore[arg-type]

    res = search_recipes(fake_tool_context, limit=10)  # type: ignore[arg-type]
    assert res["status"] == "ok"
    recipes = res["data"]["recipes"]
    assert len(recipes) >= 3
    for rec in recipes:
        assert not (set(rec["allergens"]) & {"peanuts", "dairy", "soy"})
        assert "vegan" in rec["dietary_tags"]

    # Recipe details valid and invalid
    assert get_recipe_details("rec_003")["status"] == "ok"
    assert get_recipe_details("rec_999")["status"] == "error"
    assert search_recipes(fake_tool_context, meal_type="midnight")["status"] == "error"  # type: ignore[arg-type]


def test_grocery_deals_and_split_cart_optimization(
    fake_tool_context: FakeToolContext,
) -> None:
    get_pantry_inventory(fake_tool_context)  # type: ignore[arg-type]
    deals = get_weekly_store_deals(fake_tool_context, min_discount_pct=15)  # type: ignore[arg-type]
    assert deals["status"] == "ok"
    assert deals["data"]["deal_count"] >= 5
    assert get_weekly_store_deals(fake_tool_context, min_discount_pct=99)["status"] == "error"  # type: ignore[arg-type]

    cart = optimize_grocery_cart(fake_tool_context, ["rec_003", "rec_005"])  # type: ignore[arg-type]
    assert cart["status"] == "ok"
    data = cart["data"]
    assert "baby spinach" in data["covered_by_pantry"]
    assert "chickpeas" in data["covered_by_pantry"]
    assert data["total_optimized_usd"] < data["total_regular_usd"]
    assert data["estimated_promo_savings_usd"] > 0

    assert optimize_grocery_cart(fake_tool_context, [])["status"] == "error"  # type: ignore[arg-type]
    assert optimize_grocery_cart(fake_tool_context, ["rec_bad"])["status"] == "error"  # type: ignore[arg-type]


def test_deterministic_audit_and_approval_escalation_gate(
    fake_tool_context: FakeToolContext,
) -> None:
    get_pantry_inventory(fake_tool_context)  # type: ignore[arg-type]
    scan_expiring_items(fake_tool_context, within_days=3)  # type: ignore[arg-type]
    update_user_profile(
        fake_tool_context,  # type: ignore[arg-type]
        weekly_budget_usd=25.0,
        allergies=["peanuts"],
        daily_calorie_target=1800,
        min_daily_protein_g=65,
    )

    # Cannot approve before auditing
    blocked_early = approve_meal_plan(fake_tool_context)  # type: ignore[arg-type]
    assert blocked_early["status"] == "blocked"
    assert not fake_tool_context.actions.escalate

    # Over-budget plan with premium salmon risotto (rec_007) must fail audit
    failed_audit = audit_meal_plan(
        fake_tool_context,  # type: ignore[arg-type]
        recipe_ids=["rec_002", "rec_003", "rec_007", "rec_010", "rec_004", "rec_005"],
        days=2,
    )
    assert failed_audit["status"] == "ok"
    assert failed_audit["data"]["audit"]["passed"] is False
    assert failed_audit["data"]["audit"]["budget_compliant"] is False

    # Approval MUST remain blocked when audit failed
    blocked_fail = approve_meal_plan(fake_tool_context)  # type: ignore[arg-type]
    assert blocked_fail["status"] == "blocked"
    assert not fake_tool_context.actions.escalate

    # Allergen violation (rec_008 has peanuts) must fail audit
    allergen_audit = audit_meal_plan(
        fake_tool_context,  # type: ignore[arg-type]
        recipe_ids=["rec_002", "rec_008", "rec_005", "rec_010", "rec_003", "rec_009"],
        days=2,
        budget_limit_usd=60.0,
    )
    assert allergen_audit["data"]["audit"]["passed"] is False
    assert len(allergen_audit["data"]["audit"]["allergen_violations"]) == 1

    # Compliant budget + macro + allergen-free plan passes and enables escalate=True
    good_audit = audit_meal_plan(
        fake_tool_context,  # type: ignore[arg-type]
        recipe_ids=["rec_002", "rec_003", "rec_005", "rec_010", "rec_003", "rec_009"],
        days=2,
    )
    assert good_audit["data"]["audit"]["passed"] is True
    assert good_audit["data"]["audit"]["budget_compliant"] is True
    assert len(good_audit["data"]["audit"]["expiring_items_utilized"]) >= 2

    approved = approve_meal_plan(fake_tool_context, summary_note="All green")  # type: ignore[arg-type]
    assert approved["status"] == "ok"
    assert approved["data"]["escalated"] is True
    assert fake_tool_context.actions.escalate is True


@pytest.mark.asyncio
async def test_memory_recall_and_artifact_export_tools(
    fake_tool_context: FakeToolContext,
) -> None:
    fake_tool_context.memories.append(
        MemoryEntry(
            author="user_profile",
            timestamp="2026-12-30T00:00:00Z",
            content=types.Content(
                role="model",
                parts=[types.Part.from_text(text="Allergies: peanuts. Budget: $30.")],
            ),
        )
    )
    recalled: dict[str, Any] = await recall_user_memories(fake_tool_context, "peanuts budget")  # type: ignore[arg-type]
    assert recalled["status"] == "ok"
    assert recalled["data"]["memory_count"] == 1
    assert "peanuts" in recalled["data"]["memories"][0]["text"]

    empty_q = await recall_user_memories(fake_tool_context, "   ")  # type: ignore[arg-type]
    assert empty_q["status"] == "error"

    art = await save_meal_plan_artifact(
        fake_tool_context,  # type: ignore[arg-type]
        plan_title="Demo Plan",
        markdown_summary="# Demo Plan\n- Day 1: Lentil Stew",
    )
    assert art["status"] == "ok"
    assert art["data"]["saved"] is True
    assert "meal_plan_summary.md" in fake_tool_context.saved_artifacts
    assert "meal_plan_data.json" in fake_tool_context.saved_artifacts
