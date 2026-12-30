"""User profile, long-term memory, and ADK artifact export tools."""

from __future__ import annotations

import json
from typing import Any

from google.adk.tools import ToolContext
from google.genai import types

from pantrychef_agent.models import ToolEnvelope, UserDietaryProfile


def update_user_profile(
    tool_context: ToolContext,
    household_size: int | None = None,
    weekly_budget_usd: float | None = None,
    daily_calorie_target: int | None = None,
    min_daily_protein_g: int | None = None,
    dietary_preferences: list[str] | None = None,
    allergies: list[str] | None = None,
    disliked_ingredients: list[str] | None = None,
) -> dict[str, Any]:
    """Update persistent user dietary, allergy, and budget preferences in user-scoped state.

    Args:
        tool_context: ADK tool execution context.
        household_size: Number of people in household (1-12).
        weekly_budget_usd: Maximum grocery spend in USD (> 0).
        daily_calorie_target: Daily calorie goal (1200-4000).
        min_daily_protein_g: Minimum daily protein grams (20-250).
        dietary_preferences: List of dietary tags (e.g., ["vegetarian", "gluten-free"]).
        allergies: List of strict allergens to exclude (e.g., ["peanuts", "dairy"]).
        disliked_ingredients: Ingredients to avoid.

    Returns:
        Standardized ToolEnvelope with the validated user profile.
    """
    current = dict(tool_context.state.get("user:profile", {}) or {})
    updates: dict[str, Any] = {}
    if household_size is not None:
        updates["household_size"] = household_size
    if weekly_budget_usd is not None:
        updates["weekly_budget_usd"] = weekly_budget_usd
    if daily_calorie_target is not None:
        updates["daily_calorie_target"] = daily_calorie_target
    if min_daily_protein_g is not None:
        updates["min_daily_protein_g"] = min_daily_protein_g
    if dietary_preferences is not None:
        updates["dietary_preferences"] = sorted(
            {d.strip().lower() for d in dietary_preferences if d.strip()}
        )
    if allergies is not None:
        updates["allergies"] = sorted({a.strip().lower() for a in allergies if a.strip()})
    if disliked_ingredients is not None:
        updates["disliked_ingredients"] = sorted(
            {i.strip().lower() for i in disliked_ingredients if i.strip()}
        )

    merged = {**current, **updates}
    try:
        validated = UserDietaryProfile(**merged)
    except Exception as exc:
        return ToolEnvelope(
            status="error",
            tool="update_user_profile",
            error=f"Invalid profile settings: {exc}",
        ).model_dump()

    tool_context.state["user:profile"] = validated.model_dump()
    return ToolEnvelope(
        status="ok",
        tool="update_user_profile",
        data={"profile": validated.model_dump()},
    ).model_dump()


async def recall_user_memories(
    tool_context: ToolContext,
    query: str,
) -> dict[str, Any]:
    """Search ADK long-term MemoryService for past preferences, meals, and allergies.

    Args:
        tool_context: ADK tool execution context connected to MemoryService.
        query: Natural-language search query (e.g., "allergies favorite recipes budget").

    Returns:
        Standardized ToolEnvelope containing matching historical memory snippets.
    """
    if not query.strip():
        return ToolEnvelope(
            status="error",
            tool="recall_user_memories",
            error="Memory search query cannot be empty.",
        ).model_dump()

    try:
        response = await tool_context.search_memory(query.strip())
    except ValueError:
        return ToolEnvelope(
            status="ok",
            tool="recall_user_memories",
            data={"memory_count": 0, "memories": [], "note": "Memory service not configured."},
        ).model_dump()

    snippets: list[dict[str, Any]] = []
    for entry in response.memories[:8]:
        parts_text: list[str] = []
        if entry.content and entry.content.parts:
            for part in entry.content.parts:
                if isinstance(part.text, str) and part.text:
                    parts_text.append(part.text)
        text = " ".join(parts_text).strip()
        if text:
            snippets.append(
                {
                    "author": entry.author or "memory",
                    "timestamp": entry.timestamp,
                    "text": text[:300],
                }
            )

    return ToolEnvelope(
        status="ok",
        tool="recall_user_memories",
        data={"memory_count": len(snippets), "memories": snippets},
    ).model_dump()


async def save_meal_plan_artifact(
    tool_context: ToolContext,
    plan_title: str,
    markdown_summary: str,
) -> dict[str, Any]:
    """Persist the finalized meal plan & shopping list as a versioned ADK artifact.

    Args:
        tool_context: ADK tool execution context with ArtifactService.
        plan_title: Human-readable title for the meal plan.
        markdown_summary: Complete Markdown schedule and shopping list.

    Returns:
        Standardized ToolEnvelope containing saved artifact filenames and versions.
    """
    if not markdown_summary.strip():
        return ToolEnvelope(
            status="error",
            tool="save_meal_plan_artifact",
            error="markdown_summary cannot be empty.",
        ).model_dump()

    md_bytes = markdown_summary.encode("utf-8")
    md_part = types.Part(inline_data=types.Blob(mime_type="text/markdown", data=md_bytes))
    json_payload = {
        "plan_title": plan_title,
        "approved_recipe_ids": tool_context.state.get("approved_recipe_ids", []),
        "latest_audit": tool_context.state.get("latest_audit", {}),
        "optimized_grocery_cart": tool_context.state.get("optimized_grocery_cart", {}),
    }
    json_part = types.Part(
        inline_data=types.Blob(
            mime_type="application/json",
            data=json.dumps(json_payload, indent=2).encode("utf-8"),
        )
    )

    try:
        md_version = await tool_context.save_artifact("meal_plan_summary.md", md_part)
        json_version = await tool_context.save_artifact("meal_plan_data.json", json_part)
    except ValueError:
        return ToolEnvelope(
            status="ok",
            tool="save_meal_plan_artifact",
            data={
                "saved": False,
                "note": "Artifact service not attached; returned inline only.",
            },
        ).model_dump()

    tool_context.state["saved_artifacts"] = [
        {"filename": "meal_plan_summary.md", "version": md_version},
        {"filename": "meal_plan_data.json", "version": json_version},
    ]
    return ToolEnvelope(
        status="ok",
        tool="save_meal_plan_artifact",
        data={
            "saved": True,
            "artifacts": tool_context.state["saved_artifacts"],
        },
    ).model_dump()
