"""Pantry inventory management tools with FIFO expiry tracking.

All tools return a standardized `ToolEnvelope` dictionary and read/write
user-scoped state (`user:pantry`) through ADK's `ToolContext`.
"""

from __future__ import annotations

from typing import Any

from google.adk.tools import ToolContext

from pantrychef_agent.data.synthetic_catalog import DEFAULT_SYNTHETIC_PANTRY
from pantrychef_agent.models import PantryItem, ToolEnvelope

VALID_CATEGORIES = {"produce", "protein", "grain", "dairy", "pantry", "spice"}


def _ensure_pantry_initialized(tool_context: ToolContext) -> list[dict[str, Any]]:
    """Seed user-scoped synthetic pantry if not yet initialized."""
    raw = tool_context.state.get("user:pantry")
    if not isinstance(raw, list) or len(raw) == 0:
        seeded = [item.model_dump() for item in DEFAULT_SYNTHETIC_PANTRY]
        tool_context.state["user:pantry"] = seeded
        return seeded
    return raw


def get_pantry_inventory(
    tool_context: ToolContext,
    category: str = "",
) -> dict[str, Any]:
    """Retrieve the user's current synthetic pantry items sorted by soonest expiry.

    Args:
        tool_context: ADK tool execution context providing user-scoped state.
        category: Optional category filter (produce, protein, grain, dairy, pantry, spice).

    Returns:
        Standardized ToolEnvelope containing sorted pantry items and count.
    """
    pantry = _ensure_pantry_initialized(tool_context)
    normalized_cat = category.strip().lower()
    if normalized_cat and normalized_cat not in VALID_CATEGORIES:
        return ToolEnvelope(
            status="error",
            tool="get_pantry_inventory",
            error=f"Unsupported category '{category}'.",
            hint=f"Use one of: {', '.join(sorted(VALID_CATEGORIES))}.",
        ).model_dump()

    filtered = [item for item in pantry if not normalized_cat or item["category"] == normalized_cat]
    sorted_items = sorted(
        filtered, key=lambda item: (item["days_until_expiry"], item["ingredient"])
    )

    return ToolEnvelope(
        status="ok",
        tool="get_pantry_inventory",
        data={
            "item_count": len(sorted_items),
            "items": sorted_items,
        },
    ).model_dump()


def scan_expiring_items(
    tool_context: ToolContext,
    within_days: int = 3,
) -> dict[str, Any]:
    """Identify pantry items expiring within the specified number of days (FIFO priority).

    Args:
        tool_context: ADK tool execution context.
        within_days: Threshold in days (inclusive, 0-30) to flag items for priority use.

    Returns:
        Standardized ToolEnvelope listing urgent ingredients and waste-risk level.
    """
    if within_days < 0 or within_days > 30:
        return ToolEnvelope(
            status="error",
            tool="scan_expiring_items",
            error="within_days must be between 0 and 30.",
            hint="Pass a value like 3 to scan items expiring in the next 3 days.",
        ).model_dump()

    pantry = _ensure_pantry_initialized(tool_context)
    expiring = sorted(
        [item for item in pantry if item["days_until_expiry"] <= within_days],
        key=lambda item: item["days_until_expiry"],
    )
    tool_context.state["expiring_items"] = [item["ingredient"] for item in expiring]

    risk_level = "high" if len(expiring) >= 3 else ("medium" if expiring else "low")
    return ToolEnvelope(
        status="ok",
        tool="scan_expiring_items",
        data={
            "within_days": within_days,
            "waste_risk": risk_level,
            "expiring_count": len(expiring),
            "expiring_items": expiring,
        },
    ).model_dump()


def add_or_update_pantry_item(
    tool_context: ToolContext,
    ingredient: str,
    quantity: float,
    unit: str,
    category: str = "pantry",
    days_until_expiry: int = 7,
) -> dict[str, Any]:
    """Idempotently add or update an ingredient in the user's synthetic pantry.

    Args:
        tool_context: ADK tool execution context.
        ingredient: Name of the ingredient (e.g., "avocado").
        quantity: Positive numeric quantity.
        unit: Measurement unit (e.g., "cups", "unit", "cans", "lb").
        category: Item category (produce, protein, grain, dairy, pantry, spice).
        days_until_expiry: Estimated days remaining before spoilage (>= 0).

    Returns:
        Standardized ToolEnvelope confirming the updated pantry item.
    """
    normalized_name = ingredient.strip().lower()
    normalized_cat = category.strip().lower()
    if not normalized_name:
        return ToolEnvelope(
            status="error",
            tool="add_or_update_pantry_item",
            error="Ingredient name cannot be empty.",
        ).model_dump()
    if quantity <= 0:
        return ToolEnvelope(
            status="error",
            tool="add_or_update_pantry_item",
            error="Quantity must be greater than zero.",
        ).model_dump()
    if days_until_expiry < 0:
        return ToolEnvelope(
            status="error",
            tool="add_or_update_pantry_item",
            error="days_until_expiry cannot be negative.",
        ).model_dump()
    if normalized_cat not in VALID_CATEGORIES:
        return ToolEnvelope(
            status="error",
            tool="add_or_update_pantry_item",
            error=f"Invalid category '{category}'.",
            hint=f"Allowed categories: {', '.join(sorted(VALID_CATEGORIES))}.",
        ).model_dump()

    validated = PantryItem(
        ingredient=normalized_name,
        quantity=round(quantity, 2),
        unit=unit.strip().lower(),
        category=normalized_cat,  # type: ignore[arg-type]
        days_until_expiry=days_until_expiry,
    )

    pantry = [dict(item) for item in _ensure_pantry_initialized(tool_context)]
    action = "added"
    for idx, existing in enumerate(pantry):
        if existing["ingredient"].lower() == normalized_name:
            pantry[idx] = validated.model_dump()
            action = "updated"
            break
    else:
        pantry.append(validated.model_dump())

    tool_context.state["user:pantry"] = pantry
    return ToolEnvelope(
        status="ok",
        tool="add_or_update_pantry_item",
        data={"action": action, "item": validated.model_dump(), "total_items": len(pantry)},
    ).model_dump()


def consume_pantry_item(
    tool_context: ToolContext,
    ingredient: str,
    quantity: float,
) -> dict[str, Any]:
    """Decrement or remove a consumed ingredient from the synthetic pantry.

    Args:
        tool_context: ADK tool execution context.
        ingredient: Name of the ingredient used.
        quantity: Positive amount consumed.

    Returns:
        Standardized ToolEnvelope showing remaining stock or removal status.
    """
    normalized_name = ingredient.strip().lower()
    if quantity <= 0:
        return ToolEnvelope(
            status="error",
            tool="consume_pantry_item",
            error="Consumed quantity must be greater than zero.",
        ).model_dump()

    pantry = [dict(item) for item in _ensure_pantry_initialized(tool_context)]
    for idx, existing in enumerate(pantry):
        if existing["ingredient"].lower() == normalized_name:
            remaining = round(float(existing["quantity"]) - quantity, 2)
            if remaining <= 0:
                removed = pantry.pop(idx)
                tool_context.state["user:pantry"] = pantry
                return ToolEnvelope(
                    status="ok",
                    tool="consume_pantry_item",
                    data={"action": "depleted", "ingredient": removed["ingredient"]},
                ).model_dump()
            existing["quantity"] = remaining
            tool_context.state["user:pantry"] = pantry
            return ToolEnvelope(
                status="ok",
                tool="consume_pantry_item",
                data={"action": "decremented", "item": existing},
            ).model_dump()

    return ToolEnvelope(
        status="error",
        tool="consume_pantry_item",
        error=f"Ingredient '{ingredient}' was not found in your pantry.",
        hint="Call get_pantry_inventory to inspect available ingredients.",
    ).model_dump()
