"""Synthetic multi-store grocery deal discovery and split-cart optimization tools."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from google.adk.tools import ToolContext

from pantrychef_agent.data.synthetic_catalog import (
    SYNTHETIC_STORE_OFFERS,
    SYNTHETIC_STORE_PROMO_CALENDAR,
)
from pantrychef_agent.models import StoreOffer, ToolEnvelope
from pantrychef_agent.tools.recipe_tools import RECIPE_INDEX


def _best_offer_by_ingredient() -> dict[str, StoreOffer]:
    best: dict[str, StoreOffer] = {}
    for offer in SYNTHETIC_STORE_OFFERS:
        key = offer.ingredient.lower()
        if key not in best or offer.effective_price_usd < best[key].effective_price_usd:
            best[key] = offer
    return best


def get_weekly_store_deals(
    tool_context: ToolContext,
    store_name: str = "",
    min_discount_pct: int = 10,
) -> dict[str, Any]:
    """List current promotional deals across synthetic neighborhood stores.

    Args:
        tool_context: ADK tool execution context.
        store_name: Optional filter ("SynthMart", "PixelFresh", or "ByteGrocer").
        min_discount_pct: Minimum promotional discount percentage (0-50).

    Returns:
        Standardized ToolEnvelope containing matching deals and promo summary.
    """
    if min_discount_pct < 0 or min_discount_pct > 50:
        return ToolEnvelope(
            status="error",
            tool="get_weekly_store_deals",
            error="min_discount_pct must be between 0 and 50.",
        ).model_dump()

    normalized_store = store_name.strip().lower()
    deals: list[dict[str, Any]] = [
        {
            "store_name": offer.store_name,
            "ingredient": offer.ingredient,
            "unit": offer.unit,
            "regular_price_usd": offer.unit_price_usd,
            "promo_discount_pct": offer.promo_discount_pct,
            "effective_price_usd": offer.effective_price_usd,
        }
        for offer in SYNTHETIC_STORE_OFFERS
        if offer.promo_discount_pct >= min_discount_pct
        and (not normalized_store or offer.store_name.lower() == normalized_store)
    ]
    deals.sort(key=lambda d: (-int(d["promo_discount_pct"]), str(d["ingredient"])))

    tool_context.state["app:store_promos"] = dict(SYNTHETIC_STORE_PROMO_CALENDAR)
    return ToolEnvelope(
        status="ok",
        tool="get_weekly_store_deals",
        data={
            "promo_calendar": SYNTHETIC_STORE_PROMO_CALENDAR,
            "deal_count": len(deals),
            "deals": deals[:12],
        },
    ).model_dump()


def optimize_grocery_cart(
    tool_context: ToolContext,
    recipe_ids: list[str],
) -> dict[str, Any]:
    """Compute net missing ingredients (after pantry subtraction) and optimize across stores.

    Args:
        tool_context: ADK tool execution context containing `user:pantry`.
        recipe_ids: List of synthetic recipe IDs planned for the meal schedule.

    Returns:
        Standardized ToolEnvelope with split-store cart, subtotal, and promo savings.
    """
    if not recipe_ids:
        return ToolEnvelope(
            status="error",
            tool="optimize_grocery_cart",
            error="recipe_ids must contain at least one recipe ID.",
        ).model_dump()

    unknown = [rid for rid in recipe_ids if rid not in RECIPE_INDEX]
    if unknown:
        return ToolEnvelope(
            status="error",
            tool="optimize_grocery_cart",
            error=f"Unknown recipe IDs: {', '.join(unknown)}.",
            hint="Use recipe IDs returned by search_recipes.",
        ).model_dump()

    # Aggregate total required quantities across all planned recipes
    required: dict[str, dict[str, Any]] = {}
    for rid in recipe_ids:
        recipe = RECIPE_INDEX[rid]
        for ing in recipe.ingredients:
            key = ing.ingredient.lower()
            if key not in required:
                required[key] = {"quantity": 0.0, "unit": ing.unit}
            required[key]["quantity"] = round(required[key]["quantity"] + ing.quantity, 2)

    # Subtract quantities already owned in the user's pantry
    pantry_map: dict[str, float] = {}
    for item in tool_context.state.get("user:pantry", []) or []:
        key = str(item.get("ingredient", "")).lower()
        pantry_map[key] = pantry_map.get(key, 0.0) + float(item.get("quantity", 0.0))

    best_offers = _best_offer_by_ingredient()
    cart_by_store: dict[str, list[dict[str, Any]]] = defaultdict(list)
    covered_by_pantry: list[str] = []
    total_regular = 0.0
    total_effective = 0.0

    for ing_name, req in sorted(required.items()):
        owned = pantry_map.get(ing_name, 0.0)
        deficit = round(float(req["quantity"]) - owned, 2)
        if deficit <= 0:
            covered_by_pantry.append(ing_name)
            continue

        offer = best_offers.get(ing_name)
        if offer is not None:
            line_regular = round(offer.unit_price_usd * deficit, 2)
            line_effective = round(offer.effective_price_usd * deficit, 2)
            store = offer.store_name
            discount = offer.promo_discount_pct
            unit_price = offer.effective_price_usd
        else:
            # Fallback baseline synthetic pricing if an item has no store listing
            unit_price = 1.50
            line_regular = round(unit_price * deficit, 2)
            line_effective = line_regular
            store = "SynthMart"
            discount = 0

        total_regular = round(total_regular + line_regular, 2)
        total_effective = round(total_effective + line_effective, 2)
        cart_by_store[store].append(
            {
                "ingredient": ing_name,
                "quantity_to_buy": deficit,
                "unit": req["unit"],
                "unit_price_usd": unit_price,
                "promo_discount_pct": discount,
                "line_total_usd": line_effective,
            }
        )

    savings = round(max(0.0, total_regular - total_effective), 2)
    result_payload = {
        "recipe_count": len(recipe_ids),
        "covered_by_pantry": covered_by_pantry,
        "stores": dict(cart_by_store),
        "total_regular_usd": total_regular,
        "total_optimized_usd": total_effective,
        "estimated_promo_savings_usd": savings,
    }
    tool_context.state["optimized_grocery_cart"] = result_payload

    return ToolEnvelope(
        status="ok",
        tool="optimize_grocery_cart",
        data=result_payload,
    ).model_dump()
