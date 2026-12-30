"""Recipe discovery and nutritional lookup tools.

Enforces allergen exclusion, dietary tag filtering, and FIFO pantry waste
reduction scoring while keeping responses concise for context hygiene.
"""

from __future__ import annotations

from typing import Any

from google.adk.tools import ToolContext

from pantrychef_agent.data.synthetic_catalog import SYNTHETIC_RECIPES
from pantrychef_agent.models import SyntheticRecipe, ToolEnvelope

RECIPE_INDEX: dict[str, SyntheticRecipe] = {r.recipe_id: r for r in SYNTHETIC_RECIPES}


def _normalize_list(values: list[str] | None) -> set[str]:
    if not values:
        return set()
    return {v.strip().lower() for v in values if v and v.strip()}


def search_recipes(
    tool_context: ToolContext,
    meal_type: str = "",
    dietary_tags: list[str] | None = None,
    exclude_allergens: list[str] | None = None,
    max_prep_minutes: int = 60,
    max_cost_usd: float = 30.0,
    limit: int = 6,
) -> dict[str, Any]:
    """Search synthetic recipes ranked by expiring-pantry reuse and cost efficiency.

    Automatically merges user-scoped allergies and disliked ingredients stored in
    `user:profile` so allergen exclusions are never silently dropped.

    Args:
        tool_context: ADK tool execution context.
        meal_type: Optional filter ("breakfast", "lunch", or "dinner").
        dietary_tags: Optional list of required tags (e.g., ["vegetarian", "high-protein"]).
        exclude_allergens: Additional allergens to exclude (merged with user profile).
        max_prep_minutes: Maximum preparation time in minutes.
        max_cost_usd: Maximum estimated recipe cost in USD.
        limit: Maximum number of ranked recipes to return (1-10) for context efficiency.

    Returns:
        Standardized ToolEnvelope containing ranked, compact recipe summaries.
    """
    if max_prep_minutes <= 0 or max_cost_usd <= 0:
        return ToolEnvelope(
            status="error",
            tool="search_recipes",
            error="max_prep_minutes and max_cost_usd must both be positive.",
        ).model_dump()

    clamped_limit = max(1, min(limit, 10))
    normalized_meal_type = meal_type.strip().lower()
    if normalized_meal_type and normalized_meal_type not in {"breakfast", "lunch", "dinner"}:
        return ToolEnvelope(
            status="error",
            tool="search_recipes",
            error=f"Invalid meal_type '{meal_type}'.",
            hint="Use 'breakfast', 'lunch', 'dinner', or leave empty for all.",
        ).model_dump()

    profile = tool_context.state.get("user:profile", {}) or {}
    merged_allergens = _normalize_list(exclude_allergens) | _normalize_list(
        profile.get("allergies", [])
    )
    disliked = _normalize_list(profile.get("disliked_ingredients", []))
    required_tags = _normalize_list(dietary_tags) | _normalize_list(
        profile.get("dietary_preferences", [])
    )

    expiring_set = _normalize_list(tool_context.state.get("expiring_items", []))
    pantry_items = tool_context.state.get("user:pantry", []) or []
    pantry_names = {str(p.get("ingredient", "")).lower() for p in pantry_items}

    scored_results: list[tuple[float, dict[str, Any]]] = []
    for recipe in SYNTHETIC_RECIPES:
        if normalized_meal_type and recipe.meal_type != normalized_meal_type:
            continue
        if recipe.prep_minutes > max_prep_minutes or recipe.estimated_cost_usd > max_cost_usd:
            continue

        recipe_allergens = _normalize_list(recipe.allergens)
        if recipe_allergens & merged_allergens:
            continue

        ingredient_names = {ing.ingredient.lower() for ing in recipe.ingredients}
        if ingredient_names & disliked:
            continue

        recipe_tags = _normalize_list(recipe.dietary_tags)
        if required_tags and not required_tags.issubset(recipe_tags):
            continue

        expiring_matches = sorted(ingredient_names & expiring_set)
        pantry_matches = sorted(ingredient_names & pantry_names)
        # Prioritize recipes using expiring ingredients first, then pantry overlap, then low cost.
        score = (
            len(expiring_matches) * 3.0
            + len(pantry_matches) * 1.2
            + (recipe.macros_per_serving.protein_g / 20.0)
            - (recipe.estimated_cost_usd / 10.0)
        )
        scored_results.append(
            (
                score,
                {
                    "recipe_id": recipe.recipe_id,
                    "title": recipe.title,
                    "meal_type": recipe.meal_type,
                    "prep_minutes": recipe.prep_minutes,
                    "estimated_cost_usd": recipe.estimated_cost_usd,
                    "dietary_tags": recipe.dietary_tags,
                    "allergens": recipe.allergens,
                    "macros_per_serving": recipe.macros_per_serving.model_dump(),
                    "expiring_matches": expiring_matches,
                    "pantry_matches": pantry_matches,
                    "relevance_score": round(score, 2),
                },
            )
        )

    scored_results.sort(key=lambda pair: (-pair[0], pair[1]["estimated_cost_usd"]))
    top_recipes = [item for _, item in scored_results[:clamped_limit]]
    tool_context.state["last_recipe_search_ids"] = [r["recipe_id"] for r in top_recipes]

    return ToolEnvelope(
        status="ok",
        tool="search_recipes",
        data={
            "applied_allergen_exclusions": sorted(merged_allergens),
            "applied_dietary_tags": sorted(required_tags),
            "result_count": len(top_recipes),
            "recipes": top_recipes,
        },
    ).model_dump()


def get_recipe_details(recipe_id: str) -> dict[str, Any]:
    """Fetch complete synthetic ingredient quantities and macros for a single recipe ID.

    Args:
        recipe_id: Synthetic recipe identifier (e.g., "rec_003").

    Returns:
        Standardized ToolEnvelope containing full recipe details or a helpful error.
    """
    recipe = RECIPE_INDEX.get(recipe_id.strip())
    if recipe is None:
        return ToolEnvelope(
            status="error",
            tool="get_recipe_details",
            error=f"Unknown recipe_id '{recipe_id}'.",
            hint=f"Available IDs: {', '.join(sorted(RECIPE_INDEX.keys()))}.",
        ).model_dump()

    return ToolEnvelope(
        status="ok",
        tool="get_recipe_details",
        data={"recipe": recipe.model_dump()},
    ).model_dump()
