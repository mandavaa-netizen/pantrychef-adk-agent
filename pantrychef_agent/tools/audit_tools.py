"""Deterministic plan auditor & LoopAgent escalation gate tools.

Guarantees that budget caps, allergen exclusions, dietary tags, and macro
targets are checked in deterministic Python code before allowing the
refinement loop to exit via `tool_context.actions.escalate = True`.
"""

from __future__ import annotations

from typing import Any

from google.adk.tools import ToolContext

from pantrychef_agent.models import AuditReport, ToolEnvelope
from pantrychef_agent.tools.grocery_tools import optimize_grocery_cart
from pantrychef_agent.tools.recipe_tools import RECIPE_INDEX


def audit_meal_plan(
    tool_context: ToolContext,
    recipe_ids: list[str],
    days: int = 2,
    budget_limit_usd: float | None = None,
) -> dict[str, Any]:
    """Deterministically audit a candidate meal plan against all safety and budget rules.

    Checks:
      1. Zero allergen violations against `user:profile.allergies`.
      2. Full compliance with `user:profile.dietary_preferences`.
      3. Net grocery cost (after pantry subtraction) <= weekly budget limit.
      4. Average daily calories and protein meet nutritional floor thresholds.
      5. Reports expiring pantry ingredients rescued from food waste.

    Args:
        tool_context: ADK tool execution context.
        recipe_ids: Ordered list of recipe IDs in the draft meal plan.
        days: Number of days covered by the plan (default 2).
        budget_limit_usd: Optional explicit budget override; falls back to user profile.

    Returns:
        Standardized ToolEnvelope containing the deterministic `AuditReport`.
    """
    if not recipe_ids or days <= 0:
        return ToolEnvelope(
            status="error",
            tool="audit_meal_plan",
            error="recipe_ids must be non-empty and days must be positive.",
        ).model_dump()

    unknown = [rid for rid in recipe_ids if rid not in RECIPE_INDEX]
    if unknown:
        return ToolEnvelope(
            status="error",
            tool="audit_meal_plan",
            error=f"Unknown recipe IDs in draft plan: {', '.join(unknown)}.",
        ).model_dump()

    profile = tool_context.state.get("user:profile", {}) or {}
    effective_budget = float(
        budget_limit_usd
        if budget_limit_usd is not None and budget_limit_usd > 0
        else profile.get("weekly_budget_usd", 35.0)
    )
    allergies = {str(a).lower() for a in profile.get("allergies", [])}
    dietary_prefs = {str(d).lower() for d in profile.get("dietary_preferences", [])}
    min_protein = int(profile.get("min_daily_protein_g", 65))
    target_calories = int(profile.get("daily_calorie_target", 1800))
    expiring_items = {str(i).lower() for i in tool_context.state.get("expiring_items", [])}

    # Optimize net grocery cart to get exact cost after pantry deductions
    cart_resp = optimize_grocery_cart(tool_context=tool_context, recipe_ids=recipe_ids)
    if cart_resp["status"] != "ok":
        return cart_resp
    estimated_cost = float(cart_resp["data"]["total_optimized_usd"])

    allergen_violations: list[str] = []
    dietary_violations: list[str] = []
    used_expiring: set[str] = set()
    total_calories = 0
    total_protein = 0

    for rid in recipe_ids:
        recipe = RECIPE_INDEX[rid]
        overlap_allergens = {a.lower() for a in recipe.allergens} & allergies
        if overlap_allergens:
            allergen_violations.append(
                f"{recipe.recipe_id} ({recipe.title}) contains blocked allergen(s): "
                f"{', '.join(sorted(overlap_allergens))}"
            )
        recipe_tags = {t.lower() for t in recipe.dietary_tags}
        missing_tags = dietary_prefs - recipe_tags
        if missing_tags:
            dietary_violations.append(
                f"{recipe.recipe_id} ({recipe.title}) missing dietary tag(s): "
                f"{', '.join(sorted(missing_tags))}"
            )
        for ing in recipe.ingredients:
            if ing.ingredient.lower() in expiring_items:
                used_expiring.add(ing.ingredient.lower())
        total_calories += recipe.macros_per_serving.calories
        total_protein += recipe.macros_per_serving.protein_g

    avg_calories = round(total_calories / days, 1)
    avg_protein = round(total_protein / days, 1)
    budget_compliant = estimated_cost <= effective_budget
    # Accept calories within [70%, 135%] of target and protein >= min_protein
    nutrition_compliant = (target_calories * 0.70) <= avg_calories <= (
        target_calories * 1.35
    ) and avg_protein >= min_protein

    recommendations: list[str] = []
    if allergen_violations:
        recommendations.append("Replace recipes containing blocked allergens immediately.")
    if dietary_violations:
        recommendations.append("Swap non-compliant recipes for ones matching all dietary tags.")
    if not budget_compliant:
        overage = round(estimated_cost - effective_budget, 2)
        recommendations.append(
            f"Plan exceeds budget by ${overage:.2f} (${estimated_cost:.2f} > ${effective_budget:.2f}). "
            "Replace premium recipes (such as rec_007) with budget-friendly pantry-reusing options "
            "(e.g., rec_005, rec_009, rec_003)."
        )
    if not nutrition_compliant:
        recommendations.append(
            f"Adjust meal selection to hit >= {min_protein}g/day protein and ~{target_calories} kcal/day "
            f"(current: {avg_protein}g protein, {avg_calories} kcal)."
        )
    if expiring_items and not used_expiring:
        recommendations.append(
            f"Incorporate expiring pantry items ({', '.join(sorted(expiring_items))}) to cut food waste."
        )

    passed = (
        len(allergen_violations) == 0
        and len(dietary_violations) == 0
        and budget_compliant
        and nutrition_compliant
    )

    report = AuditReport(
        passed=passed,
        allergen_violations=allergen_violations,
        dietary_violations=dietary_violations,
        budget_limit_usd=effective_budget,
        estimated_grocery_cost_usd=estimated_cost,
        budget_compliant=budget_compliant,
        avg_daily_calories=avg_calories,
        avg_daily_protein_g=avg_protein,
        nutrition_compliant=nutrition_compliant,
        expiring_items_utilized=sorted(used_expiring),
        recommendations=recommendations,
    )

    iteration = int(tool_context.state.get("refinement_iteration", 0)) + 1
    tool_context.state["refinement_iteration"] = iteration
    tool_context.state["latest_audit"] = report.model_dump()
    tool_context.state["approved_recipe_ids"] = recipe_ids if passed else []

    return ToolEnvelope(
        status="ok",
        tool="audit_meal_plan",
        data={"iteration": iteration, "audit": report.model_dump()},
    ).model_dump()


def approve_meal_plan(
    tool_context: ToolContext,
    summary_note: str = "All allergen, dietary, nutrition, and budget checks passed.",
) -> dict[str, Any]:
    """Approve the meal plan and cleanly exit the refinement LoopAgent via escalation.

    Deterministic safety gate: refuses to escalate unless `latest_audit.passed` is True.

    Args:
        tool_context: ADK tool execution context.
        summary_note: Short approval rationale stored in session state.

    Returns:
        Standardized ToolEnvelope with status 'ok' (escalated) or 'blocked' (must refine).
    """
    latest_audit = tool_context.state.get("latest_audit")
    if not isinstance(latest_audit, dict) or not latest_audit.get("passed", False):
        return ToolEnvelope(
            status="blocked",
            tool="approve_meal_plan",
            error="Cannot approve meal plan because deterministic audit has not passed.",
            hint="Call audit_meal_plan and fix all reported violations before calling approve_meal_plan.",
            data={"latest_audit": latest_audit or {}},
        ).model_dump()

    tool_context.state["plan_approved"] = True
    tool_context.state["approval_note"] = summary_note
    tool_context.actions.escalate = True

    return ToolEnvelope(
        status="ok",
        tool="approve_meal_plan",
        data={
            "approved": True,
            "escalated": True,
            "iteration": tool_context.state.get("refinement_iteration", 1),
            "approval_note": summary_note,
        },
    ).model_dump()
