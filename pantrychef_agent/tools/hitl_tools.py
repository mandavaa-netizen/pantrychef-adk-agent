"""Native Google ADK Human-in-the-Loop (HITL) execution stop tools.

Uses ADK's resumable confirmation protocol (`tool_context.request_confirmation(...)`
paired with `App(resumability_config=ResumabilityConfig(is_resumable=True))`) to
explicitly pause agent execution prior to irreversible or high-impact synthetic
actions, resuming only once a human explicitly approves or rejects the request.
"""

from __future__ import annotations

import hashlib
from typing import Any

from google.adk.tools import ToolContext

from pantrychef_agent.config import get_settings
from pantrychef_agent.models import ToolEnvelope, UserDietaryProfile


def _deterministic_order_id(recipe_ids: list[str], total_usd: float) -> str:
    seed = f"{','.join(recipe_ids)}:{total_usd:.2f}"
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:8].upper()
    return f"SYNTH-ORD-{digest}"


def place_synthetic_grocery_order(
    tool_context: ToolContext,
    delivery_window: str = "Tomorrow 10:00-12:00",
    notes: str = "",
) -> dict[str, Any]:
    """Place a synthetic multi-store grocery order gated by an explicit HITL stop.

    Safety & Governance Guarantees:
      1. Refuses to execute unless `latest_audit.passed` is True and an optimized
         cart exists in session state.
      2. When order total meets or exceeds `hitl_approval_threshold_usd` (or when
         `hitl_always_confirm_checkout` is enabled), pauses ADK execution via
         `tool_context.request_confirmation(...)` and waits for human approval.
      3. On resume, honors `tool_context.tool_confirmation.confirmed`:
           - `True`: Issues a synthetic order receipt (zero real payment/API calls).
           - `False`: Cancels cleanly without committing an order.

    Args:
        tool_context: ADK tool execution context supporting `request_confirmation`.
        delivery_window: Desired synthetic delivery slot.
        notes: Optional delivery or substitution note.

    Returns:
        Standardized `ToolEnvelope` reflecting pending confirmation, confirmed
        synthetic receipt, cancellation, or policy block.
    """
    latest_audit = tool_context.state.get("latest_audit")
    cart = tool_context.state.get("optimized_grocery_cart")
    if not isinstance(latest_audit, dict) or not latest_audit.get("passed", False):
        return ToolEnvelope(
            status="blocked",
            tool="place_synthetic_grocery_order",
            error="Cannot place order before deterministic meal-plan audit passes.",
            hint="Run audit_meal_plan and approve_meal_plan before checkout.",
        ).model_dump()

    if not isinstance(cart, dict) or "total_optimized_usd" not in cart:
        return ToolEnvelope(
            status="error",
            tool="place_synthetic_grocery_order",
            error="No optimized grocery cart found in session state.",
            hint="Call optimize_grocery_cart before placing an order.",
        ).model_dump()

    total_usd = float(cart["total_optimized_usd"])
    stores = dict(cart.get("stores", {}))
    approved_recipes = list(tool_context.state.get("approved_recipe_ids", []) or [])
    cfg = get_settings()

    requires_hitl = cfg.hitl_always_confirm_checkout or total_usd >= cfg.hitl_approval_threshold_usd

    if requires_hitl and tool_context.tool_confirmation is None:
        store_names = ", ".join(sorted(stores.keys())) or "pantry-only"
        hint = (
            f"Human approval required before placing synthetic grocery order of "
            f"${total_usd:.2f} across {store_names} (delivery: {delivery_window})."
        )
        payload = {
            "action": "place_synthetic_grocery_order",
            "total_optimized_usd": total_usd,
            "estimated_promo_savings_usd": float(cart.get("estimated_promo_savings_usd", 0.0)),
            "stores": list(sorted(stores.keys())),
            "approved_recipe_ids": approved_recipes,
            "delivery_window": delivery_window,
            "budget_limit_usd": float(latest_audit.get("budget_limit_usd", 0.0)),
        }
        tool_context.state["hitl:status"] = "awaiting_confirmation"
        tool_context.state["hitl:pending_action"] = "place_synthetic_grocery_order"
        tool_context.state["hitl:pending_payload"] = payload
        tool_context.request_confirmation(hint=hint, payload=payload)

        return ToolEnvelope(
            status="pending_confirmation",
            tool="place_synthetic_grocery_order",
            data={"awaiting_human_approval": True, "confirmation_payload": payload},
            hint=hint,
        ).model_dump()

    # Resumed after explicit human confirmation (or below threshold when always-confirm disabled)
    confirmation = tool_context.tool_confirmation
    if confirmation is not None and not confirmation.confirmed:
        reviewer_payload = confirmation.payload if isinstance(confirmation.payload, dict) else {}
        reason = str(reviewer_payload.get("reason", "Rejected by human reviewer."))
        tool_context.state["hitl:status"] = "rejected"
        tool_context.state["hitl:decision_note"] = reason
        tool_context.state["synthetic_order_receipt"] = None
        return ToolEnvelope(
            status="cancelled",
            tool="place_synthetic_grocery_order",
            data={
                "order_placed": False,
                "hitl_status": "rejected",
                "reason": reason,
            },
            hint="No synthetic grocery order was placed. You can revise the plan or budget.",
        ).model_dump()

    reviewer_payload = (
        confirmation.payload
        if confirmation is not None and isinstance(confirmation.payload, dict)
        else {}
    )
    reviewer = str(reviewer_payload.get("reviewer", "human_approver"))
    reviewer_note = str(reviewer_payload.get("note", notes or "Approved via HITL stop"))
    effective_window = str(reviewer_payload.get("delivery_window", delivery_window))

    # Optional reviewer max_spend_usd guard on resume
    if "max_spend_usd" in reviewer_payload:
        max_spend = float(reviewer_payload["max_spend_usd"])
        if total_usd > max_spend:
            tool_context.state["hitl:status"] = "rejected"
            return ToolEnvelope(
                status="cancelled",
                tool="place_synthetic_grocery_order",
                data={
                    "order_placed": False,
                    "hitl_status": "rejected",
                    "reason": (
                        f"Order total ${total_usd:.2f} exceeds reviewer's confirmed cap "
                        f"of ${max_spend:.2f}."
                    ),
                },
            ).model_dump()

    order_id = _deterministic_order_id(approved_recipes, total_usd)
    receipt = {
        "order_id": order_id,
        "synthetic_mode": True,
        "total_charged_usd": total_usd,
        "promo_savings_usd": float(cart.get("estimated_promo_savings_usd", 0.0)),
        "stores": sorted(stores.keys()),
        "delivery_window": effective_window,
        "approved_by": reviewer,
        "approval_note": reviewer_note,
        "approved_recipe_ids": approved_recipes,
    }
    tool_context.state["hitl:status"] = "approved"
    tool_context.state["hitl:decision_note"] = reviewer_note
    tool_context.state["synthetic_order_receipt"] = receipt

    return ToolEnvelope(
        status="ok",
        tool="place_synthetic_grocery_order",
        data={"order_placed": True, "hitl_status": "approved", "receipt": receipt},
    ).model_dump()


def request_budget_override_approval(
    tool_context: ToolContext,
    proposed_budget_usd: float,
    reason: str = "Special meal event",
) -> dict[str, Any]:
    """Request explicit human confirmation before making a large budget cap increase.

    Triggers an ADK HITL pause whenever `proposed_budget_usd` exceeds 150% of the
    current weekly budget or is >= $100, preventing accidental or prompt-steered
    spending-limit inflation.

    Args:
        tool_context: ADK tool execution context.
        proposed_budget_usd: Requested new weekly grocery budget in USD.
        reason: Explanation for raising the budget limit.

    Returns:
        Standardized `ToolEnvelope` with updated profile or pending/cancelled status.
    """
    if proposed_budget_usd <= 0 or proposed_budget_usd > 5000:
        return ToolEnvelope(
            status="error",
            tool="request_budget_override_approval",
            error="proposed_budget_usd must be between $0.01 and $5,000.00.",
        ).model_dump()

    current_profile = dict(tool_context.state.get("user:profile", {}) or {})
    current_budget = float(current_profile.get("weekly_budget_usd", 60.0))
    is_large_increase = proposed_budget_usd >= 100.0 or proposed_budget_usd > (current_budget * 1.5)

    if is_large_increase and tool_context.tool_confirmation is None:
        hint = (
            f"Confirm raising weekly grocery budget from ${current_budget:.2f} to "
            f"${proposed_budget_usd:.2f} (reason: {reason})?"
        )
        payload = {
            "action": "request_budget_override_approval",
            "current_budget_usd": current_budget,
            "proposed_budget_usd": proposed_budget_usd,
            "reason": reason,
        }
        tool_context.state["hitl:status"] = "awaiting_confirmation"
        tool_context.state["hitl:pending_action"] = "request_budget_override_approval"
        tool_context.state["hitl:pending_payload"] = payload
        tool_context.request_confirmation(hint=hint, payload=payload)
        return ToolEnvelope(
            status="pending_confirmation",
            tool="request_budget_override_approval",
            data={"awaiting_human_approval": True, "confirmation_payload": payload},
            hint=hint,
        ).model_dump()

    confirmation = tool_context.tool_confirmation
    if confirmation is not None and not confirmation.confirmed:
        tool_context.state["hitl:status"] = "rejected"
        return ToolEnvelope(
            status="cancelled",
            tool="request_budget_override_approval",
            data={
                "updated": False,
                "hitl_status": "rejected",
                "weekly_budget_usd": current_budget,
            },
            hint="Budget increase rejected; existing spending cap remains intact.",
        ).model_dump()

    merged = {**current_profile, "weekly_budget_usd": round(proposed_budget_usd, 2)}
    validated = UserDietaryProfile(**merged)
    tool_context.state["user:profile"] = validated.model_dump()
    tool_context.state["hitl:status"] = "approved"
    return ToolEnvelope(
        status="ok",
        tool="request_budget_override_approval",
        data={
            "updated": True,
            "hitl_status": "approved",
            "previous_budget_usd": current_budget,
            "profile": validated.model_dump(),
        },
    ).model_dump()
