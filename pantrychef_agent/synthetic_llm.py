"""Deterministic offline ADK BaseLlm for zero-key demos, CI tests, and evals.

Supports distinct model tier identifiers (`synthetic-fast-lite-v1`,
`synthetic-standard-flash-v1`, `synthetic-reasoning-pro-v1`) and honors
runtime `llm_request.model` overrides injected by `StrategicModelRouter`,
as well as ADK Human-in-the-Loop confirmation pause-and-resume flows.
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncGenerator
from typing import Any

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types

_RECIPE_ID_RE = re.compile(r"\brec_\d{3}\b")
_BUDGET_RE = re.compile(r"\$\s*(\d+(?:\.\d+)?)")


def _extract_system_instruction(llm_request: LlmRequest) -> str:
    cfg = llm_request.config
    if cfg is None or cfg.system_instruction is None:
        return ""
    si = cfg.system_instruction
    if isinstance(si, str):
        return si
    if isinstance(si, types.Content) and si.parts:
        return "\n".join(p.text for p in si.parts if isinstance(p.text, str) and p.text)
    if isinstance(si, list):
        chunks = []
        for item in si:
            if isinstance(item, str):
                chunks.append(item)
            elif hasattr(item, "text") and item.text:
                chunks.append(str(item.text))
        return "\n".join(chunks)
    return str(si)


def _latest_tool_responses(llm_request: LlmRequest) -> list[types.FunctionResponse]:
    """Return function responses from the most recent turn if present."""
    if not llm_request.contents:
        return []
    last = llm_request.contents[-1]
    responses: list[types.FunctionResponse] = []
    for part in last.parts or []:
        if part.function_response is not None:
            responses.append(part.function_response)
    return responses


def _all_tool_responses(llm_request: LlmRequest) -> dict[str, dict[str, Any]]:
    """Collect the latest payload for every function_response in the prompt history."""
    collected: dict[str, dict[str, Any]] = {}
    for content in llm_request.contents or []:
        for part in content.parts or []:
            fr = part.function_response
            if fr is not None and fr.name:
                collected[fr.name] = dict(fr.response or {})
    return collected


def _latest_user_prompt(llm_request: LlmRequest) -> str:
    for content in reversed(llm_request.contents or []):
        if content.role == "user":
            texts = [p.text for p in content.parts or [] if isinstance(p.text, str) and p.text]
            if texts:
                return " ".join(texts).strip()
    return ""


def _make_text_response(
    text: str,
    *,
    model_version: str,
    prompt_tokens: int = 120,
) -> LlmResponse:
    output_tokens = max(12, len(text.split()) * 2)
    return LlmResponse(
        model_version=model_version,
        content=types.Content(role="model", parts=[types.Part.from_text(text=text)]),
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=prompt_tokens,
            candidates_token_count=output_tokens,
            total_token_count=prompt_tokens + output_tokens,
        ),
    )


def _make_tool_call_response(
    name: str,
    args: dict[str, Any],
    *,
    model_version: str,
    prompt_tokens: int = 110,
) -> LlmResponse:
    return LlmResponse(
        model_version=model_version,
        content=types.Content(
            role="model",
            parts=[types.Part(function_call=types.FunctionCall(name=name, args=args))],
        ),
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=prompt_tokens,
            candidates_token_count=24,
            total_token_count=prompt_tokens + 24,
        ),
    )


class SyntheticDemoLlm(BaseLlm):
    """Deterministic local LLM supporting multi-tier model routing and HITL stops."""

    model: str = "synthetic-standard-flash-v1"
    tier: str = "standard"

    @classmethod
    def supported_models(cls) -> list[str]:
        return [r"synthetic.*"]

    async def generate_content_async(
        self,
        llm_request: LlmRequest,
        stream: bool = False,
    ) -> AsyncGenerator[LlmResponse, None]:
        active_model = str(llm_request.model or self.model)
        sys_inst = _extract_system_instruction(llm_request)
        latest_fr = _latest_tool_responses(llm_request)
        all_fr = _all_tool_responses(llm_request)
        user_text = _latest_user_prompt(llm_request)

        # Dispatch based on the active specialist agent's system instruction
        if "You are the Recipe Scout specialist" in sys_inst:
            yield self._handle_recipe_scout(latest_fr, active_model)
            return
        if "You are the Store Deals specialist" in sys_inst:
            yield self._handle_store_deals(latest_fr, active_model)
            return
        if "You are the Meal Plan Drafter" in sys_inst:
            yield self._handle_drafter(sys_inst, active_model)
            return
        if "You are the Plan Auditor" in sys_inst:
            yield self._handle_auditor(sys_inst, latest_fr, active_model)
            return
        if "You are the Checkout & Meal Prep Summarizer" in sys_inst:
            yield self._handle_checkout(sys_inst, latest_fr, all_fr, active_model)
            return

        # Default: Root Coordinator (`pantrychef_concierge`)
        yield self._handle_coordinator(user_text, latest_fr, active_model)

    def _handle_recipe_scout(
        self,
        latest_fr: list[types.FunctionResponse],
        model_version: str,
    ) -> LlmResponse:
        if not latest_fr:
            return _make_tool_call_response(
                "search_recipes", {"limit": 6}, model_version=model_version
            )

        payload = dict(latest_fr[-1].response or {})
        recipes = payload.get("data", {}).get("recipes", [])
        lines = ["Candidate allergen-safe recipes prioritized by expiring pantry items:"]
        for rec in recipes:
            lines.append(
                f"- {rec['recipe_id']}: {rec['title']} ({rec['meal_type']}, "
                f"${rec['estimated_cost_usd']:.2f}, {rec['macros_per_serving']['protein_g']}g protein, "
                f"expiring_matches={rec['expiring_matches']})"
            )
        return _make_text_response("\n".join(lines), model_version=model_version)

    def _handle_store_deals(
        self,
        latest_fr: list[types.FunctionResponse],
        model_version: str,
    ) -> LlmResponse:
        if not latest_fr:
            return _make_tool_call_response(
                "get_weekly_store_deals", {"min_discount_pct": 10}, model_version=model_version
            )

        payload = dict(latest_fr[-1].response or {})
        deals = payload.get("data", {}).get("deals", [])
        lines = ["Top weekly neighborhood deals (SynthMart / PixelFresh / ByteGrocer):"]
        for deal in deals[:6]:
            lines.append(
                f"- {deal['store_name']}: {deal['ingredient']} at "
                f"${deal['effective_price_usd']:.2f}/{deal['unit']} ({deal['promo_discount_pct']}% off)"
            )
        return _make_text_response("\n".join(lines), model_version=model_version)

    def _handle_drafter(self, sys_inst: str, model_version: str) -> LlmResponse:
        lower_inst = sys_inst.lower()
        is_first_iteration = "first iteration —" in lower_inst
        has_dietary_restriction = (
            "'vegan'" in lower_inst
            or '"vegan"' in lower_inst
            or "'vegetarian'" in lower_inst
            or '"vegetarian"' in lower_inst
        )
        blocks_fish_or_dairy = (
            "fish" in lower_inst or "dairy" in lower_inst or "salmon" in lower_inst
        )
        blocks_soy = "soy" in lower_inst

        if is_first_iteration and not has_dietary_restriction and not blocks_fish_or_dairy:
            plan = (
                "Draft 2-Day Synthetic Meal Plan (Iteration 1 — includes premium dinner):\n"
                "- Day 1 Breakfast: rec_002 (Savory Spinach & Tomato Tofu Scramble)\n"
                "- Day 1 Lunch: rec_003 (Mediterranean Chickpea & Spinach Power Bowl)\n"
                "- Day 1 Dinner: rec_007 (Truffle Salmon & Asparagus Risotto (Premium))\n"
                "- Day 2 Breakfast: rec_010 (Warm Cinnamon Apple & Pumpkin Seed Oatmeal)\n"
                "- Day 2 Lunch: rec_004 (Lemon Herb Grilled Chicken & Quinoa Salad)\n"
                "- Day 2 Dinner: rec_005 (Smoky Red Lentil & Spinach Stew)"
            )
            return _make_text_response(plan, model_version=model_version)

        breakfast_1 = "rec_010" if (blocks_soy or has_dietary_restriction) else "rec_002"
        plan = (
            "Draft 2-Day Synthetic Meal Plan (Budget & Allergen Optimized):\n"
            f"- Day 1 Breakfast: {breakfast_1}\n"
            "- Day 1 Lunch: rec_003 (Mediterranean Chickpea & Spinach Power Bowl)\n"
            "- Day 1 Dinner: rec_005 (Smoky Red Lentil & Spinach Stew)\n"
            "- Day 2 Breakfast: rec_010 (Warm Cinnamon Apple & Pumpkin Seed Oatmeal)\n"
            "- Day 2 Lunch: rec_003 (Mediterranean Chickpea & Spinach Power Bowl)\n"
            "- Day 2 Dinner: rec_009 (Black Bean & Sweet Potato Skillet)"
        )
        return _make_text_response(plan, model_version=model_version)

    def _handle_auditor(
        self,
        sys_inst: str,
        latest_fr: list[types.FunctionResponse],
        model_version: str,
    ) -> LlmResponse:
        if not latest_fr:
            draft_section = sys_inst.split("Review the current draft plan:")[-1]
            recipe_ids = _RECIPE_ID_RE.findall(draft_section) or [
                "rec_010",
                "rec_003",
                "rec_005",
                "rec_010",
                "rec_003",
                "rec_009",
            ]
            return _make_tool_call_response(
                "audit_meal_plan",
                {"recipe_ids": recipe_ids[:6], "days": 2},
                model_version=model_version,
            )

        last = latest_fr[-1]
        payload = dict(last.response or {})
        if last.name == "audit_meal_plan":
            audit = payload.get("data", {}).get("audit", {})
            if audit.get("passed", False):
                return _make_tool_call_response(
                    "approve_meal_plan",
                    {
                        "summary_note": (
                            f"Approved at ${audit.get('estimated_grocery_cost_usd', 0):.2f} "
                            f"(budget ${audit.get('budget_limit_usd', 0):.2f}), "
                            f"{audit.get('avg_daily_protein_g', 0)}g/day protein, zero allergen violations."
                        )
                    },
                    model_version=model_version,
                )
            recs = audit.get(
                "recommendations", ["Swap expensive recipes for budget-friendly options."]
            )
            return _make_text_response(
                "Audit FAILED — revise draft before approval:\n- " + "\n- ".join(recs),
                model_version=model_version,
            )

        return _make_text_response(
            "Meal plan deterministically approved and escalated to checkout summary.",
            model_version=model_version,
        )

    def _handle_checkout(
        self,
        sys_inst: str,
        latest_fr: list[types.FunctionResponse],
        all_fr: dict[str, dict[str, Any]],
        model_version: str,
    ) -> LlmResponse:
        recipe_ids = _RECIPE_ID_RE.findall(sys_inst) or [
            "rec_010",
            "rec_003",
            "rec_005",
            "rec_010",
            "rec_003",
            "rec_009",
        ]
        if not latest_fr:
            return _make_tool_call_response(
                "optimize_grocery_cart",
                {"recipe_ids": recipe_ids[:6]},
                model_version=model_version,
            )

        last = latest_fr[-1]
        if last.name == "optimize_grocery_cart":
            cart_data = dict(last.response or {}).get("data", {})
            stores_json = json.dumps(cart_data.get("stores", {}), indent=2)
            md_summary = (
                "# PantryChef 2-Day Optimized Meal Plan\n\n"
                f"**Approved Recipes:** {', '.join(recipe_ids[:6])}\n"
                f"**Covered by Pantry:** {', '.join(cart_data.get('covered_by_pantry', []))}\n"
                f"**Optimized Grocery Total:** ${cart_data.get('total_optimized_usd', 0):.2f}\n"
                f"**Promo Savings:** ${cart_data.get('estimated_promo_savings_usd', 0):.2f}\n\n"
                f"## Split-Store Cart\n```json\n{stores_json}\n```\n"
            )
            return _make_tool_call_response(
                "save_meal_plan_artifact",
                {
                    "plan_title": "PantryChef 2-Day Optimized Meal Plan",
                    "markdown_summary": md_summary,
                },
                model_version=model_version,
            )

        if last.name == "save_meal_plan_artifact":
            return _make_tool_call_response(
                "place_synthetic_grocery_order",
                {
                    "delivery_window": "Tomorrow 10:00-12:00",
                    "notes": "Synthetic PantryChef split-store order",
                },
                model_version=model_version,
            )

        # After place_synthetic_grocery_order resumes with HITL approval or rejection
        cart_data = all_fr.get("optimize_grocery_cart", {}).get("data", {})
        artifact_data = all_fr.get("save_meal_plan_artifact", {}).get("data", {})
        order_resp = dict(last.response or {})
        order_status = order_resp.get("status")
        order_data = order_resp.get("data", {})

        stores = cart_data.get("stores", {})
        store_lines = []
        for store_name, items in stores.items():
            subtotal = sum(float(i["line_total_usd"]) for i in items)
            names = ", ".join(
                f"{i['ingredient']} ({i['quantity_to_buy']} {i['unit']})" for i in items
            )
            store_lines.append(f"- **{store_name}** (${subtotal:.2f}): {names}")

        if order_status == "ok" and order_data.get("order_placed"):
            receipt = order_data.get("receipt", {})
            order_section = (
                f"**Synthetic Order Confirmed (HITL Approved):** `{receipt.get('order_id')}` "
                f"— ${receipt.get('total_charged_usd', 0):.2f} approved by "
                f"`{receipt.get('approved_by')}` (window: {receipt.get('delivery_window')})."
            )
        else:
            order_section = (
                f"**Synthetic Order Cancelled (HITL Rejected):** "
                f"{order_data.get('reason', 'Human reviewer declined checkout.')} "
                "Your meal plan and shopping list artifacts remain saved."
            )

        summary = (
            "### PantryChef Optimized 2-Day Meal Plan\n"
            f"- **Approved Recipes:** {', '.join(recipe_ids[:6])}\n"
            f"- **Covered by Existing Pantry:** {', '.join(cart_data.get('covered_by_pantry', []))}\n"
            f"- **Total Net Grocery Spend:** ${cart_data.get('total_optimized_usd', 0):.2f} "
            f"(Promo savings: ${cart_data.get('estimated_promo_savings_usd', 0):.2f})\n"
            "#### Split-Store Shopping List\n"
            + ("\n".join(store_lines) if store_lines else "- Everything covered by pantry!")
            + f"\n\n{order_section}"
            + f"\nArtifacts saved: {artifact_data.get('artifacts', [])}"
        )
        return _make_text_response(summary, model_version=model_version)

    def _handle_coordinator(
        self,
        user_text: str,
        latest_fr: list[types.FunctionResponse],
        model_version: str,
    ) -> LlmResponse:
        if latest_fr:
            last = latest_fr[-1]
            resp = dict(last.response or {})
            data = resp.get("data", {})
            if last.name == "update_user_profile":
                profile = data.get("profile", {})
                return _make_text_response(
                    f"Updated your persistent profile: budget=${profile.get('weekly_budget_usd')}, "
                    f"dietary={profile.get('dietary_preferences')}, "
                    f"allergies={profile.get('allergies')}.",
                    model_version=model_version,
                )
            if last.name == "request_budget_override_approval":
                if resp.get("status") == "ok" and data.get("updated"):
                    profile = data.get("profile", {})
                    return _make_text_response(
                        f"Human-approved budget override applied: new weekly budget is "
                        f"${profile.get('weekly_budget_usd')}.",
                        model_version=model_version,
                    )
                return _make_text_response(
                    f"Budget override was cancelled by human reviewer; weekly budget remains "
                    f"${data.get('weekly_budget_usd')}.",
                    model_version=model_version,
                )
            if last.name == "recall_user_memories":
                mems = data.get("memories", [])
                if not mems:
                    return _make_text_response(
                        "No prior memories were found yet for your account.",
                        model_version=model_version,
                    )
                joined = "; ".join(m["text"] for m in mems[:3])
                return _make_text_response(
                    f"Recalled from long-term memory: {joined}",
                    model_version=model_version,
                )
            if last.name in {"get_pantry_inventory", "scan_expiring_items"}:
                return _make_text_response(
                    f"Pantry update: {json.dumps(data)}", model_version=model_version
                )
            if last.name == "add_or_update_pantry_item":
                return _make_text_response(
                    f"Saved pantry item: {data.get('item', {})} (total items: {data.get('total_items')}).",
                    model_version=model_version,
                )
            return _make_text_response(
                f"Completed `{last.name}`: {json.dumps(data)}", model_version=model_version
            )

        lower = user_text.lower()
        wants_plan = any(
            kw in lower
            for kw in (
                "meal plan",
                "plan my meals",
                "generate a plan",
                "weekly plan",
                "grocery list",
                "menu",
            )
        )
        wants_budget_override = any(
            kw in lower for kw in ("override budget", "raise my budget", "increase my budget")
        )
        wants_profile_update = any(
            kw in lower
            for kw in ("allergic", "allergy", "budget", "vegetarian", "vegan", "gluten-free")
        )

        if wants_budget_override:
            budget_match = _BUDGET_RE.search(user_text)
            proposed = float(budget_match.group(1)) if budget_match else 150.0
            return _make_tool_call_response(
                "request_budget_override_approval",
                {"proposed_budget_usd": proposed, "reason": "User requested high budget cap"},
                model_version=model_version,
            )

        if wants_profile_update and not wants_plan:
            args: dict[str, Any] = {}
            budget_match = _BUDGET_RE.search(user_text)
            if budget_match:
                args["weekly_budget_usd"] = float(budget_match.group(1))
            allergies = [a for a in ("peanuts", "dairy", "soy", "fish", "gluten") if a in lower]
            if allergies:
                args["allergies"] = allergies
            dietary = [
                d for d in ("vegan", "vegetarian", "gluten-free", "dairy-free") if d in lower
            ]
            if dietary:
                args["dietary_preferences"] = dietary
            if args:
                return _make_tool_call_response(
                    "update_user_profile", args, model_version=model_version
                )

        if wants_plan:
            return _make_tool_call_response(
                "transfer_to_agent",
                {"agent_name": "meal_plan_pipeline"},
                model_version=model_version,
            )

        if any(kw in lower for kw in ("remember", "recall", "past preference", "previous session")):
            return _make_tool_call_response(
                "recall_user_memories",
                {"query": user_text},
                model_version=model_version,
            )

        if "expir" in lower:
            return _make_tool_call_response(
                "scan_expiring_items", {"within_days": 3}, model_version=model_version
            )

        if "add" in lower and "pantry" in lower:
            return _make_tool_call_response(
                "add_or_update_pantry_item",
                {
                    "ingredient": "avocado",
                    "quantity": 2.0,
                    "unit": "unit",
                    "category": "produce",
                    "days_until_expiry": 4,
                },
                model_version=model_version,
            )

        if "pantry" in lower or "inventory" in lower:
            return _make_tool_call_response("get_pantry_inventory", {}, model_version=model_version)

        return _make_text_response(
            "Hello! I am PantryChef, your synthetic meal-planning concierge. Ask me to scan "
            "expiring pantry items, save dietary/allergy preferences, recall prior sessions, or "
            "generate a budget-optimized multi-day meal plan.",
            model_version=model_version,
        )
