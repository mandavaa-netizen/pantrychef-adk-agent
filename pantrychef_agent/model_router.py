"""Strategic tiered and dynamic complexity-aware model routing for PantryChef.

Implements two complementary routing layers:
  1. **Role-based static tiering**: Assigns distinct model instances per cognitive role:
       - `fast`      (e.g., gemini-2.5-flash-lite): parallel retrieval & formatting agents
       - `standard`  (e.g., gemini-2.5-flash):      coordinator & deterministic auditor
       - `reasoning` (e.g., gemini-2.5-pro):        multi-constraint meal plan synthesis
  2. **Dynamic runtime routing**: A `before_model_callback` inspects live session state
     and prompt complexity to escalate to `reasoning` on refinement retries / dense
     allergen+budget constraints, or downgrade trivial coordinator lookups to `fast`.

Every routing decision is appended to `state["model_routing_log"]` and mirrored onto
OpenTelemetry `pantrychef.llm.generate` spans for full cost/latency observability.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from pydantic import BaseModel, Field

from pantrychef_agent.config import PantryChefSettings, get_settings

logger = logging.getLogger("pantrychef.model_router")

ModelTier = Literal["fast", "standard", "reasoning"]

AGENT_DEFAULT_TIERS: dict[str, ModelTier] = {
    "recipe_scout_agent": "fast",
    "store_deals_agent": "fast",
    "checkout_summary_agent": "fast",
    "pantrychef_concierge": "standard",
    "plan_auditor_agent": "standard",
    "meal_plan_drafter_agent": "reasoning",
}

_SIMPLE_READ_KEYWORDS: tuple[str, ...] = (
    "pantry",
    "inventory",
    "expiring",
    "expire",
    "remember",
    "recall",
)
_COMPLEX_PLANNING_KEYWORDS: tuple[str, ...] = (
    "meal plan",
    "plan my meals",
    "optimize",
    "budget",
    "allerg",
    "nutrition",
    "protein",
    "checkout",
    "order",
)


class ModelRoutingDecision(BaseModel):
    """Structured record of one strategic model routing decision."""

    agent_name: str
    base_tier: ModelTier
    effective_tier: ModelTier
    selected_model: str
    escalated: bool = False
    downgraded: bool = False
    reason: str = Field(..., min_length=1)


@dataclass(frozen=True)
class ModelTierMap:
    """Concrete model identifiers backing each routing tier."""

    fast: str
    standard: str
    reasoning: str

    def for_tier(self, tier: ModelTier) -> str:
        if tier == "fast":
            return self.fast
        if tier == "reasoning":
            return self.reasoning
        return self.standard


def _extract_latest_user_text(llm_request: LlmRequest) -> str:
    for content in reversed(llm_request.contents or []):
        if content.role == "user":
            parts = [p.text for p in content.parts or [] if isinstance(p.text, str) and p.text]
            if parts:
                return " ".join(parts).strip()
    return ""


class StrategicModelRouter:
    """Assigns distinct tier models per agent and dynamically escalates/downgrades at runtime."""

    def __init__(
        self,
        settings: PantryChefSettings | None = None,
        *,
        force_synthetic: bool = False,
        model_override: str | BaseLlm | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._override = model_override
        self._use_synthetic = (
            force_synthetic
            or (isinstance(model_override, str) and model_override.strip().lower() == "synthetic")
            or (model_override is None and self._settings.model_name.strip().lower() == "synthetic")
        )

        if self._use_synthetic:
            self._tiers = ModelTierMap(
                fast="synthetic-fast-lite-v1",
                standard="synthetic-standard-flash-v1",
                reasoning="synthetic-reasoning-pro-v1",
            )
        else:
            self._tiers = ModelTierMap(
                fast=self._settings.fast_model_name,
                standard=self._settings.standard_model_name,
                reasoning=self._settings.reasoning_model_name,
            )

    @property
    def tiers(self) -> ModelTierMap:
        """Return active model IDs for fast, standard, and reasoning tiers."""
        return self._tiers

    def default_tier_for_agent(self, agent_name: str) -> ModelTier:
        """Look up the baseline cognitive tier for a named agent."""
        return AGENT_DEFAULT_TIERS.get(agent_name, "standard")

    def build_model_for_agent(self, agent_name: str) -> str | BaseLlm:
        """Instantiate a distinct model or model ID tailored to the agent's tier.

        Guarantees that agents across different tiers do not share a single
        monolithic model instance.
        """
        tier = self.default_tier_for_agent(agent_name)
        model_id = self._tiers.for_tier(tier)

        if isinstance(self._override, BaseLlm):
            return self._override.model_copy(update={"model": model_id})

        if self._use_synthetic:
            from pantrychef_agent.synthetic_llm import SyntheticDemoLlm

            return SyntheticDemoLlm(model=model_id, tier=tier)

        return model_id

    def decide(
        self,
        *,
        agent_name: str,
        state: dict[str, Any],
        user_text: str,
    ) -> ModelRoutingDecision:
        """Evaluate runtime signals to pick the optimal tier for this LLM request."""
        base_tier = self.default_tier_for_agent(agent_name)
        effective_tier: ModelTier = base_tier
        reason = f"Baseline role routing for {agent_name} ({base_tier} tier)."

        iteration = int(state.get("refinement_iteration", 0) or 0)
        profile_raw = state.get("user:profile")
        profile: dict[str, Any] = profile_raw if isinstance(profile_raw, dict) else {}
        allergies = profile.get("allergies", [])
        dietary = profile.get("dietary_preferences", [])
        budget = float(profile.get("weekly_budget_usd", 60.0) or 60.0)
        constraint_count = len(allergies) + len(dietary)
        lower_text = user_text.lower()

        # Rule 1: Dynamic escalation to reasoning tier on iterative critique retries
        if iteration >= 1 and agent_name in {"meal_plan_drafter_agent", "plan_auditor_agent"}:
            effective_tier = "reasoning"
            reason = (
                f"Escalated to reasoning tier on refinement iteration {iteration} "
                "to resolve deterministic audit feedback."
            )
        # Rule 2: Dynamic escalation on high constraint density (allergies + dietary + tight budget)
        elif (
            constraint_count >= 3 or (constraint_count >= 1 and budget <= 25.0)
        ) and agent_name in {"plan_auditor_agent", "recipe_scout_agent", "meal_plan_drafter_agent"}:
            effective_tier = "reasoning"
            reason = (
                f"Escalated to reasoning tier due to high constraint density "
                f"(constraints={constraint_count}, budget=${budget:.2f})."
            )
        # Rule 3: Dynamic escalation on complex multi-objective coordinator prompt
        elif agent_name == "pantrychef_concierge" and (
            len(user_text) >= 160
            or sum(1 for kw in _COMPLEX_PLANNING_KEYWORDS if kw in lower_text) >= 3
        ):
            effective_tier = "reasoning"
            reason = "Escalated coordinator to reasoning tier for multi-constraint request."
        # Rule 4: Cost-saving downgrade to fast tier for simple read/inventory lookups
        elif (
            agent_name == "pantrychef_concierge"
            and any(kw in lower_text for kw in _SIMPLE_READ_KEYWORDS)
            and not any(
                kw in lower_text for kw in ("meal plan", "plan my meals", "menu", "checkout")
            )
        ):
            effective_tier = "fast"
            reason = "Downgraded coordinator to fast tier for low-complexity read/lookup query."

        tier_rank = {"fast": 0, "standard": 1, "reasoning": 2}
        escalated = tier_rank[effective_tier] > tier_rank[base_tier]
        downgraded = tier_rank[effective_tier] < tier_rank[base_tier]

        return ModelRoutingDecision(
            agent_name=agent_name,
            base_tier=base_tier,
            effective_tier=effective_tier,
            selected_model=self._tiers.for_tier(effective_tier),
            escalated=escalated,
            downgraded=downgraded,
            reason=reason,
        )

    def apply_to_request(
        self,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> ModelRoutingDecision:
        """Mutate `llm_request.model` in place and persist telemetry into session state."""
        state_dict = (
            callback_context.state.to_dict()
            if hasattr(callback_context.state, "to_dict")
            else dict(callback_context.state)  # type: ignore[arg-type]
        )
        decision = self.decide(
            agent_name=callback_context.agent_name,
            state=state_dict,
            user_text=_extract_latest_user_text(llm_request),
        )
        llm_request.model = decision.selected_model

        history = list(callback_context.state.get("model_routing_log", []) or [])
        history.append(decision.model_dump())
        callback_context.state["model_routing_log"] = history[-40:]
        callback_context.state["last_model_routing"] = decision.model_dump()

        logger.info(
            "Strategic model routed",
            extra={
                "agent_name": decision.agent_name,
                "model_tier": decision.effective_tier,
                "selected_model": decision.selected_model,
                "model_escalated": decision.escalated,
            },
        )
        return decision

    def make_before_model_callback(
        self,
        guardrail: Callable[[CallbackContext, LlmRequest], LlmResponse | None],
    ) -> Callable[[CallbackContext, LlmRequest], LlmResponse | None]:
        """Compose guardrail checks first, then apply strategic model routing."""

        def _composed_before_model(
            callback_context: CallbackContext,
            llm_request: LlmRequest,
        ) -> LlmResponse | None:
            blocked = guardrail(callback_context, llm_request)
            if blocked is not None:
                return blocked
            self.apply_to_request(callback_context, llm_request)
            return None

        return _composed_before_model
