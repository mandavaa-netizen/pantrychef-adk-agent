"""Multi-agent orchestration graph for PantryChef ADK Agent.

Architecture:
    pantrychef_concierge (Root LlmAgent — Coordinator & Memory Recall)
      └── meal_plan_pipeline (SequentialAgent)
            ├── 1. pantry_context_enricher (Custom BaseAgent — deterministic, 0 LLM tokens)
            ├── 2. parallel_discovery (ParallelAgent)
            │     ├── recipe_scout_agent (LlmAgent -> output_key: candidate_recipes)
            │     └── store_deals_agent (LlmAgent -> output_key: store_deals)
            ├── 3. plan_refinement_loop (LoopAgent, max_iterations=3)
            │     ├── meal_plan_drafter_agent (LlmAgent -> output_key: draft_meal_plan)
            │     └── plan_auditor_agent (LlmAgent -> deterministic audit + escalate gate)
            └── 4. checkout_summary_agent (LlmAgent -> split-store cart + ADK artifact export)

Exports `root_agent` and `app` so `adk web` and `adk run pantrychef_agent` discover
this package automatically at repository root.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator

from google.adk.agents import (
    BaseAgent,
    InvocationContext,
    LlmAgent,
    LoopAgent,
    ParallelAgent,
    SequentialAgent,
)
from google.adk.apps import App
from google.adk.apps.app import ContextCacheConfig, EventsCompactionConfig
from google.adk.events import Event, EventActions
from google.adk.models.base_llm import BaseLlm
from google.adk.tools import load_memory
from google.genai import types

from pantrychef_agent.callbacks import (
    auto_save_session_to_memory,
    initialize_session_state,
    recover_tool_error_callback,
    safety_and_policy_guardrail,
    validate_tool_call_guardrail,
)
from pantrychef_agent.config import PantryChefSettings, get_settings
from pantrychef_agent.data.synthetic_catalog import (
    DEFAULT_SYNTHETIC_PANTRY,
    SYNTHETIC_STORE_PROMO_CALENDAR,
)
from pantrychef_agent.models import UserDietaryProfile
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


class PantryContextEnricherAgent(BaseAgent):
    """Deterministic zero-LLM workflow node that prepares state for planning.

    Computes FIFO expiring pantry items and builds a compact context summary
    before downstream LLM agents execute, reducing token usage and preventing
    prompt bloat.
    """

    async def _run_async_impl(
        self,
        ctx: InvocationContext,
    ) -> AsyncGenerator[Event, None]:
        state = ctx.session.state
        pantry = state.get("user:pantry")
        if not isinstance(pantry, list) or not pantry:
            pantry = [item.model_dump() for item in DEFAULT_SYNTHETIC_PANTRY]

        profile = state.get("user:profile")
        if not isinstance(profile, dict) or not profile:
            profile = UserDietaryProfile().model_dump()

        expiring = sorted(
            [item for item in pantry if int(item.get("days_until_expiry", 99)) <= 3],
            key=lambda item: int(item.get("days_until_expiry", 99)),
        )
        expiring_names = [str(item["ingredient"]) for item in expiring]

        summary = (
            f"Household={profile.get('household_size', 2)} | "
            f"Budget=${profile.get('weekly_budget_usd', 60)} | "
            f"Dietary={profile.get('dietary_preferences', [])} | "
            f"Allergies={profile.get('allergies', [])} | "
            f"ExpiringSoon(<=3d)={expiring_names} | "
            f"PantryCount={len(pantry)}"
        )

        state_delta = {
            "user:pantry": pantry,
            "user:profile": profile,
            "app:store_promos": dict(SYNTHETIC_STORE_PROMO_CALENDAR),
            "expiring_items": expiring_names,
            "pantry_context_summary": summary,
            "refinement_iteration": 0,
            "plan_approved": False,
            "critic_feedback": "First iteration — prioritize expiring pantry items and stay under budget.",
        }

        yield Event(
            invocation_id=ctx.invocation_id,
            author=self.name,
            branch=ctx.branch,
            content=types.Content(
                role="model",
                parts=[types.Part.from_text(text=f"[Deterministic Context Enricher] {summary}")],
            ),
            actions=EventActions(state_delta=state_delta),
        )


def resolve_model(model_override: str | BaseLlm | None = None) -> str | BaseLlm:
    """Resolve either a Gemini model string or the offline `SyntheticDemoLlm`."""
    if isinstance(model_override, BaseLlm):
        return model_override
    model_name = model_override or get_settings().model_name
    if model_name.strip().lower() == "synthetic":
        from pantrychef_agent.synthetic_llm import SyntheticDemoLlm

        return SyntheticDemoLlm(model="synthetic-pantrychef-v1")
    return model_name


def create_root_agent(
    model: str | BaseLlm | None = None,
    settings: PantryChefSettings | None = None,
) -> LlmAgent:
    """Construct the full PantryChef multi-agent hierarchy."""
    cfg = settings or get_settings()
    resolved_model = resolve_model(model or cfg.model_name)

    # Stage 2A: Parallel Recipe Discovery Specialist
    recipe_scout_agent = LlmAgent(
        name="recipe_scout_agent",
        model=resolved_model,
        description="Finds allergen-safe synthetic recipes that prioritize expiring pantry items.",
        instruction=(
            "You are the Recipe Scout specialist.\n"
            "Context summary: {pantry_context_summary}\n"
            "Call `search_recipes` to gather breakfast, lunch, and dinner options that strictly "
            "exclude user allergies and maximize reuse of expiring pantry items. "
            "Summarize the top candidate recipe IDs, titles, costs, and expiring-item matches concisely."
        ),
        tools=[search_recipes, get_recipe_details],
        output_key="candidate_recipes",
        before_model_callback=safety_and_policy_guardrail,
        before_tool_callback=validate_tool_call_guardrail,
        on_tool_error_callback=recover_tool_error_callback,
    )

    # Stage 2B: Parallel Grocery Deal Specialist
    store_deals_agent = LlmAgent(
        name="store_deals_agent",
        model=resolved_model,
        description="Scans synthetic neighborhood store promotions across SynthMart, PixelFresh, and ByteGrocer.",
        instruction=(
            "You are the Store Deals specialist.\n"
            "Context summary: {pantry_context_summary}\n"
            "Call `get_weekly_store_deals` to collect active synthetic grocery discounts across "
            "SynthMart, PixelFresh, and ByteGrocer. Summarize the highest-value deals concisely."
        ),
        tools=[get_weekly_store_deals],
        output_key="store_deals",
        before_model_callback=safety_and_policy_guardrail,
        before_tool_callback=validate_tool_call_guardrail,
        on_tool_error_callback=recover_tool_error_callback,
    )

    parallel_discovery = ParallelAgent(
        name="parallel_discovery",
        description="Runs recipe scouting and neighborhood store deal discovery concurrently.",
        sub_agents=[recipe_scout_agent, store_deals_agent],
    )

    # Stage 3A: Iterative Meal Plan Drafter
    meal_plan_drafter_agent = LlmAgent(
        name="meal_plan_drafter_agent",
        model=resolved_model,
        description="Drafts or revises a structured multi-day meal plan using discovered recipes and critique feedback.",
        instruction=(
            "You are the Meal Plan Drafter.\n"
            "Context summary: {pantry_context_summary}\n"
            "Candidate recipes:\n{candidate_recipes}\n\n"
            "Store deals:\n{store_deals}\n\n"
            "Auditor feedback from prior iteration:\n{critic_feedback}\n\n"
            "Compose a balanced 2-day meal plan (6 meals: breakfast, lunch, dinner for Day 1 and Day 2) "
            "referencing exact `recipe_id` values (e.g., rec_001..rec_010). "
            "If prior feedback flagged budget overruns, allergen violations, or low protein, "
            "replace offending recipes immediately."
        ),
        output_key="draft_meal_plan",
        before_model_callback=safety_and_policy_guardrail,
    )

    # Stage 3B: Deterministic Plan Auditor + Escalation Gate
    plan_auditor_agent = LlmAgent(
        name="plan_auditor_agent",
        model=resolved_model,
        description="Audits draft meal plans deterministically for allergens, macros, and budget compliance.",
        instruction=(
            "You are the Plan Auditor.\n"
            "Review the current draft plan:\n{draft_meal_plan}\n\n"
            "1. Extract the list of `recipe_id` strings from the draft plan and call `audit_meal_plan`.\n"
            "2. If `audit.passed` is true, immediately call `approve_meal_plan` to exit the loop.\n"
            "3. If `audit.passed` is false, DO NOT approve; output clear, actionable revision feedback "
            "listing exact budget/allergen/nutrition fixes for the drafter's next iteration."
        ),
        tools=[audit_meal_plan, approve_meal_plan],
        output_key="critic_feedback",
        before_model_callback=safety_and_policy_guardrail,
        before_tool_callback=validate_tool_call_guardrail,
        on_tool_error_callback=recover_tool_error_callback,
    )

    plan_refinement_loop = LoopAgent(
        name="plan_refinement_loop",
        description="Iteratively drafts and deterministically audits the meal plan until compliant.",
        sub_agents=[meal_plan_drafter_agent, plan_auditor_agent],
        max_iterations=cfg.max_refinement_iterations,
    )

    # Stage 4: Final Checkout Summary & Artifact Persistence
    checkout_summary_agent = LlmAgent(
        name="checkout_summary_agent",
        model=resolved_model,
        description="Builds final split-store shopping cart, exports plan artifacts, and presents the schedule.",
        instruction=(
            "You are the Checkout & Meal Prep Summarizer.\n"
            "Approved draft plan:\n{draft_meal_plan}\n\n"
            "1. Call `optimize_grocery_cart` with the approved recipe IDs to finalize the split-store cart.\n"
            "2. Call `save_meal_plan_artifact` to persist a clean Markdown schedule + shopping list artifact.\n"
            "3. Present the final meal schedule, expiring ingredients rescued from waste, "
            "split-store shopping list with total cost and savings, and confirm the saved artifact."
        ),
        tools=[optimize_grocery_cart, save_meal_plan_artifact],
        output_key="final_meal_plan",
        before_model_callback=safety_and_policy_guardrail,
        before_tool_callback=validate_tool_call_guardrail,
        on_tool_error_callback=recover_tool_error_callback,
    )

    meal_plan_pipeline = SequentialAgent(
        name="meal_plan_pipeline",
        description=(
            "End-to-end multi-agent meal planning workflow: enriches pantry state, discovers "
            "recipes & grocery deals in parallel, iteratively refines until budget/allergen/macro "
            "audits pass, and exports an optimized split-store shopping plan."
        ),
        sub_agents=[
            PantryContextEnricherAgent(
                name="pantry_context_enricher",
                description="Deterministic zero-LLM state & FIFO expiry enricher.",
            ),
            parallel_discovery,
            plan_refinement_loop,
            checkout_summary_agent,
        ],
    )

    root = LlmAgent(
        name="pantrychef_concierge",
        model=resolved_model,
        description=(
            "PantryChef Concierge: synthetic multi-agent meal planner, pantry waste reducer, "
            "nutrition auditor, and neighborhood grocery optimizer."
        ),
        instruction=(
            "You are PantryChef, a helpful synthetic meal-planning and pantry concierge.\n"
            "Current context: {pantry_context_summary}\n\n"
            "Capabilities:\n"
            "- Inspect, add, update, or consume pantry items (`get_pantry_inventory`, "
            "`scan_expiring_items`, `add_or_update_pantry_item`, `consume_pantry_item`).\n"
            "- Save persistent dietary restrictions, allergies, and budget caps (`update_user_profile`).\n"
            "- Recall past user preferences or meal history across sessions (`recall_user_memories`, `load_memory`).\n"
            "- Transfer to `meal_plan_pipeline` whenever the user asks to generate, plan, or optimize "
            "a meal plan or weekly grocery list.\n\n"
            "Always respect user allergies strictly and keep responses concise and actionable."
        ),
        tools=[
            get_pantry_inventory,
            scan_expiring_items,
            add_or_update_pantry_item,
            consume_pantry_item,
            update_user_profile,
            recall_user_memories,
            load_memory,
            get_recipe_details,
        ],
        sub_agents=[meal_plan_pipeline],
        before_agent_callback=initialize_session_state,
        after_agent_callback=auto_save_session_to_memory,
        before_model_callback=safety_and_policy_guardrail,
        before_tool_callback=validate_tool_call_guardrail,
        on_tool_error_callback=recover_tool_error_callback,
    )
    return root


def create_adk_app(
    model: str | BaseLlm | None = None,
    settings: PantryChefSettings | None = None,
    plugins: list[object] | None = None,
) -> App:
    """Create the ADK `App` with context compaction and observability plugins."""
    cfg = settings or get_settings()
    root = create_root_agent(model=model, settings=cfg)

    resolved_plugins = list(plugins) if plugins is not None else []
    if not resolved_plugins:
        from pantrychef_agent.observability.plugin import PantryChefObservabilityPlugin

        resolved_plugins.append(PantryChefObservabilityPlugin())

    return App(
        name=cfg.app_name,
        root_agent=root,
        plugins=resolved_plugins,  # type: ignore[arg-type]
        events_compaction_config=EventsCompactionConfig(
            compaction_interval=cfg.compaction_interval,
            overlap_size=cfg.compaction_overlap_size,
        ),
        context_cache_config=ContextCacheConfig(
            min_tokens=2048,
            ttl_seconds=1800,
            cache_intervals=10,
        ),
    )


# Standard ADK CLI discovery symbols (`adk web`, `adk run pantrychef_agent`)
root_agent = create_root_agent()
app = create_adk_app()
