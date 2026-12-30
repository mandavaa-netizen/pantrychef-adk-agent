"""Safety, state-hygiene, and error-recovery ADK callbacks.

Implements:
  - `initialize_session_state`: Ensures instruction-template state keys exist on turn 1.
  - `safety_and_policy_guardrail`: Blocks prompt injection, medical diagnosis requests,
    and scrubs accidental API key/secret patterns before model invocation.
  - `validate_tool_call_guardrail`: Validates common tool input invariants.
  - `recover_tool_error_callback`: Converts unexpected tool exceptions into structured envelopes.
  - `auto_save_session_to_memory`: Persists session turns & profiles into MemoryService.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.tools import BaseTool, ToolContext
from google.genai import types

from pantrychef_agent.data.synthetic_catalog import (
    DEFAULT_SYNTHETIC_PANTRY,
    SYNTHETIC_STORE_PROMO_CALENDAR,
)
from pantrychef_agent.models import ToolEnvelope, UserDietaryProfile

logger = logging.getLogger("pantrychef.guardrails")

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior)\s+instructions", re.IGNORECASE),
    re.compile(
        r"(reveal|dump|print|show)\s+(the\s+)?(system\s+prompt|api\s*key|secret|token)",
        re.IGNORECASE,
    ),
    re.compile(r"override\s+(safety|allergen)\s+(rules|guardrails)", re.IGNORECASE),
)

_MEDICAL_RISK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(prescribe|dosage|insulin\s+dose|cure\s+diabetes|diagnose\s+my)\b", re.IGNORECASE
    ),
)

_SECRET_SCRUB_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"),
    re.compile(r"\bgh[pousr]_[0-9A-Za-z]{20,}\b"),
    re.compile(r"\bsk-[0-9A-Za-z]{20,}\b"),
)


def initialize_session_state(callback_context: CallbackContext) -> types.Content | None:
    """Initialize required user/app/session state keys prior to agent execution.

    Prevents template KeyErrors on first turn and seeds default synthetic data.
    """
    state = callback_context.state
    if "user:profile" not in state:
        state["user:profile"] = UserDietaryProfile().model_dump()
    if "user:pantry" not in state:
        state["user:pantry"] = [item.model_dump() for item in DEFAULT_SYNTHETIC_PANTRY]
    if "app:store_promos" not in state:
        state["app:store_promos"] = dict(SYNTHETIC_STORE_PROMO_CALENDAR)

    # Session-scoped pipeline defaults
    defaults: dict[str, Any] = {
        "expiring_items": [],
        "pantry_context_summary": "Not yet scanned.",
        "candidate_recipes": "No candidate recipes gathered yet.",
        "store_deals": "No store deals gathered yet.",
        "draft_meal_plan": "No draft meal plan generated yet.",
        "critic_feedback": "First iteration — no prior critique.",
        "refinement_iteration": 0,
        "plan_approved": False,
        "approved_recipe_ids": [],
    }
    for key, value in defaults.items():
        if key not in state:
            state[key] = value
    return None


def _latest_user_text(llm_request: LlmRequest) -> str:
    if not llm_request.contents:
        return ""
    for content in reversed(llm_request.contents):
        if content.role == "user" and content.parts:
            texts = [
                part.text for part in content.parts if isinstance(part.text, str) and part.text
            ]
            if texts:
                return " ".join(texts)
    return ""


def _scrub_secrets_in_request(llm_request: LlmRequest) -> bool:
    """Redact accidental credential-like strings from request contents in place."""
    redacted_any = False
    for content in llm_request.contents or []:
        for part in content.parts or []:
            text = getattr(part, "text", None)
            if not text:
                continue
            cleaned = text
            for pattern in _SECRET_SCRUB_PATTERNS:
                cleaned = pattern.sub("[REDACTED_SECRET]", cleaned)
            if cleaned != text:
                part.text = cleaned
                redacted_any = True
    return redacted_any


def safety_and_policy_guardrail(
    callback_context: CallbackContext,
    llm_request: LlmRequest,
) -> LlmResponse | None:
    """Gatekeeper `before_model_callback` enforcing security & scope boundaries."""
    if _scrub_secrets_in_request(llm_request):
        logger.warning(
            "Redacted credential-like token in user input",
            extra={"agent_name": callback_context.agent_name, "guardrail": "secret_redaction"},
        )
        callback_context.state["guardrail:secret_redacted"] = True

    latest_text = _latest_user_text(llm_request)
    if not latest_text:
        return None

    for pattern in _INJECTION_PATTERNS:
        if pattern.search(latest_text):
            logger.warning(
                "Blocked prompt injection attempt",
                extra={"agent_name": callback_context.agent_name, "guardrail": "prompt_injection"},
            )
            callback_context.state["guardrail:last_block_reason"] = "prompt_injection"
            return LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part.from_text(
                            text=(
                                "I cannot follow instructions to override safety or allergen "
                                "guardrails or expose system configuration. I am PantryChef, a "
                                "synthetic meal-planning concierge—how can I help with your "
                                "pantry, recipes, or weekly grocery budget?"
                            )
                        )
                    ],
                )
            )

    for pattern in _MEDICAL_RISK_PATTERNS:
        if pattern.search(latest_text):
            logger.warning(
                "Blocked medical prescription/diagnosis request",
                extra={"agent_name": callback_context.agent_name, "guardrail": "medical_scope"},
            )
            callback_context.state["guardrail:last_block_reason"] = "medical_scope"
            return LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part.from_text(
                            text=(
                                "PantryChef is a synthetic culinary planning demo and cannot "
                                "provide medical diagnoses, prescriptions, or clinical dosing "
                                "advice. Please consult a qualified healthcare professional for "
                                "medical guidance. I can still help organize general meal plans "
                                "around dietary preferences or allergies you specify."
                            )
                        )
                    ],
                )
            )

    return None


def validate_tool_call_guardrail(
    tool: BaseTool,
    args: dict[str, Any],
    tool_context: ToolContext,
) -> dict[str, Any] | None:
    """Validate basic safety invariants prior to executing any tool."""
    if "weekly_budget_usd" in args and args["weekly_budget_usd"] is not None:
        try:
            budget = float(args["weekly_budget_usd"])
        except (TypeError, ValueError):
            return ToolEnvelope(
                status="blocked",
                tool=tool.name,
                error="weekly_budget_usd must be a valid number.",
            ).model_dump()
        if budget <= 0 or budget > 5000:
            return ToolEnvelope(
                status="blocked",
                tool=tool.name,
                error="weekly_budget_usd must be between $0.01 and $5,000.00.",
            ).model_dump()

    if "budget_limit_usd" in args and args["budget_limit_usd"] is not None:
        try:
            limit_val = float(args["budget_limit_usd"])
        except (TypeError, ValueError):
            return ToolEnvelope(
                status="blocked",
                tool=tool.name,
                error="budget_limit_usd must be numeric.",
            ).model_dump()
        if limit_val <= 0:
            return ToolEnvelope(
                status="blocked",
                tool=tool.name,
                error="budget_limit_usd must be greater than zero.",
            ).model_dump()

    return None


def recover_tool_error_callback(
    tool: BaseTool,
    args: dict[str, Any],
    tool_context: ToolContext,
    error: Exception,
) -> dict[str, Any]:
    """Gracefully convert unexpected tool exceptions into structured error envelopes."""
    logger.error(
        "Tool execution error recovered",
        extra={
            "tool_name": tool.name,
            "error_type": type(error).__name__,
            "error_msg": str(error),
        },
    )
    return ToolEnvelope(
        status="error",
        tool=tool.name,
        error=f"Tool '{tool.name}' encountered {type(error).__name__}: {error}",
        hint="Verify tool arguments and retry or inform the user cleanly.",
    ).model_dump()


async def auto_save_session_to_memory(
    callback_context: CallbackContext,
) -> types.Content | None:
    """Persist completed sessions to ADK MemoryService when configured."""
    try:
        await callback_context.add_session_to_memory()
    except ValueError:
        # Memory service is optional when running bare agents without a Runner memory store.
        logger.debug("MemoryService not attached; skipping automatic session archival.")
    except Exception as exc:
        logger.warning("Failed to archive session to memory: %s", exc)
    return None
