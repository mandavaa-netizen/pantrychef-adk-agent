"""ADK BasePlugin for end-to-end OpenTelemetry tracing, metrics, and structured logs."""

from __future__ import annotations

import logging
import threading
import time
from collections import Counter
from typing import Any

from google.adk.agents import BaseAgent, InvocationContext
from google.adk.agents.callback_context import CallbackContext
from google.adk.events import Event
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools import BaseTool, ToolContext
from google.genai import types
from opentelemetry.trace import Span, Status, StatusCode

from pantrychef_agent.observability.telemetry import get_meter, get_tracer

logger = logging.getLogger("pantrychef.observability")


class PantryChefObservabilityPlugin(BasePlugin):
    """Instruments every ADK run, agent, model call, and tool execution with OTel."""

    def __init__(self, name: str = "pantrychef_observability") -> None:
        super().__init__(name=name)
        self._lock = threading.RLock()
        self._active_spans: dict[str, tuple[Span, float]] = {}
        self._metrics_counts: Counter[str] = Counter()
        self._tool_latencies_ms: dict[str, list[float]] = {}
        self._token_totals: Counter[str] = Counter()

        # OTel metric instruments
        meter = get_meter("pantrychef.plugin")
        self._run_counter = meter.create_counter(
            "pantrychef.runs.total", description="Total agent runs executed"
        )
        self._tool_counter = meter.create_counter(
            "pantrychef.tools.calls.total", description="Total tool invocations"
        )
        self._tool_error_counter = meter.create_counter(
            "pantrychef.tools.errors.total", description="Total tool errors recovered"
        )
        self._tool_latency_hist = meter.create_histogram(
            "pantrychef.tools.latency_ms",
            unit="ms",
            description="Tool execution latency in milliseconds",
        )
        self._llm_token_counter = meter.create_counter(
            "pantrychef.llm.tokens.total", description="Total LLM input/output tokens"
        )

    def _start_span(
        self,
        key: str,
        span_name: str,
        attributes: dict[str, Any],
    ) -> None:
        tracer = get_tracer("pantrychef.plugin")
        span = tracer.start_span(span_name, attributes=attributes)
        with self._lock:
            self._active_spans[key] = (span, time.perf_counter())

    def _end_span(
        self,
        key: str,
        extra_attributes: dict[str, Any] | None = None,
        error: Exception | None = None,
    ) -> float:
        with self._lock:
            entry = self._active_spans.pop(key, None)
        if entry is None:
            return 0.0
        span, start_ts = entry
        elapsed_ms = round((time.perf_counter() - start_ts) * 1000.0, 3)
        span.set_attribute("pantrychef.latency_ms", elapsed_ms)
        if extra_attributes:
            for attr_k, attr_v in extra_attributes.items():
                if attr_v is not None:
                    span.set_attribute(attr_k, attr_v)
        if error is not None:
            span.record_exception(error)
            span.set_status(Status(StatusCode.ERROR, str(error)))
        else:
            span.set_status(Status(StatusCode.OK))
        span.end()
        return elapsed_ms

    async def before_run_callback(
        self, *, invocation_context: InvocationContext
    ) -> types.Content | None:
        inv_id = invocation_context.invocation_id
        session = invocation_context.session
        self._run_counter.add(1, {"app.name": invocation_context.app_name})
        with self._lock:
            self._metrics_counts["runs"] += 1
        self._start_span(
            f"run:{inv_id}",
            "pantrychef.run",
            {
                "gen_ai.system": "google-adk",
                "pantrychef.invocation_id": inv_id,
                "pantrychef.session_id": session.id,
                "pantrychef.user_id": session.user_id,
            },
        )
        logger.info(
            "Agent run started",
            extra={"session_id": session.id, "user_id": session.user_id},
        )
        return None

    async def after_run_callback(self, *, invocation_context: InvocationContext) -> None:
        inv_id = invocation_context.invocation_id
        state = invocation_context.session.state
        elapsed_ms = self._end_span(
            f"run:{inv_id}",
            extra_attributes={
                "pantrychef.plan_approved": bool(state.get("plan_approved", False)),
                "pantrychef.refinement_iterations": int(state.get("refinement_iteration", 0)),
            },
        )
        logger.info(
            "Agent run completed",
            extra={
                "session_id": invocation_context.session.id,
                "user_id": invocation_context.session.user_id,
                "latency_ms": elapsed_ms,
            },
        )

    async def before_agent_callback(
        self, *, agent: BaseAgent, callback_context: CallbackContext
    ) -> types.Content | None:
        key = f"agent:{callback_context.invocation_id}:{agent.name}"
        with self._lock:
            self._metrics_counts[f"agent:{agent.name}"] += 1
        self._start_span(
            key,
            f"pantrychef.agent.{agent.name}",
            {
                "gen_ai.agent.name": agent.name,
                "pantrychef.invocation_id": callback_context.invocation_id,
            },
        )
        return None

    async def after_agent_callback(
        self, *, agent: BaseAgent, callback_context: CallbackContext
    ) -> types.Content | None:
        key = f"agent:{callback_context.invocation_id}:{agent.name}"
        elapsed_ms = self._end_span(key)
        logger.debug(
            "Sub-agent completed",
            extra={"agent_name": agent.name, "latency_ms": elapsed_ms},
        )
        return None

    async def before_model_callback(
        self, *, callback_context: CallbackContext, llm_request: LlmRequest
    ) -> LlmResponse | None:
        key = f"model:{callback_context.invocation_id}:{callback_context.agent_name}"
        with self._lock:
            self._metrics_counts["llm_calls"] += 1
        self._start_span(
            key,
            "pantrychef.llm.generate",
            {
                "gen_ai.agent.name": callback_context.agent_name,
                "gen_ai.request.model": str(llm_request.model or "default"),
            },
        )
        return None

    async def after_model_callback(
        self, *, callback_context: CallbackContext, llm_response: LlmResponse
    ) -> LlmResponse | None:
        key = f"model:{callback_context.invocation_id}:{callback_context.agent_name}"
        usage = llm_response.usage_metadata
        prompt_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
        output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
        if prompt_tokens or output_tokens:
            self._llm_token_counter.add(prompt_tokens, {"token.type": "input"})
            self._llm_token_counter.add(output_tokens, {"token.type": "output"})
            with self._lock:
                self._token_totals["input_tokens"] += prompt_tokens
                self._token_totals["output_tokens"] += output_tokens

        self._end_span(
            key,
            extra_attributes={
                "gen_ai.usage.input_tokens": prompt_tokens,
                "gen_ai.usage.output_tokens": output_tokens,
            },
        )
        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        key = (
            f"tool:{tool_context.invocation_id}:{tool.name}:{tool_context.function_call_id or '0'}"
        )
        self._tool_counter.add(1, {"gen_ai.tool.name": tool.name})
        with self._lock:
            self._metrics_counts["tool_calls"] += 1
            self._metrics_counts[f"tool:{tool.name}"] += 1
        self._start_span(
            key,
            f"pantrychef.tool.{tool.name}",
            {
                "gen_ai.tool.name": tool.name,
                "gen_ai.agent.name": tool_context.agent_name,
                "pantrychef.arg_keys": ",".join(sorted(tool_args.keys())),
            },
        )
        return None

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        key = (
            f"tool:{tool_context.invocation_id}:{tool.name}:{tool_context.function_call_id or '0'}"
        )
        status = result.get("status", "ok") if isinstance(result, dict) else "ok"
        elapsed_ms = self._end_span(key, extra_attributes={"pantrychef.tool.status": str(status)})
        self._tool_latency_hist.record(elapsed_ms, {"gen_ai.tool.name": tool.name})
        with self._lock:
            self._tool_latencies_ms.setdefault(tool.name, []).append(elapsed_ms)
        logger.info(
            "Tool executed",
            extra={
                "agent_name": tool_context.agent_name,
                "tool_name": tool.name,
                "latency_ms": elapsed_ms,
            },
        )
        return None

    async def on_tool_error_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        error: Exception,
    ) -> dict[str, Any] | None:
        key = (
            f"tool:{tool_context.invocation_id}:{tool.name}:{tool_context.function_call_id or '0'}"
        )
        self._tool_error_counter.add(1, {"gen_ai.tool.name": tool.name})
        with self._lock:
            self._metrics_counts["tool_errors"] += 1
        self._end_span(key, error=error)
        return None

    async def on_event_callback(
        self, *, invocation_context: InvocationContext, event: Event
    ) -> Event | None:
        with self._lock:
            self._metrics_counts["events"] += 1
        return None

    def get_metrics_snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable runtime metrics snapshot for API/CLI reporting."""
        with self._lock:
            avg_latencies = {
                tool_name: round(sum(vals) / len(vals), 3)
                for tool_name, vals in self._tool_latencies_ms.items()
                if vals
            }
            return {
                "counts": dict(self._metrics_counts),
                "tokens": dict(self._token_totals),
                "avg_tool_latency_ms": avg_latencies,
            }
