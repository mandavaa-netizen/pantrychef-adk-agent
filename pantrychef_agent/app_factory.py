"""Runtime factory wiring ADK App, Runner, HITL pause/resume, Model Router, and OTel."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from google.adk.apps import App
from google.adk.artifacts import InMemoryArtifactService
from google.adk.events import Event
from google.adk.memory import BaseMemoryService
from google.adk.models.base_llm import BaseLlm
from google.adk.runners import Runner
from google.adk.sessions import (
    BaseSessionService,
    DatabaseSessionService,
    InMemorySessionService,
)
from google.genai import types
from opentelemetry.sdk.trace.export import SpanExporter

from pantrychef_agent.agent import create_adk_app
from pantrychef_agent.config import PantryChefSettings, get_settings
from pantrychef_agent.memory import PersistentFileMemoryService
from pantrychef_agent.model_router import StrategicModelRouter
from pantrychef_agent.observability import (
    PantryChefObservabilityPlugin,
    configure_telemetry,
)

REQUEST_CONFIRMATION_CALL = "adk_request_confirmation"


def _extract_pending_confirmation(event: Event) -> dict[str, Any] | None:
    """Inspect an ADK event for a native `adk_request_confirmation` HITL stop."""
    for fc in event.get_function_calls():
        if fc.name == REQUEST_CONFIRMATION_CALL and fc.id:
            args = dict(fc.args or {})
            original = dict(args.get("originalFunctionCall") or {})
            tool_conf = dict(args.get("toolConfirmation") or {})
            return {
                "invocation_id": event.invocation_id,
                "confirmation_call_id": fc.id,
                "original_tool_name": original.get("name", ""),
                "original_tool_args": original.get("args", {}),
                "hint": tool_conf.get("hint", "Human approval required to continue."),
                "payload": tool_conf.get("payload"),
            }
    return None


@dataclass
class PantryChefRuntime:
    """Bundled ADK runtime components supporting HITL pause/resume & model routing."""

    settings: PantryChefSettings
    app: App
    runner: Runner
    router: StrategicModelRouter
    session_service: BaseSessionService
    memory_service: BaseMemoryService
    artifact_service: InMemoryArtifactService
    observability_plugin: PantryChefObservabilityPlugin

    async def _collect_run_result(
        self,
        *,
        user_id: str,
        session_id: str,
        new_message: types.Content,
        invocation_id: str | None = None,
    ) -> dict[str, Any]:
        agents_visited: list[str] = []
        tools_called: list[str] = []
        final_text = ""
        pending_confirmation: dict[str, Any] | None = None

        async for event in self.runner.run_async(
            user_id=user_id,
            session_id=session_id,
            invocation_id=invocation_id,
            new_message=new_message,
        ):
            if event.author and (not agents_visited or agents_visited[-1] != event.author):
                agents_visited.append(event.author)

            maybe_conf = _extract_pending_confirmation(event)
            if maybe_conf is not None:
                pending_confirmation = maybe_conf

            if event.content and event.content.parts:
                for part in event.content.parts:
                    if part.function_call and part.function_call.name:
                        tools_called.append(part.function_call.name)
                text_parts = [
                    part.text
                    for part in event.content.parts
                    if isinstance(part.text, str) and part.text
                ]
                if text_parts and event.author != "user":
                    final_text = "\n".join(text_parts).strip()

        updated_session = await self.session_service.get_session(
            app_name=self.settings.app_name,
            user_id=user_id,
            session_id=session_id,
        )
        final_state = dict(updated_session.state) if updated_session else {}

        if pending_confirmation is not None and not final_text:
            final_text = f"[PAUSED — Human Approval Required] {pending_confirmation['hint']}"

        return {
            "session_id": session_id,
            "user_id": user_id,
            "response": final_text,
            "agents_visited": agents_visited,
            "tools_called": tools_called,
            "refinement_iterations": int(final_state.get("refinement_iteration", 0)),
            "plan_approved": bool(final_state.get("plan_approved", False)),
            "latest_audit": final_state.get("latest_audit"),
            "saved_artifacts": final_state.get("saved_artifacts", []),
            "guardrail_block_reason": final_state.get("guardrail:last_block_reason"),
            "awaiting_human_confirmation": pending_confirmation is not None,
            "pending_confirmation": pending_confirmation,
            "hitl_status": final_state.get("hitl:status"),
            "synthetic_order_receipt": final_state.get("synthetic_order_receipt"),
            "model_routing_log": final_state.get("model_routing_log", []),
            "metrics": self.observability_plugin.get_metrics_snapshot(),
        }

    async def chat(
        self,
        *,
        user_id: str,
        session_id: str,
        message: str,
        initial_state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run one user turn through ADK Runner; pauses cleanly on HITL stops."""
        existing = await self.session_service.get_session(
            app_name=self.settings.app_name,
            user_id=user_id,
            session_id=session_id,
        )
        if existing is None:
            await self.session_service.create_session(
                app_name=self.settings.app_name,
                user_id=user_id,
                session_id=session_id,
                state=initial_state or {},
            )

        user_content = types.Content(
            role="user",
            parts=[types.Part.from_text(text=message)],
        )
        return await self._collect_run_result(
            user_id=user_id,
            session_id=session_id,
            new_message=user_content,
        )

    async def resume_confirmation(
        self,
        *,
        user_id: str,
        session_id: str,
        invocation_id: str,
        confirmation_call_id: str,
        confirmed: bool,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Resume a paused ADK invocation with an explicit human approval or rejection."""
        response_dict: dict[str, Any] = {"confirmed": confirmed}
        if payload is not None:
            response_dict["payload"] = payload

        resume_content = types.Content(
            role="user",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id=confirmation_call_id,
                        name=REQUEST_CONFIRMATION_CALL,
                        response=response_dict,
                    )
                )
            ],
        )
        return await self._collect_run_result(
            user_id=user_id,
            session_id=session_id,
            invocation_id=invocation_id,
            new_message=resume_content,
        )


def build_runtime(
    *,
    settings: PantryChefSettings | None = None,
    model: str | BaseLlm | None = None,
    session_service: BaseSessionService | None = None,
    memory_service: BaseMemoryService | None = None,
    extra_span_exporter: SpanExporter | None = None,
) -> PantryChefRuntime:
    """Construct a complete PantryChefRuntime with strategic model routing & HITL."""
    cfg = settings or get_settings()
    configure_telemetry(cfg, extra_exporter=extra_span_exporter)

    if session_service is None:
        if cfg.session_backend == "sqlite":
            if ":///" in cfg.session_db_url:
                db_path_str = cfg.session_db_url.split(":///", 1)[1]
                from pathlib import Path

                Path(db_path_str).parent.mkdir(parents=True, exist_ok=True)
            resolved_session_service: BaseSessionService = DatabaseSessionService(
                db_url=cfg.session_db_url
            )
        else:
            resolved_session_service = InMemorySessionService()
    else:
        resolved_session_service = session_service

    resolved_memory_service: BaseMemoryService = (
        memory_service
        if memory_service is not None
        else PersistentFileMemoryService(storage_path=cfg.memory_file)
    )
    artifact_service = InMemoryArtifactService()
    obs_plugin = PantryChefObservabilityPlugin()
    model_router = StrategicModelRouter(settings=cfg, model_override=model)

    adk_app = create_adk_app(
        model=model or cfg.model_name,
        settings=cfg,
        plugins=[obs_plugin],
        router=model_router,
    )
    runner = Runner(
        app=adk_app,
        session_service=resolved_session_service,
        memory_service=resolved_memory_service,
        artifact_service=artifact_service,
    )

    return PantryChefRuntime(
        settings=cfg,
        app=adk_app,
        runner=runner,
        router=model_router,
        session_service=resolved_session_service,
        memory_service=resolved_memory_service,
        artifact_service=artifact_service,
        observability_plugin=obs_plugin,
    )
