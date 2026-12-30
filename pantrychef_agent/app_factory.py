"""Runtime factory wiring ADK App, Runner, SessionService, MemoryService, and OTel."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from google.adk.apps import App
from google.adk.artifacts import InMemoryArtifactService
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
from pantrychef_agent.observability import (
    PantryChefObservabilityPlugin,
    configure_telemetry,
)


@dataclass
class PantryChefRuntime:
    """Bundled ADK runtime components for CLI, REST API, A2A, and testing."""

    settings: PantryChefSettings
    app: App
    runner: Runner
    session_service: BaseSessionService
    memory_service: BaseMemoryService
    artifact_service: InMemoryArtifactService
    observability_plugin: PantryChefObservabilityPlugin

    async def chat(
        self,
        *,
        user_id: str,
        session_id: str,
        message: str,
        initial_state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run one user turn through ADK Runner and return structured turn telemetry."""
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

        agents_visited: list[str] = []
        tools_called: list[str] = []
        final_text = ""

        async for event in self.runner.run_async(
            user_id=user_id,
            session_id=session_id,
            new_message=user_content,
        ):
            if event.author and (not agents_visited or agents_visited[-1] != event.author):
                agents_visited.append(event.author)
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
            "metrics": self.observability_plugin.get_metrics_snapshot(),
        }


def build_runtime(
    *,
    settings: PantryChefSettings | None = None,
    model: str | BaseLlm | None = None,
    session_service: BaseSessionService | None = None,
    memory_service: BaseMemoryService | None = None,
    extra_span_exporter: SpanExporter | None = None,
) -> PantryChefRuntime:
    """Construct a complete PantryChefRuntime with pluggable storage and tracing."""
    cfg = settings or get_settings()
    configure_telemetry(cfg, extra_exporter=extra_span_exporter)

    if session_service is None:
        if cfg.session_backend == "sqlite":
            # Ensure parent directory exists for SQLite URLs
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

    adk_app = create_adk_app(
        model=model or cfg.model_name,
        settings=cfg,
        plugins=[obs_plugin],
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
        session_service=resolved_session_service,
        memory_service=resolved_memory_service,
        artifact_service=artifact_service,
        observability_plugin=obs_plugin,
    )
