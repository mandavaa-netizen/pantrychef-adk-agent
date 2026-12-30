"""Typed configuration for PantryChef ADK Agent.

All defaults are strictly synthetic and safe for public environments.
Never hardcode API keys or internal URLs in source files.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class PantryChefSettings(BaseModel):
    """Runtime settings loaded from environment variables."""

    app_name: str = Field(default="pantrychef_agent")
    model_name: str = Field(
        default="gemini-2.5-flash",
        description="Default model or 'synthetic' for deterministic offline mode.",
    )
    fast_model_name: str = Field(
        default="gemini-2.5-flash-lite",
        description="Low-latency, cost-optimized model tier for scouting and formatting.",
    )
    standard_model_name: str = Field(
        default="gemini-2.5-flash",
        description="Balanced model tier for coordinator routing and auditing.",
    )
    reasoning_model_name: str = Field(
        default="gemini-2.5-pro",
        description="High-reasoning model tier for complex multi-constraint planning & retries.",
    )
    hitl_approval_threshold_usd: float = Field(
        default=15.0,
        ge=0.0,
        description="Order spend threshold (USD) requiring explicit human-in-the-loop approval.",
    )
    hitl_always_confirm_checkout: bool = Field(
        default=True,
        description="Require explicit human-in-the-loop approval before placing any checkout order.",
    )
    session_backend: Literal["memory", "sqlite"] = Field(default="memory")
    session_db_url: str = Field(
        default="sqlite+aiosqlite:///./.pantrychef_data/sessions.db",
    )
    memory_file: Path = Field(default=Path("./.pantrychef_data/memory_store.json"))
    otel_service_name: str = Field(default="pantrychef-adk-agent")
    otel_exporter: Literal["none", "console", "jsonl", "otlp"] = Field(default="jsonl")
    trace_file: Path = Field(default=Path("./.pantrychef_data/traces.jsonl"))
    otlp_endpoint: str | None = Field(default=None)
    log_level: str = Field(default="INFO")
    log_format: Literal["json", "text"] = Field(default="json")
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8080)
    a2a_port: int = Field(default=8081)
    public_url: str = Field(default="http://localhost:8081")
    max_refinement_iterations: int = Field(default=3, ge=1, le=6)
    compaction_interval: int = Field(default=6, ge=2)
    compaction_overlap_size: int = Field(default=1, ge=0)

    @classmethod
    def from_env(cls) -> PantryChefSettings:
        """Build settings from environment variables with safe defaults."""
        backend_raw = os.getenv("PANTRYCHEF_SESSION_BACKEND", "memory").strip().lower()
        session_backend: Literal["memory", "sqlite"] = (
            "sqlite" if backend_raw == "sqlite" else "memory"
        )

        exporter_raw = os.getenv("PANTRYCHEF_OTEL_EXPORTER", "jsonl").strip().lower()
        otel_exporter: Literal["none", "console", "jsonl", "otlp"] = (
            exporter_raw if exporter_raw in {"none", "console", "jsonl", "otlp"} else "jsonl"  # type: ignore[assignment]
        )

        log_fmt_raw = os.getenv("PANTRYCHEF_LOG_FORMAT", "json").strip().lower()
        log_format: Literal["json", "text"] = "text" if log_fmt_raw == "text" else "json"

        always_confirm_raw = (
            os.getenv("PANTRYCHEF_HITL_ALWAYS_CONFIRM_CHECKOUT", "true").strip().lower()
        )
        always_confirm = always_confirm_raw not in {"0", "false", "no"}

        base_model = os.getenv("PANTRYCHEF_MODEL", "gemini-2.5-flash")

        return cls(
            app_name=os.getenv("PANTRYCHEF_APP_NAME", "pantrychef_agent"),
            model_name=base_model,
            fast_model_name=os.getenv("PANTRYCHEF_FAST_MODEL", "gemini-2.5-flash-lite"),
            standard_model_name=os.getenv("PANTRYCHEF_STANDARD_MODEL", "gemini-2.5-flash"),
            reasoning_model_name=os.getenv("PANTRYCHEF_REASONING_MODEL", "gemini-2.5-pro"),
            hitl_approval_threshold_usd=float(os.getenv("PANTRYCHEF_HITL_THRESHOLD_USD", "15.0")),
            hitl_always_confirm_checkout=always_confirm,
            session_backend=session_backend,
            session_db_url=os.getenv(
                "PANTRYCHEF_SESSION_DB_URL",
                "sqlite+aiosqlite:///./.pantrychef_data/sessions.db",
            ),
            memory_file=Path(
                os.getenv("PANTRYCHEF_MEMORY_FILE", "./.pantrychef_data/memory_store.json")
            ),
            otel_service_name=os.getenv("OTEL_SERVICE_NAME", "pantrychef-adk-agent"),
            otel_exporter=otel_exporter,
            trace_file=Path(os.getenv("PANTRYCHEF_TRACE_FILE", "./.pantrychef_data/traces.jsonl")),
            otlp_endpoint=os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT") or None,
            log_level=os.getenv("PANTRYCHEF_LOG_LEVEL", "INFO"),
            log_format=log_format,
            host=os.getenv("PANTRYCHEF_HOST", "0.0.0.0"),
            port=int(os.getenv("PANTRYCHEF_PORT", "8080")),
            a2a_port=int(os.getenv("PANTRYCHEF_A2A_PORT", "8081")),
            public_url=os.getenv("PANTRYCHEF_PUBLIC_URL", "http://localhost:8081"),
            max_refinement_iterations=int(os.getenv("PANTRYCHEF_MAX_ITERATIONS", "3")),
        )


@lru_cache(maxsize=4)
def get_settings() -> PantryChefSettings:
    """Return cached runtime settings."""
    return PantryChefSettings.from_env()
