"""OpenTelemetry tracing, metrics, and structured JSON logging for PantryChef.

Supports:
  - `jsonl`: Writes structured spans to a local JSONL file for zero-infra debugging.
  - `console`: Pretty-prints spans to stdout.
  - `otlp`: Exports spans via OTLP/HTTP (compatible with Jaeger, Tempo, Cloud Trace).
  - `none`: No-op exporter (useful in unit tests with custom InMemorySpanExporter).
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)

from pantrychef_agent.config import PantryChefSettings, get_settings

_TELEMETRY_LOCK = threading.Lock()
_CONFIGURED = False


class JsonlFileSpanExporter(SpanExporter):
    """Lightweight OpenTelemetry SpanExporter that appends spans to a JSONL file."""

    def __init__(self, file_path: Path | str) -> None:
        self._path = Path(file_path)
        self._lock = threading.Lock()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        try:
            with self._lock:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                with self._path.open("a", encoding="utf-8") as fh:
                    for span in spans:
                        ctx = span.get_span_context()
                        duration_ms = 0.0
                        if span.start_time and span.end_time:
                            duration_ms = round((span.end_time - span.start_time) / 1_000_000, 3)
                        record = {
                            "timestamp": datetime.now(UTC).isoformat(),
                            "name": span.name,
                            "trace_id": f"{ctx.trace_id:032x}" if ctx else None,
                            "span_id": f"{ctx.span_id:016x}" if ctx else None,
                            "parent_span_id": (
                                f"{span.parent.span_id:016x}" if span.parent else None
                            ),
                            "status": span.status.status_code.name,
                            "duration_ms": duration_ms,
                            "attributes": dict(span.attributes or {}),
                        }
                        fh.write(json.dumps(record, default=str) + "\n")
            return SpanExportResult.SUCCESS
        except Exception:
            return SpanExportResult.FAILURE

    def shutdown(self) -> None:
        return None


class StructuredJsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON enriched with active OTel trace/span IDs."""

    def format(self, record: logging.LogRecord) -> str:
        span = trace.get_current_span()
        ctx = span.get_span_context() if span else None
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if ctx and ctx.is_valid:
            payload["trace_id"] = f"{ctx.trace_id:032x}"
            payload["span_id"] = f"{ctx.span_id:016x}"
        for extra_key in (
            "agent_name",
            "tool_name",
            "session_id",
            "user_id",
            "latency_ms",
            "guardrail",
            "error_type",
            "error_msg",
            "event_author",
            "model_tier",
            "selected_model",
            "model_escalated",
        ):
            val = getattr(record, extra_key, None)
            if val is not None:
                payload[extra_key] = val
        return json.dumps(payload, default=str)


def configure_logging(settings: PantryChefSettings | None = None) -> None:
    """Configure root structured logger once."""
    cfg = settings or get_settings()
    pantry_logger = logging.getLogger("pantrychef")
    pantry_logger.setLevel(getattr(logging, cfg.log_level.upper(), logging.INFO))
    if not pantry_logger.handlers:
        handler = logging.StreamHandler()
        if cfg.log_format == "json":
            handler.setFormatter(StructuredJsonFormatter())
        else:
            handler.setFormatter(
                logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
            )
        pantry_logger.addHandler(handler)
        pantry_logger.propagate = False


def configure_telemetry(
    settings: PantryChefSettings | None = None,
    extra_exporter: SpanExporter | None = None,
) -> TracerProvider:
    """Initialize OpenTelemetry TracerProvider and MeterProvider safely."""
    global _CONFIGURED
    cfg = settings or get_settings()
    configure_logging(cfg)

    with _TELEMETRY_LOCK:
        current_provider = trace.get_tracer_provider()
        if isinstance(current_provider, TracerProvider) and _CONFIGURED:
            if extra_exporter is not None:
                current_provider.add_span_processor(SimpleSpanProcessor(extra_exporter))
            return current_provider

        resource = Resource.create(
            {
                "service.name": cfg.otel_service_name,
                "service.version": "0.1.0",
                "deployment.environment": "synthetic-demo",
            }
        )
        provider = TracerProvider(resource=resource)

        if extra_exporter is not None:
            provider.add_span_processor(SimpleSpanProcessor(extra_exporter))
        elif cfg.otel_exporter == "jsonl":
            provider.add_span_processor(SimpleSpanProcessor(JsonlFileSpanExporter(cfg.trace_file)))
        elif cfg.otel_exporter == "console":
            provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
        elif cfg.otel_exporter == "otlp" and cfg.otlp_endpoint:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter,
            )

            provider.add_span_processor(
                BatchSpanProcessor(OTLPSpanExporter(endpoint=cfg.otlp_endpoint))
            )

        trace.set_tracer_provider(provider)
        metrics.set_meter_provider(MeterProvider(resource=resource))
        _CONFIGURED = True
        return provider


def get_tracer(name: str = "pantrychef_agent") -> trace.Tracer:
    """Return an OpenTelemetry tracer scoped to PantryChef."""
    return trace.get_tracer(name)


def get_meter(name: str = "pantrychef_agent") -> metrics.Meter:
    """Return an OpenTelemetry meter scoped to PantryChef."""
    return metrics.get_meter(name)
