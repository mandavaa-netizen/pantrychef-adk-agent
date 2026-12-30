"""Tests for OpenTelemetry tracing, JsonlFileSpanExporter, and PantryChefObservabilityPlugin."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from pantrychef_agent.app_factory import build_runtime
from pantrychef_agent.config import PantryChefSettings
from pantrychef_agent.observability.telemetry import (
    JsonlFileSpanExporter,
    StructuredJsonFormatter,
)


@pytest.mark.asyncio
async def test_otel_plugin_emits_run_agent_llm_and_tool_spans(tmp_path: Path) -> None:
    exporter = InMemorySpanExporter()
    jsonl_path = tmp_path / "traces.jsonl"
    settings = PantryChefSettings(
        app_name="pantrychef_otel_test",
        model_name="synthetic",
        session_backend="memory",
        memory_file=tmp_path / "mem.json",
        otel_exporter="none",
        trace_file=jsonl_path,
    )
    rt = build_runtime(settings=settings, extra_span_exporter=exporter)

    turn = await rt.chat(
        user_id="otel_chef",
        session_id="otel_sess_1",
        message="Scan my expiring pantry items.",
    )
    assert "scan_expiring_items" in turn["tools_called"]

    spans = exporter.get_finished_spans()
    span_names = {s.name for s in spans}
    assert "pantrychef.run" in span_names
    assert "pantrychef.agent.pantrychef_concierge" in span_names
    assert "pantrychef.llm.generate" in span_names
    assert "pantrychef.tool.scan_expiring_items" in span_names

    # Verify JSONL exporter writes valid JSON lines
    jsonl_exporter = JsonlFileSpanExporter(jsonl_path)
    jsonl_exporter.export(spans)
    lines = [line for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) >= 4
    first_record = json.loads(lines[0])
    assert "trace_id" in first_record and "duration_ms" in first_record

    # Verify runtime metrics snapshot captured runs, tools, and tokens
    metrics = turn["metrics"]
    assert metrics["counts"]["runs"] >= 1
    assert metrics["counts"]["tool_calls"] >= 1
    assert metrics["tokens"]["input_tokens"] > 0


def test_structured_json_log_formatter() -> None:
    formatter = StructuredJsonFormatter()
    record = logging.LogRecord(
        name="pantrychef.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Tool executed",
        args=(),
        exc_info=None,
    )
    record.tool_name = "search_recipes"
    record.latency_ms = 1.25
    formatted = json.loads(formatter.format(record))
    assert formatted["message"] == "Tool executed"
    assert formatted["tool_name"] == "search_recipes"
    assert formatted["latency_ms"] == 1.25
