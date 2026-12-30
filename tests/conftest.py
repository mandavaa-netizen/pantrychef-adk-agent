"""Shared pytest fixtures and lightweight ADK context doubles."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from google.adk.events import EventActions
from google.adk.memory.base_memory_service import SearchMemoryResponse
from google.adk.memory.memory_entry import MemoryEntry
from google.genai import types

from pantrychef_agent.app_factory import PantryChefRuntime, build_runtime
from pantrychef_agent.config import PantryChefSettings


@dataclass
class FakeToolContext:
    """Minimal stand-in matching ADK ToolContext attributes used by unit tests."""

    state: dict[str, Any] = field(default_factory=dict)
    actions: EventActions = field(default_factory=EventActions)
    agent_name: str = "test_agent"
    invocation_id: str = "inv_test"
    function_call_id: str = "fc_1"
    saved_artifacts: dict[str, list[types.Part]] = field(default_factory=dict)
    memories: list[MemoryEntry] = field(default_factory=list)

    async def save_artifact(
        self,
        filename: str,
        artifact: types.Part,
        custom_metadata: dict[str, Any] | None = None,
    ) -> int:
        versions = self.saved_artifacts.setdefault(filename, [])
        versions.append(artifact)
        return len(versions) - 1

    async def search_memory(self, query: str) -> SearchMemoryResponse:
        return SearchMemoryResponse(memories=self.memories)


@pytest.fixture
def fake_tool_context() -> FakeToolContext:
    """Provide a fresh isolated FakeToolContext."""
    return FakeToolContext()


@pytest.fixture
def synthetic_runtime(tmp_path: Path) -> PantryChefRuntime:
    """Provide an isolated PantryChefRuntime using SyntheticDemoLlm and temp storage."""
    settings = PantryChefSettings(
        app_name="pantrychef_test",
        model_name="synthetic",
        session_backend="memory",
        memory_file=tmp_path / "memory.json",
        otel_exporter="none",
        trace_file=tmp_path / "traces.jsonl",
    )
    return build_runtime(settings=settings)
