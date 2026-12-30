"""Tests for PersistentFileMemoryService and SQLite DatabaseSessionService."""

from __future__ import annotations

from pathlib import Path

import pytest
from google.adk.events import Event
from google.adk.memory.memory_entry import MemoryEntry
from google.adk.sessions import Session
from google.genai import types

from pantrychef_agent.app_factory import build_runtime
from pantrychef_agent.config import PantryChefSettings
from pantrychef_agent.memory import PersistentFileMemoryService


@pytest.mark.asyncio
async def test_persistent_file_memory_survives_reload(tmp_path: Path) -> None:
    mem_file = tmp_path / "memory_store.json"
    svc_1 = PersistentFileMemoryService(storage_path=mem_file)

    session = Session(
        id="s1",
        app_name="pantrychef",
        user_id="chef_1",
        state={
            "user:profile": {
                "household_size": 2,
                "weekly_budget_usd": 35.0,
                "dietary_preferences": ["vegetarian"],
                "allergies": ["peanuts"],
                "disliked_ingredients": ["olives"],
            }
        },
        events=[
            Event(
                invocation_id="inv1",
                author="user",
                content=types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(text="I love smoky red lentil stew on rainy days.")
                    ],
                ),
            )
        ],
    )
    await svc_1.add_session_to_memory(session)
    await svc_1.add_memory(
        app_name="pantrychef",
        user_id="chef_1",
        memories=[
            MemoryEntry(
                id="mem_custom_1",
                author="user",
                content=types.Content(
                    role="user",
                    parts=[types.Part.from_text(text="Prefer quick 20-minute weeknight lunches.")],
                ),
            )
        ],
    )

    # Re-instantiate from disk to confirm durability
    svc_2 = PersistentFileMemoryService(storage_path=mem_file)
    res_allergy = await svc_2.search_memory(
        app_name="pantrychef", user_id="chef_1", query="allergies peanuts vegetarian"
    )
    assert len(res_allergy.memories) >= 1
    assert "peanuts" in (res_allergy.memories[0].content.parts[0].text or "").lower()

    res_lunch = await svc_2.search_memory(
        app_name="pantrychef", user_id="chef_1", query="weeknight lunches"
    )
    assert any(
        "20-minute" in (m.content.parts[0].text or "")
        for m in res_lunch.memories
        if m.content and m.content.parts
    )

    # Delete specific memory and verify removal
    await svc_2.delete_memory(app_name="pantrychef", user_id="chef_1", memory_id="mem_custom_1")
    res_after = await svc_2.search_memory(
        app_name="pantrychef", user_id="chef_1", query="20-minute weeknight"
    )
    assert len(res_after.memories) == 0


@pytest.mark.asyncio
async def test_sqlite_database_session_service_persistence(tmp_path: Path) -> None:
    db_path = tmp_path / "sessions.db"
    settings = PantryChefSettings(
        app_name="pantrychef_sqlite_test",
        model_name="synthetic",
        session_backend="sqlite",
        session_db_url=f"sqlite+aiosqlite:///{db_path}",
        memory_file=tmp_path / "memory.json",
        otel_exporter="none",
    )
    rt = build_runtime(settings=settings)

    turn_1 = await rt.chat(
        user_id="sqlite_chef",
        session_id="persist_sess_1",
        message="My budget is $32 and I am allergic to dairy.",
    )
    assert "dairy" in turn_1["response"].lower()

    # Verify session persists in SQLite across fresh session lookup
    fetched = await rt.session_service.get_session(
        app_name=settings.app_name,
        user_id="sqlite_chef",
        session_id="persist_sess_1",
    )
    assert fetched is not None
    assert fetched.state["user:profile"]["weekly_budget_usd"] == 32.0
    assert "dairy" in fetched.state["user:profile"]["allergies"]
