"""File-backed persistent ADK BaseMemoryService for cross-session recall.

Stores normalized conversational and preference memories in a local JSON file
using atomic writes, supporting multi-session retrieval with weighted keyword
relevance scoring and recency boosts. Designed to be cleanly swapped for
Vertex AI Memory Bank in cloud deployments.
"""

from __future__ import annotations

import json
import re
import threading
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from google.adk.events import Event
from google.adk.memory import BaseMemoryService
from google.adk.memory.base_memory_service import SearchMemoryResponse
from google.adk.memory.memory_entry import MemoryEntry
from google.adk.sessions import Session
from google.genai import types

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "for",
        "from",
        "have",
        "i",
        "in",
        "is",
        "it",
        "me",
        "my",
        "of",
        "on",
        "or",
        "please",
        "that",
        "the",
        "to",
        "we",
        "with",
        "you",
    }
)


def _tokenize(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1 and t not in _STOPWORDS}


def _extract_text(content: types.Content | None) -> str:
    if not content or not content.parts:
        return ""
    chunks = [
        part.text.strip() for part in content.parts if isinstance(part.text, str) and part.text
    ]
    return " ".join(c for c in chunks if c)


class PersistentFileMemoryService(BaseMemoryService):
    """Persistent local JSON-backed implementation of ADK's `BaseMemoryService`."""

    def __init__(self, storage_path: Path | str, max_entries_per_user: int = 200) -> None:
        self._path = Path(storage_path)
        self._max_entries = max_entries_per_user
        self._lock = threading.RLock()
        self._store: dict[str, list[dict[str, Any]]] = {}
        self._load_from_disk()

    @property
    def storage_path(self) -> Path:
        """Return backing JSON file path."""
        return self._path

    def _scope_key(self, app_name: str, user_id: str) -> str:
        return f"{app_name}::{user_id}"

    def _load_from_disk(self) -> None:
        with self._lock:
            if not self._path.exists():
                self._store = {}
                return
            try:
                raw = json.loads(self._path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._store = {str(k): list(v) for k, v in raw.items() if isinstance(v, list)}
            except (OSError, json.JSONDecodeError):
                self._store = {}

    def _save_to_disk(self) -> None:
        with self._lock:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self._path.with_suffix(f"{self._path.suffix}.tmp")
            tmp_path.write_text(json.dumps(self._store, indent=2), encoding="utf-8")
            tmp_path.replace(self._path)

    def _append_records(
        self,
        app_name: str,
        user_id: str,
        records: list[dict[str, Any]],
    ) -> None:
        if not records:
            return
        key = self._scope_key(app_name, user_id)
        with self._lock:
            bucket = self._store.setdefault(key, [])
            existing_texts = {r.get("text", "").strip().lower() for r in bucket}
            for rec in records:
                norm_text = rec["text"].strip().lower()
                if not norm_text or norm_text in existing_texts:
                    continue
                bucket.append(rec)
                existing_texts.add(norm_text)
            if len(bucket) > self._max_entries:
                self._store[key] = bucket[-self._max_entries :]
            self._save_to_disk()

    async def add_session_to_memory(self, session: Session) -> None:
        """Archive informative turns and user profile snapshots from a session."""
        records: list[dict[str, Any]] = []
        now_iso = datetime.now(UTC).isoformat()

        # Persist user profile summary if present in session state
        profile = session.state.get("user:profile")
        if isinstance(profile, dict) and profile:
            profile_summary = (
                f"User dietary profile: household_size={profile.get('household_size', 2)}, "
                f"weekly_budget_usd={profile.get('weekly_budget_usd', 60)}, "
                f"dietary_preferences={profile.get('dietary_preferences', [])}, "
                f"allergies={profile.get('allergies', [])}, "
                f"disliked_ingredients={profile.get('disliked_ingredients', [])}."
            )
            records.append(
                {
                    "id": str(uuid.uuid4()),
                    "author": "user_profile",
                    "timestamp": now_iso,
                    "text": profile_summary,
                    "custom_metadata": {
                        "session_id": session.id,
                        "kind": "dietary_profile",
                    },
                }
            )

        for event in session.events:
            text = _extract_text(event.content)
            if not text or len(text) < 8:
                continue
            records.append(
                {
                    "id": str(uuid.uuid4()),
                    "author": event.author or "unknown",
                    "timestamp": now_iso,
                    "text": text[:600],
                    "custom_metadata": {"session_id": session.id, "kind": "event"},
                }
            )

        self._append_records(session.app_name, session.user_id, records)

    async def add_events_to_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        events: Sequence[Event],
        session_id: str | None = None,
        custom_metadata: Mapping[str, object] | None = None,
    ) -> None:
        """Persist a specific batch of ADK events to long-term memory."""
        now_iso = datetime.now(UTC).isoformat()
        base_meta = dict(custom_metadata or {})
        if session_id:
            base_meta["session_id"] = session_id

        records: list[dict[str, Any]] = []
        for event in events:
            text = _extract_text(event.content)
            if not text:
                continue
            records.append(
                {
                    "id": str(uuid.uuid4()),
                    "author": event.author or "unknown",
                    "timestamp": now_iso,
                    "text": text[:600],
                    "custom_metadata": dict(base_meta),
                }
            )
        self._append_records(app_name, user_id, records)

    async def add_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        memories: Sequence[MemoryEntry],
        custom_metadata: Mapping[str, object] | None = None,
    ) -> None:
        """Persist explicit ADK `MemoryEntry` items directly."""
        now_iso = datetime.now(UTC).isoformat()
        records: list[dict[str, Any]] = []
        for entry in memories:
            text = _extract_text(entry.content)
            if not text:
                continue
            merged_meta = {**dict(custom_metadata or {}), **dict(entry.custom_metadata or {})}
            records.append(
                {
                    "id": entry.id or str(uuid.uuid4()),
                    "author": entry.author or "user",
                    "timestamp": entry.timestamp or now_iso,
                    "text": text[:600],
                    "custom_metadata": merged_meta,
                }
            )
        self._append_records(app_name, user_id, records)

    async def search_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        query: str,
    ) -> SearchMemoryResponse:
        """Search persisted memories using token overlap, profile boost, and recency."""
        key = self._scope_key(app_name, user_id)
        with self._lock:
            bucket = list(self._store.get(key, []))

        if not bucket:
            return SearchMemoryResponse(memories=[])

        query_tokens = _tokenize(query)
        scored: list[tuple[float, dict[str, Any]]] = []
        total = max(1, len(bucket))

        for idx, rec in enumerate(bucket):
            text = str(rec.get("text", ""))
            doc_tokens = _tokenize(text)
            overlap = len(query_tokens & doc_tokens) if query_tokens else 1
            if query_tokens and overlap == 0:
                continue
            recency_boost = (idx + 1) / total * 0.25
            profile_boost = 0.5 if rec.get("author") == "user_profile" else 0.0
            score = (overlap / max(1, len(query_tokens))) + recency_boost + profile_boost
            scored.append((score, rec))

        scored.sort(key=lambda pair: -pair[0])
        results = [
            MemoryEntry(
                id=str(rec.get("id", "")),
                author=str(rec.get("author", "memory")),
                timestamp=str(rec.get("timestamp", "")),
                content=types.Content(
                    role="user" if rec.get("author") == "user" else "model",
                    parts=[types.Part.from_text(text=str(rec.get("text", "")))],
                ),
                custom_metadata=dict(rec.get("custom_metadata", {})),
            )
            for _, rec in scored[:10]
        ]
        return SearchMemoryResponse(memories=results)

    async def delete_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        memory_id: str | None = None,
    ) -> None:
        """Delete a single memory by ID or clear all memories for an app/user scope."""
        key = self._scope_key(app_name, user_id)
        with self._lock:
            if memory_id is None:
                self._store.pop(key, None)
            elif key in self._store:
                self._store[key] = [rec for rec in self._store[key] if rec.get("id") != memory_id]
            self._save_to_disk()
