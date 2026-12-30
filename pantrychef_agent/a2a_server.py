"""A2A (Agent-to-Agent) Protocol Starlette application for PantryChef.

Exposes the ADK multi-agent system using `google.adk.a2a.utils.agent_to_a2a.to_a2a`,
publishing an A2A v1.0 AgentCard at `/.well-known/agent-card.json` and JSON-RPC
endpoint so remote agents can discover and invoke PantryChef cleanly.

Run locally:
    PANTRYCHEF_MODEL=synthetic uvicorn pantrychef_agent.a2a_server:a2a_app --port 8081
"""

from __future__ import annotations

from urllib.parse import urlparse

from google.adk.a2a.utils.agent_to_a2a import to_a2a
from google.adk.agents import BaseAgent
from starlette.applications import Starlette

from pantrychef_agent.app_factory import PantryChefRuntime, build_runtime
from pantrychef_agent.config import PantryChefSettings, get_settings


def create_a2a_app(
    *,
    settings: PantryChefSettings | None = None,
    runtime: PantryChefRuntime | None = None,
) -> Starlette:
    """Create an A2A-compliant Starlette application wrapping PantryChef's ADK Runner."""
    cfg = settings or get_settings()
    rt = runtime or build_runtime(settings=cfg)

    parsed = urlparse(cfg.public_url)
    host = parsed.hostname or "localhost"
    port = parsed.port or cfg.a2a_port
    protocol = parsed.scheme or "http"

    root = rt.app.root_agent
    if not isinstance(root, BaseAgent):
        raise TypeError("Expected ADK App.root_agent to be a BaseAgent instance.")

    return to_a2a(
        root,
        host=host,
        port=port,
        protocol=protocol,
        runner=rt.runner,
    )


a2a_app = create_a2a_app()
