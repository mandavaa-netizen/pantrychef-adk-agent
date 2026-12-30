"""CLI entrypoint for PantryChef ADK Agent (`pantrychef`).

Commands:
    pantrychef demo       Run a zero-key offline multi-agent demo with trace summary.
    pantrychef chat       Send a single prompt (supports Gemini or --synthetic mode).
    pantrychef serve-api  Launch the FastAPI REST & OpenAPI server.
    pantrychef serve-a2a  Launch the A2A Protocol server.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid

import uvicorn

from pantrychef_agent.app_factory import build_runtime
from pantrychef_agent.config import PantryChefSettings


async def _run_demo(budget: float) -> int:
    settings = PantryChefSettings.from_env().model_copy(
        update={"model_name": "synthetic", "session_backend": "memory", "otel_exporter": "jsonl"}
    )
    runtime = build_runtime(settings=settings)
    user_id = "demo_chef"

    print("=== PantryChef ADK Multi-Agent Synthetic Demo (Zero API Key) ===\n")

    # Session 1: Save dietary profile & trigger multi-iteration meal plan optimization
    sess_1 = f"demo_sess_1_{uuid.uuid4().hex[:6]}"
    turn_1 = await runtime.chat(
        user_id=user_id,
        session_id=sess_1,
        message=f"My weekly grocery budget is ${budget:.0f} and I am allergic to peanuts.",
    )
    print(f"[Turn 1 — Profile Saved]\n{turn_1['response']}\n")

    turn_2 = await runtime.chat(
        user_id=user_id,
        session_id=sess_1,
        message="Generate a 2-day meal plan and optimized grocery list using my expiring pantry items.",
    )
    print(f"[Turn 2 — Multi-Agent Pipeline Result]\n{turn_2['response']}\n")
    print(f"Agents visited        : {' -> '.join(turn_2['agents_visited'])}")
    print(f"Refinement iterations : {turn_2['refinement_iterations']}")
    print(f"Deterministic approval: {turn_2['plan_approved']}")
    print(f"Tools called          : {', '.join(turn_2['tools_called'])}")
    print(f"Saved artifacts       : {turn_2['saved_artifacts']}\n")

    # Session 2: Cross-session long-term memory recall
    sess_2 = f"demo_sess_2_{uuid.uuid4().hex[:6]}"
    turn_3 = await runtime.chat(
        user_id=user_id,
        session_id=sess_2,
        message="What do you remember about my allergies and budget from my previous session?",
    )
    print(f"[Session 2 — Cross-Session Memory Recall]\n{turn_3['response']}\n")
    print("Runtime Metrics Snapshot:")
    print(json.dumps(turn_3["metrics"], indent=2))
    print(f"\nOTel JSONL trace file : {settings.trace_file}")
    return 0


async def _run_chat(prompt: str, synthetic: bool, user_id: str, session_id: str) -> int:
    settings = PantryChefSettings.from_env()
    if synthetic:
        settings = settings.model_copy(update={"model_name": "synthetic"})
    runtime = build_runtime(settings=settings)
    result = await runtime.chat(user_id=user_id, session_id=session_id, message=prompt)
    print(result["response"])
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pantrychef",
        description="PantryChef ADK Multi-Agent Concierge CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run zero-key end-to-end synthetic multi-agent demo.")
    demo_p.add_argument("--budget", type=float, default=25.0, help="Synthetic budget cap in USD.")

    chat_p = sub.add_parser("chat", help="Send a prompt to PantryChef.")
    chat_p.add_argument("prompt", help="User message to send.")
    chat_p.add_argument("--synthetic", action="store_true", help="Use offline SyntheticDemoLlm.")
    chat_p.add_argument("--user-id", default="demo_chef")
    chat_p.add_argument("--session-id", default="cli_session")

    api_p = sub.add_parser("serve-api", help="Start FastAPI REST + OpenAPI server.")
    api_p.add_argument("--host", default="0.0.0.0")
    api_p.add_argument("--port", type=int, default=8080)

    a2a_p = sub.add_parser("serve-a2a", help="Start A2A Protocol server.")
    a2a_p.add_argument("--host", default="0.0.0.0")
    a2a_p.add_argument("--port", type=int, default=8081)

    args = parser.parse_args(argv)
    if args.command == "demo":
        return asyncio.run(_run_demo(args.budget))
    if args.command == "chat":
        return asyncio.run(_run_chat(args.prompt, args.synthetic, args.user_id, args.session_id))
    if args.command == "serve-api":
        uvicorn.run("pantrychef_agent.api_server:api_app", host=args.host, port=args.port)
        return 0
    if args.command == "serve-a2a":
        uvicorn.run("pantrychef_agent.a2a_server:a2a_app", host=args.host, port=args.port)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
