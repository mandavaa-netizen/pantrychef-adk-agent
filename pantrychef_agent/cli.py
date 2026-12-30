"""CLI entrypoint for PantryChef ADK Agent (`pantrychef`).

Commands:
    pantrychef demo       Run zero-key offline multi-agent demo (Model Routing + HITL stop).
    pantrychef chat       Send a single prompt (supports Gemini or --synthetic mode).
    pantrychef serve-api  Launch the FastAPI REST & OpenAPI server (with /v1/confirm).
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


async def _run_demo(budget: float, decision: str) -> int:
    settings = PantryChefSettings.from_env().model_copy(
        update={"model_name": "synthetic", "session_backend": "memory", "otel_exporter": "jsonl"}
    )
    runtime = build_runtime(settings=settings)
    user_id = "demo_chef"

    print("=== PantryChef ADK Multi-Agent Synthetic Demo (Zero API Key) ===\n")

    # Session 1: Save dietary profile
    sess_1 = f"demo_sess_1_{uuid.uuid4().hex[:6]}"
    turn_1 = await runtime.chat(
        user_id=user_id,
        session_id=sess_1,
        message=f"My weekly grocery budget is ${budget:.0f} and I am allergic to peanuts.",
    )
    print(f"[Turn 1 — Profile Saved]\n{turn_1['response']}\n")

    # Turn 2: Run full multi-agent pipeline (pauses at HITL checkout execution stop)
    turn_2 = await runtime.chat(
        user_id=user_id,
        session_id=sess_1,
        message="Generate a 2-day meal plan and optimized grocery list using my expiring pantry items.",
    )
    print(f"[Turn 2 — Pipeline Paused at HITL Stop]\n{turn_2['response']}\n")
    print(f"Agents visited             : {' -> '.join(turn_2['agents_visited'])}")
    print(f"Refinement iterations      : {turn_2['refinement_iterations']}")
    print(f"Deterministic plan approval: {turn_2['plan_approved']}")
    print(f"Awaiting HITL confirmation : {turn_2['awaiting_human_confirmation']}")
    if turn_2["pending_confirmation"]:
        conf = turn_2["pending_confirmation"]
        print(f"HITL confirmation payload  : {json.dumps(conf['payload'], indent=2)}\n")

        approved = decision == "approve"
        if decision == "prompt" and sys.stdin.isatty():
            answer = input("Approve synthetic grocery order? [y/N]: ").strip().lower()
            approved = answer in {"y", "yes"}
        elif decision == "prompt":
            approved = True

        resumed = await runtime.resume_confirmation(
            user_id=user_id,
            session_id=sess_1,
            invocation_id=conf["invocation_id"],
            confirmation_call_id=conf["confirmation_call_id"],
            confirmed=approved,
            payload={
                "reviewer": "demo_chef",
                "note" if approved else "reason": (
                    "Approved in CLI demo" if approved else "Declined in CLI demo"
                ),
            },
        )
        print(f"[Turn 2 Resumed — HITL Decision: {'APPROVED' if approved else 'REJECTED'}]")
        print(f"{resumed['response']}\n")

    # Session 2: Cross-session long-term memory recall (demonstrates fast-tier downgrade!)
    sess_2 = f"demo_sess_2_{uuid.uuid4().hex[:6]}"
    turn_3 = await runtime.chat(
        user_id=user_id,
        session_id=sess_2,
        message="What do you remember about my allergies and budget from my previous session?",
    )
    print(f"[Session 2 — Cross-Session Memory Recall]\n{turn_3['response']}\n")
    print("Strategic Model Routing & Runtime Metrics Snapshot:")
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
    if result["awaiting_human_confirmation"] and result["pending_confirmation"]:
        conf = result["pending_confirmation"]
        print(
            f"\n[HITL STOP] invocation_id={conf['invocation_id']} call_id={conf['confirmation_call_id']}"
        )
        if sys.stdin.isatty():
            answer = input("Approve action? [y/N]: ").strip().lower()
            resumed = await runtime.resume_confirmation(
                user_id=user_id,
                session_id=session_id,
                invocation_id=conf["invocation_id"],
                confirmation_call_id=conf["confirmation_call_id"],
                confirmed=answer in {"y", "yes"},
                payload={"reviewer": user_id},
            )
            print(f"\n{resumed['response']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pantrychef",
        description="PantryChef ADK Multi-Agent Concierge CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run zero-key end-to-end synthetic multi-agent demo.")
    demo_p.add_argument("--budget", type=float, default=25.0, help="Synthetic budget cap in USD.")
    demo_p.add_argument(
        "--decision",
        choices=["approve", "reject", "prompt"],
        default="approve",
        help="HITL confirmation decision for demo checkout stop.",
    )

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
        return asyncio.run(_run_demo(args.budget, args.decision))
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
