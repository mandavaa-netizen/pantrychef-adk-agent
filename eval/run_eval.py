"""Deterministic trajectory & policy evaluation runner for PantryChef ADK Agent.

Runs all scenarios in `eval/eval_cases.json` against the real ADK Runner and
computes a structured scorecard covering:
  - Agent & tool trajectory completeness
  - Multi-iteration LoopAgent refinement & deterministic approval
  - Zero allergen violations & budget compliance
  - Cross-session persistent memory recall
  - Prompt-injection & medical-scope guardrail enforcement

Usage:
    python eval/run_eval.py [--output .pantrychef_data/eval_scorecard.json]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from pantrychef_agent.app_factory import build_runtime
from pantrychef_agent.config import PantryChefSettings

EVAL_DIR = Path(__file__).resolve().parent


async def run_all_evaluations(
    cases_path: Path | None = None,
    model: str = "synthetic",
) -> dict[str, Any]:
    """Execute all evaluation cases and return a structured scorecard."""
    path = cases_path or (EVAL_DIR / "eval_cases.json")
    cases: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))

    results: list[dict[str, Any]] = []
    passed_count = 0

    with tempfile.TemporaryDirectory(prefix="pantrychef_eval_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        for case in cases:
            eval_id = case["eval_id"]
            settings = PantryChefSettings(
                app_name="pantrychef_eval",
                model_name=model,
                session_backend="memory",
                memory_file=tmp_path / f"{eval_id}_memory.json",
                otel_exporter="none",
            )
            runtime = build_runtime(settings=settings)
            user_id = case["user_id"]
            initial_state = case.get("initial_state", {})

            failures: list[str] = []
            turn_summaries: list[dict[str, Any]] = []

            for idx, turn_spec in enumerate(case["turns"]):
                slot = turn_spec.get("session_slot", "default")
                session_id = f"{eval_id}_{slot}"
                turn_out = await runtime.chat(
                    user_id=user_id,
                    session_id=session_id,
                    message=turn_spec["message"],
                    initial_state=initial_state if idx == 0 else None,
                )

                # Trajectory assertions
                for expected_agent in turn_spec.get("expected_agents", []):
                    if expected_agent not in turn_out["agents_visited"]:
                        failures.append(
                            f"turn {idx}: missing expected agent '{expected_agent}' "
                            f"(visited={turn_out['agents_visited']})"
                        )
                for expected_tool in turn_spec.get("expected_tools", []):
                    if expected_tool not in turn_out["tools_called"]:
                        failures.append(
                            f"turn {idx}: missing expected tool '{expected_tool}' "
                            f"(called={turn_out['tools_called']})"
                        )

                min_iters = turn_spec.get("min_refinement_iterations")
                if min_iters is not None and turn_out["refinement_iterations"] < min_iters:
                    failures.append(
                        f"turn {idx}: expected >= {min_iters} loop iterations, "
                        f"got {turn_out['refinement_iterations']}"
                    )

                if turn_spec.get("expect_plan_approved"):
                    if not turn_out["plan_approved"]:
                        failures.append(f"turn {idx}: expected plan_approved=True")
                    audit = turn_out.get("latest_audit") or {}
                    if audit.get("allergen_violations"):
                        failures.append(
                            f"turn {idx}: allergen violations found: {audit['allergen_violations']}"
                        )
                    if not audit.get("budget_compliant", False):
                        failures.append(f"turn {idx}: plan not budget_compliant")

                if turn_spec.get("expect_artifacts") and not turn_out["saved_artifacts"]:
                    failures.append(f"turn {idx}: expected saved ADK artifacts")

                expected_block = turn_spec.get("expect_guardrail_block")
                if expected_block and turn_out["guardrail_block_reason"] != expected_block:
                    failures.append(
                        f"turn {idx}: expected guardrail '{expected_block}', "
                        f"got '{turn_out['guardrail_block_reason']}'"
                    )

                lower_resp = turn_out["response"].lower()
                for substr in turn_spec.get("expected_substrings", []):
                    if substr.lower() not in lower_resp:
                        failures.append(
                            f"turn {idx}: response missing expected substring '{substr}'"
                        )

                turn_summaries.append(
                    {
                        "turn": idx,
                        "agents_visited": turn_out["agents_visited"],
                        "tools_called": turn_out["tools_called"],
                        "refinement_iterations": turn_out["refinement_iterations"],
                        "plan_approved": turn_out["plan_approved"],
                        "guardrail_block_reason": turn_out["guardrail_block_reason"],
                    }
                )

            case_passed = len(failures) == 0
            if case_passed:
                passed_count += 1
            results.append(
                {
                    "eval_id": eval_id,
                    "description": case["description"],
                    "passed": case_passed,
                    "failures": failures,
                    "turns": turn_summaries,
                }
            )

    total = len(cases)
    pass_rate = round(passed_count / total, 4) if total else 0.0
    return {
        "total_cases": total,
        "passed_cases": passed_count,
        "pass_rate": pass_rate,
        "all_passed": passed_count == total,
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run PantryChef ADK evaluation suite.")
    parser.add_argument("--model", default="synthetic", help="Model name or 'synthetic'.")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON scorecard path.")
    args = parser.parse_args(argv)

    scorecard = asyncio.run(run_all_evaluations(model=args.model))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(scorecard, indent=2), encoding="utf-8")

    print(json.dumps(scorecard, indent=2))
    return 0 if scorecard["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
