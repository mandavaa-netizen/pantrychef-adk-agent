"""Pytest gate wrapping PantryChef's 7-scenario trajectory, routing, and HITL eval suite."""

from __future__ import annotations

import pytest

from eval.run_eval import run_all_evaluations


@pytest.mark.eval
@pytest.mark.asyncio
async def test_trajectory_and_policy_eval_suite_passes_100_percent() -> None:
    scorecard = await run_all_evaluations(model="synthetic")
    assert scorecard["all_passed"] is True, f"Eval failures: {scorecard['results']}"
    assert scorecard["pass_rate"] == 1.0
    assert scorecard["total_cases"] >= 7
