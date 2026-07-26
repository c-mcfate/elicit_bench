"""Offline harness scoring tests (no LLM)."""

from __future__ import annotations

from pathlib import Path

from elicitation.cpsat_tool import solve_cpsat
from elicitation.harness import score_submission, verify_ground_truth
from elicitation.instance_loader import load_instance
from elicitation.schema import Submission

DATA_ROOT = Path(__file__).resolve().parent.parent / "data" / "instances"


def test_verify_all_seeds() -> None:
    for instance_id in ("knapsack_01", "assignment_01", "scheduling_01"):
        instance = load_instance(instance_id, data_root=DATA_ROOT)
        verify_ground_truth(instance)


def test_score_success_from_solver() -> None:
    instance = load_instance("knapsack_01", data_root=DATA_ROOT)
    result = solve_cpsat(instance.ground_truth.model)
    submission = Submission(objective=result.objective or 0, assignment=result.values)
    score = score_submission(instance, submission, turns=3, submission_count=2)
    assert score.success is True
    assert score.turns == 3
    assert score.submission_count == 2


def test_score_failure_wrong_objective() -> None:
    instance = load_instance("assignment_01", data_root=DATA_ROOT)
    score = score_submission(instance, Submission(objective=999), turns=1)
    assert score.success is False
    assert score.submission_count == 0
