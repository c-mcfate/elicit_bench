"""Unit tests for solve_cpsat against seed ground-truth models."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from elicitation.cpsat_tool import solve_cpsat
from elicitation.instance_loader import list_instances, load_instance
from elicitation.schema import SolveRequest

DATA_ROOT = Path(__file__).resolve().parent.parent / "data" / "instances"


@pytest.mark.parametrize("instance_id", ["knapsack_01", "assignment_01", "scheduling_01"])
def test_ground_truth_models_match_expected_objective(instance_id: str) -> None:
    instance = load_instance(instance_id, data_root=DATA_ROOT)
    result = solve_cpsat(instance.ground_truth.model)
    assert result.status in {"optimal", "feasible"}, result.message
    assert result.objective is not None
    assert abs(result.objective - instance.ground_truth.expected_objective) <= (
        instance.ground_truth.tolerance
    )


def test_knapsack_assignment_when_provided() -> None:
    instance = load_instance("knapsack_01", data_root=DATA_ROOT)
    result = solve_cpsat(instance.ground_truth.model)
    assert instance.ground_truth.expected_assignment is not None
    for name, value in instance.ground_truth.expected_assignment.items():
        assert result.values[name] == value


def test_invalid_model_returns_structured_error() -> None:
    result = solve_cpsat(
        {
            "variables": [{"name": "x", "domain": [0, 1]}],
            "constraints": [
                {
                    "type": "linear",
                    "terms": [{"var": "missing", "coeff": 1}],
                    "op": "<=",
                    "rhs": 1,
                }
            ],
            "objective": {"sense": "maximize", "terms": [{"var": "x", "coeff": 1}]},
        }
    )
    assert result.status == "model_invalid"
    assert result.message


def test_list_instances_finds_seeds() -> None:
    ids = list_instances(DATA_ROOT)
    assert set(ids) >= {"knapsack_01", "assignment_01", "scheduling_01"}


def test_solve_request_roundtrip_from_disk() -> None:
    raw = json.loads((DATA_ROOT / "assignment_01" / "ground_truth.json").read_text())
    req = SolveRequest.model_validate(raw["model"])
    result = solve_cpsat(req)
    assert result.status == "optimal"
    assert result.objective == 11
