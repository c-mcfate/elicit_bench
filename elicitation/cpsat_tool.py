"""OR-Tools CP-SAT tool: structured JSON model → solution."""

from __future__ import annotations

import time
from typing import Any

from ortools.sat.python import cp_model
from pydantic import ValidationError

from elicitation.schema import (
    AllDifferentConstraint,
    LinearConstraint,
    SolveRequest,
    SolveResult,
)

SOLVE_CPSAT_TOOL_NAME = "solve_cpsat"

SOLVE_CPSAT_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": SOLVE_CPSAT_TOOL_NAME,
        "description": (
            "Solve an integer optimization problem with OR-Tools CP-SAT. "
            "Provide variables with integer domains, linear and all_different "
            "constraints, and a linear objective."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "variables": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "domain": {
                                "type": "array",
                                "items": {"type": "integer"},
                                "minItems": 2,
                                "maxItems": 2,
                            },
                        },
                        "required": ["name", "domain"],
                    },
                },
                "constraints": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "type": {
                                "type": "string",
                                "enum": ["linear", "all_different"],
                            },
                            "terms": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "var": {"type": "string"},
                                        "coeff": {"type": "number"},
                                    },
                                    "required": ["var"],
                                },
                            },
                            "op": {"type": "string", "enum": ["<=", ">=", "=="]},
                            "rhs": {"type": "number"},
                            "vars": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                        },
                        "required": ["type"],
                    },
                },
                "objective": {
                    "type": "object",
                    "properties": {
                        "sense": {
                            "type": "string",
                            "enum": ["minimize", "maximize"],
                        },
                        "terms": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "var": {"type": "string"},
                                    "coeff": {"type": "number"},
                                },
                                "required": ["var"],
                            },
                        },
                    },
                    "required": ["sense", "terms"],
                },
                "time_limit_s": {"type": "number"},
            },
            "required": ["variables", "objective"],
        },
    },
}


def _scale_coeff(coeff: float) -> int:
    """Convert float coeffs to ints; reject non-integral values after scaling."""
    scaled = coeff * 1000
    if abs(scaled - round(scaled)) > 1e-6:
        raise ValueError(
            f"coefficient {coeff} is not representable as a milli-integer; "
            "use integer or 3-decimal values"
        )
    return int(round(scaled))


def solve_cpsat(request: SolveRequest | dict[str, Any]) -> SolveResult:
    """Solve a CP-SAT model. Never raises for model/runtime issues; returns SolveResult."""
    started = time.perf_counter()
    try:
        if isinstance(request, dict):
            model_req = SolveRequest.model_validate(request)
        else:
            model_req = request
    except (ValidationError, ValueError) as exc:
        return SolveResult(
            status="model_invalid",
            message=str(exc),
            wall_time_s=time.perf_counter() - started,
        )

    try:
        model = cp_model.CpModel()
        vars_map: dict[str, cp_model.IntVar] = {}
        for spec in model_req.variables:
            lo, hi = spec.domain
            if lo > hi:
                return SolveResult(
                    status="model_invalid",
                    message=f"invalid domain for {spec.name}: [{lo}, {hi}]",
                    wall_time_s=time.perf_counter() - started,
                )
            vars_map[spec.name] = model.new_int_var(lo, hi, spec.name)

        for constraint in model_req.constraints:
            if isinstance(constraint, LinearConstraint) or (
                isinstance(constraint, dict) and constraint.get("type") == "linear"
            ):
                c = (
                    constraint
                    if isinstance(constraint, LinearConstraint)
                    else LinearConstraint.model_validate(constraint)
                )
                expr = sum(
                    _scale_coeff(t.coeff) * vars_map[t.var] for t in c.terms
                )
                rhs = _scale_coeff(c.rhs)
                if c.op == "<=":
                    model.add(expr <= rhs)
                elif c.op == ">=":
                    model.add(expr >= rhs)
                else:
                    model.add(expr == rhs)
            else:
                c = (
                    constraint
                    if isinstance(constraint, AllDifferentConstraint)
                    else AllDifferentConstraint.model_validate(constraint)
                )
                model.add_all_different([vars_map[name] for name in c.vars])

        obj_expr = sum(
            _scale_coeff(t.coeff) * vars_map[t.var] for t in model_req.objective.terms
        )
        if model_req.objective.sense == "minimize":
            model.minimize(obj_expr)
        else:
            model.maximize(obj_expr)

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = model_req.time_limit_s
        status = solver.solve(model)
        wall = time.perf_counter() - started

        if status == cp_model.OPTIMAL:
            label = "optimal"
        elif status == cp_model.FEASIBLE:
            label = "feasible"
        elif status == cp_model.INFEASIBLE:
            return SolveResult(
                status="infeasible",
                message="no feasible solution",
                wall_time_s=wall,
            )
        elif status == cp_model.MODEL_INVALID:
            return SolveResult(
                status="model_invalid",
                message="CP-SAT rejected the model",
                wall_time_s=wall,
            )
        else:
            return SolveResult(
                status="unknown",
                message=f"solver status={solver.status_name(status)}",
                wall_time_s=wall,
            )

        values = {name: int(solver.value(var)) for name, var in vars_map.items()}
        # Objective was scaled by 1000
        objective = solver.objective_value / 1000.0
        return SolveResult(
            status=label,
            objective=objective,
            values=values,
            wall_time_s=wall,
        )
    except Exception as exc:  # noqa: BLE001 — tool boundary returns structured errors
        return SolveResult(
            status="error",
            message=str(exc),
            wall_time_s=time.perf_counter() - started,
        )


def solve_cpsat_tool(arguments: dict[str, Any]) -> dict[str, Any]:
    """Tool entrypoint returning a JSON-serializable dict."""
    return solve_cpsat(arguments).model_dump()
