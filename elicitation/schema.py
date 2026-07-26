"""Pydantic schemas for instances, CP-SAT models, and scoring."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class FaultType(str, Enum):
    INTENTION = "intention"
    PREMISE = "premise"
    PARAMETER = "parameter"
    EXPRESSION = "expression"


class Persona(str, Enum):
    RATIONAL = "rational"
    AVOIDANT = "avoidant"


class LinearTerm(BaseModel):
    var: str
    coeff: float = 1.0


class VariableSpec(BaseModel):
    name: str
    domain: list[int] = Field(
        ...,
        min_length=2,
        max_length=2,
        description="Inclusive [lo, hi] integer domain",
    )


class LinearConstraint(BaseModel):
    type: Literal["linear"] = "linear"
    terms: list[LinearTerm]
    op: Literal["<=", ">=", "=="]
    rhs: float


class AllDifferentConstraint(BaseModel):
    type: Literal["all_different"] = "all_different"
    vars: list[str]


Constraint = LinearConstraint | AllDifferentConstraint


class ObjectiveSpec(BaseModel):
    sense: Literal["minimize", "maximize"]
    terms: list[LinearTerm]


class SolveRequest(BaseModel):
    """Structured CP-SAT model accepted by the solve_cpsat tool."""

    variables: list[VariableSpec]
    constraints: list[LinearConstraint | AllDifferentConstraint] = Field(
        default_factory=list
    )
    objective: ObjectiveSpec
    time_limit_s: float = 10.0

    @model_validator(mode="after")
    def _unique_var_names(self) -> SolveRequest:
        names = [v.name for v in self.variables]
        if len(names) != len(set(names)):
            raise ValueError("variable names must be unique")
        known = set(names)
        for term in self.objective.terms:
            if term.var not in known:
                raise ValueError(f"objective references unknown variable {term.var!r}")
        for c in self.constraints:
            if isinstance(c, LinearConstraint):
                for term in c.terms:
                    if term.var not in known:
                        raise ValueError(
                            f"constraint references unknown variable {term.var!r}"
                        )
            else:
                for name in c.vars:
                    if name not in known:
                        raise ValueError(
                            f"all_different references unknown variable {name!r}"
                        )
        return self


class SolveResult(BaseModel):
    status: Literal["optimal", "feasible", "infeasible", "model_invalid", "error", "unknown"]
    objective: float | None = None
    values: dict[str, int] = Field(default_factory=dict)
    wall_time_s: float | None = None
    message: str | None = None


class GroundTruth(BaseModel):
    requirements_nl: str
    required_slots: list[str] = Field(default_factory=list)
    model: SolveRequest
    expected_objective: float
    expected_assignment: dict[str, int] | None = None
    tolerance: float = 1e-6


class FaultSpec(BaseModel):
    fault_type: FaultType
    opening_message: str
    withholding_rules: str
    false_content: str | None = None


class InstanceMeta(BaseModel):
    id: str
    family: Literal["knapsack", "assignment", "scheduling"]
    default_persona: Persona = Persona.RATIONAL
    default_fault: FaultType = FaultType.PARAMETER


class Instance(BaseModel):
    meta: InstanceMeta
    brief: str
    data: dict[str, Any]
    ground_truth: GroundTruth
    faults: dict[FaultType, FaultSpec]

    def public_data(self) -> dict[str, Any]:
        """Data visible to the eliciting agent (catalog only when split)."""
        if _is_split_data(self.data):
            return dict(self.data["public"])
        return dict(self.data)

    def private_data(self) -> dict[str, Any]:
        """Stakeholder-only fields that must be elicited (empty if unsplit)."""
        if _is_split_data(self.data):
            return dict(self.data["private"])
        return {}

    def stakeholder_data(self) -> dict[str, Any]:
        """Full facts available to the user simulator."""
        if _is_split_data(self.data):
            return {**self.data["public"], **self.data["private"]}
        return dict(self.data)


def _is_split_data(data: dict[str, Any]) -> bool:
    return (
        isinstance(data.get("public"), dict)
        and isinstance(data.get("private"), dict)
        and set(data.keys()) <= {"public", "private"}
    )


class Submission(BaseModel):
    objective: float
    assignment: dict[str, int] | None = None
    notes: str | None = None


class Score(BaseModel):
    success: bool
    turns: int
    expected_objective: float
    submitted_objective: float | None
    objective_error: float | None
    assignment_match: bool | None
    elicit_coverage: float | None = None
    submission_count: int = 0
    message: str | None = None


class LLMCallEvent(BaseModel):
    """One chat-completion request to the LLM provider."""

    agent: str
    model: str
    has_tools: bool = False
    finish_reason: str | None = None
    tool_call_names: list[str] = Field(default_factory=list)


class ToolCallEvent(BaseModel):
    """One eliciting-agent tool invocation (e.g. solve_cpsat)."""

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] | str | None = None


class EpisodeTrace(BaseModel):
    llm_model: str
    llm_calls: list[LLMCallEvent] = Field(default_factory=list)
    tool_calls: list[ToolCallEvent] = Field(default_factory=list)


class EpisodeResult(BaseModel):
    instance_id: str
    fault: FaultType
    persona: Persona
    eliciting_agent: str
    score: Score
    transcript: list[dict[str, Any]] = Field(default_factory=list)
    submissions: list[Submission] = Field(default_factory=list)
    trace: EpisodeTrace | None = None
