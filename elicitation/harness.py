"""Episode harness: load instance, chat loop, validate, score."""

from __future__ import annotations

import importlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from elicitation.cpsat_tool import solve_cpsat
from elicitation.eliciting_agent import BaseElicitingAgent, EpisodeEnv
from elicitation.instance_loader import DEFAULT_DATA_ROOT, load_instance
from elicitation.llm import LLMClient
from elicitation.schema import (
    EpisodeResult,
    EpisodeTrace,
    FaultType,
    Instance,
    Persona,
    Score,
    Submission,
)
from elicitation.user_simulator import UserSimulator


def verify_ground_truth(instance: Instance) -> None:
    result = solve_cpsat(instance.ground_truth.model)
    if result.status not in {"optimal", "feasible"} or result.objective is None:
        raise RuntimeError(
            f"ground truth model for {instance.meta.id} failed: {result.status} {result.message}"
        )
    err = abs(result.objective - instance.ground_truth.expected_objective)
    if err > instance.ground_truth.tolerance:
        raise RuntimeError(
            f"ground truth objective mismatch for {instance.meta.id}: "
            f"got {result.objective}, expected {instance.ground_truth.expected_objective}"
        )


def score_submission(
    instance: Instance,
    submission: Submission | None,
    turns: int,
    *,
    submission_count: int = 0,
) -> Score:
    expected = instance.ground_truth.expected_objective
    if submission is None:
        return Score(
            success=False,
            turns=turns,
            expected_objective=expected,
            submitted_objective=None,
            objective_error=None,
            assignment_match=None,
            submission_count=submission_count,
            message="no submission",
        )

    err = abs(submission.objective - expected)
    success = err <= instance.ground_truth.tolerance
    assignment_match: bool | None = None
    if instance.ground_truth.expected_assignment is not None:
        if submission.assignment is None:
            assignment_match = False
            success = False
        else:
            assignment_match = all(
                submission.assignment.get(k) == v
                for k, v in instance.ground_truth.expected_assignment.items()
            )
            if not assignment_match:
                success = False

    return Score(
        success=success,
        turns=turns,
        expected_objective=expected,
        submitted_objective=submission.objective,
        objective_error=err,
        assignment_match=assignment_match,
        submission_count=submission_count,
        message=None if success else "objective or assignment mismatch",
    )


def compute_elicit_coverage(transcript: list[dict[str, Any]], slots: list[str]) -> float:
    """Simple checklist: fraction of required slot tokens appearing in dialogue."""
    if not slots:
        return 1.0
    blob = " ".join(
        str(turn.get("content", "")) for turn in transcript if turn.get("role") != "system"
    ).lower()
    hits = 0
    for slot in slots:
        tokens = [t for t in re.split(r"[_\s]+", slot.lower()) if t]
        if tokens and all(tok in blob for tok in tokens):
            hits += 1
    return hits / len(slots)


def load_eliciting_agent_class(path: str) -> type[BaseElicitingAgent]:
    """Load 'module.sub:ClassName' eliciting agent class."""
    if ":" not in path:
        raise ValueError("eliciting agent must be module.path:ClassName")
    module_name, class_name = path.split(":", 1)
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name)
    if not issubclass(cls, BaseElicitingAgent):
        raise TypeError(f"{path} is not a BaseElicitingAgent subclass")
    return cls


def run_episode(
    *,
    instance_id: str,
    fault: FaultType | str,
    persona: Persona | str,
    eliciting_agent_path: str = "eliciting_agents.reference_agent:ReferenceAgent",
    max_turns: int = 10,
    data_root: Path | None = None,
    llm: LLMClient | None = None,
) -> EpisodeResult:
    fault_t = FaultType(fault)
    persona_t = Persona(persona)
    instance = load_instance(instance_id, data_root=data_root or DEFAULT_DATA_ROOT)
    verify_ground_truth(instance)

    base_client = llm or LLMClient()
    trace = EpisodeTrace(llm_model=base_client.model)
    # Share one trace across both agents; label each LLM call by role.
    if base_client.trace is None:
        base_client.trace = trace
    else:
        trace = base_client.trace
        if not trace.llm_model:
            trace.llm_model = base_client.model

    user_llm = base_client.with_agent("user_simulator")
    elicitor_llm = base_client.with_agent("eliciting_agent")
    user_simulator = UserSimulator(instance, fault_t, persona_t, llm=user_llm)
    eliciting_cls = load_eliciting_agent_class(eliciting_agent_path)
    eliciting_agent = eliciting_cls(llm=elicitor_llm, trace=trace)

    transcript: list[dict[str, Any]] = []
    opening = user_simulator.opening_message()
    transcript.append({"role": "user_simulator", "content": opening})

    turns = 0

    def send(msg: str) -> str:
        nonlocal turns
        turns += 1
        transcript.append({"role": "eliciting_agent", "content": msg})
        reply = user_simulator.respond(msg)
        transcript.append({"role": "user_simulator", "content": reply})
        return reply

    env = EpisodeEnv(
        instance_id=instance.meta.id,
        brief=instance.brief,
        data=instance.public_data(),
        opening_message=opening,
        send_to_user_simulator=send,
        max_turns=max_turns,
    )
    submissions = eliciting_agent.run_episode(env)
    latest = submissions[-1] if submissions else None
    score = score_submission(
        instance, latest, turns, submission_count=len(submissions)
    )
    coverage = compute_elicit_coverage(
        transcript, instance.ground_truth.required_slots
    )
    score = score.model_copy(update={"elicit_coverage": coverage})

    for i, submission in enumerate(submissions, start=1):
        transcript.append(
            {
                "role": "submission_entry",
                "index": i,
                "content": submission.model_dump(mode="json"),
            }
        )

    return EpisodeResult(
        instance_id=instance.meta.id,
        fault=fault_t,
        persona=persona_t,
        eliciting_agent=eliciting_agent_path,
        score=score,
        transcript=transcript,
        submissions=submissions,
        trace=trace,
    )


def result_to_json(result: EpisodeResult) -> str:
    return json.dumps(result.model_dump(mode="json"), indent=2)


DEFAULT_TRANSCRIPT_DIR = Path(__file__).resolve().parent.parent / "data" / "transcripts"


def write_episode_transcript(
    result: EpisodeResult,
    transcript_dir: Path | None = None,
) -> Path:
    """Write full EpisodeResult JSON (includes transcript) under transcript_dir."""
    out_dir = transcript_dir or DEFAULT_TRANSCRIPT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    fault = result.fault.value if hasattr(result.fault, "value") else str(result.fault)
    persona = (
        result.persona.value if hasattr(result.persona, "value") else str(result.persona)
    )
    path = out_dir / f"{result.instance_id}_{fault}_{persona}_{stamp}.json"
    path.write_text(result_to_json(result) + "\n", encoding="utf-8")
    return path
