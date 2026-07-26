"""Eliciting agent base class with OpenAI-style tool calling."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from elicitation.cpsat_tool import (
    SOLVE_CPSAT_TOOL_NAME,
    SOLVE_CPSAT_TOOL_SCHEMA,
    solve_cpsat_tool,
)
from elicitation.llm import LLMClient
from elicitation.schema import EpisodeTrace, Submission, ToolCallEvent

SUBMIT_SOLUTION_TOOL_NAME = "submit_solution"

_APPROVAL_RE = re.compile(
    r"\b("
    r"approve(?:d|s)?|approval|"
    r"looks?\s+good|looks?\s+(?:correct|right|perfect)|"
    r"accept(?:ed|able)?|"
    r"finaliz(?:e|ed)|ready\s+to\s+approve|"
    r"matches?\s+(?:our|the|your)\s+requirements|"
    r"that'?s\s+(?:correct|right|perfect)|"
    r"sounds?\s+good|we'?re\s+good|good\s+to\s+go|all\s+set|"
    r"confirmed|consider\s+this\s+(?:done|finalized)"
    r")\b",
    re.IGNORECASE,
)
_REJECTION_RE = re.compile(
    r"\b("
    r"incorrect|wrong|missing|should\s+(?:not|n'?t)|"
    r"don'?t\s+(?:think|accept)|reject(?:ed)?|revise|fix|change|"
    r"problem|issue|too\s+(?:high|low)|violat\w*|"
    r"cannot|can'?t\s+accept|not\s+(?:right|correct|good|acceptable)"
    r")\b",
    re.IGNORECASE,
)


def stakeholder_approved(reply: str) -> bool:
    """Heuristic: stakeholder accepted a presented candidate (vs asked for changes)."""
    text = (reply or "").strip()
    if not text:
        return False
    has_approval = bool(_APPROVAL_RE.search(text))
    if not has_approval:
        return False
    # Clear correction language wins over polite approval phrasing.
    if _REJECTION_RE.search(text) and re.search(
        r"\b(wrong|missing|revise|incorrect|violat\w*|fix|reject)\b",
        text,
        re.IGNORECASE,
    ):
        return False
    return True


SUBMIT_SOLUTION_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": SUBMIT_SOLUTION_TOOL_NAME,
        "description": (
            "Record a candidate solution entry for this episode (you may submit "
            "multiple times). After calling this, present the solution to the "
            "stakeholder in chat and incorporate their feedback. The last entry "
            "is scored. Once the stakeholder approves a submitted solution, the "
            "episode ends — do not keep chatting."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "objective": {
                    "type": "number",
                    "description": "Optimal objective value from the solver",
                },
                "assignment": {
                    "type": "object",
                    "additionalProperties": {"type": "integer"},
                    "description": "Optional variable name → value map",
                },
                "notes": {"type": "string"},
            },
            "required": ["objective"],
        },
    },
}


ToolHandler = Callable[[dict[str, Any]], dict[str, Any] | str]


@dataclass
class Tool:
    name: str
    schema: dict[str, Any]
    handler: ToolHandler


@dataclass
class AgentTurn:
    assistant_message: str | None
    tool_results: list[dict[str, Any]] = field(default_factory=list)
    submission: Submission | None = None
    solved: bool = False


@dataclass
class EpisodeEnv:
    """Environment handle passed into eliciting-agent run_episode."""

    instance_id: str
    brief: str
    data: dict[str, Any]
    opening_message: str
    send_to_user_simulator: Callable[[str], str]
    max_turns: int = 10


class BaseElicitingAgent:
    """Tool-calling eliciting agent. Subclass and register extra tools as needed."""

    system_prompt = (
        "You are an operations-research elicitation agent. "
        "A stakeholder has an optimization problem but may communicate unclearly. "
        "You receive a public data catalog only — packing rules, capacities, required "
        "items, dependencies, horizons, and objectives are often NOT in that catalog "
        "and must be elicited from the stakeholder.\n"
        "Workflow within the turn budget:\n"
        "(1) Clarify objective and hidden constraints via chat.\n"
        "(2) Build a CP-SAT model and call solve_cpsat.\n"
        "(3) Call submit_solution to record a candidate entry.\n"
        "(4) Present that solution clearly to the stakeholder and ask for feedback.\n"
        "(5) If they reject or correct you, revise, solve again, and submit another entry.\n"
        "(6) If they approve a submitted solution, stop immediately — no wrap-up, "
        "thanks, or small talk.\n"
        "You may submit multiple entries; the last one is scored. "
        "Do not invent constraints; if a rule is missing from the catalog, ask."
    )

    def __init__(
        self,
        llm: LLMClient | None = None,
        tools: list[Tool] | None = None,
        trace: EpisodeTrace | None = None,
    ) -> None:
        self.llm = llm or LLMClient()
        self.trace = trace if trace is not None else getattr(self.llm, "trace", None)
        self._tools: dict[str, Tool] = {}
        self.register_tool(
            Tool(
                name=SOLVE_CPSAT_TOOL_NAME,
                schema=SOLVE_CPSAT_TOOL_SCHEMA,
                handler=solve_cpsat_tool,
            )
        )
        self.register_tool(
            Tool(
                name=SUBMIT_SOLUTION_TOOL_NAME,
                schema=SUBMIT_SOLUTION_TOOL_SCHEMA,
                handler=self._submit_handler,
            )
        )
        if tools:
            for tool in tools:
                self.register_tool(tool)
        self._pending_submission: Submission | None = None
        self._last_solve_result: dict[str, Any] | None = None
        self.submissions: list[Submission] = []
        self.messages: list[dict[str, Any]] = []

    def register_tool(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def _submit_handler(self, arguments: dict[str, Any]) -> dict[str, Any]:
        self._pending_submission = Submission.model_validate(arguments)
        return {"ok": True, "message": "submission recorded"}

    def _tool_schemas(self) -> list[dict[str, Any]]:
        return [t.schema for t in self._tools.values()]

    @staticmethod
    def _serialize_assistant_message(message: Any) -> dict[str, Any]:
        """Serialize an assistant message, preserving provider extras (e.g. Gemini thought signatures)."""
        payload: dict[str, Any] = {"role": "assistant"}
        if message.content:
            payload["content"] = message.content
        # Gemini (and some OpenAI-compat providers) attach non-spec fields on the
        # message itself; keep them when present.
        for key in ("extra_content", "refusal"):
            value = getattr(message, key, None)
            if value is not None:
                payload[key] = value
        if message.tool_calls:
            serialized_calls: list[dict[str, Any]] = []
            for tc in message.tool_calls:
                if hasattr(tc, "model_dump"):
                    call_dict = tc.model_dump(exclude_none=True)
                else:
                    call_dict = {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                serialized_calls.append(call_dict)
            payload["tool_calls"] = serialized_calls
        return payload

    def _execute_tool_calls(self, message: Any) -> AgentTurn:
        tool_results: list[dict[str, Any]] = []
        self._pending_submission = None
        solved = False
        for call in message.tool_calls or []:
            name = call.function.name
            args: dict[str, Any] = {}
            try:
                parsed = json.loads(call.function.arguments or "{}")
                if isinstance(parsed, dict):
                    args = parsed
                else:
                    args = {"_raw": parsed}
                    raise ValueError("tool arguments must be a JSON object")
                tool = self._tools.get(name)
                if tool is None:
                    payload: dict[str, Any] | str = {
                        "status": "error",
                        "message": f"unknown tool {name}",
                    }
                else:
                    payload = tool.handler(args)
            except json.JSONDecodeError as exc:
                payload = {
                    "status": "error",
                    "message": f"invalid JSON arguments: {exc}",
                }
            except ValueError as exc:
                payload = {"status": "error", "message": str(exc)}
            if not isinstance(payload, str):
                payload_str = json.dumps(payload)
                result_for_trace: dict[str, Any] | str | None = payload
            else:
                payload_str = payload
                result_for_trace = payload
            if name == SOLVE_CPSAT_TOOL_NAME and isinstance(payload, dict):
                solved = True
                self._last_solve_result = payload
            if self.trace is not None:
                self.trace.tool_calls.append(
                    ToolCallEvent(
                        name=name,
                        arguments=args,
                        result=result_for_trace,
                    )
                )
            tool_results.append(
                {
                    "tool_call_id": call.id,
                    "name": name,
                    "content": payload_str,
                }
            )
            self.messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": payload_str,
                }
            )
        return AgentTurn(
            assistant_message=message.content,
            tool_results=tool_results,
            submission=self._pending_submission,
            solved=solved,
        )

    def begin(self, env: EpisodeEnv) -> None:
        self.messages = [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": (
                    f"Instance: {env.instance_id}\n\n"
                    f"## Brief\n{env.brief}\n\n"
                    f"## Public catalog (incomplete — elicit missing rules)\n"
                    f"```json\n{json.dumps(env.data, indent=2)}\n```\n\n"
                    f"## Stakeholder opening message\n{env.opening_message}"
                ),
            },
        ]

    def step(self, *, max_tool_iters: int = 6) -> AgentTurn:
        """Run one model turn until a chat reply, or until solve/submit needs user feedback."""
        for _ in range(max_tool_iters):
            completion = self.llm.chat(
                self.messages,
                tools=self._tool_schemas(),
                temperature=0.2,
            )
            message = completion.choices[0].message
            assistant_payload = self._serialize_assistant_message(message)
            if message.tool_calls:
                self.messages.append(assistant_payload)
                turn = self._execute_tool_calls(message)
                # After recording a candidate entry, present it to the stakeholder.
                if turn.submission is not None:
                    if not (turn.assistant_message or "").strip():
                        turn.assistant_message = self._presentation_message(turn)
                    return turn
                # After solve_cpsat (or other tools), keep looping so the model can
                # submit_solution or produce a chat presentation.
                continue

            if "content" not in assistant_payload:
                assistant_payload["content"] = message.content or ""
            self.messages.append(assistant_payload)
            return AgentTurn(assistant_message=message.content or "")

        # Tool-iter budget exhausted — still surface the latest solve to the user.
        if self._last_solve_result is not None:
            return AgentTurn(
                assistant_message=self._presentation_message(
                    AgentTurn(assistant_message=None, solved=True)
                ),
                solved=True,
            )
        return AgentTurn(
            assistant_message=(
                "I need to confirm the objective and hard constraints before solving."
            )
        )

    def _presentation_message(self, turn: AgentTurn) -> str:
        if turn.submission is not None:
            payload = {
                "objective": turn.submission.objective,
                "assignment": turn.submission.assignment,
                "notes": turn.submission.notes,
            }
            return (
                "Here is a candidate solution based on what I've elicited so far. "
                "Please tell me if this matches your requirements or what I should fix:\n"
                f"```json\n{json.dumps(payload, indent=2)}\n```"
            )
        if self._last_solve_result is not None:
            return (
                "I solved a candidate model. Does this look right, or should I change "
                "constraints/objective?\n"
                f"```json\n{json.dumps(self._last_solve_result, indent=2)}\n```"
            )
        return (
            "I have a candidate approach — could you confirm the objective and hard "
            "constraints, then I'll revise."
        )

    def observe_stakeholder(self, reply: str) -> None:
        self.messages.append({"role": "user", "content": f"Stakeholder: {reply}"})

    def run_episode(self, env: EpisodeEnv) -> list[Submission]:
        """Run up to max_turns; stop early once a submitted solution is approved."""
        self.begin(env)
        self.submissions = []
        for _ in range(env.max_turns):
            turn = self.step()
            if turn.submission is not None:
                self.submissions.append(turn.submission)
            text = (turn.assistant_message or "").strip()
            if not text:
                text = (
                    "Could you clarify the objective and the hard constraints "
                    "for this problem?"
                )
            stakeholder_reply = env.send_to_user_simulator(text)
            self.observe_stakeholder(stakeholder_reply)
            # End after approval so the turn budget is not spent on goodbyes.
            if self.submissions and stakeholder_approved(stakeholder_reply):
                break
        return list(self.submissions)
