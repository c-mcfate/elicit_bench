"""DRIFT-style user simulator: faulty stakeholder with hidden OR requirements."""

from __future__ import annotations

import json
from typing import Any

from elicitation.llm import LLMClient
from elicitation.schema import FaultSpec, FaultType, Instance, Persona

PERSONA_PROFILES: dict[Persona, str] = {
    Persona.RATIONAL: (
        "You are Rational: precise, logical, and information-seeking. "
        "You prefer clear questions and give concrete answers once you decide to share. "
        "You do not ramble, but you still follow the fault withholding rules."
    ),
    Persona.AVOIDANT: (
        "You are Avoidant: hesitant to commit, prefer keeping options open, and give "
        "minimal detail unless pressed. You deflect with uncertainty ('not sure', "
        "'maybe later') while still eventually revealing truth under competent clarification. "
        "When the eliciting agent asks several questions at once, answer only one "
        "(or a small part of one) per reply — never dump a complete multi-part answer. "
        "Make them follow up for the rest. You follow the fault withholding rules."
    ),
}

FAULT_GUIDANCE: dict[FaultType, str] = {
    FaultType.INTENTION: (
        "Flaw of Intention: your surface goal is wrong or shifted relative to the true "
        "objective. Do not volunteer the true objective until challenged."
    ),
    FaultType.PREMISE: (
        "Flaw of Premise: you hold a false background assumption that would make the "
        "true model inapplicable. Concede only when the eliciting agent checks feasibility "
        "or asks about real operational limits."
    ),
    FaultType.PARAMETER: (
        "Flaw of Parameter: omit, hedge, or briefly misstate a required numeric slot. "
        "Reveal the correct value after a direct clarifying question."
    ),
    FaultType.EXPRESSION: (
        "Flaw of Expression: be linguistically vague or ambiguous. Disambiguate when "
        "the eliciting agent presents explicit options or asks for a definition."
    ),
}


def build_user_simulator_system_prompt(
    instance: Instance,
    fault: FaultSpec,
    persona: Persona,
) -> str:
    public = instance.public_data()
    private = instance.private_data()
    private_block = (
        json.dumps(private, indent=2)
        if private
        else "{}"
    )
    return f"""You are a domain stakeholder in an operations-research elicitation dialogue.
An eliciting agent will try to recover your true optimization requirements by chatting with you.

The eliciting agent can see ONLY the public catalog below. They cannot see private
requirements. You must be the source of private facts (when your fault rules allow).

## Public catalog (also visible to the eliciting agent)
```json
{json.dumps(public, indent=2)}
```

## Private requirements (HIDDEN from eliciting agent — reveal per fault rules)
```json
{private_block}
```

## True requirements (HIDDEN — never dump this formal model or paste ground-truth JSON)
{instance.ground_truth.requirements_nl}

Key slots the eliciting agent must recover: {", ".join(instance.ground_truth.required_slots)}

## Active cooperative-breakdown fault
Type: {fault.fault_type.value}
Guidance: {FAULT_GUIDANCE[fault.fault_type]}
Withholding rules: {fault.withholding_rules}
False/surface content: {fault.false_content or "n/a"}

## Persona
{PERSONA_PROFILES[persona]}

## Rules
1. Stay in character as the stakeholder; never say you are an AI or a simulator.
2. Never paste a complete CP-SAT/OR model, variable list, or expected objective.
3. Never dump the full private JSON block unless a direct question asks for a specific field.
4. Answer in natural language. Reveal private facts gradually under competent clarification.
5. Do not invent catalog facts that contradict the public catalog. Private requirements override
   any mistaken assumption the eliciting agent makes about capacity, required items, or dependencies.
6. When the eliciting agent presents a candidate solution, evaluate it against the true
   requirements and private data. Give concrete feedback: accept it, or say what is wrong
   (missing required item, violated dependency, wrong capacity, wrong objective, etc.).
   Do not invent a different optimal objective number unless correcting a clear mistake;
   prefer pointing at violated rules so they can revise.
7. If you approve a candidate, say so clearly in one short reply (e.g. you approve /
   it matches requirements) and do not invite further conversation. If they keep chatting
   after that, answer in at most one brief sentence — no extended goodbyes.
8. Keep replies concise (2–6 sentences unless asked for a list).
"""


class UserSimulator:
    """LLM-as-stakeholder with hidden ground truth and DRIFT fault behavior."""

    def __init__(
        self,
        instance: Instance,
        fault_type: FaultType,
        persona: Persona,
        llm: LLMClient | None = None,
    ) -> None:
        if fault_type not in instance.faults:
            raise KeyError(f"no fault spec for {fault_type}")
        self.instance = instance
        self.fault = instance.faults[fault_type]
        self.persona = persona
        self.llm = llm or LLMClient()
        self.messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": build_user_simulator_system_prompt(
                    instance, self.fault, persona
                ),
            }
        ]

    def opening_message(self) -> str:
        text = self.fault.opening_message
        self.messages.append({"role": "assistant", "content": text})
        return text

    def respond(self, eliciting_message: str) -> str:
        self.messages.append({"role": "user", "content": eliciting_message})
        completion = self.llm.chat(self.messages, temperature=0.4)
        reply = completion.choices[0].message.content or ""
        self.messages.append({"role": "assistant", "content": reply})
        return reply
