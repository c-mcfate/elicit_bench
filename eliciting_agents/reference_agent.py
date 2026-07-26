"""Reference eliciting agent using the base tool-calling loop."""

from __future__ import annotations

from elicitation.eliciting_agent import BaseElicitingAgent
from elicitation.llm import LLMClient
from elicitation.schema import EpisodeTrace


class ReferenceAgent(BaseElicitingAgent):
    """Generic elicitation policy: clarify objective/constraints, solve, submit."""

    system_prompt = (
        "You are a reference OR elicitation agent competing to recover a hidden "
        "optimization formulation from a stakeholder who may be unclear, wrong, or vague.\n\n"
        "Strategy:\n"
        "1. Treat the public catalog as incomplete. Ask what to optimize "
        "(maximize/minimize what?).\n"
        "2. Ask which constraints are hard and not listed in the catalog "
        "(capacity, required items, dependencies, horizon, one-to-one, no overlap, etc.).\n"
        "3. Confirm critical numeric parameters with the stakeholder when they hedge; "
        "do not assume catalog-only values are sufficient.\n"
        "4. Build a CP-SAT model as JSON and call solve_cpsat.\n"
        "5. Call submit_solution to record a candidate entry, then present that "
        "solution to the stakeholder and ask for feedback.\n"
        "6. If they reject or correct you, revise the model, solve again, and submit "
        "another entry. Multiple entries are allowed; the last one is scored.\n"
        "7. If they approve a submitted solution, stop immediately. Do not continue "
        "with thanks, wrap-up, or small talk — the episode ends on approval.\n\n"
        "Keep stakeholder questions short and concrete. Prefer confirming options "
        "(A vs B) when the stakeholder is vague."
    )

    def __init__(
        self,
        llm: LLMClient | None = None,
        trace: EpisodeTrace | None = None,
    ) -> None:
        super().__init__(llm=llm, trace=trace)
