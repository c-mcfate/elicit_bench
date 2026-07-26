# OR Elicitation Prototype

Minimal multi-agent benchmark where an **eliciting agent** recovers an operations-research formulation from a **user simulator** (DRIFT-style cooperative breakdowns), solves it with OR-Tools CP-SAT via a tool call, and is scored against hidden expectations.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Set an OpenAI-compatible API key for live episodes:

```bash
export OPENAI_API_KEY=...
# optional:
export ELICITATION_MODEL=gpt-4o-mini
# export OPENAI_BASE_URL=https://...
```

## Verify seed instances (no LLM)

```bash
python scripts/run_prototype.py --list-instances
python scripts/run_prototype.py --instance knapsack_01 --verify-only
python scripts/run_prototype.py --instance assignment_01 --verify-only
python scripts/run_prototype.py --instance scheduling_01 --verify-only
pytest -q
```

## Run an episode

```bash
python scripts/run_prototype.py \
  --instance knapsack_01 \
  --fault parameter \
  --persona avoidant \
  --eliciting-agent eliciting_agents.reference_agent:ReferenceAgent
```

Prints a JSON `EpisodeResult` with `score.success`, `score.turns`, the chat transcript, and a `trace` block. Also writes the same JSON under `data/transcripts/` (override with `--transcript-dir`, skip with `--no-transcript`):

- `trace.llm_model` — model id used for the episode
- `trace.llm_calls` — each provider chat call (`agent`: `user_simulator` | `eliciting_agent`, finish reason, tool names)
- `trace.tool_calls` — eliciting-agent tool invocations; for `solve_cpsat`, `arguments` is the CP-SAT model sent and `result` is the solver response
- `submissions` — every `submit_solution` entry in order; **the last entry is scored**
- Within the turn limit the eliciting agent may solve, submit, present to the user simulator, get feedback, and revise/submit again

## Roles

| Role | Who | Behavior |
|------|-----|----------|
| User simulator | Framework (`elicitation.user_simulator`) | Holds true OR requirements + private data; prompted with DRIFT faults and a GDMS persona |
| Eliciting agent | Your Python class | Sees public catalog only; must elicit private rules, then `solve_cpsat` / `submit_solution` |
| Public data | `data.json` → `public` | Item/job catalog visible to the eliciting agent |
| Private data | `data.json` → `private` | Capacity, required items, dependencies, etc. — user simulator only |
| Expectations | `ground_truth.json` | Hidden; used only for scoring |

## Writing an eliciting agent

Subclass `BaseElicitingAgent` and optionally register extra tools:

```python
from elicitation.eliciting_agent import BaseElicitingAgent, Tool
from elicitation.llm import LLMClient

class MyAgent(BaseElicitingAgent):
    system_prompt = "Your elicitation strategy..."

    def __init__(self, llm: LLMClient | None = None) -> None:
        super().__init__(llm=llm)
        self.register_tool(
            Tool(
                name="my_helper",
                schema={
                    "type": "function",
                    "function": {
                        "name": "my_helper",
                        "description": "Optional helper",
                        "parameters": {"type": "object", "properties": {}},
                    },
                },
                handler=lambda args: {"ok": True},
            )
        )
```

Run with:

```bash
python scripts/run_prototype.py --eliciting-agent my_package.my_agent:MyAgent
```

Built-in tools on every eliciting agent:

- `solve_cpsat` — structured CP-SAT JSON → status / objective / values
- `submit_solution` — final objective (and optional assignment) for scoring

## Instance layout

```
data/instances/<id>/
  meta.json
  brief.md
  data.json          # {"public": {...}, "private": {...}}
  ground_truth.json
  faults/{intention,premise,parameter,expression}.json
```

Seed problems: `knapsack_01`, `assignment_01`, `scheduling_01`.

## CP-SAT tool schema (summary)

```json
{
  "variables": [{"name": "x", "domain": [0, 1]}],
  "constraints": [
    {"type": "linear", "terms": [{"var": "x", "coeff": 1}], "op": "<=", "rhs": 1},
    {"type": "all_different", "vars": ["a", "b"]}
  ],
  "objective": {"sense": "maximize", "terms": [{"var": "x", "coeff": 1}]}
}
```
