"""Offline tests for episode tracing of tools and LLM model labels."""

from __future__ import annotations

from elicitation.eliciting_agent import BaseElicitingAgent
from elicitation.schema import EpisodeTrace


def test_tool_call_trace_records_solve_model() -> None:
    trace = EpisodeTrace(llm_model="test-model")
    agent = BaseElicitingAgent(trace=trace)

    class _Fn:
        name = "solve_cpsat"
        arguments = (
            '{"variables":[{"name":"x","domain":[0,1]}],'
            '"objective":{"sense":"maximize","terms":[{"var":"x","coeff":1}]}}'
        )

    class _Call:
        id = "call_1"
        function = _Fn()

    class _Msg:
        content = None
        tool_calls = [_Call()]

    agent._execute_tool_calls(_Msg())
    assert len(trace.tool_calls) == 1
    event = trace.tool_calls[0]
    assert event.name == "solve_cpsat"
    assert event.arguments["variables"][0]["name"] == "x"
    assert isinstance(event.result, dict)
    assert event.result["status"] in {"optimal", "feasible", "model_invalid", "error"}
