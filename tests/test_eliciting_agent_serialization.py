"""Ensure provider extras on tool calls are preserved (Gemini thought signatures)."""

from __future__ import annotations

from types import SimpleNamespace

from openai.types.chat.chat_completion_message_tool_call import (
    ChatCompletionMessageFunctionToolCall,
)

from elicitation.eliciting_agent import BaseElicitingAgent


def test_serialize_assistant_message_keeps_extra_content() -> None:
    tc = ChatCompletionMessageFunctionToolCall.model_validate(
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "solve_cpsat", "arguments": "{}"},
            "extra_content": {
                "google": {"thought_signature": "sig-abc"},
            },
        }
    )
    message = SimpleNamespace(
        content=None,
        tool_calls=[tc],
        extra_content=None,
        refusal=None,
    )
    payload = BaseElicitingAgent._serialize_assistant_message(message)
    assert payload["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == (
        "sig-abc"
    )
