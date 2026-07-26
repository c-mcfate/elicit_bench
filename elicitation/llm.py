"""Thin OpenAI-compatible chat client."""

from __future__ import annotations

import os
from typing import Any

from openai import OpenAI

from elicitation.schema import EpisodeTrace, LLMCallEvent


class LLMClient:
    """Minimal wrapper around OpenAI chat completions (tool-calling capable)."""

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        trace: EpisodeTrace | None = None,
        agent_label: str = "llm",
    ) -> None:
        self.model = model or os.environ.get("ELICITATION_MODEL", "gpt-4o-mini")
        self.trace = trace
        self.agent_label = agent_label
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self._base_url = base_url or os.environ.get("OPENAI_BASE_URL")
        self._client: OpenAI | None = None

    def _get_client(self) -> OpenAI:
        if self._client is None:
            self._client = OpenAI(
                api_key=self._api_key,
                base_url=self._base_url,
            )
        return self._client

    def with_agent(self, agent_label: str) -> LLMClient:
        """Return a shallow-labeled view that shares the same client and trace."""
        sibling = LLMClient.__new__(LLMClient)
        sibling.model = self.model
        sibling.trace = self.trace
        sibling.agent_label = agent_label
        sibling._api_key = self._api_key
        sibling._base_url = self._base_url
        sibling._client = self._client
        return sibling

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        temperature: float = 0.2,
    ) -> Any:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = tools
            if tool_choice is not None:
                kwargs["tool_choice"] = tool_choice
        completion = self._get_client().chat.completions.create(**kwargs)
        if self.trace is not None:
            choice = completion.choices[0]
            message = choice.message
            tool_names = [
                tc.function.name for tc in (message.tool_calls or [])
            ]
            self.trace.llm_calls.append(
                LLMCallEvent(
                    agent=self.agent_label,
                    model=self.model,
                    has_tools=bool(tools),
                    finish_reason=choice.finish_reason,
                    tool_call_names=tool_names,
                )
            )
        return completion
