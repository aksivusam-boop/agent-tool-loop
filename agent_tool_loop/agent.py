"""The agent loop: ask the model, run any tool calls, repeat until a final answer.

The loop is model-agnostic. A :class:`Model` just has to inspect the running
transcript and return the next :class:`Step` — either a final text answer or one
or more tool calls. ``ScriptedModel`` makes the whole loop testable offline;
``AnthropicModel`` (separate module) plugs in the real API.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from .tools import ToolError, ToolRegistry


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass(frozen=True)
class Step:
    """One model turn: a final answer, tool calls, or both kinds of content."""

    text: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()

    @property
    def is_final(self) -> bool:
        return not self.tool_calls


class Model(Protocol):
    def next_step(self, system: str, transcript: list[dict], tools: list[dict]) -> Step:
        ...


@dataclass
class AgentResult:
    answer: str
    steps: int
    transcript: list[dict] = field(default_factory=list)
    tool_invocations: list[tuple[str, str]] = field(default_factory=list)


class Agent:
    """Runs a model + tools to completion for a single task."""

    def __init__(
        self,
        model: Model,
        registry: ToolRegistry,
        system: str = "You are a helpful agent. Use tools when they help.",
        max_steps: int = 8,
    ) -> None:
        self.model = model
        self.registry = registry
        self.system = system
        self.max_steps = max_steps

    def run(self, task: str) -> AgentResult:
        transcript: list[dict] = [{"role": "user", "content": task}]
        invocations: list[tuple[str, str]] = []

        for step_no in range(1, self.max_steps + 1):
            step = self.model.next_step(self.system, transcript, self.registry.specs())

            if step.is_final:
                transcript.append({"role": "assistant", "content": step.text or ""})
                return AgentResult(
                    answer=step.text or "",
                    steps=step_no,
                    transcript=transcript,
                    tool_invocations=invocations,
                )

            # Record the assistant's decision to call tools, then run them.
            transcript.append(
                {
                    "role": "assistant",
                    "content": step.text or "",
                    "tool_calls": [
                        {"id": c.id, "name": c.name, "arguments": c.arguments}
                        for c in step.tool_calls
                    ],
                }
            )
            for call in step.tool_calls:
                try:
                    result = self.registry.invoke(call.name, call.arguments)
                except ToolError as exc:
                    result = f"ERROR: {exc}"
                invocations.append((call.name, result))
                transcript.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "name": call.name,
                        "content": result,
                    }
                )

        raise RuntimeError(f"agent did not finish within {self.max_steps} steps")


class ScriptedModel:
    """A deterministic model that replays a fixed list of steps.

    Indispensable for testing the loop: you can assert that tool results are fed
    back correctly without any network calls or API keys.
    """

    def __init__(self, steps: list[Step]) -> None:
        self._steps = list(steps)
        self._i = 0

    def next_step(self, system: str, transcript: list[dict], tools: list[dict]) -> Step:
        if self._i >= len(self._steps):
            raise AssertionError("ScriptedModel ran out of steps")
        step = self._steps[self._i]
        self._i += 1
        return step
