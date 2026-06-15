"""A :class:`Model` backed by the Anthropic Messages API tool-use loop.

Kept separate (and lazily importing the SDK) so the package and its tests run
with no third-party dependencies. Translate our neutral transcript into Messages
API content blocks and back.
"""
from __future__ import annotations

from .agent import Step, ToolCall


class AnthropicModel:
    def __init__(self, model: str = "claude-opus-4-8", max_tokens: int = 1024) -> None:
        self.model = model
        self.max_tokens = max_tokens

    def next_step(self, system: str, transcript: list[dict], tools: list[dict]) -> Step:
        import anthropic  # lazy import; only needed for live runs

        client = anthropic.Anthropic()
        resp = client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            tools=tools,
            messages=_to_blocks(transcript),
        )

        text_parts: list[str] = []
        calls: list[ToolCall] = []
        for block in resp.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                calls.append(ToolCall(id=block.id, name=block.name, arguments=block.input))

        return Step(text="".join(text_parts) or None, tool_calls=tuple(calls))


def _to_blocks(transcript: list[dict]) -> list[dict]:
    """Convert the neutral transcript into Messages API content blocks."""
    out: list[dict] = []
    for turn in transcript:
        role = turn["role"]
        if role == "user":
            out.append({"role": "user", "content": turn["content"]})
        elif role == "assistant":
            content: list[dict] = []
            if turn.get("content"):
                content.append({"type": "text", "text": turn["content"]})
            for call in turn.get("tool_calls", []):
                content.append(
                    {
                        "type": "tool_use",
                        "id": call["id"],
                        "name": call["name"],
                        "input": call["arguments"],
                    }
                )
            out.append({"role": "assistant", "content": content})
        elif role == "tool":
            out.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": turn["tool_call_id"],
                            "content": turn["content"],
                        }
                    ],
                }
            )
    return out
