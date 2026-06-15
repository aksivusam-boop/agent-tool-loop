"""Tool definitions and a registry the agent can call.

Each tool carries a JSON-schema describing its input, which is exactly what the
Anthropic Messages API expects under ``tools=[...]``. Tools return strings so
their output can be fed straight back to the model as a tool result.
"""
from __future__ import annotations

import ast
import operator
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

ToolFunc = Callable[[dict], str]


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict  # JSON schema for the input object
    func: ToolFunc

    def spec(self) -> dict:
        """Anthropic-style tool definition."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.parameters,
        }


class ToolError(Exception):
    """Raised when a tool is missing or fails; surfaced back to the model."""


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool: {tool.name}")
        self._tools[tool.name] = tool

    def specs(self) -> list[dict]:
        return [t.spec() for t in self._tools.values()]

    def names(self) -> list[str]:
        return list(self._tools)

    def invoke(self, name: str, arguments: dict) -> str:
        tool = self._tools.get(name)
        if tool is None:
            raise ToolError(f"no such tool: {name}")
        try:
            return tool.func(arguments)
        except ToolError:
            raise
        except Exception as exc:  # turn tool bugs into model-visible feedback
            raise ToolError(f"{name} failed: {exc}") from exc


# --- example tools -------------------------------------------------------

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.FloorDiv: operator.floordiv,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _safe_eval(node: ast.AST) -> float:
    """Evaluate an arithmetic AST without ``eval`` (no names, calls or attrs)."""
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        return _BIN_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_safe_eval(node.operand))
    raise ToolError("unsupported expression")


def _calculator(args: dict) -> str:
    expr = str(args.get("expression", ""))
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ToolError(f"could not parse: {expr!r}") from exc
    return str(_safe_eval(tree))


def _current_time(args: dict) -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _word_count(args: dict) -> str:
    return str(len(str(args.get("text", "")).split()))


def default_registry() -> ToolRegistry:
    """A registry pre-loaded with a few safe, useful tools."""
    reg = ToolRegistry()
    reg.register(
        Tool(
            name="calculator",
            description="Evaluate a basic arithmetic expression (+, -, *, /, **, %).",
            parameters={
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "e.g. '2 + 2 * 10'"}
                },
                "required": ["expression"],
            },
            func=_calculator,
        )
    )
    reg.register(
        Tool(
            name="current_time",
            description="Return the current UTC time in ISO-8601 format.",
            parameters={"type": "object", "properties": {}},
            func=_current_time,
        )
    )
    reg.register(
        Tool(
            name="word_count",
            description="Count the words in a piece of text.",
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
            func=_word_count,
        )
    )
    return reg
