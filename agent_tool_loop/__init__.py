"""agent-tool-loop: a minimal, model-agnostic tool-use agent.

Demonstrates the canonical agentic loop — model proposes tool calls, the runtime
executes them, results are fed back — with a fully offline ``ScriptedModel`` for
tests and an ``AnthropicModel`` for live use.
"""
from .agent import Agent, AgentResult, Model, ScriptedModel, Step, ToolCall
from .tools import Tool, ToolError, ToolRegistry, default_registry

__all__ = [
    "Agent",
    "AgentResult",
    "Model",
    "ScriptedModel",
    "Step",
    "ToolCall",
    "Tool",
    "ToolError",
    "ToolRegistry",
    "default_registry",
]
__version__ = "0.1.0"
