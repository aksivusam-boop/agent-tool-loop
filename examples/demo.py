"""End-to-end demo with no API key: a scripted model drives the real tools.

Run:  python examples/demo.py
"""
from agent_tool_loop import Agent, ScriptedModel, Step, ToolCall, default_registry

# The model "decides" to call the calculator, then answers using the result.
script = [
    Step(
        text="Let me compute that.",
        tool_calls=(ToolCall(id="c1", name="calculator", arguments={"expression": "2 + 2 * 10"}),),
    ),
    Step(text="The answer is 22."),
]

agent = Agent(ScriptedModel(script), default_registry())
result = agent.run("What is 2 + 2 * 10?")

print("answer:", result.answer)
print("steps:", result.steps)
print("tools used:", result.tool_invocations)
