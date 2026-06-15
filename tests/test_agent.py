import unittest

from agent_tool_loop import Agent, ScriptedModel, Step, ToolCall, default_registry
from agent_tool_loop.tools import ToolError, _safe_eval
import ast


class TestCalculator(unittest.TestCase):
    def test_order_of_operations(self):
        reg = default_registry()
        self.assertEqual(reg.invoke("calculator", {"expression": "2 + 2 * 10"}), "22")

    def test_rejects_names_and_calls(self):
        with self.assertRaises(ToolError):
            _safe_eval(ast.parse("__import__('os')", mode="eval"))
        with self.assertRaises(ToolError):
            _safe_eval(ast.parse("a + 1", mode="eval"))

    def test_unknown_tool_raises(self):
        with self.assertRaises(ToolError):
            default_registry().invoke("nope", {})


class TestAgentLoop(unittest.TestCase):
    def test_runs_tool_then_finishes(self):
        script = [
            Step(tool_calls=(ToolCall("c1", "calculator", {"expression": "21 * 2"}),)),
            Step(text="42"),
        ]
        agent = Agent(ScriptedModel(script), default_registry())
        result = agent.run("what is 21*2?")
        self.assertEqual(result.answer, "42")
        self.assertEqual(result.steps, 2)
        self.assertEqual(result.tool_invocations, [("calculator", "42")])
        # the tool result was appended to the transcript for the model to see
        self.assertTrue(any(t["role"] == "tool" for t in result.transcript))

    def test_tool_error_is_fed_back_not_raised(self):
        script = [
            Step(tool_calls=(ToolCall("c1", "calculator", {"expression": "1 +"}),)),
            Step(text="that expression was invalid"),
        ]
        agent = Agent(ScriptedModel(script), default_registry())
        result = agent.run("bad math")
        self.assertEqual(result.answer, "that expression was invalid")
        self.assertIn("ERROR", result.tool_invocations[0][1])

    def test_step_budget_enforced(self):
        # model never finishes -> loop must stop with RuntimeError
        looping = [Step(tool_calls=(ToolCall("c", "current_time", {}),))] * 10
        agent = Agent(ScriptedModel(looping), default_registry(), max_steps=3)
        with self.assertRaises(RuntimeError):
            agent.run("loop forever")


if __name__ == "__main__":
    unittest.main()
