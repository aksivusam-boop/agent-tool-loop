# agent-tool-loop

A compact, readable implementation of the **tool-use agent loop** that powers
modern LLM agents: the model proposes tool calls, the runtime executes them, the
results are fed back, and the loop repeats until the model produces a final
answer.

The design is deliberately **model-agnostic**. The loop only depends on a tiny
`Model` protocol, so you can drive it with a deterministic `ScriptedModel` in
tests or the live `AnthropicModel` in production.

## Highlights

- **Safe calculator tool** — arithmetic is evaluated through an AST walker, not
  `eval`, so names, calls and attribute access are rejected.
- **Tool errors become feedback**, not crashes — a failing tool returns an
  `ERROR: ...` string the model can react to.
- **Step budget** guards against infinite tool-calling loops.
- **Anthropic adapter** translates the neutral transcript to/from Messages API
  `tool_use` / `tool_result` content blocks.

## Run the offline demo

```bash
python -m examples.demo   # from the repo root
```

```
answer: The answer is 22.
steps: 2
tools used: [('calculator', '22')]
```

## Live usage

```python
from agent_tool_loop import Agent, default_registry
from agent_tool_loop.anthropic_model import AnthropicModel  # needs: pip install anthropic

agent = Agent(AnthropicModel(model="claude-opus-4-8"), default_registry())
print(agent.run("What is 17 * 23, and what time is it?").answer)
```

## Adding a tool

```python
from agent_tool_loop import Tool, default_registry

reg = default_registry()
reg.register(Tool(
    name="reverse",
    description="Reverse a string.",
    parameters={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
    func=lambda args: args["text"][::-1],
))
```

## Tests

```bash
python -m unittest discover -s tests -v
```

## License

MIT — see [LICENSE](LICENSE).
