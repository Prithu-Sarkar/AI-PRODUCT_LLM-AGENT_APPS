"""
03 - Plugin System for LLM Agents
Demonstrates a plugin architecture where tools/capabilities are
registered as plugins and injected into the agent at runtime.
Supports: OpenAI (paid) | Groq (open source)
"""

import os
import json
import inspect
from typing import Callable, Any
from openai import OpenAI
from groq import Groq


# ── Plugin Registry ───────────────────────────────────────────────────────────
class PluginRegistry:
    """Central registry that holds all agent plugins (tools)."""

    def __init__(self):
        self._plugins: dict[str, dict] = {}

    def register(self, func: Callable = None, *, name: str = None, description: str = None):
        """Decorator to register a function as a plugin."""
        def decorator(f):
            plugin_name = name or f.__name__
            plugin_desc = description or inspect.getdoc(f) or ""
            # Build OpenAI-compatible tool schema
            params = {}
            hints = f.__annotations__
            for param, annotation in hints.items():
                if param == "return":
                    continue
                params[param] = {
                    "type": "string" if annotation == str else "number",
                    "description": f"Parameter: {param}",
                }
            self._plugins[plugin_name] = {
                "function": f,
                "schema": {
                    "type": "function",
                    "function": {
                        "name": plugin_name,
                        "description": plugin_desc,
                        "parameters": {
                            "type": "object",
                            "properties": params,
                            "required": list(params.keys()),
                        },
                    },
                },
            }
            return f
        return decorator(func) if func else decorator

    def get_schemas(self) -> list[dict]:
        return [p["schema"] for p in self._plugins.values()]

    def call(self, name: str, args: dict) -> Any:
        if name not in self._plugins:
            raise ValueError(f"Plugin '{name}' not found.")
        return self._plugins[name]["function"](**args)


# ── Built-in Plugins ──────────────────────────────────────────────────────────
registry = PluginRegistry()


@registry.register(description="Return today's date and time in UTC.")
def get_current_time() -> str:
    """Return today's date and time in UTC."""
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


@registry.register(description="Add two numbers together.")
def add_numbers(a: float, b: float) -> str:
    """Add two numbers together."""
    return str(a + b)


@registry.register(description="Convert text to uppercase.")
def to_uppercase(text: str) -> str:
    """Convert text to uppercase."""
    return text.upper()


@registry.register(description="Reverse a string.")
def reverse_string(text: str) -> str:
    """Reverse a string."""
    return text[::-1]


# ── Plugin-Powered Agent ──────────────────────────────────────────────────────
class PluginAgent:
    def __init__(self, provider: str = "openai"):
        if provider == "openai":
            self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
            self.model = "gpt-4o"
        else:
            self.client = Groq(api_key=os.environ["GROQ_API_KEY"])
            self.model = "llama-3.3-70b-versatile"
        self.registry = registry

    def run(self, user_message: str) -> str:
        messages = [
            {"role": "system", "content": "You are a helpful assistant with access to plugins."},
            {"role": "user", "content": user_message},
        ]
        tools = self.registry.get_schemas()

        while True:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools,
                tool_choice="auto",
            )
            msg = response.choices[0].message

            # No more tool calls → return final answer
            if not msg.tool_calls:
                return msg.content

            # Execute each tool call
            messages.append(msg)
            for tc in msg.tool_calls:
                fn_name = tc.function.name
                fn_args = json.loads(tc.function.arguments)
                result = self.registry.call(fn_name, fn_args)
                print(f"  🔌 Plugin called: {fn_name}({fn_args}) → {result}")
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": str(result),
                })


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="openai", choices=["openai", "groq"])
    args = parser.parse_args()

    agent = PluginAgent(provider=args.provider)
    print(f"🔌 Plugin Agent  |  provider={args.provider}\n")

    queries = [
        "What time is it right now?",
        "What is 42 plus 58?",
        "Reverse the string 'Hello World' and convert to uppercase.",
    ]
    for q in queries:
        print(f"User : {q}")
        print(f"Agent: {agent.run(q)}\n")
