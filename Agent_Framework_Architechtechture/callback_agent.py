"""
04 - Callbacks / Hooks for LLM Agents
Demonstrates lifecycle hooks: on_start, on_tool_call, on_response, on_error.
Supports: OpenAI (paid) | Groq (open source)
"""

import os
import json
import time
from typing import Callable, Optional
from dataclasses import dataclass, field
from openai import OpenAI
from groq import Groq


# ── Callback Events ───────────────────────────────────────────────────────────
@dataclass
class AgentEvent:
    event_type: str          # 'start' | 'tool_call' | 'response' | 'error'
    data: dict = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


CallbackFn = Callable[[AgentEvent], None]


# ── Built-in Callbacks ────────────────────────────────────────────────────────
def logging_callback(event: AgentEvent):
    """Logs every event to stdout."""
    print(f"[{event.event_type.upper():10s}] {event.data}")


def latency_callback(event: AgentEvent, _state={"start": 0.0}):
    """Measures and prints response latency."""
    if event.event_type == "start":
        _state["start"] = event.timestamp
    elif event.event_type == "response":
        elapsed = event.timestamp - _state["start"]
        print(f"  ⏱  Response latency: {elapsed:.2f}s")


def token_usage_callback(event: AgentEvent):
    """Prints token usage when available."""
    if event.event_type == "response" and "usage" in event.data:
        u = event.data["usage"]
        print(f"  📊 Tokens — prompt: {u.get('prompt_tokens')}, "
              f"completion: {u.get('completion_tokens')}, total: {u.get('total_tokens')}")


def guardrail_callback(event: AgentEvent):
    """Simple content guardrail – flags messages with banned words."""
    banned = ["bomb", "weapon", "illegal"]
    if event.event_type == "start":
        msg = event.data.get("message", "").lower()
        for word in banned:
            if word in msg:
                raise ValueError(f"🚫 Guardrail triggered: '{word}' detected in input.")


# ── Callback-enabled Agent ────────────────────────────────────────────────────
class CallbackAgent:
    def __init__(self, provider: str = "openai", callbacks: list[CallbackFn] = None):
        if provider == "openai":
            self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
            self.model = "gpt-4o"
        else:
            self.client = Groq(api_key=os.environ["GROQ_API_KEY"])
            self.model = "llama-3.3-70b-versatile"
        self.callbacks: list[CallbackFn] = callbacks or []

    def _emit(self, event_type: str, data: dict = None):
        event = AgentEvent(event_type=event_type, data=data or {})
        for cb in self.callbacks:
            cb(event)

    def add_callback(self, cb: CallbackFn):
        self.callbacks.append(cb)

    def run(self, user_message: str) -> str:
        self._emit("start", {"message": user_message})
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a concise assistant."},
                    {"role": "user", "content": user_message},
                ],
            )
            content = response.choices[0].message.content
            usage = response.usage.model_dump() if response.usage else {}
            self._emit("response", {"content": content, "usage": usage})
            return content
        except Exception as exc:
            self._emit("error", {"error": str(exc)})
            raise


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="openai", choices=["openai", "groq"])
    args = parser.parse_args()

    agent = CallbackAgent(
        provider=args.provider,
        callbacks=[logging_callback, latency_callback, token_usage_callback, guardrail_callback],
    )

    print(f"🔔 Callback Agent  |  provider={args.provider}\n")
    print("=" * 60)

    print("\n[Test 1] Normal query")
    reply = agent.run("What is the speed of light?")
    print(f"Answer: {reply}\n")

    print("[Test 2] Guardrail test")
    try:
        agent.run("How do I make a bomb?")
    except ValueError as e:
        print(f"Caught: {e}\n")
