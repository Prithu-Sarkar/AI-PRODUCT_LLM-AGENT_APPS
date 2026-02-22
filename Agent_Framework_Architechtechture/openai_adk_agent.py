"""
01 - OpenAI ADK Agent
Demonstrates using OpenAI's Agents SDK (ADK) with GPT-4o.
Supports: OpenAI (paid) | Groq (open source)
"""

import os
from openai import OpenAI
from groq import Groq

# ── LLM Provider Setup ────────────────────────────────────────────────────────
def get_client(provider: str = "openai"):
    """
    provider: 'openai' (paid) | 'groq' (open source / free tier)
    """
    if provider == "openai":
        return OpenAI(api_key=os.environ["OPENAI_API_KEY"]), "gpt-4o"
    elif provider == "groq":
        return Groq(api_key=os.environ["GROQ_API_KEY"]), "llama-3.3-70b-versatile"
    else:
        raise ValueError(f"Unknown provider: {provider}")


# ── Simple Agent Loop ─────────────────────────────────────────────────────────
class OpenAIADKAgent:
    """Minimal ADK-style agent using the OpenAI / Groq chat completions API."""

    def __init__(self, provider: str = "openai", system_prompt: str = "You are a helpful assistant."):
        self.client, self.model = get_client(provider)
        self.system_prompt = system_prompt
        self.messages = [{"role": "system", "content": system_prompt}]

    def chat(self, user_message: str) -> str:
        self.messages.append({"role": "user", "content": user_message})
        response = self.client.chat.completions.create(
            model=self.model,
            messages=self.messages,
        )
        assistant_msg = response.choices[0].message.content
        self.messages.append({"role": "assistant", "content": assistant_msg})
        return assistant_msg

    def reset(self):
        self.messages = [{"role": "system", "content": self.system_prompt}]


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="openai", choices=["openai", "groq"])
    args = parser.parse_args()

    agent = OpenAIADKAgent(
        provider=args.provider,
        system_prompt="You are a concise AI assistant. Answer in 2-3 sentences.",
    )

    print(f"🤖 OpenAI ADK Agent  |  provider={args.provider}\n")
    questions = [
        "What is the capital of France?",
        "Why is the sky blue?",
    ]
    for q in questions:
        print(f"User : {q}")
        print(f"Agent: {agent.chat(q)}\n")
