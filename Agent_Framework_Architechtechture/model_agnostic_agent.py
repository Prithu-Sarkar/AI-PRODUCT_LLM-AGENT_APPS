"""
08 - Model-Agnostic Agent
A single agent interface that works across OpenAI, Groq, Anthropic, and Ollama
using a unified provider abstraction layer.
"""

import os
import json
from abc import ABC, abstractmethod
from typing import Optional
from dataclasses import dataclass


# ── Message ───────────────────────────────────────────────────────────────────
@dataclass
class Message:
    role: str    # 'system' | 'user' | 'assistant'
    content: str


@dataclass
class LLMResponse:
    content: str
    model: str
    provider: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


# ── Provider Interface ────────────────────────────────────────────────────────
class LLMProvider(ABC):
    name: str
    default_model: str

    @abstractmethod
    def complete(self, messages: list[Message], **kwargs) -> LLMResponse:
        pass

    @abstractmethod
    def is_available(self) -> bool:
        pass


# ── OpenAI Provider ───────────────────────────────────────────────────────────
class OpenAIProvider(LLMProvider):
    name = "openai"
    default_model = "gpt-4o"

    def __init__(self, model: str = None):
        self.model = model or self.default_model

    def is_available(self) -> bool:
        return bool(os.environ.get("OPENAI_API_KEY"))

    def complete(self, messages: list[Message], **kwargs) -> LLMResponse:
        from openai import OpenAI
        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        response = client.chat.completions.create(
            model=self.model,
            messages=[{"role": m.role, "content": m.content} for m in messages],
            **kwargs,
        )
        return LLMResponse(
            content=response.choices[0].message.content,
            model=self.model,
            provider=self.name,
            prompt_tokens=response.usage.prompt_tokens if response.usage else 0,
            completion_tokens=response.usage.completion_tokens if response.usage else 0,
        )


# ── Groq Provider (Open Source Models) ───────────────────────────────────────
class GroqProvider(LLMProvider):
    name = "groq"
    default_model = "llama-3.3-70b-versatile"

    def __init__(self, model: str = None):
        self.model = model or self.default_model

    def is_available(self) -> bool:
        return bool(os.environ.get("GROQ_API_KEY"))

    def complete(self, messages: list[Message], **kwargs) -> LLMResponse:
        from groq import Groq
        client = Groq(api_key=os.environ["GROQ_API_KEY"])
        response = client.chat.completions.create(
            model=self.model,
            messages=[{"role": m.role, "content": m.content} for m in messages],
            **kwargs,
        )
        return LLMResponse(
            content=response.choices[0].message.content,
            model=self.model,
            provider=self.name,
            prompt_tokens=response.usage.prompt_tokens if response.usage else 0,
            completion_tokens=response.usage.completion_tokens if response.usage else 0,
        )


# ── Anthropic Provider ────────────────────────────────────────────────────────
class AnthropicProvider(LLMProvider):
    name = "anthropic"
    default_model = "claude-3-5-sonnet-20241022"

    def __init__(self, model: str = None):
        self.model = model or self.default_model

    def is_available(self) -> bool:
        return bool(os.environ.get("ANTHROPIC_API_KEY"))

    def complete(self, messages: list[Message], **kwargs) -> LLMResponse:
        import anthropic
        client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        system = next((m.content for m in messages if m.role == "system"), "")
        chat_msgs = [{"role": m.role, "content": m.content} for m in messages if m.role != "system"]
        response = client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=system,
            messages=chat_msgs,
        )
        return LLMResponse(
            content=response.content[0].text,
            model=self.model,
            provider=self.name,
            prompt_tokens=response.usage.input_tokens,
            completion_tokens=response.usage.output_tokens,
        )


# ── Ollama Provider (Local) ───────────────────────────────────────────────────
class OllamaProvider(LLMProvider):
    name = "ollama"
    default_model = "llama3.2"

    def __init__(self, model: str = None, base_url: str = "http://localhost:11434"):
        self.model = model or self.default_model
        self.base_url = base_url

    def is_available(self) -> bool:
        try:
            import requests
            requests.get(f"{self.base_url}/api/tags", timeout=2)
            return True
        except Exception:
            return False

    def complete(self, messages: list[Message], **kwargs) -> LLMResponse:
        import requests
        payload = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
        }
        response = requests.post(f"{self.base_url}/api/chat", json=payload)
        data = response.json()
        return LLMResponse(
            content=data["message"]["content"],
            model=self.model,
            provider=self.name,
        )


# ── Model-Agnostic Agent ──────────────────────────────────────────────────────
class ModelAgnosticAgent:
    """
    Works with ANY provider. Falls back automatically if primary is unavailable.
    Priority: openai → groq → anthropic → ollama
    """

    PROVIDERS = [OpenAIProvider, GroqProvider, AnthropicProvider, OllamaProvider]

    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        system_prompt: str = "You are a helpful assistant.",
        auto_fallback: bool = True,
    ):
        self.system_prompt = system_prompt
        self.auto_fallback = auto_fallback
        self._provider = self._resolve_provider(provider, model)
        print(f"✅ Using provider: {self._provider.name} / {self._provider.model}")

    def _resolve_provider(self, name: Optional[str], model: Optional[str]) -> LLMProvider:
        if name:
            for cls in self.PROVIDERS:
                instance = cls(model=model) if model else cls()
                if instance.name == name:
                    if instance.is_available():
                        return instance
                    raise EnvironmentError(f"Provider '{name}' is not available (missing API key?).")
            raise ValueError(f"Unknown provider: {name}")

        if self.auto_fallback:
            for cls in self.PROVIDERS:
                instance = cls()
                if instance.is_available():
                    return instance
            raise EnvironmentError("No LLM provider is available. Set at least one API key.")

        raise ValueError("No provider specified and auto_fallback=False.")

    def chat(self, user_message: str) -> LLMResponse:
        messages = [
            Message(role="system", content=self.system_prompt),
            Message(role="user", content=user_message),
        ]
        return self._provider.complete(messages)

    @classmethod
    def available_providers(cls) -> list[str]:
        return [p().name for p in cls.PROVIDERS if p().is_available()]


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default=None, choices=["openai", "groq", "anthropic", "ollama", None])
    args = parser.parse_args()

    print(f"🌐 Model-Agnostic Agent")
    print(f"Available providers: {ModelAgnosticAgent.available_providers()}\n")

    agent = ModelAgnosticAgent(
        provider=args.provider,
        system_prompt="You are a concise AI assistant. Answer in 1-2 sentences.",
        auto_fallback=True,
    )

    questions = [
        "What is quantum entanglement?",
        "Name 3 programming languages invented before 1970.",
    ]

    for q in questions:
        response = agent.chat(q)
        print(f"User  : {q}")
        print(f"Agent : {response.content}")
        print(f"Meta  : provider={response.provider}, model={response.model}, tokens={response.prompt_tokens}+{response.completion_tokens}\n")
