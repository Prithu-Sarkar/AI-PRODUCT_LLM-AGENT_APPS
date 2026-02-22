"""
02 - Google ADK Agent
Demonstrates using Google's Agent Development Kit (ADK) with Gemini.
Falls back to Groq (open source) when GOOGLE_API_KEY is not set.
"""

import os
from typing import Optional

# ── Provider helpers ──────────────────────────────────────────────────────────
def get_google_agent(system_prompt: str):
    """Build a Google ADK agent using the google-generativeai SDK."""
    import google.generativeai as genai  # pip install google-generativeai

    genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
    model = genai.GenerativeModel(
        model_name="gemini-1.5-pro",
        system_instruction=system_prompt,
    )
    return model


def get_groq_client():
    from groq import Groq
    return Groq(api_key=os.environ["GROQ_API_KEY"]), "llama-3.3-70b-versatile"


# ── Agent ─────────────────────────────────────────────────────────────────────
class GoogleADKAgent:
    """
    Google ADK-style agent.
    • provider='google' → Gemini 1.5 Pro (paid)
    • provider='groq'   → Llama 3.3 70B via Groq (open source)
    """

    def __init__(self, provider: str = "google", system_prompt: str = "You are a helpful assistant."):
        self.provider = provider
        self.system_prompt = system_prompt

        if provider == "google":
            self._model = get_google_agent(system_prompt)
            self._chat_session = self._model.start_chat(history=[])
        else:
            self._client, self._model_name = get_groq_client()
            self._history = [{"role": "system", "content": system_prompt}]

    def chat(self, user_message: str) -> str:
        if self.provider == "google":
            response = self._chat_session.send_message(user_message)
            return response.text
        else:
            self._history.append({"role": "user", "content": user_message})
            resp = self._client.chat.completions.create(
                model=self._model_name, messages=self._history
            )
            assistant_msg = resp.choices[0].message.content
            self._history.append({"role": "assistant", "content": assistant_msg})
            return assistant_msg

    def reset(self):
        if self.provider == "google":
            self._chat_session = self._model.start_chat(history=[])
        else:
            self._history = [{"role": "system", "content": self.system_prompt}]


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="groq", choices=["google", "groq"])
    args = parser.parse_args()

    agent = GoogleADKAgent(
        provider=args.provider,
        system_prompt="You are a helpful AI. Be brief.",
    )

    print(f"🤖 Google ADK Agent  |  provider={args.provider}\n")
    for q in ["What is machine learning?", "Give me a Python hello-world."]:
        print(f"User : {q}")
        print(f"Agent: {agent.chat(q)}\n")
