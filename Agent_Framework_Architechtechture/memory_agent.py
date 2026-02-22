"""
06 - Memory Usage in LLM Agents
Demonstrates three memory types:
  1. Short-term  → in-conversation message buffer (sliding window)
  2. Long-term   → persistent JSON file storage
  3. Semantic    → vector-similarity retrieval (ChromaDB)
Supports: OpenAI (paid) | Groq (open source)
"""

import os
import json
import time
from pathlib import Path
from typing import Optional
from openai import OpenAI
from groq import Groq


# ── LLM Helper ───────────────────────────────────────────────────────────────
def get_client(provider: str):
    if provider == "openai":
        return OpenAI(api_key=os.environ["OPENAI_API_KEY"]), "gpt-4o"
    return Groq(api_key=os.environ["GROQ_API_KEY"]), "llama-3.3-70b-versatile"


# ── 1. Short-Term Memory (Sliding Window) ─────────────────────────────────────
class ShortTermMemory:
    """Keeps the last N conversation turns."""

    def __init__(self, max_turns: int = 5):
        self.max_turns = max_turns
        self._buffer: list[dict] = []

    def add(self, role: str, content: str):
        self._buffer.append({"role": role, "content": content})
        # Keep only recent turns (each turn = user + assistant = 2 messages)
        if len(self._buffer) > self.max_turns * 2:
            self._buffer = self._buffer[-self.max_turns * 2:]

    def get_messages(self, system_prompt: str) -> list[dict]:
        return [{"role": "system", "content": system_prompt}] + self._buffer

    def clear(self):
        self._buffer.clear()


# ── 2. Long-Term Memory (Persistent JSON) ────────────────────────────────────
class LongTermMemory:
    """Persists key facts to a JSON file across sessions."""

    def __init__(self, path: str = "long_term_memory.json"):
        self.path = Path(path)
        self._store: dict = self._load()

    def _load(self) -> dict:
        if self.path.exists():
            return json.loads(self.path.read_text())
        return {}

    def save_fact(self, key: str, value: str):
        self._store[key] = {"value": value, "saved_at": time.time()}
        self.path.write_text(json.dumps(self._store, indent=2))

    def get_fact(self, key: str) -> Optional[str]:
        entry = self._store.get(key)
        return entry["value"] if entry else None

    def all_facts(self) -> dict:
        return {k: v["value"] for k, v in self._store.items()}

    def as_context(self) -> str:
        if not self._store:
            return ""
        facts = "\n".join(f"- {k}: {v['value']}" for k, v in self._store.items())
        return f"\n\nKnown facts about the user:\n{facts}"


# ── 3. Semantic Memory (ChromaDB) ─────────────────────────────────────────────
class SemanticMemory:
    """
    Stores conversation snippets and retrieves the most relevant ones
    using vector similarity via ChromaDB.
    """

    def __init__(self, collection_name: str = "agent_memory", persist_dir: str = ".chroma"):
        try:
            import chromadb
            self._client = chromadb.PersistentClient(path=persist_dir)
            self._col = self._client.get_or_create_collection(
                collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            self._available = True
        except ImportError:
            print("⚠️  chromadb not installed. SemanticMemory disabled. Run: pip install chromadb")
            self._available = False

    def add(self, text: str, doc_id: str = None):
        if not self._available:
            return
        import uuid
        doc_id = doc_id or str(uuid.uuid4())
        self._col.add(documents=[text], ids=[doc_id])

    def search(self, query: str, n_results: int = 3) -> list[str]:
        if not self._available or self._col.count() == 0:
            return []
        results = self._col.query(query_texts=[query], n_results=min(n_results, self._col.count()))
        return results["documents"][0]


# ── Full Memory Agent ─────────────────────────────────────────────────────────
class MemoryAgent:
    def __init__(self, provider: str = "openai", user_id: str = "user"):
        self.client, self.model = get_client(provider)
        self.short_term = ShortTermMemory(max_turns=5)
        self.long_term = LongTermMemory(path=f"{user_id}_memory.json")
        self.semantic = SemanticMemory(collection_name=f"{user_id}_semantic")
        self.system_prompt = "You are a helpful assistant with excellent memory."

    def chat(self, user_message: str) -> str:
        # Retrieve relevant semantic memories
        relevant = self.semantic.search(user_message, n_results=2)
        memory_context = ""
        if relevant:
            memory_context = "\n\nRelevant past context:\n" + "\n".join(f"• {r}" for r in relevant)

        # Add long-term facts
        lt_context = self.long_term.as_context()

        # Build messages
        system = self.system_prompt + lt_context + memory_context
        messages = self.short_term.get_messages(system)
        messages.append({"role": "user", "content": user_message})

        response = self.client.chat.completions.create(
            model=self.model, messages=messages
        )
        reply = response.choices[0].message.content

        # Store in all memory layers
        self.short_term.add("user", user_message)
        self.short_term.add("assistant", reply)
        self.semantic.add(f"User: {user_message}\nAssistant: {reply}")

        # Auto-extract facts (simple heuristic)
        if "my name is" in user_message.lower():
            name = user_message.lower().split("my name is")[-1].strip().split()[0].title()
            self.long_term.save_fact("user_name", name)

        return reply


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="openai", choices=["openai", "groq"])
    args = parser.parse_args()

    agent = MemoryAgent(provider=args.provider, user_id="demo_user")
    print(f"🧠 Memory Agent  |  provider={args.provider}\n")

    conversation = [
        "Hi! My name is Alice.",
        "What's my name?",
        "I love hiking and photography.",
        "What are my hobbies?",
        "Tell me something interesting about AI.",
        "What did we talk about earlier?",
    ]

    for msg in conversation:
        print(f"User : {msg}")
        print(f"Agent: {agent.chat(msg)}\n")
