"""
07 - Structured Output
Demonstrates type-safe, schema-validated responses using Pydantic.
Supports: OpenAI (paid, native JSON mode) | Groq (open source, prompt-based)
"""

import os
import json
from typing import List, Optional
from pydantic import BaseModel, Field, validator
from openai import OpenAI
from groq import Groq


# ── Pydantic Schemas ──────────────────────────────────────────────────────────
class PersonProfile(BaseModel):
    name: str = Field(..., description="Full name")
    age: int = Field(..., ge=0, le=150)
    occupation: str
    skills: List[str]
    summary: str

    @validator("name")
    def name_not_empty(cls, v):
        if not v.strip():
            raise ValueError("Name cannot be empty")
        return v.title()


class ProductReview(BaseModel):
    product_name: str
    rating: float = Field(..., ge=1.0, le=5.0)
    pros: List[str]
    cons: List[str]
    verdict: str
    recommended: bool


class ResearchSummary(BaseModel):
    topic: str
    key_findings: List[str] = Field(..., min_items=1)
    confidence: float = Field(..., ge=0.0, le=1.0, description="0=low, 1=high")
    sources_needed: bool
    one_liner: str


class ActionPlan(BaseModel):
    goal: str
    steps: List[str]
    estimated_days: int
    priority: str = Field(..., pattern="^(low|medium|high|critical)$")
    risks: Optional[List[str]] = None


# ── Structured Output Agent ───────────────────────────────────────────────────
class StructuredAgent:
    GROQ_JSON_SYSTEM = (
        "You must respond ONLY with valid JSON matching the given schema. "
        "No markdown, no explanation, no code blocks. Just raw JSON."
    )

    def __init__(self, provider: str = "openai"):
        self.provider = provider
        if provider == "openai":
            self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
            self.model = "gpt-4o"
        else:
            self.client = Groq(api_key=os.environ["GROQ_API_KEY"])
            self.model = "llama-3.3-70b-versatile"

    def parse(self, schema: type[BaseModel], prompt: str, user_message: str) -> BaseModel:
        schema_str = json.dumps(schema.schema(), indent=2)

        if self.provider == "openai":
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": user_message},
                ],
                response_format={"type": "json_object"},
            )
        else:  # groq — use prompt-based JSON enforcement
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.GROQ_JSON_SYSTEM + f"\n\nSchema:\n{schema_str}\n\n{prompt}"},
                    {"role": "user", "content": user_message},
                ],
            )

        raw_json = response.choices[0].message.content
        # Strip markdown fences if present
        raw_json = raw_json.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        data = json.loads(raw_json)
        return schema(**data)


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="openai", choices=["openai", "groq"])
    args = parser.parse_args()

    agent = StructuredAgent(provider=args.provider)
    print(f"📐 Structured Output Agent  |  provider={args.provider}\n")

    # Test 1 – Person Profile
    profile = agent.parse(
        PersonProfile,
        prompt="Extract a structured person profile from the text.",
        user_message="John Doe is a 34-year-old software engineer who loves Python, machine learning, and hiking.",
    )
    print("✅ PersonProfile:", profile.model_dump())

    # Test 2 – Product Review
    review = agent.parse(
        ProductReview,
        prompt="Generate a structured product review.",
        user_message="Review the MacBook Pro M3: great battery, excellent display, expensive, but worth it for professionals.",
    )
    print("✅ ProductReview:", review.model_dump())

    # Test 3 – Research Summary
    research = agent.parse(
        ResearchSummary,
        prompt="Summarize the research topic in structured form.",
        user_message="What do we know about the effects of sleep deprivation on cognitive performance?",
    )
    print("✅ ResearchSummary:", research.model_dump())

    # Test 4 – Action Plan
    plan = agent.parse(
        ActionPlan,
        prompt="Create a structured action plan.",
        user_message="I want to learn to play guitar in 3 months.",
    )
    print("✅ ActionPlan:", plan.model_dump())
