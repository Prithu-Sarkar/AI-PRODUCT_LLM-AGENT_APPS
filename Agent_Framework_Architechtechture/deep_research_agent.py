"""
10a - Deep Research Agent
An autonomous research agent that:
  1. Decomposes a question into sub-questions
  2. Searches for information on each (mock/real web search)
  3. Synthesizes findings into a structured research report
  4. Self-critiques and refines the output

Supports: OpenAI (paid) | Groq (open source)
"""

import os
import json
from datetime import datetime
from pydantic import BaseModel, Field
from typing import List
from openai import OpenAI
from groq import Groq


# ── Schemas ───────────────────────────────────────────────────────────────────
class SubQuestion(BaseModel):
    question: str
    rationale: str
    priority: int  # 1=highest


class ResearchPlan(BaseModel):
    main_question: str
    sub_questions: List[SubQuestion]
    search_strategy: str


class SearchResult(BaseModel):
    query: str
    findings: str
    confidence: float
    sources: List[str]


class ResearchReport(BaseModel):
    title: str
    executive_summary: str
    key_findings: List[str]
    detailed_analysis: str
    limitations: List[str]
    recommendations: List[str]
    confidence_score: float


# ── LLM Helper ───────────────────────────────────────────────────────────────
def get_client(provider: str):
    if provider == "openai":
        return OpenAI(api_key=os.environ["OPENAI_API_KEY"]), "gpt-4o"
    return Groq(api_key=os.environ["GROQ_API_KEY"]), "llama-3.3-70b-versatile"


def llm_call(client, model: str, system: str, user: str, json_mode: bool = False) -> str:
    kwargs = {}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        **kwargs,
    )
    return response.choices[0].message.content


# ── Mock Web Search (replace with real API: Tavily, SerpAPI, etc.) ────────────
def mock_web_search(query: str) -> dict:
    """Simulates web search. Replace with: tavily_client.search(query) """
    return {
        "query": query,
        "results": [
            {
                "title": f"Comprehensive study on '{query[:40]}'",
                "url": f"https://research-hub.example.com/{query[:20].replace(' ', '-')}",
                "content": (
                    f"Recent research indicates that {query} is a multifaceted topic. "
                    f"Studies show significant developments in the field, with experts "
                    f"noting both opportunities and challenges. Key data points suggest "
                    f"continued growth and evolution in this area."
                ),
            },
            {
                "title": f"Analysis: {query[:40]}",
                "url": f"https://analyst-reports.example.com/{query[:15].replace(' ', '_')}",
                "content": (
                    f"Expert analysis of {query} reveals important trends and patterns. "
                    f"The consensus among specialists points to several critical factors "
                    f"that will shape future developments."
                ),
            },
        ],
    }


# ── Deep Research Agent ───────────────────────────────────────────────────────
class DeepResearchAgent:
    def __init__(self, provider: str = "openai", max_sub_questions: int = 4):
        self.client, self.model = get_client(provider)
        self.max_sub_questions = max_sub_questions
        self.research_log: list = []

    def _log(self, step: str, data: str):
        self.research_log.append({"step": step, "data": data, "timestamp": datetime.now().isoformat()})
        print(f"  [{step}] {data[:80]}...")

    # Step 1: Decompose
    def decompose_question(self, question: str) -> ResearchPlan:
        print(f"\n🔍 Step 1: Decomposing question...")
        raw = llm_call(
            self.client, self.model,
            system=(
                "You are a research strategist. Decompose complex questions into sub-questions. "
                "Respond ONLY with valid JSON matching: "
                '{"main_question": str, "sub_questions": [{"question": str, "rationale": str, "priority": int}], '
                '"search_strategy": str}'
            ),
            user=f"Decompose for deep research: {question}\nLimit to {self.max_sub_questions} sub-questions.",
            json_mode=True,
        )
        data = json.loads(raw)
        plan = ResearchPlan(**data)
        self._log("Decompose", f"Generated {len(plan.sub_questions)} sub-questions")
        return plan

    # Step 2: Search & Gather
    def gather_information(self, plan: ResearchPlan) -> list[SearchResult]:
        print(f"\n🌐 Step 2: Gathering information...")
        results = []
        sorted_qs = sorted(plan.sub_questions, key=lambda x: x.priority)

        for sq in sorted_qs:
            raw_results = mock_web_search(sq.question)
            combined_content = "\n".join(r["content"] for r in raw_results["results"])
            sources = [r["url"] for r in raw_results["results"]]

            # Synthesize findings for this sub-question
            synthesis = llm_call(
                self.client, self.model,
                system="You are a research analyst. Synthesize web search results into concise findings.",
                user=f"Question: {sq.question}\n\nSearch results:\n{combined_content}\n\nProvide 2-3 sentence findings.",
            )
            result = SearchResult(
                query=sq.question,
                findings=synthesis,
                confidence=0.75,
                sources=sources,
            )
            results.append(result)
            self._log("Gather", f"Q: {sq.question[:50]}")

        return results

    # Step 3: Synthesize
    def synthesize_report(self, question: str, plan: ResearchPlan, results: list[SearchResult]) -> ResearchReport:
        print(f"\n📝 Step 3: Synthesizing report...")
        context = "\n\n".join(
            f"Sub-question: {r.query}\nFindings: {r.findings}\nSources: {', '.join(r.sources)}"
            for r in results
        )
        raw = llm_call(
            self.client, self.model,
            system=(
                "You are an expert research writer. Create a comprehensive research report. "
                "Respond ONLY with valid JSON matching: "
                '{"title": str, "executive_summary": str, "key_findings": [str], '
                '"detailed_analysis": str, "limitations": [str], "recommendations": [str], "confidence_score": float}'
            ),
            user=f"Main question: {question}\n\nResearch findings:\n{context}",
            json_mode=True,
        )
        data = json.loads(raw)
        report = ResearchReport(**data)
        self._log("Synthesize", f"Report: {report.title}")
        return report

    # Step 4: Self-Critique & Refine
    def critique_and_refine(self, report: ResearchReport) -> str:
        print(f"\n🔄 Step 4: Self-critique and refinement...")
        critique = llm_call(
            self.client, self.model,
            system="You are a critical reviewer. Identify gaps, weaknesses, and improvements in research reports.",
            user=f"Review this report and suggest specific improvements:\n\n{report.model_dump_json(indent=2)}",
        )
        refined = llm_call(
            self.client, self.model,
            system="You are an expert editor. Produce a final polished research report.",
            user=f"Original report:\n{report.detailed_analysis}\n\nCritique:\n{critique}\n\nProduce the final improved version.",
        )
        self._log("Refine", "Report refined based on critique")
        return refined

    # Main entry point
    def research(self, question: str) -> dict:
        print(f"\n{'='*60}")
        print(f"🔬 Deep Research Agent")
        print(f"Question: {question}")
        print(f"{'='*60}")

        plan = self.decompose_question(question)
        raw_results = self.gather_information(plan)
        report = self.synthesize_report(question, plan, raw_results)
        final = self.critique_and_refine(report)

        return {
            "question": question,
            "plan": plan.model_dump(),
            "raw_results": [r.model_dump() for r in raw_results],
            "structured_report": report.model_dump(),
            "final_report": final,
            "research_log": self.research_log,
        }


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="openai", choices=["openai", "groq"])
    parser.add_argument("--question", default="What are the economic and social impacts of generative AI on knowledge workers?")
    args = parser.parse_args()

    agent = DeepResearchAgent(provider=args.provider, max_sub_questions=3)
    result = agent.research(args.question)

    print(f"\n{'='*60}")
    print("📊 FINAL RESEARCH REPORT")
    print(f"{'='*60}")
    print(result["final_report"])
    print(f"\n✅ Research complete! Log entries: {len(result['research_log'])}")
