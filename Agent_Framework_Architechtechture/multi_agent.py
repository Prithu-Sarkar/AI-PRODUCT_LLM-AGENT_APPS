"""
09 - Multi-Agent System
Demonstrates orchestrator + specialist agents working together.

Architecture:
  Orchestrator Agent
    ├── ResearchAgent  – gathers information
    ├── AnalysisAgent  – analyses data
    ├── WriterAgent    – drafts reports
    └── CriticAgent    – reviews and improves output

Supports: OpenAI (paid) | Groq (open source)
"""

import os
import json
from openai import OpenAI
from groq import Groq


# ── Base Agent ────────────────────────────────────────────────────────────────
class BaseAgent:
    def __init__(self, name: str, role: str, provider: str = "openai"):
        self.name = name
        self.role = role
        if provider == "openai":
            self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
            self.model = "gpt-4o"
        else:
            self.client = Groq(api_key=os.environ["GROQ_API_KEY"])
            self.model = "llama-3.3-70b-versatile"

    def run(self, task: str, context: str = "") -> str:
        system = f"You are {self.name}, a specialist AI. Your role: {self.role}. Be concise and focused."
        user_msg = f"Task: {task}"
        if context:
            user_msg += f"\n\nContext from previous agents:\n{context}"

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_msg},
            ],
        )
        return response.choices[0].message.content


# ── Specialist Agents ─────────────────────────────────────────────────────────
class ResearchAgent(BaseAgent):
    def __init__(self, provider: str = "openai"):
        super().__init__(
            name="ResearchBot",
            role="Gather key facts, data, and background information on topics. Be thorough and fact-focused.",
            provider=provider,
        )


class AnalysisAgent(BaseAgent):
    def __init__(self, provider: str = "openai"):
        super().__init__(
            name="AnalystBot",
            role="Analyze information, identify patterns, pros/cons, risks, and draw insights.",
            provider=provider,
        )


class WriterAgent(BaseAgent):
    def __init__(self, provider: str = "openai"):
        super().__init__(
            name="WriterBot",
            role="Transform raw information and analysis into clear, well-structured, readable content.",
            provider=provider,
        )


class CriticAgent(BaseAgent):
    def __init__(self, provider: str = "openai"):
        super().__init__(
            name="CriticBot",
            role="Review content for accuracy, clarity, completeness, and suggest specific improvements.",
            provider=provider,
        )


class SummarizerAgent(BaseAgent):
    def __init__(self, provider: str = "openai"):
        super().__init__(
            name="SummarizerBot",
            role="Condense long content into crisp executive summaries with bullet key points.",
            provider=provider,
        )


# ── Orchestrator ──────────────────────────────────────────────────────────────
class MultiAgentOrchestrator:
    """
    Sequential pipeline orchestrator.
    Chains agent outputs as context for the next agent.
    """

    def __init__(self, provider: str = "openai"):
        self.provider = provider
        self.research = ResearchAgent(provider)
        self.analysis = AnalysisAgent(provider)
        self.writer = WriterAgent(provider)
        self.critic = CriticAgent(provider)
        self.summarizer = SummarizerAgent(provider)

    def run_pipeline(self, topic: str, verbose: bool = True) -> dict:
        results = {}

        def log(step: str, output: str):
            results[step] = output
            if verbose:
                print(f"\n{'='*60}")
                print(f"🤖 {step}")
                print(f"{'='*60}")
                print(output[:500] + ("..." if len(output) > 500 else ""))

        # Step 1: Research
        research_out = self.research.run(f"Research: {topic}")
        log("Research", research_out)

        # Step 2: Analysis (uses research as context)
        analysis_out = self.analysis.run(
            f"Analyze the research on: {topic}",
            context=research_out,
        )
        log("Analysis", analysis_out)

        # Step 3: Writing (uses both research + analysis)
        writer_out = self.writer.run(
            f"Write a comprehensive report about: {topic}",
            context=f"Research:\n{research_out}\n\nAnalysis:\n{analysis_out}",
        )
        log("Draft Report", writer_out)

        # Step 4: Critic review
        critic_out = self.critic.run(
            "Review and improve this report.",
            context=writer_out,
        )
        log("Critic Review", critic_out)

        # Step 5: Final summary
        summary_out = self.summarizer.run(
            "Create an executive summary.",
            context=critic_out,
        )
        log("Executive Summary", summary_out)

        return results

    def parallel_agents(self, topic: str) -> dict:
        """
        Run research + analysis in 'parallel' (sequential for simplicity,
        but can be adapted with asyncio/threading).
        """
        import concurrent.futures

        tasks = {
            "research": (self.research, f"Research: {topic}"),
            "analysis": (self.analysis, f"Independent analysis of: {topic}"),
            "facts": (self.summarizer, f"List key facts about: {topic}"),
        }

        results = {}
        with concurrent.futures.ThreadPoolExecutor() as executor:
            futures = {
                key: executor.submit(agent.run, task)
                for key, (agent, task) in tasks.items()
            }
            for key, future in futures.items():
                results[key] = future.result()
                print(f"✅ {key} completed")

        # Synthesize all results
        combined = "\n\n".join(f"[{k.upper()}]\n{v}" for k, v in results.items())
        synthesis = self.writer.run(
            f"Synthesize these parallel agent outputs into a unified report on: {topic}",
            context=combined,
        )
        results["synthesis"] = synthesis
        return results


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="openai", choices=["openai", "groq"])
    parser.add_argument("--mode", default="pipeline", choices=["pipeline", "parallel"])
    parser.add_argument("--topic", default="The impact of AI on the job market")
    args = parser.parse_args()

    print(f"🏭 Multi-Agent System  |  provider={args.provider}  |  mode={args.mode}")
    print(f"Topic: {args.topic}\n")

    orchestrator = MultiAgentOrchestrator(provider=args.provider)

    if args.mode == "pipeline":
        results = orchestrator.run_pipeline(args.topic)
        print(f"\n✅ Pipeline complete! Generated {len(results)} outputs.")
    else:
        results = orchestrator.parallel_agents(args.topic)
        print(f"\n✅ Parallel run complete!")
        print("\nFinal Synthesis:\n", results.get("synthesis", ""))
