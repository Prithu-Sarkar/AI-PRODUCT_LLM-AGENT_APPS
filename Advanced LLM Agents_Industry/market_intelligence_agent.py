"""
╔══════════════════════════════════════════════════════════════╗
║          MARKET INTELLIGENCE & INSIGHTS AGENT                ║
║  Monitor news, web, social → strategic insights & forecasts  ║
╚══════════════════════════════════════════════════════════════╝

Model Stack:
  • Local/Groq LLM    → Streaming data ingestion (security-safe)
  • OpenAI GPT-4o     → Deep analysis & reasoning
  • Claude Opus       → Summarization & strategic insights
  • Rules Engine      → Audit logging & compliance

Tracks: Competitors | Market trends | Regulatory changes | Sentiment
"""

import os
import json
import uuid
import random
from datetime import datetime, timezone, timedelta
from typing import Optional
from dataclasses import dataclass, field
from enum import Enum
from openai import OpenAI
from anthropic import Anthropic
from groq import Groq


# ── Enums ─────────────────────────────────────────────────────────────────────
class SignalType(str, Enum):
    NEWS            = "news"
    SOCIAL          = "social"
    REGULATORY      = "regulatory"
    COMPETITOR      = "competitor"
    MARKET_DATA     = "market_data"
    RESEARCH        = "research"
    EARNINGS        = "earnings"

class TrendDirection(str, Enum):
    RISING   = "rising"
    FALLING  = "falling"
    STABLE   = "stable"
    VOLATILE = "volatile"

class AlertPriority(str, Enum):
    LOW      = "low"
    MEDIUM   = "medium"
    HIGH     = "high"
    URGENT   = "urgent"

class SentimentScore(str, Enum):
    VERY_POSITIVE = "very_positive"
    POSITIVE      = "positive"
    NEUTRAL       = "neutral"
    NEGATIVE      = "negative"
    VERY_NEGATIVE = "very_negative"


# ── Data Models ───────────────────────────────────────────────────────────────
@dataclass
class RawSignal:
    signal_id:   str
    signal_type: SignalType
    source:      str
    headline:    str
    content:     str
    url:         str = ""
    timestamp:   str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    relevance:   float = 0.0     # 0-1 relevance to tracked topics
    entities:    list = field(default_factory=list)   # companies, products, people

@dataclass
class ProcessedInsight:
    insight_id:      str
    signal_ids:      list[str]
    topic:           str
    headline:        str
    summary:         str
    implication:     str        # what this means for our business
    sentiment:       SentimentScore
    trend_direction: TrendDirection
    confidence:      float      # 0-1
    priority:        AlertPriority
    recommended_actions: list[str]
    competitors_mentioned: list[str]
    tags:            list[str]
    created_at:      str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

@dataclass
class CompetitorProfile:
    name:          str
    domain:        str
    products:      list[str]
    last_seen:     str = ""
    recent_moves:  list[str] = field(default_factory=list)
    sentiment:     SentimentScore = SentimentScore.NEUTRAL

@dataclass
class TrendReport:
    report_id:     str
    period:        str           # e.g. "2024-W03"
    topics_tracked:list[str]
    top_insights:  list[ProcessedInsight]
    competitor_activity: list[CompetitorProfile]
    market_sentiment:    SentimentScore
    key_opportunities:   list[str]
    key_risks:           list[str]
    forecast:            str
    generated_at:  str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    model_stack:   str = "groq+gpt4o+claude-opus"


# ── Mock Data Ingestion (replace with real APIs) ──────────────────────────────
SAMPLE_SIGNALS = [
    RawSignal(
        signal_id="SIG-001", signal_type=SignalType.NEWS,
        source="TechCrunch", relevance=0.92,
        headline="OpenAI announces GPT-5 with 10x reasoning improvements",
        content="OpenAI today unveiled GPT-5, claiming substantial improvements in reasoning, coding, and multi-modal tasks. Enterprise pricing starts at $30/1M tokens. Early access partners include Microsoft, Salesforce, and several Fortune 500 companies.",
        url="https://techcrunch.com/gpt5-announcement",
        entities=["OpenAI","GPT-5","Microsoft","Salesforce"],
    ),
    RawSignal(
        signal_id="SIG-002", signal_type=SignalType.COMPETITOR,
        source="Anthropic Blog", relevance=0.88,
        headline="Anthropic Claude 3.5 Opus achieves SOTA on legal reasoning benchmarks",
        content="Anthropic's Claude 3.5 Opus scores 94.2% on the LegalBench dataset, outperforming GPT-4o by 8 percentage points. The model shows particular strength in contract analysis and compliance checking.",
        url="https://anthropic.com/research/claude-legal",
        entities=["Anthropic","Claude 3.5 Opus","LegalBench"],
    ),
    RawSignal(
        signal_id="SIG-003", signal_type=SignalType.REGULATORY,
        source="EU Official Journal", relevance=0.95,
        headline="EU AI Act enforcement begins: High-risk AI systems require immediate compliance",
        content="The EU AI Act's high-risk provisions take effect today. Companies deploying AI in healthcare, education, employment, and critical infrastructure must demonstrate conformity assessment, maintain technical documentation, and register systems in the EU database.",
        url="https://eur-lex.europa.eu/ai-act-enforcement",
        entities=["EU AI Act","European Union","compliance","healthcare","education"],
    ),
    RawSignal(
        signal_id="SIG-004", signal_type=SignalType.MARKET_DATA,
        source="Bloomberg Intelligence", relevance=0.81,
        headline="Enterprise AI spending to reach $200B by 2025, 40% CAGR",
        content="Bloomberg Intelligence projects enterprise AI platform spending will reach $200 billion by 2025, driven by automation, copilot adoption, and agentic AI deployments. Healthcare and financial services lead adoption.",
        url="https://bloomberg.com/ai-spending-forecast",
        entities=["Bloomberg","enterprise AI","healthcare","financial services"],
    ),
    RawSignal(
        signal_id="SIG-005", signal_type=SignalType.SOCIAL,
        source="LinkedIn/Twitter aggregate", relevance=0.74,
        headline="Negative sentiment spike around AI hallucination concerns in enterprise deployments",
        content="Social listening data shows 340% increase in posts about AI reliability issues in enterprise settings. Keywords: 'hallucination', 'wrong answers', 'can't trust AI', 'compliance risk'. Primarily from legal, finance, and healthcare professionals.",
        url="https://internal-social-monitor/report-2024-01-15",
        entities=["enterprise AI","hallucination","legal","finance","healthcare"],
    ),
    RawSignal(
        signal_id="SIG-006", signal_type=SignalType.EARNINGS,
        source="SEC Filings / Investor Relations", relevance=0.86,
        headline="Salesforce AI revenue up 65% QoQ following Einstein Copilot launch",
        content="Salesforce Q3 2024 earnings show AI-related revenue growing 65% quarter-over-quarter following Einstein Copilot launch. CEO Marc Benioff credits AI integration with 3-point improvement in net revenue retention. Guidance raised for FY2025.",
        url="https://investor.salesforce.com/q3-2024",
        entities=["Salesforce","Einstein Copilot","Marc Benioff"],
    ),
]

TRACKED_TOPICS = [
    "enterprise AI adoption", "LLM API pricing", "AI regulation compliance",
    "competitor product launches", "market sentiment AI tools",
]

COMPETITORS = [
    CompetitorProfile("OpenAI", "openai.com", ["GPT-4o","ChatGPT","API"]),
    CompetitorProfile("Anthropic", "anthropic.com", ["Claude","API","Constitutional AI"]),
    CompetitorProfile("Google DeepMind", "deepmind.google", ["Gemini","Vertex AI"]),
    CompetitorProfile("Microsoft", "microsoft.com", ["Azure OpenAI","Copilot"]),
    CompetitorProfile("Salesforce", "salesforce.com", ["Einstein","CRM AI"]),
]


# ── Governance / Audit for Intelligence ──────────────────────────────────────
class IntelligenceGovernance:
    def __init__(self):
        self._audit: list[dict] = []
        self._data_sources_accessed: set = set()

    def log_access(self, source: str, data_type: str, signal_id: str, model: str):
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "source": source, "data_type": data_type,
            "signal_id": signal_id, "model_used": model,
        }
        self._audit.append(entry)
        self._data_sources_accessed.add(source)

    def log_insight(self, insight_id: str, topic: str, model: str):
        self._audit.append({
            "ts": datetime.now(timezone.utc).isoformat(),
            "action": "INSIGHT_GENERATED", "insight_id": insight_id,
            "topic": topic, "model_used": model,
        })
        print(f"  📋 Insight generated [{insight_id}] by {model}: {topic[:60]}")

    def get_data_lineage(self) -> dict:
        return {
            "sources_accessed": list(self._data_sources_accessed),
            "total_operations": len(self._audit),
            "audit_trail": self._audit[-10:],
        }


# ── Market Intelligence Agent ─────────────────────────────────────────────────
class MarketIntelligenceAgent:
    def __init__(self):
        # Local ingestion — Groq never sees proprietary internal data
        self.groq   = Groq(api_key=os.environ.get("GROQ_API_KEY",""))

        # Deep analysis — OpenAI
        self.openai = OpenAI(api_key=os.environ.get("OPENAI_API_KEY",""))

        # Summarization & strategic insights — Claude
        self.claude = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY",""))

        self.governance  = IntelligenceGovernance()
        self.groq_model  = "llama-3.3-70b-versatile"
        self.insights_db: list[ProcessedInsight] = []

    # ── Step 1: Filter & Relevance Scoring (Groq — local) ────────────────────
    def score_relevance(self, signals: list[RawSignal], topics: list[str]) -> list[RawSignal]:
        print(f"  🔍 Scoring {len(signals)} signals for relevance (Groq)...")
        scored = []
        for sig in signals:
            self.governance.log_access(sig.source, sig.signal_type.value, sig.signal_id, "groq/local")
            resp = self.groq.chat.completions.create(
                model=self.groq_model,
                messages=[
                    {"role":"system","content":(
                        "Score signal relevance to business topics. Return JSON: "
                        '{"relevance": 0.0-1.0, "reason": str, "topics_matched": [str]}'
                    )},
                    {"role":"user","content":(
                        f"Topics: {', '.join(topics)}\n\n"
                        f"Signal: {sig.headline}\n{sig.content[:500]}"
                    )},
                ],
            )
            raw = resp.choices[0].message.content.strip()
            raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            try:
                data = json.loads(raw)
                sig.relevance = float(data.get("relevance", sig.relevance))
            except Exception:
                pass
            scored.append(sig)

        # Return only relevant signals (threshold > 0.6)
        relevant = [s for s in scored if s.relevance >= 0.6]
        print(f"  ✅ {len(relevant)}/{len(signals)} signals above relevance threshold")
        return sorted(relevant, key=lambda x: x.relevance, reverse=True)

    # ── Step 2: Deep Analysis per Signal (OpenAI GPT-4o) ─────────────────────
    def analyze_signal(self, signal: RawSignal, competitors: list[CompetitorProfile]) -> dict:
        comp_names = [c.name for c in competitors]
        resp = self.openai.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role":"system","content":(
                    "You are a senior market intelligence analyst. Analyze signals for strategic implications. "
                    "Return JSON only."
                )},
                {"role":"user","content":(
                    f"Analyze this market signal:\n\n"
                    f"Type: {signal.signal_type.value}\nSource: {signal.source}\n"
                    f"Headline: {signal.headline}\nContent: {signal.content}\n\n"
                    f"Known competitors: {', '.join(comp_names)}\n\n"
                    f"Return JSON: {{"
                    f'"sentiment": "very_positive|positive|neutral|negative|very_negative", '
                    f'"trend_direction": "rising|falling|stable|volatile", '
                    f'"priority": "low|medium|high|urgent", '
                    f'"competitors_mentioned": [str], '
                    f'"key_themes": [str], '
                    f'"immediate_implication": str, '
                    f'"confidence": 0.0-1.0'
                    f"}}"
                )},
            ],
            response_format={"type":"json_object"},
        )
        data = json.loads(resp.choices[0].message.content)
        return data

    # ── Step 3: Synthesize Insights (Claude Opus) ─────────────────────────────
    def synthesize_insights(self, signals: list[RawSignal], analyses: list[dict]) -> list[ProcessedInsight]:
        print(f"  🧠 Synthesizing strategic insights (Claude Opus)...")
        insights = []

        # Group by topic/theme for synthesis
        combined = "\n\n".join(
            f"[Signal {i+1}] Source: {sig.source} | {sig.headline}\n"
            f"Content: {sig.content[:300]}\n"
            f"Analysis: {json.dumps(an, indent=2)}"
            for i, (sig, an) in enumerate(zip(signals, analyses))
        )

        resp = self.claude.messages.create(
            model="claude-opus-4-20250514" if os.environ.get("ANTHROPIC_API_KEY") else "claude-3-haiku-20240307",
            max_tokens=2048,
            system=(
                "You are a chief strategy officer synthesizing market intelligence. "
                "Generate actionable strategic insights from multiple signals. "
                "Return JSON array only."
            ),
            messages=[{"role":"user","content":(
                f"Synthesize these market signals into 2-3 strategic insights:\n\n{combined}\n\n"
                f"Return JSON array:\n"
                f'[{{"topic": str, "headline": str, "summary": str, '
                f'"implication": str, "sentiment": str, "trend_direction": str, '
                f'"confidence": float, "priority": str, '
                f'"recommended_actions": [str], "competitors_mentioned": [str], "tags": [str]}}]'
            )}],
        )
        raw = resp.content[0].text.strip()
        raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        items = json.loads(raw)
        if isinstance(items, dict):
            items = list(items.values())[0]

        for item in items:
            try:
                insight = ProcessedInsight(
                    insight_id  = f"INS-{uuid.uuid4().hex[:8].upper()}",
                    signal_ids  = [s.signal_id for s in signals[:2]],
                    topic       = item.get("topic","General"),
                    headline    = item.get("headline",""),
                    summary     = item.get("summary",""),
                    implication = item.get("implication",""),
                    sentiment   = SentimentScore(item.get("sentiment","neutral")),
                    trend_direction = TrendDirection(item.get("trend_direction","stable")),
                    confidence  = float(item.get("confidence",0.7)),
                    priority    = AlertPriority(item.get("priority","medium")),
                    recommended_actions = item.get("recommended_actions",[]),
                    competitors_mentioned = item.get("competitors_mentioned",[]),
                    tags        = item.get("tags",[]),
                )
                insights.append(insight)
                self.governance.log_insight(insight.insight_id, insight.topic, "claude-opus")
            except Exception as e:
                print(f"  ⚠️  Failed to parse insight: {e}")

        return insights

    # ── Step 4: Update Competitor Profiles ────────────────────────────────────
    def update_competitor_profiles(self, signals: list[RawSignal], analyses: list[dict]) -> list[CompetitorProfile]:
        comp_map: dict[str, CompetitorProfile] = {c.name: c for c in COMPETITORS}

        for sig, an in zip(signals, analyses):
            for comp_name in an.get("competitors_mentioned",[]):
                if comp_name in comp_map:
                    comp = comp_map[comp_name]
                    comp.last_seen = sig.timestamp
                    comp.recent_moves.append(sig.headline[:80])
                    comp.recent_moves = comp.recent_moves[-5:]   # keep last 5

        return list(comp_map.values())

    # ── Step 5: Trend Report (Claude) ─────────────────────────────────────────
    def generate_trend_report(self, insights: list[ProcessedInsight], competitors: list[CompetitorProfile]) -> TrendReport:
        print(f"  📊 Generating trend report...")
        # Calculate overall market sentiment
        sentiment_map = {
            SentimentScore.VERY_POSITIVE:2, SentimentScore.POSITIVE:1,
            SentimentScore.NEUTRAL:0, SentimentScore.NEGATIVE:-1, SentimentScore.VERY_NEGATIVE:-2,
        }
        avg_sentiment = sum(sentiment_map[i.sentiment] for i in insights) / max(len(insights),1)
        if avg_sentiment >= 1: market_sentiment = SentimentScore.POSITIVE
        elif avg_sentiment <= -1: market_sentiment = SentimentScore.NEGATIVE
        else: market_sentiment = SentimentScore.NEUTRAL

        # LLM forecast
        insights_text = "\n".join(f"- {i.headline}: {i.implication[:100]}" for i in insights[:5])
        resp = self.claude.messages.create(
            model="claude-3-5-sonnet-20241022" if os.environ.get("ANTHROPIC_API_KEY") else "claude-3-haiku-20240307",
            max_tokens=512,
            system="You are a market forecaster. Write concise, actionable forecasts for business leaders.",
            messages=[{"role":"user","content":(
                f"Based on these market insights, write a 90-day market forecast (2-3 sentences):\n{insights_text}"
            )}],
        )
        forecast = resp.content[0].text

        # Extract opportunities & risks
        opps  = []
        risks = []
        for ins in insights:
            if ins.sentiment in [SentimentScore.POSITIVE, SentimentScore.VERY_POSITIVE]:
                opps.extend(ins.recommended_actions[:1])
            if ins.priority in [AlertPriority.HIGH, AlertPriority.URGENT]:
                risks.append(ins.headline)

        return TrendReport(
            report_id            = f"TRD-{uuid.uuid4().hex[:8].upper()}",
            period               = datetime.now().strftime("%Y-W%V"),
            topics_tracked       = TRACKED_TOPICS,
            top_insights         = insights[:5],
            competitor_activity  = [c for c in competitors if c.recent_moves],
            market_sentiment     = market_sentiment,
            key_opportunities    = opps[:3],
            key_risks            = risks[:3],
            forecast             = forecast,
        )

    # ── Main: Full Intelligence Run ───────────────────────────────────────────
    def run(self, signals: list[RawSignal] = None, topics: list[str] = None) -> dict:
        signals = signals or SAMPLE_SIGNALS
        topics  = topics  or TRACKED_TOPICS

        print(f"\n{'='*60}")
        print(f"🔭 Market Intelligence Agent")
        print(f"   Signals to process: {len(signals)}")
        print(f"   Topics tracked: {len(topics)}")
        print(f"{'='*60}")

        # Step 1: Relevance scoring (Groq — local, fast)
        relevant = self.score_relevance(signals, topics)

        # Step 2: Deep analysis per signal (OpenAI — reasoning)
        print(f"\n  🔬 Analyzing {len(relevant)} relevant signals (GPT-4o)...")
        analyses = []
        for sig in relevant:
            analysis = self.analyze_signal(sig, COMPETITORS)
            analyses.append(analysis)
            print(f"    ✅ {sig.signal_id}: {analysis.get('priority','?')} priority | {analysis.get('sentiment','?')}")

        # Step 3: Synthesize insights (Claude Opus)
        insights = self.synthesize_insights(relevant, analyses)

        # Step 4: Update competitor profiles
        updated_competitors = self.update_competitor_profiles(relevant, analyses)

        # Step 5: Generate report (Claude)
        report = self.generate_trend_report(insights, updated_competitors)

        # Print report
        print(f"\n{'='*60}")
        print(f"📊 MARKET INTELLIGENCE REPORT")
        print(f"   Period: {report.period} | Sentiment: {report.market_sentiment.value}")
        print(f"{'='*60}")
        print(f"\n🔮 90-Day Forecast:\n{report.forecast}")

        print(f"\n💡 Key Insights ({len(insights)}):")
        for ins in insights:
            print(f"  [{ins.priority.value.upper()}] {ins.headline}")
            print(f"  Implication: {ins.implication[:100]}")
            if ins.recommended_actions:
                print(f"  Action: {ins.recommended_actions[0]}")
            print()

        print(f"🏢 Competitor Activity:")
        for comp in updated_competitors:
            if comp.recent_moves:
                print(f"  {comp.name}: {comp.recent_moves[-1][:80]}")

        print(f"\n🚀 Opportunities:")
        for opp in report.key_opportunities:
            print(f"  • {opp}")

        print(f"\n⚠️  Risks:")
        for risk in report.key_risks:
            print(f"  • {risk}")

        lineage = self.governance.get_data_lineage()
        print(f"\n  📋 Audit: {lineage['total_operations']} operations across {len(lineage['sources_accessed'])} sources")

        return {
            "report_id"           : report.report_id,
            "period"              : report.period,
            "signals_processed"   : len(signals),
            "relevant_signals"    : len(relevant),
            "insights_generated"  : len(insights),
            "market_sentiment"    : report.market_sentiment.value,
            "forecast"            : report.forecast,
            "opportunities"       : report.key_opportunities,
            "risks"               : report.key_risks,
            "competitor_activity" : {c.name: c.recent_moves for c in updated_competitors if c.recent_moves},
            "audit_operations"    : lineage["total_operations"],
        }


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    agent = MarketIntelligenceAgent()
    result = agent.run()
    print(f"\n  ✅ Intelligence run complete. Report ID: {result['report_id']}")
