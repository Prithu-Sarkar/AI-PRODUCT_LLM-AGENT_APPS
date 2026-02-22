# 🔭 Market Intelligence & Insights Agent

## What It Does

Continuously monitors news, social media, regulatory feeds, and competitor activity — automatically processing signals through a multi-model pipeline to produce strategic insights, competitor profiles, and 90-day market forecasts.

```
Data Ingestion Sources
  News APIs │ Social Listening │ SEC Filings │ Regulatory Feeds
            │
            ▼
  ┌─────────────────────────┐
  │  Relevance Scoring      │  ← Groq (local, secure)
  │  (Groq / Local LLM)     │    Never send proprietary signals to cloud
  │  Filter threshold: 0.6  │    until relevance confirmed
  └─────────┬───────────────┘
            │ Relevant signals only
            ▼
  ┌─────────────────────────┐
  │  Deep Signal Analysis   │  ← OpenAI GPT-4o (reasoning depth)
  │  (OpenAI GPT-4o)        │    sentiment, trend, competitor refs,
  │                         │    immediate business implication
  └─────────┬───────────────┘
            │
            ▼
  ┌─────────────────────────┐
  │  Strategic Synthesis    │  ← Claude Opus (strategic thinking)
  │  (Claude Opus)          │    cross-signal patterns, opportunities,
  │                         │    recommended actions
  └─────────┬───────────────┘
            │
            ▼
  ┌─────────────────────────────────────────┐
  │  Trend Report + Competitor Profiles     │
  │  + 90-Day Forecast (Claude)             │
  └─────────────────────────────────────────┘
  Full data lineage + compliance audit trail
```

## Signal Types Tracked

| Type | Examples |
|---|---|
| `news` | TechCrunch, Bloomberg, Reuters |
| `competitor` | Product launches, pricing changes, hiring |
| `regulatory` | EU AI Act, SEC filings, GDPR updates |
| `market_data` | Analyst reports, spend forecasts |
| `social` | LinkedIn trends, Reddit sentiment, Twitter |
| `earnings` | Quarterly reports, guidance updates |

## Model Stack

| Role | Model | Why |
|---|---|---|
| Relevance scoring | Groq Llama 3.3 | Fast, local — raw signals never leave secure perimeter |
| Signal analysis | OpenAI GPT-4o | Best reasoning for strategic implications |
| Synthesis + forecast | Claude Opus | Coherent multi-signal strategic narrative |
| Competitor tracking | Rules + GPT-4o | Entity extraction + profile maintenance |
| Audit compliance | Rule engine | Immutable data lineage for every operation |

## Output Artifacts

- **ProcessedInsight**: Per-topic insight with sentiment, trend, implication, recommended actions
- **CompetitorProfile**: Updated competitive landscape with recent moves
- **TrendReport**: Weekly executive summary with opportunities, risks, and 90-day forecast

## Setup

```bash
pip install openai anthropic groq

export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
export GROQ_API_KEY="gsk_..."
```

## Run

```bash
python market_intelligence_agent.py
```

## Custom Topics & Signals

```python
from market_intelligence_agent import MarketIntelligenceAgent, RawSignal, SignalType

agent = MarketIntelligenceAgent()

# Add custom signals (from your real data sources)
custom_signals = [
    RawSignal(
        signal_id="SIG-CUSTOM-001",
        signal_type=SignalType.COMPETITOR,
        source="Company Website",
        headline="Competitor X launches freemium tier",
        content="Full article text here...",
    )
]

# Custom topics
custom_topics = ["pricing strategy", "freemium competition", "customer churn risk"]

result = agent.run(signals=custom_signals, topics=custom_topics)
```

## Compliance & Governance

Every operation logs:
- Source accessed
- Data type
- Model used
- Timestamp
- Signal/insight IDs

The full data lineage report shows which sources contributed to each insight, meeting regulatory requirements for explainability and traceability.

## Extending to Production

1. **Real news APIs**: Integrate NewsAPI, Tavily, or Diffbot for live articles
2. **Social listening**: Connect Brandwatch, Sprout Social, or raw Twitter/Reddit APIs
3. **Streaming ingestion**: Use Kafka + local Llama for continuous signal processing
4. **Alerting**: Push urgent signals to Slack via webhook, email via SendGrid
5. **Scheduling**: Run nightly via Airflow, AWS EventBridge, or GitHub Actions cron
6. **Dashboard**: Feed insights into Grafana/Metabase for visual trend tracking
