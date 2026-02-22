# 🏭 Supply Chain Control Tower Agent (SCM)

## What It Does

A real-time supply chain intelligence platform that monitors disruptions, forecasts demand, models supplier network risk, runs cost-vs-time scenario simulations, and executes mitigation workflows — all with full audit governance for human-in-the-loop oversight.

```
External Events / ERP Signals
  Port alerts │ Supplier feeds │ Weather APIs │ Market data
              │
              ▼
  ┌───────────────────────────┐
  │  Disruption Classifier    │  ← Groq / Local LLM
  │  (Groq — local safe)      │    Sensitive ERP data never leaves
  │  type, severity, impact   │    secure perimeter until classified
  └──────────┬────────────────┘
             │
    ┌────────┴────────────────────────────────────┐
    │                                             │
    ▼                                             ▼
┌─────────────────────────┐        ┌──────────────────────────┐
│  Demand Forecasting     │        │  Supplier Risk Graph      │
│  (Facebook Prophet)     │        │  (NetworkX)               │
│  - Time-series per SKU  │        │  - Tier 1/2/3 mapping     │
│  - Safety stock calc    │        │  - Centrality analysis    │
│  - 95% CI bounds        │        │  - Single-POF detection   │
└─────────────────────────┘        └──────────────────────────┘
             │
             ▼
  ┌───────────────────────────────────────┐
  │  Scenario Simulation (GPT-4o)         │
  │  3 scenarios: cost vs time trade-off  │
  │  - Reroute via air (+$85K, -12d)     │
  │  - Activate alternate supplier (+$20K)│
  │  - Increase safety stock buffer       │
  └──────────────┬────────────────────────┘
                 │
                 ▼
  ┌───────────────────────────────────────┐
  │  Policy & SLA Interpretation          │  ← Claude Opus
  │  (Claude — long context)              │    Contract clauses,
  │  Force majeure, penalties,            │    force majeure analysis,
  │  supplier communications              │    regulatory compliance
  └──────────────┬────────────────────────┘
                 │
    ┌────────────┴──────────────────┐
    │  Governance Gate              │  HIGH-COST actions require
    │  (Approval for rerouting,     │  human approval before execution
    │   alt supplier activation)    │
    └────────────┬──────────────────┘
                 │
                 ▼
  ┌───────────────────────────────────────┐
  │  Execution Workflow (GPT-4o tools)    │
  │  → ERP inventory query               │
  │  → Open PO status                    │
  │  → Demand forecast per SKU           │
  │  → Supplier risk scores              │
  │  → OTIF metrics                      │
  └───────────────────────────────────────┘
```

## External Libraries

| Library | Purpose | Install |
|---|---|---|
| **Facebook Prophet** | Production time-series demand forecasting | `pip install prophet` |
| **NetworkX** | Supplier dependency graph + centrality analysis | `pip install networkx` |
| **NumPy / Pandas** | Signal processing, statistical calculations | `pip install numpy pandas` |
| Google OR-Tools | Route optimisation (optional extension) | `pip install ortools` |

Both Prophet and NetworkX degrade gracefully — agent runs with fallback logic if not installed.

## Model Stack

| Role | Model | Why |
|---|---|---|
| Disruption classification | Groq Llama 3.3 | ERP/supplier data never sent to cloud raw |
| Scenario simulation | OpenAI GPT-4o | Multi-step cost/time reasoning |
| SLA/contract interpretation | Claude Opus | 200K context window for full contract text |
| Demand forecasting | Prophet (local) | Industry-standard time-series algorithm |
| Supplier risk graph | NetworkX (local) | Deterministic graph analysis, no LLM needed |

## Key KPIs Tracked

- **OTIF** (On-Time-In-Full) — industry standard, target 95%
- **Safety Stock** — 95% service level (z=1.65 × σ × √lead_time)
- **Supplier Risk Score** — composite: geopolitical + concentration + utilisation
- **Network Centrality** — identifies suppliers whose failure cascades through Tiers 1-3
- **Cost vs Time Trade-off** — every scenario quantified in USD + days + CO₂ kg

## Governance

Actions requiring human approval before execution:
- `reroute_shipment` — significant cost impact
- `activate_alternate_supplier` — contract implications
- `expedite_production` — overtime/premium costs

Every action writes an immutable audit entry (timestamp, actor, entity, detail).

## Setup

```bash
pip install openai anthropic groq numpy pandas prophet networkx

export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
export GROQ_API_KEY="gsk_..."
```

## Run

```bash
python supply_chain_agent.py
```

Two disruptions are simulated:
1. Port of Shanghai closure (typhoon)
2. Tier-1 semiconductor supplier capacity reduction

## Extending to Production

1. **SAP IBP**: Replace `ERPConnector` with `pyrfc` (SAP BAPI calls) or SAP OData APIs
2. **Oracle SCM**: Use Oracle Cloud REST APIs for PO/inventory data
3. **Blue Yonder**: Connect Luminate Control Tower APIs for real-time signals
4. **Real forecasting data**: Feed actual POS + e-commerce demand signals into Prophet
5. **Route optimisation**: Add Google OR-Tools for actual lane cost minimisation
6. **Streaming**: Kafka consumer for real-time port/customs/weather event feeds
