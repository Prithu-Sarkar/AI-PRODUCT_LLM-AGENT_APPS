# 🏢 Enterprise LLM Agent Suite — Volume II (Agents 07–10)

Four industry-specific agents with production-grade external tooling, hybrid model architectures, and full governance layers. Each agent integrates domain-specific Python libraries alongside LLMs to meet the rigour expected in enterprise deployments.

---

## 📁 Structure

```
enterprise-agents-2/
│
├── 07_supply_chain/
│   ├── supply_chain_agent.py    ← Disruption monitoring, demand forecast, scenario sim
│   └── README.md
│
├── 08_ecommerce_personalization/
│   ├── ecommerce_agent.py       ← Real-time personalisation, bundles, cart recovery
│   └── README.md
│
├── 09_financial_risk/
│   ├── financial_risk_agent.py  ← VaR, CVaR, compliance, fraud detection
│   └── README.md
│
├── 10_education_curriculum/
│   ├── education_agent.py       ← FERPA-safe risk classification, adaptive learning
│   └── README.md
│
├── requirements.txt
└── README.md  ← you are here
```

---

## 🧰 External Tools Used (Beyond LLMs)

| Agent | Library | Purpose |
|---|---|---|
| Supply Chain | **Facebook Prophet** | Time-series demand forecasting |
| Supply Chain | **NetworkX** | Supplier risk graph, centrality |
| Supply Chain | **NumPy/Pandas** | Signal processing |
| E-Commerce | **sentence-transformers** | Semantic product similarity |
| E-Commerce | **scikit-learn** | Collaborative filtering |
| E-Commerce | **scipy.stats** | A/B test significance |
| Financial | **NumPy/SciPy** | VaR, CVaR, Sharpe, drawdown |
| Financial | **yfinance** | Real market data |
| Financial | **statsmodels** | Time-series risk modelling |
| Education | **scikit-learn** | Student clustering, decision trees |
| Education | **scipy.stats** | Bias detection (t-test, chi-squared) |
| Education | **sentence-transformers** | Content similarity matching |

All computationally sensitive or PII-containing operations run **locally** — never in cloud LLMs.

---

## 🔒 Governance by Agent

| Agent | Key Compliance | Human Override Triggers |
|---|---|---|
| **Supply Chain** | SAP/Oracle audit logs, OTIF SLAs | Rerouting, alternate supplier, expediting |
| **E-Commerce** | GDPR/CCPA consent, bias monitoring | Discounts >20%, high-value promotions |
| **Financial** | Basel III, MiFID II, Dodd-Frank | RED risk alerts, capital decisions, fraud freeze |
| **Education** | FERPA (US), GDPR (EU), IDEA | Critical risk classification, accommodation decisions |

---

## 🤖 Hybrid Model Architecture

```
┌────────────────────────────────────────────────────────────┐
│                   Shared Design Pattern                     │
│                                                            │
│  Local / Groq Layer         Cloud LLM Layer               │
│  ─────────────────          ────────────────              │
│  • PII scrubbing            • OpenAI GPT-4o               │
│  • Risk classification        - Tool-use & reasoning      │
│  • Statistical computation    - Structured output         │
│  • Sensitive data ops       • Claude Opus/Sonnet          │
│  • Real-time scoring          - Long-context policy       │
│  • Quantitative models        - Empathetic communication  │
│                                                            │
│  Domain Libraries (always local)                          │
│  Prophet · NetworkX · sklearn · scipy · yfinance          │
└────────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

```bash
pip install -r requirements.txt

export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
export GROQ_API_KEY="gsk_..."        # Free tier — works for all agents

# Supply Chain Control Tower
python 07_supply_chain/supply_chain_agent.py

# E-Commerce Personalisation
python 08_ecommerce_personalization/ecommerce_agent.py

# Financial Risk & Portfolio
python 09_financial_risk/financial_risk_agent.py

# Academic Intelligence
python 10_education_curriculum/education_agent.py
```

---

## 💰 Cost Guide

| Agent | Recommended Setup | Est. Cost/Run |
|---|---|---|
| Supply Chain | GPT-4o + Claude + Groq | ~$0.10–0.30 per disruption |
| E-Commerce | Groq (intent) + GPT-4o (bundles) + Claude (copy) | ~$0.002/session |
| Financial Risk | GPT-4o + Claude + local quant | ~$0.15–0.40 per analysis |
| Education | Groq (risk) + GPT-4o (analysis) + Claude (message) | ~$0.05–0.15/student |

**Free-only run**: Set only `GROQ_API_KEY` — all agents include Groq fallback paths.

---

## 🏭 Production Deployment

All agents are self-contained classes — wrap in FastAPI for REST deployment:

```python
from fastapi import FastAPI
from supply_chain_agent import SupplyChainControlTower

app = FastAPI()
tower = SupplyChainControlTower()

@app.post("/supply-chain/disruption")
def handle_disruption(event: dict):
    return tower.handle_disruption(event)
```

Docker, Cloud Run, Lambda — see individual agent READMEs for platform-specific guidance.
