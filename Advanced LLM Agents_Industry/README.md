# 🏢 Enterprise LLM Agent Suite

Six production-grade enterprise AI agents built on a hybrid model architecture — Claude for safe conversational interaction, OpenAI for deep reasoning and tool execution, and Groq/local LLMs for sensitive data handling and low-latency operations.

---

## 📁 Project Structure

```
enterprise-agents/
│
├── 01_customer_support/
│   ├── customer_support_agent.py   ← Multi-channel autonomous support
│   └── README.md
│
├── 02_sales_lead/
│   ├── sales_lead_agent.py         ← Lead scoring, routing, demo booking
│   └── README.md
│
├── 03_legal_compliance/
│   ├── legal_compliance_agent.py   ← Contract review, risk flagging
│   └── README.md
│
├── 04_operations_workflow/
│   ├── operations_workflow_agent.py ← Multi-step ops, alerts, reports
│   └── README.md
│
├── 05_virtual_reception/
│   ├── virtual_reception_agent.py  ← 24/7 booking, multi-language
│   └── README.md
│
├── 06_market_intelligence/
│   ├── market_intelligence_agent.py ← News → insights → forecasts
│   └── README.md
│
├── requirements.txt
├── .env.example
└── README.md  ← you are here
```

---

## 🏗️ Hybrid Model Architecture

Every agent follows the same design principle:

```
User-Facing Layer       Action Layer            Local/Safe Layer
─────────────────       ─────────────           ────────────────
Claude                  OpenAI GPT-4o           Groq / Local LLM
─────────────────       ─────────────           ────────────────
• Conversational        • Tool-use &            • PII scrubbing
• Empathetic replies      function calling      • Compliance checks
• Multi-language        • CRM/API actions       • Sensitive data ops
• Context retention     • Structured output     • Low-latency tasks
• Safe by default       • Deep reasoning        • On-premise control
```

---

## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Set API keys
cp .env.example .env
# Edit .env with your keys

# Run any agent
python 01_customer_support/customer_support_agent.py
python 02_sales_lead/sales_lead_agent.py
python 03_legal_compliance/legal_compliance_agent.py
python 04_operations_workflow/operations_workflow_agent.py --workflow daily
python 05_virtual_reception/virtual_reception_agent.py
python 06_market_intelligence/market_intelligence_agent.py
```

---

## 🤖 Agent Overview

### 1️⃣ Enterprise Customer Support Agent
**Purpose**: Autonomous tier-1 support across chat, email, and ticketing  
**Key features**: PII scrubbing, intent/sentiment classification, auto-escalation, CRM sync  
**Stack**: Groq (PII+classify) → Claude (reply) → GPT-4o (CRM actions)  
```bash
python 01_customer_support/customer_support_agent.py
```

### 2️⃣ AI Sales & Lead Qualification Agent
**Purpose**: Engage prospects, score leads (0-100), route to reps, book demos  
**Key features**: 5-dimension ICP scoring, RBAC governance, multi-queue routing  
**Stack**: OpenAI/Groq (conversation) → Scoring engine → OpenAI (workflow tools)  
```bash
python 02_sales_lead/sales_lead_agent.py --provider openai
```

### 3️⃣ Automated Legal & Compliance Review Agent
**Purpose**: Contract risk analysis across GDPR, HIPAA, SOC2, firm policy  
**Key features**: Clause extraction, prohibited term detection, evidence trail  
**Stack**: Groq (pre-screen) → GPT-4o (clauses) → Claude Opus (compliance)  
```bash
python 03_legal_compliance/legal_compliance_agent.py
```

### 4️⃣ Automated Operations & Workflow Agent
**Purpose**: Multi-step operational workflows: reports, alerts, incident response  
**Key features**: LLM planning, human approval gate, governance on destructive actions  
**Stack**: GPT-4o (planning + tools) → Notification/report services  
```bash
python 04_operations_workflow/operations_workflow_agent.py --workflow daily
python 04_operations_workflow/operations_workflow_agent.py --workflow incident
```

### 5️⃣ Virtual Reception & Appointment Agent
**Purpose**: 24/7 reception: book, reschedule, cancel in 5 languages  
**Key features**: Emergency escalation, VIP routing, calendar integration  
**Stack**: Groq (intent+lang detect) → Claude (conversation) → Calendar system  
```bash
python 05_virtual_reception/virtual_reception_agent.py
```

### 6️⃣ Market Intelligence & Insights Agent
**Purpose**: Monitor signals → filter → analyze → strategic insights + forecast  
**Key features**: Competitor tracking, multi-source fusion, 90-day forecast  
**Stack**: Groq (relevance filter) → GPT-4o (analysis) → Claude Opus (synthesis)  
```bash
python 06_market_intelligence/market_intelligence_agent.py
```

---

## 🛡️ Governance Design Principles

All six agents implement these patterns:

### 1. Safety & Audit Layer
Every significant action generates an immutable log entry with:
- Timestamp (UTC)
- Actor (which model / system)
- Action type
- Input/output detail
- PII detection flags

### 2. Human Override
All agents support human override / approval gates for:
- Sensitive data operations
- Destructive actions (delete, rollback)
- Escalation to human queue

### 3. PII-First Architecture
- Raw user data is scrubbed **before** reaching any external LLM
- Groq/local models handle sensitive classification tasks
- Cloud LLMs only receive redacted or pre-screened data

### 4. Deterministic Safety Nets
Critical decisions (escalation, prohibited terms, jurisdiction) use rule-based checks — not subject to LLM hallucination:
- Emergency keyword detection
- Prohibited contract terms
- RBAC action gates

---

## 🔐 Environment Variables

```bash
# Required for full functionality
OPENAI_API_KEY=sk-...           # GPT-4o — tool-use, deep reasoning
ANTHROPIC_API_KEY=sk-ant-...    # Claude — conversation, compliance
GROQ_API_KEY=gsk_...            # Groq — local-safe, fast, free tier

# Optional providers
GOOGLE_API_KEY=AIza...          # Gemini (alternative to OpenAI)
```

**Minimum viable setup** (free tier only):
```bash
export GROQ_API_KEY="gsk_..."
```
All agents degrade gracefully — Claude/OpenAI calls fall back to Groq where possible.

---

## 💰 Cost Guide

| Agent | Recommended Setup | Est. Cost/Day |
|---|---|---|
| Customer Support | Groq (classify) + Claude (reply) | ~$0.50–2.00 for 500 tickets |
| Sales Lead | Groq only for dev | Free; GPT-4o in prod ~$0.02/lead |
| Legal Review | GPT-4o + Claude Opus | ~$0.20–1.00/contract |
| Operations | GPT-4o + rules | ~$0.05–0.20/workflow run |
| Virtual Reception | Groq + Claude | ~$0.001/conversation turn |
| Market Intelligence | Full stack | ~$0.30–1.00/daily report |

**Dev tip**: Set `GROQ_API_KEY` only and run all agents — Groq's free tier handles most demo workloads.

---

## 🏭 Production Deployment

### Option 1: FastAPI Microservices
Each agent is a self-contained class — wrap any in a FastAPI endpoint:
```python
from fastapi import FastAPI
from customer_support.customer_support_agent import CustomerSupportAgent

app = FastAPI()
agent = CustomerSupportAgent()

@app.post("/support/message")
def handle_message(req: dict):
    return agent.handle_message(**req)
```

### Option 2: Docker
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Option 3: Serverless (AWS Lambda / GCP Cloud Run)
Each agent function is stateless and works well in serverless containers. Use managed secrets (AWS Secrets Manager / GCP Secret Manager) for API keys.

---

## ⚠️ Disclaimers

- **Legal Agent**: AI findings supplement, not replace, qualified legal counsel
- **Market Intelligence**: Forward-looking statements are probabilistic, not guaranteed  
- **Virtual Reception**: Always maintain human emergency fallback for healthcare use
- **All agents**: Validate in staging before production deployment
