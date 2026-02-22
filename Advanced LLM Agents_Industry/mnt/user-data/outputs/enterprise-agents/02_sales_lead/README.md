# 🎯 AI Sales & Lead Qualification Agent

## What It Does

Automates the full top-of-funnel sales process — from first prospect touch to demo booked and CRM updated — without a human touching it until the right moment.

```
Incoming Lead (web form / chat / email)
          │
          ▼
  ┌──────────────────┐
  │  Engagement Bot  │  ← OpenAI/Groq: warm reply + extract intent
  │  (conversational)│    pain points, budget signals, urgency, authority
  └────────┬─────────┘
           │
           ▼
  ┌──────────────────────────────────────────────┐
  │              5-Dimension ICP Scoring          │
  │  Fit (30%) + Intent (25%) + Budget (20%)     │
  │  Authority (15%) + Timing (10%)              │
  └────────┬─────────────────────────────────────┘
           │
    ┌──────┴───────────────────────────┐
    │         Score-Based Routing       │
    │  ≥75 → SQL → Enterprise Rep      │
    │  50–74 → MQL → Mid-Market Rep    │
    │  30–49 → Qualified → SMB Rep     │
    │  <30 → Nurture → Email Sequence  │
    └──────┬──────────────────────────┘
           │
           ▼
  ┌────────────────────┐   ┌──────────────┐   ┌──────────────────┐
  │  Book Demo         │   │  CRM Update  │   │  Nurture Enroll  │
  │  (Calendly mock)   │   │  (Salesforce)│   │  (email seq.)    │
  └────────────────────┘   └──────────────┘   └──────────────────┘
                  ↓
             Audit Log (RBAC enforced)
```

## Scoring Dimensions

| Dimension | Weight | Signals |
|---|---|---|
| **ICP Fit** | 30% | Industry, company size, title, source |
| **Intent** | 25% | Pain points mentioned, urgency words |
| **Budget** | 20% | Budget range disclosed |
| **Authority** | 15% | Decision-maker vs. influencer |
| **Timing** | 10% | Immediate / this month / this quarter |

## Model Stack

| Role | Model | Why |
|---|---|---|
| Conversational intake | OpenAI GPT-4o / Groq | Warm engagement + structured extraction |
| Scoring engine | Rule-based + LLM assist | Deterministic, auditable, explainable |
| Workflow orchestration | OpenAI GPT-4o (tool-use) | Book demos, CRM updates, enrollments |
| Governance | Rules + RBAC | Only approved stages can trigger actions |

## Setup

```bash
pip install openai groq

export OPENAI_API_KEY="sk-..."
export GROQ_API_KEY="gsk_..."   # for --provider groq
```

## Run

```bash
# OpenAI (default)
python sales_lead_agent.py --provider openai

# Groq (free, open source)
python sales_lead_agent.py --provider groq
```

## Governance Features

- **RBAC**: Only SQL/MQL stage leads can have demos booked automatically
- **Audit log**: Every action (score, route, book, enroll) timestamped + actor tracked
- **Human handoff**: Score thresholds configurable; enterprise leads always get human review
- **No cold actions**: Agent only takes actions appropriate to the scoring stage

## Extending to Production

1. **Real CRM**: Replace `CRMMock` with `salesforce-api` or HubSpot SDK
2. **Real Calendar**: Replace `CalendarMock` with Calendly API or Google Calendar
3. **Email automation**: Integrate SendGrid/Mailchimp for nurture sequences
4. **Voice intake**: Add Twilio for inbound call lead capture
5. **Re-engagement**: Trigger re-scoring when lead revisits website (Segment events)
