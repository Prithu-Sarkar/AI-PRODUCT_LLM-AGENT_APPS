# 🎧 Enterprise Customer Support Agent

## What It Does

A fully autonomous, multi-channel customer support agent that handles tier-1 queries end-to-end — from intent classification to CRM updates — with built-in PII protection, escalation logic, and a complete audit trail.

```
Customer Message (chat/email/ticket)
         │
         ▼
  ┌─────────────────┐
  │  PII Scrubber   │  ← Runs LOCALLY before any external API call
  │  (Groq / Local) │    Redacts: cards, SSNs, emails, phones
  └────────┬────────┘
           │
           ▼
  ┌─────────────────┐
  │  Intent &       │  ← Groq Llama (fast, local-safe)
  │  Sentiment      │    billing / technical / complaint / general
  │  Classifier     │    positive / neutral / negative / frustrated
  └────────┬────────┘
           │
     ┌─────┴──────┐
     │ Escalation │  ← Triggered by: "cancel", "refund", "manager",
     │  Check     │    "lawsuit", high frustration sentiment
     └─────┬──────┘
           │
    ┌──────┴───────┐
    │ NO ESCALATE  │                │ ESCALATE │
    ▼              ▼                ▼          ▼
┌────────┐  ┌──────────┐    ┌──────────────────┐
│ Claude │  │ OpenAI   │    │ Human Agent Queue │
│ Reply  │  │ CRM Tools│    │ (senior/urgent)   │
│ (safe, │  │ (actions)│    └──────────────────┘
│ empath)│  │          │
└────────┘  └──────────┘
  Zendesk + Salesforce sync → Audit Log
```

## Model Stack

| Role | Model | Why |
|---|---|---|
| PII Scrubbing | Groq / Local regex | Never send raw PII externally |
| Intent/Sentiment | Groq Llama 3.3 | Fast, cheap, local-safe |
| Customer Reply | Claude (Anthropic) | Safe, empathetic, context-aware |
| CRM Action Execution | OpenAI GPT-4o | Best tool-use / function calling |
| Fallback/Escalation | Rule engine | Deterministic safety net |

## Key Capabilities

- **Multi-channel**: Chat, email, ticketing system
- **PII redaction** before any external LLM call
- **Auto-escalation** on frustration, keywords, or premium tier rules
- **CRM integration**: Zendesk + Salesforce (mock, swap for real APIs)
- **Tool execution**: Refunds, ticket updates, follow-up emails
- **Complete audit trail**: Every decision logged with timestamp + actor

## Setup

```bash
pip install openai anthropic groq

export ANTHROPIC_API_KEY="sk-ant-..."
export OPENAI_API_KEY="sk-..."
export GROQ_API_KEY="gsk_..."
```

## Run

```bash
# Full demo with 3 test cases
python customer_support_agent.py

# Groq-only mode (no paid APIs needed for classification + fallback)
# Set only GROQ_API_KEY — Claude/OpenAI will gracefully degrade
```

## Extending to Production

1. **Real Zendesk**: Replace `ZendeskMock` with `zenpy` client
2. **Real Salesforce**: Use `simple_salesforce` library
3. **Real voice**: Integrate Twilio + Deepgram for phone channel
4. **Vector memory**: Add ChromaDB to recall past customer interactions
5. **Fine-tuned classifier**: Train on your ticket history for better intent accuracy

## Governance

Every action writes to the audit log with:
- Timestamp (UTC)
- Actor (which model / system made the decision)
- Action type
- Detail snippet
- PII detection flag

Human override is available at any point via `governance.human_override(ticket_id, reason)`.
