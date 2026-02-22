# 📞 Virtual Reception & Appointment Agent

## What It Does

A 24/7 AI receptionist that handles appointment booking, rescheduling, and cancellations across chat and phone channels — in multiple languages — with automatic escalation to human agents for emergencies and complex situations.

```
Incoming Call / Chat
          │
          ▼
  ┌────────────────────────┐
  │  Intent + Language     │  ← Groq (fast, low-latency, PII-safe)
  │  Detector              │    language: en/es/hi/fr/zh
  └────────────┬───────────┘    intent: booking/emergency/reschedule
               │
    ┌──────────┴──────────┐
    │ Emergency Check     │  ← Deterministic keywords, always-on
    │ "chest pain"/"urgent"│   IMMEDIATE escalation to human
    └──────────┬──────────┘
               │
    ┌──────────┴────────────────────────────┐
    │         Claude Receptionist           │  Natural conversation
    │         (multi-language, contextual)  │  in caller's language
    │                                       │  
    │  • Collects: name, date, reason       │
    │  • Shows available slots              │
    │  • Confirms booking                   │
    └──────────┬────────────────────────────┘
               │
    ┌──────────┴───────────┐
    │  Calendar System     │  Books, cancels, reschedules
    │  (Google Cal / mock) │  Sends confirmation + reminders
    └──────────┬───────────┘
               │
    ┌──────────┴──────────────────┐
    │  Escalation Manager         │
    │  Emergency → <2 min wait    │
    │  VIP → priority queue       │
    │  Repeated fail → supervisor │
    └─────────────────────────────┘
```

## Escalation Triggers

| Trigger | Reason | Action |
|---|---|---|
| Emergency keywords | "chest pain", "can't breathe", "bleeding" | Immediate human + 112/911 prompt |
| VIP customer flag | `is_vip=True` | Priority human queue |
| > 8 turns unresolved | Complexity | Route to senior advisor |
| Complaint language | "manager", "unacceptable" | Escalation + follow-up call |

## Language Support

Built-in support for: **English, Spanish, Hindi, French, Chinese**

Claude automatically detects the caller's language and responds in-kind. Add more languages by extending `GREETINGS` and `CONFIRMATION_TEMPLATES` dictionaries.

## Model Stack

| Role | Model | Why |
|---|---|---|
| Language + intent detection | Groq Llama 3.3 | Sub-200ms latency, no PII leaves locally |
| Conversational reception | Claude 3.5 Sonnet | Natural, warm multi-language conversation |
| Emergency routing | Deterministic rules | 100% reliable, zero hallucination risk |
| Structured booking | Calendar system | Atomic, no LLM involved in actual booking write |

## Setup

```bash
pip install anthropic groq openai

export ANTHROPIC_API_KEY="sk-ant-..."
export GROQ_API_KEY="gsk_..."
export OPENAI_API_KEY="sk-..."   # optional fallback
```

## Run

```bash
python virtual_reception_agent.py
```

Three scenarios auto-run:
1. Normal appointment booking (English)
2. Emergency escalation
3. Cancellation request (Spanish)

## Custom Deployment

```python
from virtual_reception_agent import VirtualReceptionAgent

agent = VirtualReceptionAgent(
    business_name="Dr. Shah's Dental Clinic"
)

# Integrate with your chat widget / phone system
session = agent.start_session(channel="web_chat")
reply = agent.handle_message(session, user_input)
```

## Extending to Production

1. **Phone integration**: Wrap with Twilio + Deepgram STT for real phone calls
2. **Real calendar**: Connect Google Calendar API or Microsoft Bookings
3. **CRM sync**: Write bookings to Salesforce/HubSpot patient records
4. **SMS reminders**: Send confirmation + 24h reminder via Twilio SMS
5. **Voice TTS**: Use ElevenLabs or Azure TTS for phone response synthesis
6. **Custom business hours**: Add availability rules per provider/day
