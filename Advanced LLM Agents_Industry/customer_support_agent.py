"""
╔══════════════════════════════════════════════════════════════╗
║        ENTERPRISE CUSTOMER SUPPORT AGENT                     ║
║  Multi-channel autonomous support: chat, email, tickets      ║
╚══════════════════════════════════════════════════════════════╝

Model Stack:
  • Claude          → Safe, context-aware conversational replies
  • OpenAI GPT-4o   → Tool-use, action execution, CRM integration
  • Local/Groq      → PII scrubbing & compliance checks

Channels supported: Chat | Email | Ticket
Integrations:      Zendesk (mock) | Salesforce (mock) | Escalation Engine
"""

import os
import json
import re
import uuid
from datetime import datetime, timezone
from typing import Optional
from dataclasses import dataclass, field
from enum import Enum
from openai import OpenAI
from anthropic import Anthropic
from groq import Groq


# ── Enums & Constants ─────────────────────────────────────────────────────────
class Sentiment(str, Enum):
    POSITIVE  = "positive"
    NEUTRAL   = "neutral"
    NEGATIVE  = "negative"
    FRUSTRATED= "frustrated"

class Intent(str, Enum):
    BILLING      = "billing"
    TECHNICAL    = "technical"
    ACCOUNT      = "account"
    COMPLAINT    = "complaint"
    GENERAL      = "general"
    ESCALATION   = "escalation"

class TicketStatus(str, Enum):
    OPEN       = "open"
    IN_PROGRESS= "in_progress"
    ESCALATED  = "escalated"
    RESOLVED   = "resolved"

class Priority(str, Enum):
    LOW    = "low"
    MEDIUM = "medium"
    HIGH   = "high"
    URGENT = "urgent"

ESCALATION_TRIGGERS = ["refund", "lawsuit", "fraud", "cancel account", "speak to manager", "unacceptable", "terrible"]
PII_PATTERNS = [
    (r"\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b", "[CARD_REDACTED]"),   # Credit card
    (r"\b\d{3}-\d{2}-\d{4}\b",                         "[SSN_REDACTED]"),   # SSN
    (r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", "[EMAIL_REDACTED]"),
    (r"\b\d{10,11}\b",                                  "[PHONE_REDACTED]"), # Phone
]


# ── Data Models ───────────────────────────────────────────────────────────────
@dataclass
class CustomerProfile:
    customer_id: str
    name: str
    email: str
    tier: str = "standard"          # standard | premium | enterprise
    open_tickets: int = 0
    lifetime_value: float = 0.0
    account_status: str = "active"

@dataclass
class SupportTicket:
    ticket_id:    str
    customer_id:  str
    channel:      str
    subject:      str
    body:         str
    status:       TicketStatus = TicketStatus.OPEN
    priority:     Priority = Priority.MEDIUM
    intent:       Optional[Intent] = None
    sentiment:    Optional[Sentiment] = None
    resolution:   Optional[str] = None
    escalated_to: Optional[str] = None
    created_at:   str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    messages:     list = field(default_factory=list)

@dataclass
class AuditEntry:
    timestamp: str
    action: str
    actor: str
    ticket_id: str
    detail: str
    pii_detected: bool = False


# ── Governance / Audit Logger ─────────────────────────────────────────────────
class GovernanceLayer:
    """All agent decisions are logged here. Supports human override."""
    def __init__(self):
        self._log: list[AuditEntry] = []

    def record(self, action: str, actor: str, ticket_id: str, detail: str, pii: bool = False):
        entry = AuditEntry(
            timestamp=datetime.now(timezone.utc).isoformat(),
            action=action, actor=actor, ticket_id=ticket_id,
            detail=detail, pii_detected=pii,
        )
        self._log.append(entry)
        flag = "⚠️ PII" if pii else ""
        print(f"  📋 AUDIT [{entry.timestamp}] {actor} → {action}: {detail[:60]} {flag}")

    def human_override(self, ticket_id: str, override_reason: str):
        self.record("HUMAN_OVERRIDE", "human_agent", ticket_id, override_reason)
        print(f"  🔴 HUMAN OVERRIDE on ticket {ticket_id}: {override_reason}")

    def export(self) -> list[dict]:
        return [e.__dict__ for e in self._log]


# ── PII Scrubber (Local Compliance Model) ────────────────────────────────────
class PIIScrubber:
    """Runs locally — no raw PII sent to external LLMs."""
    def scrub(self, text: str) -> tuple[str, bool]:
        """Returns (scrubbed_text, pii_detected)."""
        found = False
        for pattern, replacement in PII_PATTERNS:
            if re.search(pattern, text):
                found = True
                text = re.sub(pattern, replacement, text)
        return text, found


# ── Mock CRM Integrations ─────────────────────────────────────────────────────
class ZendeskMock:
    def create_ticket(self, subject: str, body: str, priority: str) -> dict:
        return {"zendesk_id": f"ZD-{uuid.uuid4().hex[:6].upper()}", "status": "created"}

    def update_ticket(self, zendesk_id: str, status: str, note: str) -> dict:
        return {"zendesk_id": zendesk_id, "updated": True}

class SalesforceMock:
    def get_customer(self, customer_id: str) -> CustomerProfile:
        return CustomerProfile(
            customer_id=customer_id, name="Priya Sharma",
            email="priya@example.com", tier="premium",
            open_tickets=2, lifetime_value=12500.0,
        )
    def log_interaction(self, customer_id: str, channel: str, summary: str) -> dict:
        return {"sf_case_id": f"CASE-{uuid.uuid4().hex[:8].upper()}", "logged": True}


# ── OpenAI Tool Definitions (Action Execution) ───────────────────────────────
CRM_TOOLS = [
    {"type":"function","function":{
        "name": "lookup_customer",
        "description": "Retrieve customer profile from CRM by customer_id.",
        "parameters": {"type":"object","properties":{"customer_id":{"type":"string"}},"required":["customer_id"]},
    }},
    {"type":"function","function":{
        "name": "update_ticket_status",
        "description": "Update the support ticket status and add a note.",
        "parameters": {"type":"object","properties":{
            "ticket_id":{"type":"string"},"status":{"type":"string","enum":["open","in_progress","escalated","resolved"]},
            "note":{"type":"string"},
        },"required":["ticket_id","status","note"]},
    }},
    {"type":"function","function":{
        "name": "escalate_to_human",
        "description": "Escalate ticket to a human agent with priority level.",
        "parameters": {"type":"object","properties":{
            "ticket_id":{"type":"string"},"reason":{"type":"string"},
            "priority":{"type":"string","enum":["medium","high","urgent"]},
        },"required":["ticket_id","reason","priority"]},
    }},
    {"type":"function","function":{
        "name": "issue_refund",
        "description": "Process a refund for a customer. Requires ticket_id and amount.",
        "parameters": {"type":"object","properties":{
            "ticket_id":{"type":"string"},"amount":{"type":"number"},"reason":{"type":"string"},
        },"required":["ticket_id","amount","reason"]},
    }},
    {"type":"function","function":{
        "name": "send_follow_up_email",
        "description": "Send a follow-up or resolution email to the customer.",
        "parameters": {"type":"object","properties":{
            "customer_email":{"type":"string"},"subject":{"type":"string"},"body":{"type":"string"},
        },"required":["customer_email","subject","body"]},
    }},
]


# ── Customer Support Agent ────────────────────────────────────────────────────
class CustomerSupportAgent:
    def __init__(self, provider_conversation: str = "anthropic", provider_actions: str = "openai"):
        # Conversational: Claude (safe, empathetic)
        self.claude = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", ""))

        # Action execution: OpenAI (tool-use)
        self.openai = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", ""))

        # Compliance (local / Groq for PII-safe operations)
        self.groq = Groq(api_key=os.environ.get("GROQ_API_KEY", ""))
        self.groq_model = "llama-3.3-70b-versatile"

        self.scrubber   = PIIScrubber()
        self.governance = GovernanceLayer()
        self.zendesk    = ZendeskMock()
        self.salesforce = SalesforceMock()

    # ── Step 1: Classify Intent & Sentiment (Groq – local safe) ──────────────
    def classify_message(self, message: str) -> tuple[Intent, Sentiment]:
        response = self.groq.chat.completions.create(
            model=self.groq_model,
            messages=[
                {"role":"system","content":(
                    "Classify customer support messages. Return ONLY valid JSON: "
                    '{"intent": "billing|technical|account|complaint|general|escalation", '
                    '"sentiment": "positive|neutral|negative|frustrated"}'
                )},
                {"role":"user","content":f"Classify: {message}"},
            ],
        )
        raw = response.choices[0].message.content.strip()
        raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        data = json.loads(raw)
        return Intent(data["intent"]), Sentiment(data["sentiment"])

    # ── Step 2: Check escalation triggers ─────────────────────────────────────
    def needs_escalation(self, message: str, sentiment: Sentiment) -> bool:
        msg_lower = message.lower()
        if any(trigger in msg_lower for trigger in ESCALATION_TRIGGERS):
            return True
        if sentiment == Sentiment.FRUSTRATED:
            return True
        return False

    # ── Step 3: Generate empathetic reply (Claude) ────────────────────────────
    def generate_reply(self, ticket: SupportTicket, customer: CustomerProfile, clean_message: str) -> str:
        conversation_history = [
            {"role": m["role"], "content": m["content"]}
            for m in ticket.messages[-6:]  # last 3 turns
        ]
        system = f"""You are a senior customer support specialist at a premium SaaS company.
Customer: {customer.name} | Tier: {customer.tier} | Lifetime Value: ${customer.lifetime_value:,.0f}
Channel: {ticket.channel} | Ticket: {ticket.ticket_id}
Intent: {ticket.intent} | Sentiment: {ticket.sentiment}

Guidelines:
- Be warm, empathetic, and solution-focused
- For premium/enterprise customers, be especially attentive
- Never make promises you cannot keep
- Do NOT ask for sensitive data like passwords or card numbers
- If you cannot resolve, say you are escalating to a specialist
- Keep replies concise (under 150 words) unless technical detail is needed"""

        messages = conversation_history + [{"role": "user", "content": clean_message}]
        response = self.claude.messages.create(
            model="claude-opus-4-20250514" if os.environ.get("ANTHROPIC_API_KEY") else "claude-3-haiku-20240307",
            max_tokens=512,
            system=system,
            messages=messages,
        )
        return response.content[0].text

    # ── Step 4: Execute CRM Actions (OpenAI tool-use) ─────────────────────────
    def execute_actions(self, ticket: SupportTicket, customer: CustomerProfile, intent: Intent) -> list[dict]:
        actions_taken = []
        context = (
            f"Support ticket {ticket.ticket_id} for {customer.name} (tier={customer.tier}).\n"
            f"Intent: {intent.value} | Sentiment: {ticket.sentiment}\n"
            f"Message: {ticket.body[:200]}\n\n"
            f"Determine what CRM actions to take. Be conservative — only act when clearly appropriate."
        )
        messages = [
            {"role":"system","content":"You are an action-execution agent for customer support. Use tools to perform CRM actions."},
            {"role":"user","content":context},
        ]
        response = self.openai.chat.completions.create(
            model="gpt-4o",
            messages=messages,
            tools=CRM_TOOLS,
            tool_choice="auto",
        )
        msg = response.choices[0].message
        if not msg.tool_calls:
            return actions_taken

        for tc in msg.tool_calls:
            fn   = tc.function.name
            args = json.loads(tc.function.arguments)
            result = self._execute_tool(fn, args, ticket, customer)
            actions_taken.append({"tool": fn, "args": args, "result": result})
            self.governance.record(f"TOOL:{fn}", "openai_agent", ticket.ticket_id, str(args))

        return actions_taken

    def _execute_tool(self, name: str, args: dict, ticket: SupportTicket, customer: CustomerProfile) -> dict:
        if name == "lookup_customer":
            return self.salesforce.get_customer(args["customer_id"]).__dict__
        elif name == "update_ticket_status":
            ticket.status = TicketStatus(args["status"])
            return {"updated": True}
        elif name == "escalate_to_human":
            ticket.status = TicketStatus.ESCALATED
            ticket.escalated_to = f"human_agent_pool_{args['priority']}"
            return {"escalated": True, "queue": args["priority"]}
        elif name == "issue_refund":
            return {"refund_id": f"REF-{uuid.uuid4().hex[:8].upper()}", "amount": args["amount"], "status": "processed"}
        elif name == "send_follow_up_email":
            return {"email_sent": True, "to": args["customer_email"]}
        return {"error": f"Unknown tool: {name}"}

    # ── Main Entry: Handle Incoming Message ───────────────────────────────────
    def handle_message(self, customer_id: str, channel: str, subject: str, message: str) -> dict:
        print(f"\n{'='*60}")
        print(f"📨 Incoming [{channel.upper()}] from customer {customer_id}")
        print(f"{'='*60}")

        # PII scrub before anything hits external APIs
        clean_message, pii_found = self.scrubber.scrub(message)
        if pii_found:
            print(f"  🔒 PII detected and redacted before external processing")

        # Create ticket
        ticket = SupportTicket(
            ticket_id   = f"TKT-{uuid.uuid4().hex[:8].upper()}",
            customer_id = customer_id,
            channel     = channel,
            subject     = subject,
            body        = clean_message,
        )
        self.governance.record("TICKET_CREATED", "system", ticket.ticket_id, f"channel={channel}", pii_found)

        # Classify
        intent, sentiment = self.classify_message(clean_message)
        ticket.intent    = intent
        ticket.sentiment = sentiment
        print(f"  🎯 Intent: {intent.value} | Sentiment: {sentiment.value}")
        self.governance.record("CLASSIFIED", "groq_local", ticket.ticket_id, f"{intent.value}/{sentiment.value}")

        # Load customer from CRM
        customer = self.salesforce.get_customer(customer_id)
        print(f"  👤 Customer: {customer.name} ({customer.tier} tier)")

        # Check escalation
        if self.needs_escalation(clean_message, sentiment):
            ticket.status = TicketStatus.ESCALATED
            ticket.escalated_to = "senior_agent_queue"
            self.governance.record("ESCALATION_TRIGGERED", "system", ticket.ticket_id, "auto-escalation criteria met")
            print(f"  🚨 AUTO-ESCALATED to senior agent queue")
            reply = f"I can see this is a priority situation, {customer.name}. I'm connecting you with a senior specialist right now. Your ticket {ticket.ticket_id} is marked urgent."
        else:
            # Generate reply with Claude
            ticket.messages.append({"role": "user", "content": clean_message})
            reply = self.generate_reply(ticket, customer, clean_message)
            ticket.messages.append({"role": "assistant", "content": reply})
            self.governance.record("REPLY_GENERATED", "claude", ticket.ticket_id, reply[:80])
            print(f"  💬 Reply generated by Claude")

            # Execute CRM actions via OpenAI
            actions = self.execute_actions(ticket, customer, intent)
            if actions:
                print(f"  ⚙️  {len(actions)} CRM action(s) executed")

        # Log to Zendesk
        zd = self.zendesk.create_ticket(subject, clean_message, ticket.priority.value)
        self.governance.record("ZENDESK_SYNCED", "system", ticket.ticket_id, zd["zendesk_id"])

        # Log to Salesforce
        sf = self.salesforce.log_interaction(customer_id, channel, reply[:100])

        ticket.status = TicketStatus.RESOLVED if not ticket.escalated_to else TicketStatus.ESCALATED
        ticket.resolution = reply

        print(f"\n  ✅ Ticket {ticket.ticket_id} → {ticket.status.value}")
        print(f"\n  📣 Response to customer:\n  {reply}")

        return {
            "ticket_id"    : ticket.ticket_id,
            "status"       : ticket.status.value,
            "intent"       : intent.value,
            "sentiment"    : sentiment.value,
            "escalated"    : ticket.escalated_to is not None,
            "reply"        : reply,
            "zendesk_id"   : zd["zendesk_id"],
            "sf_case_id"   : sf["sf_case_id"],
            "pii_detected" : pii_found,
            "audit_entries": len(self.governance.export()),
        }


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    agent = CustomerSupportAgent()

    test_cases = [
        {
            "customer_id": "CUST-001",
            "channel": "chat",
            "subject": "Can't access my account",
            "message": "Hi, I've been trying to log in for the past hour and keep getting an error. This is really frustrating, I have an important presentation.",
        },
        {
            "customer_id": "CUST-002",
            "channel": "email",
            "subject": "Wrong charge on my account",
            "message": "I was charged $299 but should have been $99. I want a refund immediately or I'm cancelling my account and speaking to a manager.",
        },
        {
            "customer_id": "CUST-003",
            "channel": "chat",
            "subject": "General question",
            "message": "Can you tell me what integrations you support?",
        },
    ]

    for tc in test_cases:
        result = agent.handle_message(**tc)
        print(f"\n  📊 Summary: {json.dumps({k:v for k,v in result.items() if k not in ('reply','audit_entries')}, indent=2)}")
        print()
