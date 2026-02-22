"""
╔══════════════════════════════════════════════════════════════╗
║          AI SALES & LEAD QUALIFICATION AGENT                 ║
║  Engage prospects, score leads, schedule demos, update CRM   ║
╚══════════════════════════════════════════════════════════════╝

Model Stack:
  • Claude / OpenAI → Conversational engagement & lead scoring
  • Groq (local)    → Workflow orchestration & CRM actions
  • Rules Engine    → Governance, RBAC, audit logs

Pipeline:
  Intake → Score → Route → Schedule → CRM Update → Nurture
"""

import os
import json
import uuid
from datetime import datetime, timezone, timedelta
from typing import Optional
from dataclasses import dataclass, field
from enum import Enum
from openai import OpenAI
from groq import Groq


# ── Enums ─────────────────────────────────────────────────────────────────────
class LeadStage(str, Enum):
    RAW         = "raw"
    QUALIFIED   = "qualified"
    MQL         = "mql"          # Marketing Qualified Lead
    SQL         = "sql"          # Sales Qualified Lead
    DEMO_BOOKED = "demo_booked"
    NURTURE     = "nurture"
    DISQUALIFIED= "disqualified"

class LeadSource(str, Enum):
    WEBSITE_FORM  = "website_form"
    CHAT_WIDGET   = "chat_widget"
    EMAIL_INBOUND = "email_inbound"
    LINKEDIN      = "linkedin"
    REFERRAL      = "referral"
    EVENT         = "event"

class BudgetRange(str, Enum):
    UNKNOWN      = "unknown"
    UNDER_10K    = "under_10k"
    TEN_50K      = "10k_50k"
    FIFTY_200K   = "50k_200k"
    OVER_200K    = "over_200k"

class Urgency(str, Enum):
    EXPLORING = "exploring"
    QUARTER   = "this_quarter"
    MONTH     = "this_month"
    IMMEDIATE = "immediate"


# ── Data Models ───────────────────────────────────────────────────────────────
@dataclass
class LeadProfile:
    lead_id:      str
    name:         str
    email:        str
    company:      str
    title:        str
    phone:        str = ""
    company_size: str = "unknown"
    industry:     str = "unknown"
    source:       LeadSource = LeadSource.WEBSITE_FORM
    budget:       BudgetRange = BudgetRange.UNKNOWN
    urgency:      Urgency = Urgency.EXPLORING
    pain_points:  list = field(default_factory=list)
    stage:        LeadStage = LeadStage.RAW
    score:        float = 0.0
    assigned_rep: Optional[str] = None
    created_at:   str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

@dataclass
class ScoringResult:
    lead_id:         str
    total_score:     float          # 0-100
    fit_score:       float          # ICP fit
    intent_score:    float          # buying signals
    authority_score: float          # decision-maker level
    budget_score:    float          # budget alignment
    timing_score:    float          # urgency
    stage:           LeadStage
    routing:         str            # which rep / queue
    reasoning:       str
    next_action:     str

@dataclass
class MeetingSlot:
    date:     str
    time:     str
    duration: int   # minutes
    rep:      str
    link:     str

@dataclass
class AuditLog:
    entries: list = field(default_factory=list)
    def add(self, action: str, actor: str, lead_id: str, detail: str):
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "action": action, "actor": actor,
            "lead_id": lead_id, "detail": detail,
        }
        self.entries.append(entry)
        print(f"  📋 [{action}] {actor}: {detail[:70]}")


# ── ICP (Ideal Customer Profile) Configuration ────────────────────────────────
ICP_CONFIG = {
    "target_industries":   ["SaaS", "FinTech", "Healthcare", "E-commerce", "Manufacturing"],
    "target_company_sizes":["51-200", "201-1000", "1001-5000", "5000+"],
    "target_titles":       ["CTO", "VP Engineering", "Head of Product", "CEO", "COO", "Director"],
    "min_budget":          "10k_50k",
    "disqualify_if":       ["student", "freelancer", "unemployed"],
}

REP_ROUTING = {
    "enterprise":  {"rep": "alice_wang", "threshold": 75},
    "mid_market":  {"rep": "bob_chen",   "threshold": 50},
    "smb":         {"rep": "carol_patel","threshold": 30},
    "nurture":     {"rep": "crm_automation", "threshold": 0},
}


# ── Mock CRM ──────────────────────────────────────────────────────────────────
class CRMMock:
    def __init__(self):
        self._leads: dict[str, LeadProfile] = {}

    def upsert_lead(self, lead: LeadProfile) -> dict:
        self._leads[lead.lead_id] = lead
        return {"crm_id": f"CRM-{lead.lead_id}", "status": "upserted"}

    def get_lead(self, lead_id: str) -> Optional[LeadProfile]:
        return self._leads.get(lead_id)

    def assign_rep(self, lead_id: str, rep: str) -> dict:
        if lead_id in self._leads:
            self._leads[lead_id].assigned_rep = rep
        return {"assigned": rep, "lead_id": lead_id}

    def all_leads(self) -> list[LeadProfile]:
        return list(self._leads.values())


# ── Calendar / Scheduling (Mock) ──────────────────────────────────────────────
class CalendarMock:
    def get_available_slots(self, rep: str, days_ahead: int = 3) -> list[MeetingSlot]:
        slots = []
        base = datetime.now(timezone.utc) + timedelta(days=1)
        for i in range(days_ahead):
            day = base + timedelta(days=i)
            for hour in [10, 14, 16]:
                slots.append(MeetingSlot(
                    date=day.strftime("%Y-%m-%d"),
                    time=f"{hour:02d}:00",
                    duration=30,
                    rep=rep,
                    link=f"https://calendly.com/{rep}/{uuid.uuid4().hex[:8]}",
                ))
        return slots

    def book_slot(self, slot: MeetingSlot, lead: LeadProfile) -> dict:
        return {
            "booking_id": f"BK-{uuid.uuid4().hex[:8].upper()}",
            "datetime"  : f"{slot.date} {slot.time}",
            "rep"       : slot.rep,
            "lead_email": lead.email,
            "link"      : slot.link,
            "confirmed" : True,
        }


# ── OpenAI Tools for Workflow Orchestration ───────────────────────────────────
SALES_TOOLS = [
    {"type":"function","function":{
        "name": "score_lead",
        "description": "Score a lead against ICP and return score + routing decision.",
        "parameters": {"type":"object","properties":{
            "lead_id":{"type":"string"},
            "company_size":{"type":"string"},
            "title":{"type":"string"},
            "industry":{"type":"string"},
            "budget":{"type":"string"},
            "urgency":{"type":"string"},
        },"required":["lead_id","company_size","title","industry"]},
    }},
    {"type":"function","function":{
        "name": "check_calendar_availability",
        "description": "Get available meeting slots for a sales rep.",
        "parameters": {"type":"object","properties":{
            "rep_id":{"type":"string"},
            "days_ahead":{"type":"integer","default":3},
        },"required":["rep_id"]},
    }},
    {"type":"function","function":{
        "name": "book_demo",
        "description": "Book a product demo meeting for a lead.",
        "parameters": {"type":"object","properties":{
            "lead_id":{"type":"string"},
            "rep_id":{"type":"string"},
            "preferred_date":{"type":"string"},
        },"required":["lead_id","rep_id"]},
    }},
    {"type":"function","function":{
        "name": "update_crm",
        "description": "Update lead stage, score, and notes in CRM.",
        "parameters": {"type":"object","properties":{
            "lead_id":{"type":"string"},
            "stage":{"type":"string"},
            "score":{"type":"number"},
            "notes":{"type":"string"},
        },"required":["lead_id","stage"]},
    }},
    {"type":"function","function":{
        "name": "enroll_nurture_sequence",
        "description": "Enroll lead in email nurture campaign.",
        "parameters": {"type":"object","properties":{
            "lead_id":{"type":"string"},
            "sequence_type":{"type":"string","enum":["educational","product_tips","case_studies","re_engagement"]},
        },"required":["lead_id","sequence_type"]},
    }},
]


# ── Sales & Lead Qualification Agent ─────────────────────────────────────────
class SalesLeadAgent:
    def __init__(self, provider: str = "openai"):
        self.provider = provider
        if provider == "openai":
            self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
            self.model  = "gpt-4o"
        else:
            self.client = Groq(api_key=os.environ["GROQ_API_KEY"])
            self.model  = "llama-3.3-70b-versatile"

        self.crm      = CRMMock()
        self.calendar = CalendarMock()
        self.audit    = AuditLog()

    # ── Conversational Intake: Engage prospect ────────────────────────────────
    def engage_prospect(self, lead: LeadProfile, incoming_message: str) -> tuple[str, dict]:
        """Generate conversational reply + extract structured info from conversation."""
        extraction_prompt = f"""
You are a friendly, consultative sales development representative.

Lead Info: {lead.name} | {lead.title} at {lead.company} | Source: {lead.source.value}

Their message: "{incoming_message}"

1. Reply warmly and ask 1-2 qualifying questions to understand:
   - Their main pain point / challenge
   - Company size and current solution
   - Budget range and timeline
   - Decision-making process

2. Also extract any information already available from the message.

Return JSON:
{{
  "reply": "your warm conversational reply",
  "extracted": {{
    "pain_points": [],
    "budget_signal": "unknown|under_10k|10k_50k|50k_200k|over_200k",
    "urgency_signal": "exploring|this_quarter|this_month|immediate",
    "company_size_signal": "unknown|1-10|11-50|51-200|201-1000|1001+",
    "authority_signal": "unknown|influencer|champion|decision_maker"
  }}
}}"""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role":"system","content":"You are an expert B2B sales development rep. Always respond with valid JSON only."},
                {"role":"user","content":extraction_prompt},
            ],
            response_format={"type":"json_object"} if "gpt" in self.model else None,
        )
        raw = response.choices[0].message.content.strip()
        raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        data = json.loads(raw)
        return data["reply"], data.get("extracted", {})

    # ── Lead Scoring ──────────────────────────────────────────────────────────
    def score_lead(self, lead: LeadProfile) -> ScoringResult:
        """Multi-dimensional ICP scoring (0-100)."""
        # Fit Score: How well does the company match ICP?
        fit = 0.0
        if lead.industry in ICP_CONFIG["target_industries"]:         fit += 25
        if lead.company_size in ICP_CONFIG["target_company_sizes"]:  fit += 25
        if any(t in lead.title for t in ["VP","Head","Director","CTO","CEO","COO"]): fit += 20
        if not any(d in lead.title.lower() for d in ICP_CONFIG["disqualify_if"]):   fit += 10
        if lead.source in [LeadSource.REFERRAL, LeadSource.EVENT]:   fit += 20

        # Intent Score: Buying signals
        intent = 0.0
        if lead.urgency == Urgency.IMMEDIATE:  intent = 100
        elif lead.urgency == Urgency.MONTH:    intent = 75
        elif lead.urgency == Urgency.QUARTER:  intent = 50
        else:                                  intent = 20
        if len(lead.pain_points) >= 2:         intent = min(intent + 15, 100)

        # Budget Score
        budget_map = {
            BudgetRange.OVER_200K:  100,
            BudgetRange.FIFTY_200K: 80,
            BudgetRange.TEN_50K:    60,
            BudgetRange.UNDER_10K:  30,
            BudgetRange.UNKNOWN:    20,
        }
        budget = float(budget_map.get(lead.budget, 20))

        # Authority Score
        authority = 70.0
        if any(t in lead.title for t in ["CEO","CTO","CFO","COO"]):             authority = 100
        elif any(t in lead.title for t in ["VP","Head","Director"]):             authority = 85
        elif any(t in lead.title for t in ["Manager","Lead","Senior"]):          authority = 60
        else:                                                                    authority = 40

        # Timing Score
        timing = float({Urgency.IMMEDIATE:100, Urgency.MONTH:75, Urgency.QUARTER:50, Urgency.EXPLORING:20}.get(lead.urgency, 20))

        total = (fit * 0.30 + intent * 0.25 + budget * 0.20 + authority * 0.15 + timing * 0.10)

        # Determine stage & routing
        if total >= 75:
            stage   = LeadStage.SQL
            routing = REP_ROUTING["enterprise"]["rep"]
        elif total >= 50:
            stage   = LeadStage.MQL
            routing = REP_ROUTING["mid_market"]["rep"]
        elif total >= 30:
            stage   = LeadStage.QUALIFIED
            routing = REP_ROUTING["smb"]["rep"]
        else:
            stage   = LeadStage.NURTURE
            routing = REP_ROUTING["nurture"]["rep"]

        reasoning = (
            f"Fit={fit:.0f}/100, Intent={intent:.0f}/100, Budget={budget:.0f}/100, "
            f"Authority={authority:.0f}/100, Timing={timing:.0f}/100 → Total={total:.1f}"
        )
        next_action = {
            LeadStage.SQL:       "Book product demo immediately",
            LeadStage.MQL:       "Send case study + book exploratory call",
            LeadStage.QUALIFIED: "Send pricing deck + follow up in 48h",
            LeadStage.NURTURE:   "Enroll in educational email sequence",
        }.get(stage, "Review manually")

        return ScoringResult(
            lead_id=lead.lead_id, total_score=round(total, 1),
            fit_score=fit, intent_score=intent, authority_score=authority,
            budget_score=budget, timing_score=timing, stage=stage,
            routing=routing, reasoning=reasoning, next_action=next_action,
        )

    # ── Workflow Orchestration (OpenAI tool-use) ──────────────────────────────
    def orchestrate_workflow(self, lead: LeadProfile, scoring: ScoringResult) -> list[dict]:
        """Execute post-scoring workflow: schedule, CRM update, nurture enrollment."""
        actions = []
        context = (
            f"Lead {lead.name} ({lead.title} at {lead.company}) scored {scoring.total_score}/100.\n"
            f"Stage: {scoring.stage.value} | Routing to: {scoring.routing}\n"
            f"Next action: {scoring.next_action}\n\n"
            f"Execute appropriate workflow actions based on the lead stage."
        )
        messages = [
            {"role":"system","content":"You are a sales workflow automation agent. Use tools to execute the correct actions."},
            {"role":"user","content":context},
        ]
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=SALES_TOOLS,
            tool_choice="auto",
        )
        msg = response.choices[0].message

        if not msg.tool_calls:
            return actions

        for tc in msg.tool_calls:
            fn   = tc.function.name
            args = json.loads(tc.function.arguments)
            result = self._run_tool(fn, args, lead, scoring)
            actions.append({"tool": fn, "args": args, "result": result})
            self.audit.add(f"TOOL:{fn}", "openai_orchestrator", lead.lead_id, str(args)[:80])

        return actions

    def _run_tool(self, name: str, args: dict, lead: LeadProfile, scoring: ScoringResult) -> dict:
        if name == "check_calendar_availability":
            slots = self.calendar.get_available_slots(args.get("rep_id", scoring.routing))
            return {"slots": [f"{s.date} {s.time}" for s in slots[:3]]}
        elif name == "book_demo":
            slots = self.calendar.get_available_slots(args.get("rep_id", scoring.routing))
            if slots:
                booking = self.calendar.book_slot(slots[0], lead)
                lead.stage = LeadStage.DEMO_BOOKED
                return booking
        elif name == "update_crm":
            lead.stage = LeadStage(args.get("stage", lead.stage.value))
            lead.score = args.get("score", scoring.total_score)
            crm_result = self.crm.upsert_lead(lead)
            return crm_result
        elif name == "enroll_nurture_sequence":
            lead.stage = LeadStage.NURTURE
            return {"enrolled": True, "sequence": args.get("sequence_type"), "emails": 5}
        elif name == "score_lead":
            return {"score": scoring.total_score, "stage": scoring.stage.value}
        return {"error": f"Unknown: {name}"}

    # ── Main: Process Incoming Lead ───────────────────────────────────────────
    def process_lead(self, lead: LeadProfile, initial_message: str) -> dict:
        print(f"\n{'='*60}")
        print(f"🎯 New Lead: {lead.name} | {lead.title} @ {lead.company}")
        print(f"   Source: {lead.source.value}")
        print(f"{'='*60}")
        self.audit.add("LEAD_RECEIVED", "intake_system", lead.lead_id, f"source={lead.source.value}")

        # Engage & extract info
        reply, extracted = self.engage_prospect(lead, initial_message)
        if extracted:
            lead.pain_points = extracted.get("pain_points", [])
            if extracted.get("budget_signal"): lead.budget = BudgetRange(extracted["budget_signal"])
            if extracted.get("urgency_signal"): lead.urgency = Urgency(extracted["urgency_signal"])
            if extracted.get("company_size_signal") and extracted["company_size_signal"] != "unknown":
                lead.company_size = extracted["company_size_signal"]
        self.audit.add("INFO_EXTRACTED", "openai_agent", lead.lead_id, str(extracted)[:80])

        # Score
        scoring = self.score_lead(lead)
        lead.score = scoring.total_score
        lead.stage = scoring.stage
        lead.assigned_rep = scoring.routing
        print(f"\n  📊 Score: {scoring.total_score}/100 → Stage: {scoring.stage.value}")
        print(f"     {scoring.reasoning}")
        print(f"     Next: {scoring.next_action}")
        self.audit.add("LEAD_SCORED", "scoring_engine", lead.lead_id, f"score={scoring.total_score}")

        # Check RBAC — only reps can book demos
        can_book = scoring.stage in [LeadStage.SQL, LeadStage.MQL]
        if not can_book:
            self.audit.add("RBAC_CHECK", "governance", lead.lead_id, "booking not permitted at this stage")

        # Orchestrate workflow
        actions = self.orchestrate_workflow(lead, scoring)
        print(f"\n  ⚙️  {len(actions)} workflow action(s) executed")

        # Save to CRM
        self.crm.upsert_lead(lead)
        self.crm.assign_rep(lead.lead_id, scoring.routing)
        self.audit.add("CRM_UPDATED", "system", lead.lead_id, f"assigned_to={scoring.routing}")

        print(f"\n  💬 Engagement Reply:\n  {reply}")

        return {
            "lead_id"       : lead.lead_id,
            "name"          : lead.name,
            "score"         : scoring.total_score,
            "stage"         : scoring.stage.value,
            "assigned_rep"  : scoring.routing,
            "next_action"   : scoring.next_action,
            "reply"         : reply,
            "actions_taken" : len(actions),
            "audit_entries" : len(self.audit.entries),
        }


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="openai", choices=["openai","groq"])
    args = parser.parse_args()

    agent = SalesLeadAgent(provider=args.provider)

    leads = [
        (
            LeadProfile(
                lead_id="LEAD-001", name="Sarah Johnson", email="sarah@techcorp.com",
                company="TechCorp Inc", title="VP of Engineering",
                company_size="201-1000", industry="SaaS",
                budget=BudgetRange.FIFTY_200K, urgency=Urgency.MONTH,
                source=LeadSource.WEBSITE_FORM,
            ),
            "Hi, we're evaluating platforms for our 300-person eng team. We need something that integrates with Jira and has robust analytics. What can you offer?"
        ),
        (
            LeadProfile(
                lead_id="LEAD-002", name="Mike Peters", email="mike@startup.io",
                company="Startup.io", title="Founder",
                company_size="1-10", industry="FinTech",
                source=LeadSource.CHAT_WIDGET,
            ),
            "Just exploring options, not really sure what I need yet. Heard about you from a friend."
        ),
        (
            LeadProfile(
                lead_id="LEAD-003", name="Diana Chen", email="diana@bigcorp.com",
                company="BigCorp Global", title="CTO",
                company_size="5000+", industry="Manufacturing",
                budget=BudgetRange.OVER_200K, urgency=Urgency.IMMEDIATE,
                source=LeadSource.REFERRAL,
            ),
            "We need to replace our legacy system urgently. Board has approved $500K budget. Can we schedule a call this week?"
        ),
    ]

    for lead, message in leads:
        result = agent.process_lead(lead, message)
        print(f"\n  📊 Result: score={result['score']}, stage={result['stage']}, rep={result['assigned_rep']}\n")
        print("─"*60)
