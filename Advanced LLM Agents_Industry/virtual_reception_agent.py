"""
╔══════════════════════════════════════════════════════════════╗
║         VIRTUAL RECEPTION & APPOINTMENT AGENT                ║
║  24/7 automated receptionist: booking, rescheduling, routing ║
╚══════════════════════════════════════════════════════════════╝

Model Stack:
  • Local/Groq LLM   → Voice/text understanding (PII-safe, low latency)
  • Claude            → NLP reasoning, scheduling, multi-language support
  • Emergency router  → Deterministic fallback to human agent

Channels: Chat | Phone (text-to-speech wrapper) | Web widget
Industries: Healthcare | Legal | Financial Services | Retail
"""

import os
import json
import uuid
from datetime import datetime, timezone, timedelta
from typing import Optional
from dataclasses import dataclass, field
from enum import Enum
from anthropic import Anthropic
from groq import Groq
from openai import OpenAI


# ── Enums ─────────────────────────────────────────────────────────────────────
class AppointmentType(str, Enum):
    CONSULTATION   = "consultation"
    FOLLOW_UP      = "follow_up"
    EMERGENCY      = "emergency"
    GENERAL_INQUIRY= "general_inquiry"
    SERVICE        = "service"
    DEMO           = "demo"

class BookingStatus(str, Enum):
    CONFIRMED    = "confirmed"
    PENDING      = "pending"
    CANCELLED    = "cancelled"
    RESCHEDULED  = "rescheduled"
    NO_SHOW      = "no_show"

class Language(str, Enum):
    EN = "en"   # English
    ES = "es"   # Spanish
    HI = "hi"   # Hindi
    FR = "fr"   # French
    ZH = "zh"   # Chinese

class EscalationReason(str, Enum):
    EMERGENCY      = "emergency"
    COMPLAINT      = "complaint"
    COMPLEX_QUERY  = "complex_query"
    VIP_CUSTOMER   = "vip_customer"
    REPEATED_FAIL  = "repeated_failure"


# ── Data Models ───────────────────────────────────────────────────────────────
@dataclass
class CallerProfile:
    caller_id:   str
    name:        str = "Guest"
    phone:       str = ""
    email:       str = ""
    language:    Language = Language.EN
    is_existing: bool = False
    is_vip:      bool = False
    visit_count:  int = 0
    notes:       str = ""

@dataclass
class TimeSlot:
    slot_id:  str
    date:     str
    time:     str
    duration: int       # minutes
    provider: str       # doctor/rep/advisor name
    specialty:str = ""
    available:bool = True
    location: str = "Main Office"

@dataclass
class Appointment:
    booking_id:      str
    caller_id:       str
    appointment_type:AppointmentType
    provider:        str
    date:            str
    time:            str
    duration:        int
    status:          BookingStatus = BookingStatus.CONFIRMED
    notes:           str = ""
    confirmation_no: str = field(default_factory=lambda: f"APT-{uuid.uuid4().hex[:6].upper()}")
    created_at:      str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    reminders_set:   bool = False

@dataclass
class ReceptionSession:
    session_id:     str
    caller:         CallerProfile
    channel:        str    # chat | phone | web
    intent:         Optional[AppointmentType] = None
    turns:          list = field(default_factory=list)
    resolved:       bool = False
    escalated:      bool = False
    booking:        Optional[Appointment] = None
    language:       Language = Language.EN
    started_at:     str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


# ── Calendar System (Mock) ────────────────────────────────────────────────────
class AppointmentCalendar:
    def __init__(self):
        self._bookings: dict[str, Appointment] = {}
        self._availability = self._generate_availability()

    def _generate_availability(self) -> list[TimeSlot]:
        slots = []
        providers = [
            ("Dr. Sharma", "General"),
            ("Dr. Patel", "Specialist"),
            ("Ms. Gupta", "Advisor"),
        ]
        base = datetime.now(timezone.utc).replace(hour=9, minute=0, second=0, microsecond=0)
        for day in range(1, 4):
            day_dt = base + timedelta(days=day)
            for hour in [9, 10, 11, 14, 15, 16]:
                for provider, specialty in providers:
                    slot_dt = day_dt.replace(hour=hour)
                    slots.append(TimeSlot(
                        slot_id  = f"SL-{uuid.uuid4().hex[:8]}",
                        date     = slot_dt.strftime("%Y-%m-%d"),
                        time     = slot_dt.strftime("%H:%M"),
                        duration = 30,
                        provider = provider,
                        specialty= specialty,
                        available= True,
                    ))
        return slots

    def get_available_slots(self, date: str = None, provider: str = None, n: int = 5) -> list[TimeSlot]:
        available = [s for s in self._availability if s.available]
        if date:
            available = [s for s in available if s.date == date]
        if provider:
            available = [s for s in available if provider.lower() in s.provider.lower()]
        return available[:n]

    def book(self, slot_id: str, caller: CallerProfile, apt_type: AppointmentType, notes: str = "") -> Optional[Appointment]:
        slot = next((s for s in self._availability if s.slot_id == slot_id), None)
        if not slot or not slot.available:
            return None
        slot.available = False
        apt = Appointment(
            booking_id       = f"BK-{uuid.uuid4().hex[:8].upper()}",
            caller_id        = caller.caller_id,
            appointment_type = apt_type,
            provider         = slot.provider,
            date             = slot.date,
            time             = slot.time,
            duration         = slot.duration,
            notes            = notes,
        )
        self._bookings[apt.booking_id] = apt
        return apt

    def cancel(self, booking_id: str) -> bool:
        if booking_id in self._bookings:
            self._bookings[booking_id].status = BookingStatus.CANCELLED
            # Free up the slot
            for slot in self._availability:
                if (slot.date == self._bookings[booking_id].date and
                    slot.time == self._bookings[booking_id].time and
                    slot.provider == self._bookings[booking_id].provider):
                    slot.available = True
            return True
        return False

    def get_booking(self, booking_id: str) -> Optional[Appointment]:
        return self._bookings.get(booking_id)


# ── Language Support ───────────────────────────────────────────────────────────
GREETINGS = {
    Language.EN: "Hello! Welcome. How can I help you today?",
    Language.ES: "¡Hola! Bienvenido. ¿En qué puedo ayudarle hoy?",
    Language.HI: "नमस्ते! आपका स्वागत है। आज मैं आपकी कैसे सहायता कर सकता हूँ?",
    Language.FR: "Bonjour! Bienvenue. Comment puis-je vous aider aujourd'hui?",
    Language.ZH: "您好！欢迎。今天我能为您做什么？",
}

CONFIRMATION_TEMPLATES = {
    Language.EN: "Your appointment is confirmed for {date} at {time} with {provider}. Confirmation: {confirmation}",
    Language.ES: "Su cita está confirmada para {date} a las {time} con {provider}. Confirmación: {confirmation}",
    Language.HI: "आपकी नियुक्ति {date} को {time} बजे {provider} के साथ पुष्टि की गई है। पुष्टि: {confirmation}",
}

EMERGENCY_KEYWORDS = ["emergency", "urgent", "chest pain", "can't breathe", "stroke", "bleeding", "unconscious", "overdose"]


# ── Escalation Manager ─────────────────────────────────────────────────────────
class EscalationManager:
    def __init__(self):
        self._human_queue: list[dict] = []

    def should_escalate(self, message: str, session: ReceptionSession) -> Optional[EscalationReason]:
        msg_lower = message.lower()
        # Emergency check — ALWAYS override
        if any(kw in msg_lower for kw in EMERGENCY_KEYWORDS):
            return EscalationReason.EMERGENCY
        # VIP
        if session.caller.is_vip:
            return EscalationReason.VIP_CUSTOMER
        # Repeated failures
        if len(session.turns) > 8 and not session.resolved:
            return EscalationReason.REPEATED_FAIL
        # Explicit complaint
        if any(w in msg_lower for w in ["complaint", "terrible", "unacceptable", "manager"]):
            return EscalationReason.COMPLAINT
        return None

    def escalate(self, session: ReceptionSession, reason: EscalationReason) -> dict:
        queue_entry = {
            "queue_id"  : f"Q-{uuid.uuid4().hex[:8].upper()}",
            "session_id": session.session_id,
            "caller"    : session.caller.name,
            "reason"    : reason.value,
            "priority"  : "URGENT" if reason == EscalationReason.EMERGENCY else "HIGH",
            "wait_time" : "< 2 minutes" if reason == EscalationReason.EMERGENCY else "< 5 minutes",
            "timestamp" : datetime.now(timezone.utc).isoformat(),
        }
        self._human_queue.append(queue_entry)
        session.escalated = True
        print(f"  🚨 ESCALATED [{reason.value}]: Connecting to human agent (ETA: {queue_entry['wait_time']})")
        return queue_entry


# ── Virtual Receptionist ──────────────────────────────────────────────────────
class VirtualReceptionAgent:
    def __init__(self, business_name: str = "Apex Medical Centre", provider: str = "anthropic"):
        self.business_name  = business_name
        self.calendar       = AppointmentCalendar()
        self.escalation_mgr = EscalationManager()

        # Conversational: Claude (multilingual, context-aware)
        self.claude  = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY",""))
        # Fast intent detection: Groq (local-safe, low latency)
        self.groq    = Groq(api_key=os.environ.get("GROQ_API_KEY",""))
        # Fallback / structured tasks
        self.openai  = OpenAI(api_key=os.environ.get("OPENAI_API_KEY",""))

        self.groq_model = "llama-3.3-70b-versatile"

    # ── Detect language & intent ──────────────────────────────────────────────
    def detect_language_and_intent(self, message: str) -> tuple[Language, AppointmentType, dict]:
        resp = self.groq.chat.completions.create(
            model=self.groq_model,
            messages=[
                {"role":"system","content":(
                    "Detect language and intent from a receptionist call. Return JSON: "
                    '{"language": "en|es|hi|fr|zh", '
                    '"intent": "consultation|follow_up|emergency|general_inquiry|service|demo", '
                    '"urgency": "low|medium|high|emergency", '
                    '"extracted": {"name": str, "preferred_date": str, "preferred_time": str, "reason": str}}'
                )},
                {"role":"user","content":message},
            ],
        )
        raw = resp.choices[0].message.content.strip()
        raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        data = json.loads(raw)
        try:
            lang   = Language(data.get("language","en"))
            intent = AppointmentType(data.get("intent","general_inquiry"))
        except ValueError:
            lang, intent = Language.EN, AppointmentType.GENERAL_INQUIRY
        return lang, intent, data.get("extracted", {})

    # ── Generate conversational reply (Claude) ────────────────────────────────
    def generate_reply(self, session: ReceptionSession, user_message: str, slots: list[TimeSlot] = None) -> str:
        slots_text = ""
        if slots:
            slots_text = "\n\nAvailable appointment slots:\n" + "\n".join(
                f"  • {s.date} at {s.time} with {s.provider} ({s.specialty})" for s in slots
            )

        history = [{"role": t["role"], "content": t["content"]} for t in session.turns[-6:]]

        system = f"""You are the virtual receptionist for {self.business_name}.
Language: {session.language.value} — respond in the SAME language as the caller.
Caller: {session.caller.name} | Existing patient: {session.caller.is_existing} | VIP: {session.caller.is_vip}
Intent detected: {session.intent.value if session.intent else 'unknown'}

Your role:
- Be warm, professional, and efficient
- Help callers book, reschedule, or cancel appointments
- Collect: name, preferred date/time, reason for visit
- Always confirm the booking details before finalizing
- For emergencies: immediately say you're connecting them to urgent care
- Never discuss medical advice or diagnosis
{slots_text}"""

        messages = history + [{"role":"user","content":user_message}]
        resp = self.claude.messages.create(
            model="claude-3-5-sonnet-20241022" if os.environ.get("ANTHROPIC_API_KEY") else "claude-3-haiku-20240307",
            max_tokens=400,
            system=system,
            messages=messages,
        )
        return resp.content[0].text

    # ── Process booking request ───────────────────────────────────────────────
    def process_booking(self, session: ReceptionSession, extracted: dict) -> tuple[Optional[Appointment], list[TimeSlot]]:
        preferred_date = extracted.get("preferred_date")
        available      = self.calendar.get_available_slots(date=preferred_date, n=3)

        if not available:
            available = self.calendar.get_available_slots(n=3)

        # If enough info to book directly, book the first slot
        if session.intent and len(session.turns) > 2 and session.caller.name != "Guest":
            apt = self.calendar.book(
                slot_id  = available[0].slot_id,
                caller   = session.caller,
                apt_type = session.intent or AppointmentType.CONSULTATION,
                notes    = extracted.get("reason",""),
            )
            return apt, available

        return None, available

    # ── Handle a single message in the session ────────────────────────────────
    def handle_message(self, session: ReceptionSession, user_message: str) -> str:
        # Check escalation first
        esc_reason = self.escalation_mgr.should_escalate(user_message, session)
        if esc_reason == EscalationReason.EMERGENCY:
            self.escalation_mgr.escalate(session, esc_reason)
            return (
                "🚨 I'm connecting you to our emergency team immediately. "
                "Please stay on the line. If this is life-threatening, please call 112/911 now."
            )

        # Detect language & intent (Groq — fast, local)
        lang, intent, extracted = self.detect_language_and_intent(user_message)
        session.language = lang
        if not session.intent:
            session.intent = intent

        # Update caller name if extracted
        if extracted.get("name") and session.caller.name == "Guest":
            session.caller.name = extracted["name"]

        # Add to session history
        session.turns.append({"role":"user","content":user_message})

        # Check if we should try to book
        apt, slots = self.process_booking(session, extracted)
        if apt:
            session.booking  = apt
            session.resolved = True
            # Build confirmation in caller's language
            template = CONFIRMATION_TEMPLATES.get(lang, CONFIRMATION_TEMPLATES[Language.EN])
            confirmation = template.format(
                date=apt.date, time=apt.time,
                provider=apt.provider, confirmation=apt.confirmation_no,
            )
            reply = f"{confirmation}\n\nIs there anything else I can help you with?"
        else:
            # Generate conversational reply with Claude
            reply = self.generate_reply(session, user_message, slots if slots else None)

        # Non-emergency escalation check
        if esc_reason and esc_reason != EscalationReason.EMERGENCY:
            self.escalation_mgr.escalate(session, esc_reason)
            reply += "\n\nI'm also connecting you with one of our senior team members who will follow up shortly."

        session.turns.append({"role":"assistant","content":reply})
        return reply

    # ── Start a new session ───────────────────────────────────────────────────
    def start_session(self, channel: str = "chat", caller_id: str = None) -> ReceptionSession:
        caller = CallerProfile(
            caller_id = caller_id or f"CALL-{uuid.uuid4().hex[:8].upper()}",
        )
        session = ReceptionSession(
            session_id = f"SES-{uuid.uuid4().hex[:8].upper()}",
            caller     = caller,
            channel    = channel,
        )
        greeting = GREETINGS.get(Language.EN)
        session.turns.append({"role":"assistant","content":greeting})
        print(f"\n  🤝 Session {session.session_id} started [{channel}]")
        print(f"  🤖 Receptionist: {greeting}")
        return session

    # ── Simulate full multi-turn conversation ────────────────────────────────
    def simulate_call(self, messages: list[str], channel: str = "chat") -> dict:
        print(f"\n{'='*60}")
        print(f"📞 Virtual Reception — {self.business_name}")
        print(f"   Channel: {channel}")
        print(f"{'='*60}")

        session = self.start_session(channel)

        for msg in messages:
            print(f"\n  👤 Caller: {msg}")
            reply = self.handle_message(session, msg)
            print(f"  🤖 Receptionist: {reply}")
            if session.resolved or session.escalated:
                break

        result = {
            "session_id"  : session.session_id,
            "turns"       : len(session.turns),
            "resolved"    : session.resolved,
            "escalated"   : session.escalated,
            "language"    : session.language.value,
            "intent"      : session.intent.value if session.intent else None,
        }
        if session.booking:
            result["booking"] = {
                "confirmation": session.booking.confirmation_no,
                "date"        : session.booking.date,
                "time"        : session.booking.time,
                "provider"    : session.booking.provider,
            }
        return result


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    agent = VirtualReceptionAgent(business_name="Apex Medical Centre")

    # Test 1: Normal appointment booking
    result1 = agent.simulate_call([
        "Hi, I need to book an appointment with a doctor.",
        "My name is Priya Sharma. I'd like to see someone tomorrow if possible.",
        "I have a recurring headache. Morning would be fine.",
        "Yes, that works. Please confirm.",
    ])
    print(f"\n  📊 Result: {result1}")

    # Test 2: Emergency escalation
    result2 = agent.simulate_call([
        "Hello, this is an emergency, my husband is having chest pain and can't breathe.",
    ])
    print(f"\n  📊 Result: {result2}")

    # Test 3: Spanish-language caller
    result3 = agent.simulate_call([
        "Hola, quiero cancelar mi cita del próximo martes.",
        "Mi nombre es Carlos Rodríguez y mi número de confirmación es APT-ABC123.",
    ])
    print(f"\n  📊 Result: {result3}")
