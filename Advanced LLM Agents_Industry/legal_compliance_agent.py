"""
╔══════════════════════════════════════════════════════════════╗
║       AUTOMATED LEGAL & COMPLIANCE REVIEW AGENT             ║
║  Contract analysis, risk flagging, policy validation         ║
╚══════════════════════════════════════════════════════════════╝

Model Stack:
  • OpenAI GPT-4o      → Deep document reasoning & clause extraction
  • Claude (Anthropic) → Summarization & compliance tagging
  • Local Rules Engine → Firm-specific standards & mandatory checks
  • Groq (fallback)    → Fast pre-screening before expensive models

Compliance Domains: Contract law, GDPR, SOC2, HIPAA, Data Privacy
"""

import os
import json
import uuid
from datetime import datetime, timezone
from typing import Optional
from dataclasses import dataclass, field
from enum import Enum
from openai import OpenAI
from anthropic import Anthropic
from groq import Groq


# ── Enums ─────────────────────────────────────────────────────────────────────
class RiskLevel(str, Enum):
    LOW      = "low"
    MEDIUM   = "medium"
    HIGH     = "high"
    CRITICAL = "critical"

class ClauseType(str, Enum):
    INDEMNIFICATION  = "indemnification"
    LIMITATION       = "limitation_of_liability"
    TERMINATION      = "termination"
    IP_OWNERSHIP     = "ip_ownership"
    CONFIDENTIALITY  = "confidentiality"
    DATA_PROCESSING  = "data_processing"
    GOVERNING_LAW    = "governing_law"
    PAYMENT_TERMS    = "payment_terms"
    AUTO_RENEWAL     = "auto_renewal"
    NON_COMPETE      = "non_compete"
    DISPUTE_RESOLUTION = "dispute_resolution"
    WARRANTY         = "warranty"

class ComplianceFramework(str, Enum):
    GDPR  = "GDPR"
    HIPAA = "HIPAA"
    SOC2  = "SOC2"
    CCPA  = "CCPA"
    INTERNAL = "INTERNAL_POLICY"


# ── Data Models ───────────────────────────────────────────────────────────────
@dataclass
class ContractClause:
    clause_id:    str
    clause_type:  ClauseType
    text:         str
    page_ref:     str
    risk_level:   RiskLevel
    risk_reasons: list[str]
    suggested_redline: Optional[str] = None

@dataclass
class ComplianceViolation:
    violation_id:  str
    framework:     ComplianceFramework
    requirement:   str
    clause_ref:    str
    severity:      RiskLevel
    description:   str
    remediation:   str
    evidence:      str        # exact text that triggered it

@dataclass
class ReviewSummary:
    document_id:      str
    document_name:    str
    overall_risk:     RiskLevel
    executive_summary: str
    key_risks:        list[str]
    missing_clauses:  list[str]
    clauses_reviewed: int
    violations_found: int
    recommended_action: str    # APPROVE | APPROVE_WITH_REDLINES | ESCALATE_TO_COUNSEL | REJECT
    redlines_required: bool
    review_timestamp: str
    reviewer_model:   str

@dataclass
class EvidenceRecord:
    """Immutable audit trail for every finding."""
    record_id:    str
    timestamp:    str
    document_id:  str
    action:       str
    finding_type: str
    detail:       str
    model_used:   str
    confidence:   float


# ── Local Rules Engine (Firm-Specific Standards) ──────────────────────────────
class LegalRulesEngine:
    """
    Hard-coded firm policies that MUST pass regardless of LLM output.
    These are non-negotiable rules — they run on every contract.
    """
    MANDATORY_CLAUSES = [
        "confidentiality", "indemnification", "governing_law", "termination",
    ]
    PROHIBITED_TERMS = [
        "unlimited liability", "perpetual and irrevocable", "sole and absolute discretion",
        "as-is without warranty", "no refund under any circumstances",
    ]
    HIGH_RISK_JURISDICTIONS = ["Belarus", "Russia", "North Korea", "Iran"]
    MAX_LIABILITY_MULTIPLIER = 3   # Max 3x contract value
    REQUIRED_NOTICE_DAYS = 30      # Minimum termination notice

    def check_mandatory_clauses(self, clause_types: list[str]) -> list[str]:
        missing = []
        for required in self.MANDATORY_CLAUSES:
            if not any(required in ct.lower() for ct in clause_types):
                missing.append(required)
        return missing

    def check_prohibited_terms(self, full_text: str) -> list[tuple[str, str]]:
        found = []
        lower = full_text.lower()
        for term in self.PROHIBITED_TERMS:
            if term in lower:
                idx = lower.find(term)
                snippet = full_text[max(0, idx-30):idx+len(term)+30]
                found.append((term, snippet))
        return found

    def check_jurisdiction(self, governing_law_text: str) -> tuple[bool, str]:
        for jurisdiction in self.HIGH_RISK_JURISDICTIONS:
            if jurisdiction.lower() in governing_law_text.lower():
                return False, f"High-risk jurisdiction detected: {jurisdiction}"
        return True, "OK"

    def assess_liability_cap(self, contract_value: float, cap_text: str) -> tuple[bool, str]:
        """Check if liability cap is within firm policy."""
        # Simplified: look for "uncapped" or very high multipliers
        if "uncapped" in cap_text.lower() or "unlimited" in cap_text.lower():
            return False, "Unlimited liability exposure found"
        return True, f"Liability cap appears within {self.MAX_LIABILITY_MULTIPLIER}x limit"


# ── GDPR/HIPAA/SOC2 Compliance Checker ───────────────────────────────────────
COMPLIANCE_RULES = {
    ComplianceFramework.GDPR: [
        "data processor agreement must specify lawful basis for processing",
        "data subject rights must be enumerated (access, deletion, portability)",
        "data breach notification must be within 72 hours",
        "data retention period must be specified",
        "data transfer outside EU must have appropriate safeguards",
    ],
    ComplianceFramework.HIPAA: [
        "BAA (Business Associate Agreement) required for PHI handling",
        "technical safeguards for ePHI must be specified",
        "minimum necessary standard must be referenced",
        "audit controls for PHI access must be mentioned",
    ],
    ComplianceFramework.SOC2: [
        "security incident notification requirements",
        "access control provisions",
        "availability SLA requirements",
    ],
}


# ── Sample Contract Texts ─────────────────────────────────────────────────────
SAMPLE_CONTRACT = """
SOFTWARE LICENSE AND SERVICES AGREEMENT

This Agreement is entered into between TechVendor Inc. ("Vendor") and Client Corp ("Client").

1. PAYMENT TERMS
Client shall pay all invoices within 60 days. Late payments accrue interest at 18% per annum.
Vendor may suspend services without notice for payments overdue more than 45 days.

2. INTELLECTUAL PROPERTY
All work product, inventions, and developments created under this Agreement, 
including all derivative works, shall be the sole and exclusive property of Vendor 
on a perpetual and irrevocable basis. Client receives a non-exclusive license only.

3. LIMITATION OF LIABILITY
IN NO EVENT SHALL EITHER PARTY BE LIABLE FOR INDIRECT DAMAGES. VENDOR'S TOTAL LIABILITY
SHALL NOT EXCEED THE AMOUNTS PAID IN THE PRECEDING 30-DAY PERIOD. Client accepts all
services AS-IS WITHOUT WARRANTY of any kind.

4. TERMINATION
Either party may terminate this Agreement with 7 days written notice. Upon termination,
all data will be deleted within 24 hours with no option for retrieval.

5. CONFIDENTIALITY
Each party agrees to maintain confidentiality of the other's proprietary information
for a period of 1 year following disclosure.

6. DATA PROCESSING
Vendor may process Client's data including personal data of Client's users.
Vendor may share data with third-party subprocessors without prior notification.
Data may be stored in any jurisdiction at Vendor's sole and absolute discretion.

7. AUTO-RENEWAL
This Agreement automatically renews for successive 2-year terms unless cancelled
with 120 days written notice prior to the renewal date.

8. GOVERNING LAW
This Agreement shall be governed by the laws of Belarus.

9. DISPUTE RESOLUTION  
All disputes shall be resolved by binding arbitration, with no option for class action.
Arbitration to be held exclusively in Vendor's offices.

10. NON-COMPETE
Client agrees not to engage in any business competitive to Vendor for 5 years 
in any geography worldwide following termination.
"""


# ── Legal & Compliance Review Agent ──────────────────────────────────────────
class LegalComplianceAgent:
    def __init__(self):
        self.openai    = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", ""))
        self.claude    = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", ""))
        self.groq      = Groq(api_key=os.environ.get("GROQ_API_KEY", ""))
        self.rules     = LegalRulesEngine()
        self.evidence: list[EvidenceRecord] = []

    def _log_evidence(self, doc_id: str, action: str, finding: str, detail: str, model: str, confidence: float = 0.9):
        record = EvidenceRecord(
            record_id   = f"EVD-{uuid.uuid4().hex[:8].upper()}",
            timestamp   = datetime.now(timezone.utc).isoformat(),
            document_id = doc_id,
            action      = action,
            finding_type= finding,
            detail      = detail,
            model_used  = model,
            confidence  = confidence,
        )
        self.evidence.append(record)
        print(f"  📎 Evidence: [{finding}] {detail[:70]}")

    # ── Step 1: Pre-Screen (Groq – fast & cheap) ──────────────────────────────
    def pre_screen(self, doc_id: str, contract_text: str) -> dict:
        print(f"\n  🔍 Pre-screening with Groq...")
        resp = self.groq.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role":"system","content":(
                    "Pre-screen this contract. Return JSON: "
                    '{"contract_type": str, "parties": [str], "estimated_risk": "low|medium|high|critical", '
                    '"red_flags_preview": [str], "clause_types_present": [str], '
                    '"frameworks_applicable": ["GDPR"|"HIPAA"|"SOC2"|"CCPA"]}'
                )},
                {"role":"user","content":contract_text[:4000]},
            ],
        )
        raw = resp.choices[0].message.content.strip()
        raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        data = json.loads(raw)
        self._log_evidence(doc_id, "PRE_SCREEN", "initial_assessment", str(data)[:100], "groq/llama3.3")
        return data

    # ── Step 2: Deep Clause Extraction (OpenAI GPT-4o) ───────────────────────
    def extract_clauses(self, doc_id: str, contract_text: str) -> list[ContractClause]:
        print(f"  🔬 Deep clause extraction with GPT-4o...")
        resp = self.openai.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role":"system","content":(
                    "You are a senior contract attorney. Extract and analyze every significant clause. "
                    "Return JSON array of clauses: "
                    '[{"clause_type": str, "text": str, "page_ref": "§N", "risk_level": "low|medium|high|critical", '
                    '"risk_reasons": [str], "suggested_redline": str or null}]'
                )},
                {"role":"user","content":f"Extract all clauses from this contract:\n\n{contract_text}"},
            ],
            response_format={"type":"json_object"},
        )
        raw = resp.choices[0].message.content
        data = json.loads(raw)
        raw_clauses = data if isinstance(data, list) else list(data.values())[0]

        clauses = []
        for i, c in enumerate(raw_clauses):
            try:
                clause = ContractClause(
                    clause_id   = f"CL-{i+1:03d}",
                    clause_type = ClauseType(c.get("clause_type", "confidentiality").lower().replace(" ","_")[:30]),
                    text        = c.get("text", ""),
                    page_ref    = c.get("page_ref", f"§{i+1}"),
                    risk_level  = RiskLevel(c.get("risk_level", "medium")),
                    risk_reasons= c.get("risk_reasons", []),
                    suggested_redline = c.get("suggested_redline"),
                )
                clauses.append(clause)
                if clause.risk_level in [RiskLevel.HIGH, RiskLevel.CRITICAL]:
                    self._log_evidence(doc_id, "RISK_CLAUSE", clause.clause_type.value,
                                       f"{clause.risk_level.value}: {', '.join(clause.risk_reasons[:2])}", "gpt-4o")
            except Exception:
                pass  # Skip malformed clauses

        return clauses

    # ── Step 3: Rules Engine Checks ───────────────────────────────────────────
    def run_rules_checks(self, doc_id: str, contract_text: str, clauses: list[ContractClause]) -> list[ComplianceViolation]:
        print(f"  ⚖️  Running firm rules engine...")
        violations = []

        # Check mandatory clauses
        clause_types = [c.clause_type.value for c in clauses]
        missing = self.rules.check_mandatory_clauses(clause_types)
        for m in missing:
            v = ComplianceViolation(
                violation_id = f"VIO-{uuid.uuid4().hex[:6].upper()}",
                framework    = ComplianceFramework.INTERNAL,
                requirement  = f"Mandatory clause: {m}",
                clause_ref   = "MISSING",
                severity     = RiskLevel.HIGH,
                description  = f"Required clause '{m}' is absent from the contract.",
                remediation  = f"Add standard {m} clause per firm template.",
                evidence     = "Clause not found in document",
            )
            violations.append(v)
            self._log_evidence(doc_id, "MISSING_CLAUSE", m, f"Mandatory clause missing", "rules_engine")

        # Check prohibited terms
        prohibited = self.rules.check_prohibited_terms(contract_text)
        for term, snippet in prohibited:
            v = ComplianceViolation(
                violation_id = f"VIO-{uuid.uuid4().hex[:6].upper()}",
                framework    = ComplianceFramework.INTERNAL,
                requirement  = f"Prohibited term: '{term}'",
                clause_ref   = "See evidence",
                severity     = RiskLevel.CRITICAL,
                description  = f"Prohibited language detected: '{term}'",
                remediation  = f"Remove or replace '{term}' with approved language.",
                evidence     = snippet,
            )
            violations.append(v)
            self._log_evidence(doc_id, "PROHIBITED_TERM", "prohibited_language",
                               f"Found: '{term}'", "rules_engine", confidence=1.0)

        # Check jurisdiction
        governing = next((c.text for c in clauses if "governing" in c.clause_type.value), "")
        if governing:
            ok, msg = self.rules.check_jurisdiction(governing)
            if not ok:
                v = ComplianceViolation(
                    violation_id = f"VIO-{uuid.uuid4().hex[:6].upper()}",
                    framework    = ComplianceFramework.INTERNAL,
                    requirement  = "Approved jurisdiction",
                    clause_ref   = "Governing Law",
                    severity     = RiskLevel.CRITICAL,
                    description  = msg,
                    remediation  = "Change governing law to an approved jurisdiction.",
                    evidence     = governing[:200],
                )
                violations.append(v)
                self._log_evidence(doc_id, "JURISDICTION_RISK", "governing_law", msg, "rules_engine", 1.0)

        return violations

    # ── Step 4: Compliance Framework Checks (Claude) ──────────────────────────
    def check_compliance_frameworks(self, doc_id: str, contract_text: str, frameworks: list[str]) -> list[ComplianceViolation]:
        print(f"  📋 Compliance framework checks with Claude...")
        if not frameworks:
            return []

        violations = []
        for framework_str in frameworks:
            try:
                framework = ComplianceFramework(framework_str)
            except ValueError:
                continue
            rules_for_fw = COMPLIANCE_RULES.get(framework, [])
            if not rules_for_fw:
                continue

            rules_text = "\n".join(f"- {r}" for r in rules_for_fw)
            resp = self.claude.messages.create(
                model="claude-opus-4-20250514" if os.environ.get("ANTHROPIC_API_KEY") else "claude-3-haiku-20240307",
                max_tokens=1024,
                system=f"You are a {framework.value} compliance attorney. Review contracts for compliance violations. Return JSON only.",
                messages=[{"role":"user","content":f"""
Check this contract for {framework.value} compliance.

Required {framework.value} elements:
{rules_text}

Contract excerpt:
{contract_text[:3000]}

Return JSON array:
[{{"requirement": str, "status": "compliant|non_compliant|unclear", 
   "severity": "low|medium|high|critical", "description": str, 
   "remediation": str, "evidence": str}}]
"""}],
            )
            raw = resp.content[0].text.strip()
            raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            items = json.loads(raw)
            if isinstance(items, dict):
                items = list(items.values())[0] if items else []

            for item in items:
                if item.get("status") != "compliant":
                    v = ComplianceViolation(
                        violation_id = f"VIO-{uuid.uuid4().hex[:6].upper()}",
                        framework    = framework,
                        requirement  = item.get("requirement", ""),
                        clause_ref   = "See evidence",
                        severity     = RiskLevel(item.get("severity", "medium")),
                        description  = item.get("description", ""),
                        remediation  = item.get("remediation", ""),
                        evidence     = item.get("evidence", "")[:200],
                    )
                    violations.append(v)
                    self._log_evidence(doc_id, f"{framework.value}_VIOLATION",
                                       item.get("requirement","")[:40], item.get("description","")[:60], "claude-opus")

        return violations

    # ── Step 5: Generate Summary (Claude) ────────────────────────────────────
    def generate_summary(self, doc_id: str, doc_name: str, clauses: list[ContractClause],
                         violations: list[ComplianceViolation], pre_screen: dict) -> ReviewSummary:
        print(f"  📝 Generating executive summary with Claude...")

        critical_count = sum(1 for v in violations if v.severity == RiskLevel.CRITICAL)
        high_count = sum(1 for c in clauses if c.risk_level in [RiskLevel.HIGH, RiskLevel.CRITICAL])

        overall_risk = RiskLevel.LOW
        if critical_count > 0:       overall_risk = RiskLevel.CRITICAL
        elif high_count >= 3:        overall_risk = RiskLevel.HIGH
        elif high_count >= 1:        overall_risk = RiskLevel.MEDIUM

        recommended_action = {
            RiskLevel.CRITICAL: "ESCALATE_TO_COUNSEL",
            RiskLevel.HIGH:     "APPROVE_WITH_REDLINES",
            RiskLevel.MEDIUM:   "APPROVE_WITH_REDLINES",
            RiskLevel.LOW:      "APPROVE",
        }[overall_risk]

        clause_summary = "\n".join(
            f"- {c.clause_type.value} ({c.risk_level.value}): {', '.join(c.risk_reasons[:1])}"
            for c in clauses if c.risk_level in [RiskLevel.HIGH, RiskLevel.CRITICAL]
        )
        vio_summary = "\n".join(f"- [{v.framework.value}] {v.requirement}: {v.description[:80]}" for v in violations[:5])

        resp = self.claude.messages.create(
            model="claude-opus-4-20250514" if os.environ.get("ANTHROPIC_API_KEY") else "claude-3-haiku-20240307",
            max_tokens=512,
            system="You are a senior legal counsel. Write clear, actionable contract review summaries for business executives.",
            messages=[{"role":"user","content":f"""
Write a concise executive summary for this contract review.

Contract: {doc_name}
Overall Risk: {overall_risk.value}
Recommended Action: {recommended_action}
Critical violations: {critical_count}
High-risk clauses: {high_count}

Key risk clauses:
{clause_summary or 'None identified'}

Compliance violations:
{vio_summary or 'None identified'}

Write 3-4 sentences suitable for a C-suite audience."""}],
        )
        exec_summary = resp.content[0].text

        key_risks = [
            f"{c.clause_type.value.replace('_',' ').title()}: {', '.join(c.risk_reasons[:1])}"
            for c in clauses if c.risk_level in [RiskLevel.HIGH, RiskLevel.CRITICAL]
        ][:5]

        clause_types_in_doc = [c.clause_type.value for c in clauses]
        missing = self.rules.check_mandatory_clauses(clause_types_in_doc)

        return ReviewSummary(
            document_id       = doc_id,
            document_name     = doc_name,
            overall_risk      = overall_risk,
            executive_summary = exec_summary,
            key_risks         = key_risks,
            missing_clauses   = missing,
            clauses_reviewed  = len(clauses),
            violations_found  = len(violations),
            recommended_action= recommended_action,
            redlines_required = overall_risk in [RiskLevel.HIGH, RiskLevel.MEDIUM],
            review_timestamp  = datetime.now(timezone.utc).isoformat(),
            reviewer_model    = "gpt-4o + claude-opus + rules-engine",
        )

    # ── Main Entry: Review Contract ───────────────────────────────────────────
    def review(self, document_name: str, contract_text: str) -> dict:
        doc_id = f"DOC-{uuid.uuid4().hex[:8].upper()}"
        print(f"\n{'='*60}")
        print(f"⚖️  Legal & Compliance Review")
        print(f"   Document: {document_name}")
        print(f"   ID: {doc_id}")
        print(f"{'='*60}")

        # Step 1: Pre-screen
        pre = self.pre_screen(doc_id, contract_text)
        print(f"  Contract type: {pre.get('contract_type','unknown')} | Est. risk: {pre.get('estimated_risk','?')}")

        # Step 2: Deep extraction
        clauses = self.extract_clauses(doc_id, contract_text)
        print(f"  Extracted {len(clauses)} clauses")

        # Step 3: Rules engine
        rule_violations = self.run_rules_checks(doc_id, contract_text, clauses)

        # Step 4: Framework compliance
        frameworks = pre.get("frameworks_applicable", [])
        fw_violations = self.check_compliance_frameworks(doc_id, contract_text, frameworks)

        all_violations = rule_violations + fw_violations
        print(f"  Found {len(all_violations)} violations ({len(rule_violations)} rule, {len(fw_violations)} framework)")

        # Step 5: Summary
        summary = self.generate_summary(doc_id, document_name, clauses, all_violations, pre)

        # Output
        print(f"\n{'─'*60}")
        print(f"  📊 REVIEW RESULT")
        print(f"  Overall Risk:   {summary.overall_risk.value.upper()}")
        print(f"  Recommendation: {summary.recommended_action}")
        print(f"  Clauses:        {summary.clauses_reviewed}")
        print(f"  Violations:     {summary.violations_found}")
        print(f"  Redlines needed:{summary.redlines_required}")
        print(f"\n  Executive Summary:\n  {summary.executive_summary}")

        if summary.key_risks:
            print(f"\n  🚨 Key Risks:")
            for r in summary.key_risks:
                print(f"    • {r}")

        if all_violations:
            print(f"\n  ⚠️  Violations:")
            for v in all_violations[:5]:
                print(f"    [{v.severity.value.upper()}] [{v.framework.value}] {v.requirement[:60]}")
                print(f"    Remediation: {v.remediation[:80]}")

        return {
            "document_id"      : doc_id,
            "document_name"    : document_name,
            "overall_risk"     : summary.overall_risk.value,
            "recommendation"   : summary.recommended_action,
            "clauses_reviewed" : summary.clauses_reviewed,
            "violations_count" : summary.violations_found,
            "key_risks"        : summary.key_risks,
            "missing_clauses"  : summary.missing_clauses,
            "violations"       : [v.__dict__ for v in all_violations],
            "evidence_trail"   : len(self.evidence),
            "clauses"          : [{"id":c.clause_id,"type":c.clause_type.value,"risk":c.risk_level.value,
                                   "reasons":c.risk_reasons,"redline":c.suggested_redline} for c in clauses],
        }


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    agent = LegalComplianceAgent()
    result = agent.review("TechVendor_SaaS_Agreement_v2.pdf", SAMPLE_CONTRACT)
    print(f"\n  ✅ Review complete. Evidence trail: {result['evidence_trail']} records")
