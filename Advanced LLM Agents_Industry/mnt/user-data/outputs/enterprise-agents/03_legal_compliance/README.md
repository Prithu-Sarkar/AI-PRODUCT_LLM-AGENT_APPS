# ⚖️ Automated Legal & Compliance Review Agent

## What It Does

Autonomously reviews contracts for legal risks, compliance violations, and firm-policy breaches across GDPR, HIPAA, SOC2, and internal standards — producing a complete audit-ready evidence trail.

```
Contract Document (text/PDF)
          │
          ▼
  ┌────────────────────┐
  │   Pre-Screen       │  ← Groq Llama (fast, cheap)
  │   (Groq)           │    contract type, risk estimate, frameworks
  └────────┬───────────┘
           │
           ▼
  ┌────────────────────────┐
  │  Deep Clause           │  ← OpenAI GPT-4o (deep legal reasoning)
  │  Extraction (GPT-4o)   │    every clause: type, risk, redline suggestions
  └────────┬───────────────┘
           │
     ┌─────┴──────┐
     │            │
     ▼            ▼
┌─────────┐  ┌─────────────────────────┐
│  Local  │  │  Compliance Frameworks  │
│  Rules  │  │  (Claude Opus)          │
│  Engine │  │  GDPR / HIPAA / SOC2    │
│ - Banned│  │  per-framework checks   │
│   terms │  └─────────────────────────┘
│ - Juris-│
│  diction│
│ - Mandry│
│  clauses│
└────┬────┘
     │
     ▼
  ┌─────────────────────────┐
  │  Executive Summary      │  ← Claude Opus (clear, C-suite language)
  │  + Recommendation       │    APPROVE | REDLINES | ESCALATE | REJECT
  └─────────────────────────┘
     │
     ▼
  Immutable Evidence Trail (every finding logged)
```

## Risk Findings

The agent identifies:
- **Prohibited terms**: "unlimited liability", "as-is without warranty", "sole discretion"
- **High-risk jurisdictions**: Belarus, Russia, North Korea, Iran
- **Missing mandatory clauses**: confidentiality, indemnification, governing law, termination
- **GDPR violations**: missing data subject rights, no breach notification window
- **HIPAA violations**: missing BAA, no PHI safeguards
- **One-sided clauses**: asymmetric IP ownership, unreasonable notice periods, auto-renewal traps

## Model Stack

| Role | Model | Why |
|---|---|---|
| Pre-screening | Groq Llama 3.3 | Fast pass — identify contract type & frameworks cheaply |
| Clause extraction | OpenAI GPT-4o | Best legal reasoning, structured JSON output |
| Compliance checks | Claude Opus | Nuanced multi-framework compliance analysis |
| Rules engine | Python rules | 100% deterministic — not subject to LLM hallucination |
| Summary | Claude Opus | Clear, concise executive communication |

## Recommendations

| Level | Trigger | Action |
|---|---|---|
| `APPROVE` | No significant risks | Sign as-is |
| `APPROVE_WITH_REDLINES` | Medium risks | Mark up specific clauses |
| `ESCALATE_TO_COUNSEL` | Critical violations | Human attorney must review |
| `REJECT` | Fundamental problems | Do not proceed |

## Setup

```bash
pip install openai anthropic groq

export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
export GROQ_API_KEY="gsk_..."
```

## Run

```bash
# Review the built-in sample contract
python legal_compliance_agent.py

# In your own code:
from legal_compliance_agent import LegalComplianceAgent

agent = LegalComplianceAgent()
result = agent.review("MyContract.pdf", contract_text_string)
print(result["recommendation"])  # APPROVE | APPROVE_WITH_REDLINES | ESCALATE_TO_COUNSEL
```

## Evidence Trail

Every finding generates an immutable `EvidenceRecord` with:
- Timestamp (UTC)
- Finding type and description
- Exact text that triggered the finding (evidence)
- Which model made the call
- Confidence score

This trail is suitable for legal defensibility and audit requirements.

## Extending to Production

1. **PDF parsing**: Add `pypdf2` or `pdfplumber` to extract text from actual contracts
2. **Custom rules**: Extend `LegalRulesEngine` with your firm's specific playbook
3. **Redline generation**: Export findings as `.docx` with tracked changes via `python-docx`
4. **Integration**: Connect to DocuSign, SharePoint, or contract management systems
5. **Fine-tuning**: Fine-tune on your firm's historical reviews for improved accuracy
