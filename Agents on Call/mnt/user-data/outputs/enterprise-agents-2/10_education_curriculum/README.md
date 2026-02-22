# 🎓 Academic Performance & Curriculum Intelligence Agent

## What It Does

An adaptive learning intelligence platform that identifies at-risk students, personalises learning paths, generates empathetic advisor messages, and audits for evaluation bias — with full FERPA/GDPR compliance ensuring student PII never reaches cloud LLMs.

```
Student Interaction Data (LMS / Assessments / Engagement)
              │
              ▼
  ┌───────────────────────────────────┐
  │  FERPA Compliance Layer           │  ALL PII anonymised before
  │  student_id → anon_id            │  any data leaves local systems
  │  Masked before any cloud API call │  
  └──────────┬────────────────────────┘
             │ Anonymised data only →
    ┌────────┴──────────────────────────────────┐
    │                                           │
    ▼                                           ▼
┌─────────────────────────────┐   ┌────────────────────────────────┐
│  Risk Classification        │   │  Bias Detection Engine          │
│  (Groq — local, FERPA-safe) │   │  (SciPy stats — local)         │
│  on_track → watch →         │   │  Grade parity across groups     │
│  at_risk → critical         │   │  Chi-squared significance test  │
│  Based on: GPA, engagement, │   │  Flags 10%+ disparity for       │
│  submission rates, login    │   │  educator review                │
└─────────────────────────────┘   └────────────────────────────────┘
             │
             ▼
  ┌───────────────────────────────────────────────────┐
  │  Performance Analysis (GPT-4o tools)              │
  │  - Assessment score trend (improving/declining)   │
  │  - Knowledge gap identification per topic         │
  │  - Risk score computation                         │
  │  - Intervention recommendation engine             │
  └──────────────┬────────────────────────────────────┘
                 │
                 ▼
  ┌──────────────────────────────────────────────────┐
  │  Curriculum Personalisation (sklearn + local)    │
  │  K-Means clustering of student profiles          │
  │  Learning style → content type matching          │
  │  Prerequisite-aware path building                │
  │  At-risk students → exam prep first              │
  └──────────────┬───────────────────────────────────┘
                 │
                 ▼
  ┌──────────────────────────────────────────────────┐
  │  Empathetic Advisor Message (Claude)             │
  │  Growth mindset language                         │
  │  Tone-matched to risk level                      │
  │  Accommodation-aware                             │
  │  Actionable next steps                           │
  └──────────────────────────────────────────────────┘
  Full FERPA audit trail (who accessed what, when)
```

## External Libraries

| Library | Purpose | Install |
|---|---|---|
| **scikit-learn** | K-Means clustering, decision tree for learning paths | `pip install scikit-learn` |
| **NumPy / Pandas** | Assessment scoring, engagement trend analysis | `pip install numpy pandas` |
| **SciPy** | Statistical bias detection (t-test, chi-squared) | `pip install scipy` |
| Matplotlib | Progress visualisation charts | `pip install matplotlib` (optional) |

scikit-learn degrades gracefully with rule-based fallback.

## FERPA / GDPR Compliance Architecture

```
Real Student Data (Local only)          Cloud LLMs (Never receive PII)
─────────────────────────────           ──────────────────────────────
student_id: STU-1001            →       anon_id: ANON-001
full_name:  Jane Doe            →       [NEVER SENT]
email:      jane@uni.edu        →       [NEVER SENT]
dob:        1999-03-15          →       [NEVER SENT]
demographics: {race, gender}   →       [NEVER SENT]

GPA: 2.1                        →       GPA: 2.1 ✅ (not PII)
Program: CS BSc Year 3          →       Program: CS BSc Year 3 ✅
Assessment scores               →       Scores only (no name) ✅
```

## Risk Classification Tiers

| Level | Trigger Signals | Interventions |
|---|---|---|
| `on_track` | GPA ≥ 2.5, active engagement | Self-service resources |
| `watch` | GPA 2.0–2.5 or declining engagement | Office hours, additional resources |
| `at_risk` | GPA < 2.0 or >7 days inactive | Peer tutoring, academic counselling |
| `critical` | GPA < 1.5, multiple late submissions | Counselling, academic accommodation, possible extension |

## Learning Style → Content Matching

| Learning Style | Preferred Content |
|---|---|
| Visual | Videos, simulations, diagrams |
| Reading/Writing | Articles, quizzes, written assignments |
| Kinesthetic | Projects, simulations, hands-on exercises |
| Auditory | Videos, discussions, podcasts |
| Multimodal | All content types |

## Bias Monitoring

Statistical tests run on every cohort analysis:
- **t-test**: Mean grade differences across demographic groups
- **Significance threshold**: p < 0.05
- **Disparity flag**: >10% difference in average scores
- **Outcome**: Flagged disparities escalate to educator for manual review

No automated decisions made on biased models — human educator must review.

## Model Stack

| Role | Model | Why |
|---|---|---|
| Risk classification | Groq (local, FERPA-safe) | Anonymised features only, no PII |
| Performance analysis | OpenAI GPT-4o | Structured trend & gap identification |
| Advisor message | Claude 3.5 Sonnet | Empathetic, growth-mindset language |
| Learning path | sklearn (local) | Deterministic, auditable, no cloud cost |
| Bias detection | SciPy (local) | Statistical rigour, reproducible |

## Setup

```bash
pip install openai anthropic groq numpy pandas scipy scikit-learn

export ANTHROPIC_API_KEY="sk-ant-..."
export OPENAI_API_KEY="sk-..."
export GROQ_API_KEY="gsk_..."
```

## Run

```bash
python education_agent.py
```

Analyses three students across different risk levels:
1. High-performing Data Science MSc student (on track)
2. Struggling CS student with accommodations (at risk)
3. Critical-risk student with very low engagement

## Extending to Production

1. **Canvas LMS**: Connect Canvas REST API for real submission/login data
2. **Blackboard**: Blackboard REST APIs for assessment and engagement events
3. **Coursera**: Coursera for Campus API for MOOC completion data
4. **Pearson**: MyLab & Mastering API for adaptive assessment scores
5. **Real clustering**: Train on full cohort history for better segmentation
6. **Intervention tracking**: Log outcomes to measure which interventions work
7. **Parent/guardian portal**: FERPA-compliant alert to authorised contacts
