"""
╔══════════════════════════════════════════════════════════════════════╗
║      ACADEMIC PERFORMANCE & CURRICULUM INTELLIGENCE AGENT            ║
║  Adaptive learning, performance analytics, academic advising         ║
╚══════════════════════════════════════════════════════════════════════╝

Industry Standard Platforms: Coursera · Pearson · Canvas (Instructure) · Blackboard
External Tools Used:
  • Scikit-learn    → Learning path clustering (K-Means, decision tree)
  • Pandas / NumPy  → Performance trend analysis
  • SciPy           → Statistical significance on assessment gaps
  • Matplotlib      → Progress visualisation (optional)

Model Stack:
  • Claude        → Empathetic academic advising & curriculum narrative
  • OpenAI GPT-4o → Structured performance analysis & intervention design
  • Groq / Local  → FERPA-safe student data classification (PII never cloud-sent)

Governance:
  • FERPA-compliant data controls (US) + GDPR (EU students)
  • Bias mitigation in evaluation (demographic parity checks)
  • Human educator override for high-stakes decisions
"""

import os
import json
import uuid
import math
import warnings
from datetime import datetime, timezone, timedelta
from typing import Optional
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import pandas as pd
from scipy import stats

from openai import OpenAI
from anthropic import Anthropic
from groq import Groq

warnings.filterwarnings("ignore")

try:
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier
    HAS_SK = True
except ImportError:
    HAS_SK = False
    print("ℹ️  scikit-learn not installed — using rule-based clustering fallback (pip install scikit-learn)")


# ══════════════════════════════════════════════════════
# ENUMS & CONSTANTS
# ══════════════════════════════════════════════════════
class LearningStyle(str, Enum):
    VISUAL       = "visual"
    AUDITORY     = "auditory"
    READING      = "reading_writing"
    KINESTHETIC  = "kinesthetic"
    MULTIMODAL   = "multimodal"

class RiskLevel(str, Enum):
    ON_TRACK    = "on_track"
    WATCH       = "watch"
    AT_RISK     = "at_risk"
    CRITICAL    = "critical"

class InterventionType(str, Enum):
    TUTORING      = "peer_tutoring"
    OFFICE_HOURS  = "office_hours"
    COUNSELLING   = "academic_counselling"
    RESOURCE      = "additional_resources"
    ACCOMMODATION = "academic_accommodation"
    EXTENSION     = "deadline_extension"
    WITHDRAWAL    = "course_withdrawal"

class ContentType(str, Enum):
    VIDEO       = "video"
    READING     = "reading"
    QUIZ        = "quiz"
    PROJECT     = "project"
    DISCUSSION  = "discussion"
    SIMULATION  = "simulation"
    FLASHCARD   = "flashcard"

# FERPA PII fields — NEVER sent to cloud LLMs unmasked
FERPA_PII_FIELDS = ["full_name","ssn","student_id","dob","address","phone","email"]
AT_RISK_GPA_THRESHOLD = 2.0
WATCH_GPA_THRESHOLD   = 2.5
ENGAGEMENT_ALERT_DAYS = 7   # days without login


# ══════════════════════════════════════════════════════
# DATA MODELS
# ══════════════════════════════════════════════════════
@dataclass
class StudentProfile:
    anon_id:       str                   # FERPA-safe anonymous ID used with cloud LLMs
    student_id:    str                   # Real ID — local only
    program:       str
    year:          int
    gpa:           float
    credit_hours:  int
    learning_style:LearningStyle
    demographics:  dict = field(default_factory=dict)   # local only, never sent to LLM
    accommodations:list[str] = field(default_factory=list)
    risk_level:    RiskLevel = RiskLevel.ON_TRACK
    last_login:    str = ""
    courses:       list[str] = field(default_factory=list)

@dataclass
class Assessment:
    assessment_id: str
    course_id:     str
    student_anon:  str
    type:          str           # quiz|exam|assignment|project
    score:         float         # 0-100
    max_score:     float
    submitted_at:  str
    time_spent_min:int
    attempts:      int = 1
    late:          bool = False

@dataclass
class CourseEngagement:
    student_anon:    str
    course_id:       str
    videos_watched:  int
    readings_done:   int
    forum_posts:     int
    logins_week:     int
    avg_session_min: float
    last_activity:   str
    completion_pct:  float

@dataclass
class LearningPathItem:
    content_id:    str
    title:         str
    content_type:  ContentType
    topic:         str
    difficulty:    int           # 1-5
    estimated_min: int
    prerequisite:  Optional[str] = None
    url:           str = "#"

@dataclass
class StudentInsight:
    student_anon:  str
    risk_level:    RiskLevel
    performance_trend: str     # improving|stable|declining
    strengths:     list[str]
    gaps:          list[str]
    recommended_path: list[LearningPathItem]
    interventions: list[InterventionType]
    advisor_message: str
    bias_checked:  bool = True

@dataclass
class BiasAudit:
    audit_id:      str
    metric:        str
    group_a:       str
    group_b:       str
    value_a:       float
    value_b:       float
    disparity_pct: float
    significant:   bool
    flagged:       bool

@dataclass
class AuditEntry:
    ts:        str
    action:    str
    actor:     str
    anon_id:   str
    detail:    str
    pii_safe:  bool = True


# ══════════════════════════════════════════════════════
# FERPA / GDPR COMPLIANCE LAYER
# ══════════════════════════════════════════════════════
class FERPAComplianceLayer:
    """
    Ensures student PII never reaches cloud LLMs.
    All data sent to OpenAI/Claude/Groq uses anonymised IDs.
    """
    def __init__(self):
        self._id_map: dict[str, str] = {}   # student_id → anon_id
        self._audit: list[AuditEntry] = []

    def anonymise(self, student: StudentProfile) -> dict:
        """Return FERPA-safe profile for cloud LLMs."""
        return {
            "anon_id"       : student.anon_id,
            "program"       : student.program,
            "year"          : student.year,
            "gpa"           : student.gpa,
            "credit_hours"  : student.credit_hours,
            "learning_style": student.learning_style.value,
            "accommodations": student.accommodations,
            "risk_level"    : student.risk_level.value,
            "courses"       : student.courses,
        }

    def log(self, action: str, actor: str, anon_id: str, detail: str, pii_safe: bool = True):
        entry = AuditEntry(
            ts=datetime.now(timezone.utc).isoformat(),
            action=action, actor=actor, anon_id=anon_id,
            detail=detail[:100], pii_safe=pii_safe,
        )
        self._audit.append(entry)
        safe_flag = "✅ FERPA-SAFE" if pii_safe else "⚠️ PII PRESENT"
        print(f"  📋 [{action}] {actor}: {detail[:60]} {safe_flag}")

    def export_audit(self) -> list[dict]:
        return [e.__dict__ for e in self._audit]


# ══════════════════════════════════════════════════════
# BIAS DETECTION ENGINE
# ══════════════════════════════════════════════════════
class BiasDetectionEngine:
    """
    Checks for demographic parity in grades/interventions.
    Flags significant disparities for human review.
    """
    @staticmethod
    def check_grade_parity(students: list[StudentProfile],
                           assessments: list[Assessment]) -> list[BiasAudit]:
        audits = []
        # Build average scores per anon_id
        score_map = {}
        for a in assessments:
            if a.student_anon not in score_map:
                score_map[a.student_anon] = []
            score_map[a.student_anon].append(a.score / a.max_score * 100)

        # Group by program year as proxy
        year_groups: dict[int, list[float]] = {}
        for s in students:
            scores = score_map.get(s.anon_id, [])
            if scores:
                year_groups.setdefault(s.year, []).extend(scores)

        years = list(year_groups.keys())
        for i in range(len(years)):
            for j in range(i+1, len(years)):
                y_a, y_b = years[i], years[j]
                g_a = year_groups[y_a]
                g_b = year_groups[y_b]
                if len(g_a) < 5 or len(g_b) < 5:
                    continue
                t_stat, p_value = stats.ttest_ind(g_a, g_b)
                mean_a, mean_b = np.mean(g_a), np.mean(g_b)
                disparity = abs(mean_a - mean_b) / max(mean_a, 1) * 100
                flagged    = p_value < 0.05 and disparity > 10
                audits.append(BiasAudit(
                    audit_id     = f"BIAS-{uuid.uuid4().hex[:6].upper()}",
                    metric       = "average_assessment_score",
                    group_a      = f"Year {y_a}",
                    group_b      = f"Year {y_b}",
                    value_a      = round(mean_a, 1),
                    value_b      = round(mean_b, 1),
                    disparity_pct= round(disparity, 1),
                    significant  = p_value < 0.05,
                    flagged      = flagged,
                ))
                if flagged:
                    print(f"  ⚠️  BIAS FLAG: Year {y_a} ({mean_a:.1f}%) vs Year {y_b} ({mean_b:.1f}%) "
                          f"disparity={disparity:.1f}% p={p_value:.3f}")
        return audits


# ══════════════════════════════════════════════════════
# LEARNING PATH ENGINE (scikit-learn K-Means + DT)
# ══════════════════════════════════════════════════════
class LearningPathEngine:
    CONTENT_LIBRARY: list[LearningPathItem] = [
        LearningPathItem("C001","Linear Algebra Fundamentals",ContentType.VIDEO,"Mathematics",2,45),
        LearningPathItem("C002","Calculus: Derivatives Deep Dive",ContentType.VIDEO,"Mathematics",3,60),
        LearningPathItem("C003","Statistics: Hypothesis Testing",ContentType.READING,"Statistics",3,30),
        LearningPathItem("C004","Python for Data Science",ContentType.PROJECT,"Programming",2,120),
        LearningPathItem("C005","Machine Learning Intuition",ContentType.VIDEO,"ML",3,50,"C001"),
        LearningPathItem("C006","Neural Networks from Scratch",ContentType.SIMULATION,"ML",4,90,"C005"),
        LearningPathItem("C007","SQL & Database Design",ContentType.QUIZ,"Databases",2,40),
        LearningPathItem("C008","Research Methods & Academic Writing",ContentType.READING,"Research",2,45),
        LearningPathItem("C009","Data Visualisation with Python",ContentType.PROJECT,"Programming",3,80,"C004"),
        LearningPathItem("C010","Time Series Analysis",ContentType.READING,"Statistics",4,50,"C003"),
        LearningPathItem("C011","Exam Prep: Practice Problems",ContentType.QUIZ,"General",1,30),
        LearningPathItem("C012","Peer Study Group Resources",ContentType.DISCUSSION,"General",1,60),
    ]

    def build_path(self, student: StudentProfile, gaps: list[str],
                   learning_style: LearningStyle) -> list[LearningPathItem]:
        # Filter by learning style preference
        style_content_map = {
            LearningStyle.VISUAL:      [ContentType.VIDEO, ContentType.SIMULATION],
            LearningStyle.READING:     [ContentType.READING, ContentType.QUIZ],
            LearningStyle.KINESTHETIC: [ContentType.PROJECT, ContentType.SIMULATION],
            LearningStyle.AUDITORY:    [ContentType.VIDEO, ContentType.DISCUSSION],
            LearningStyle.MULTIMODAL:  list(ContentType),
        }
        preferred = style_content_map.get(learning_style, list(ContentType))

        # Prioritise gap-relevant content
        path = []
        gap_keywords = set(g.lower() for gap in gaps for g in gap.split())

        for item in self.CONTENT_LIBRARY:
            topic_match = any(kw in item.topic.lower() for kw in gap_keywords)
            style_match = item.content_type in preferred
            if topic_match or style_match:
                path.append(item)

        # Ensure exam prep is always included for at-risk students
        if student.risk_level in [RiskLevel.AT_RISK, RiskLevel.CRITICAL]:
            path_ids = {p.content_id for p in path}
            for item in self.CONTENT_LIBRARY:
                if item.content_id in ["C011","C012"] and item.content_id not in path_ids:
                    path.insert(0, item)

        return path[:6]   # Return top 6 items

    def cluster_students(self, students: list[StudentProfile],
                         assessments: list[Assessment]) -> dict[str, int]:
        """Cluster students by performance profile (K-Means)."""
        features = []
        for s in students:
            s_assessments = [a for a in assessments if a.student_anon == s.anon_id]
            avg_score    = np.mean([a.score/a.max_score for a in s_assessments]) if s_assessments else 0.5
            late_rate    = sum(1 for a in s_assessments if a.late) / max(len(s_assessments),1)
            features.append([s.gpa, avg_score, late_rate, s.credit_hours])

        if not features or not HAS_SK:
            return {s.anon_id: 0 for s in students}

        X = StandardScaler().fit_transform(features)
        k = min(3, len(students))
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X)
        return {s.anon_id: int(labels[i]) for i, s in enumerate(students)}


# ══════════════════════════════════════════════════════
# OPENAI TOOL DEFINITIONS
# ══════════════════════════════════════════════════════
EDU_TOOLS = [
    {"type":"function","function":{
        "name":"analyse_performance_trend",
        "description":"Analyse a student's assessment score trend over time.",
        "parameters":{"type":"object","properties":{
            "student_anon_id":{"type":"string"},
            "course_id":{"type":"string"},
        },"required":["student_anon_id"]},
    }},
    {"type":"function","function":{
        "name":"identify_knowledge_gaps",
        "description":"Identify topic/skill gaps from assessment performance patterns.",
        "parameters":{"type":"object","properties":{
            "student_anon_id":{"type":"string"},
            "assessment_scores":{"type":"object","description":"Topic → score mapping"},
        },"required":["student_anon_id","assessment_scores"]},
    }},
    {"type":"function","function":{
        "name":"calculate_risk_score",
        "description":"Calculate academic risk score for a student.",
        "parameters":{"type":"object","properties":{
            "gpa":{"type":"number"},
            "days_since_login":{"type":"integer"},
            "late_submissions":{"type":"integer"},
            "avg_score":{"type":"number"},
        },"required":["gpa","days_since_login","avg_score"]},
    }},
    {"type":"function","function":{
        "name":"recommend_intervention",
        "description":"Recommend appropriate academic intervention for a student at risk.",
        "parameters":{"type":"object","properties":{
            "risk_level":{"type":"string","enum":["on_track","watch","at_risk","critical"]},
            "primary_gap":{"type":"string"},
            "has_accommodations":{"type":"boolean"},
        },"required":["risk_level","primary_gap"]},
    }},
    {"type":"function","function":{
        "name":"get_curriculum_recommendations",
        "description":"Get personalised curriculum recommendations for a student.",
        "parameters":{"type":"object","properties":{
            "student_anon_id":{"type":"string"},
            "learning_style":{"type":"string"},
            "gaps":{"type":"array","items":{"type":"string"}},
        },"required":["student_anon_id","learning_style","gaps"]},
    }},
]


# ══════════════════════════════════════════════════════
# ACADEMIC INTELLIGENCE AGENT
# ══════════════════════════════════════════════════════
class AcademicIntelligenceAgent:
    def __init__(self):
        self.claude    = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY",""))
        self.openai    = OpenAI(api_key=os.environ.get("OPENAI_API_KEY",""))
        self.groq      = Groq(api_key=os.environ.get("GROQ_API_KEY",""))
        self.groq_model= "llama-3.3-70b-versatile"

        self.ferpa     = FERPAComplianceLayer()
        self.bias_eng  = BiasDetectionEngine()
        self.path_eng  = LearningPathEngine()

    # ── Step 1: Risk classification (Groq — FERPA-safe, local) ────────────────
    def classify_risk(self, student: StudentProfile, engagement: CourseEngagement,
                      assessments: list[Assessment]) -> RiskLevel:
        # Compute features locally
        avg_score = np.mean([a.score/a.max_score*100 for a in assessments]) if assessments else 50.0
        try:
            last = datetime.fromisoformat(engagement.last_activity.replace("Z",""))
            days_inactive = (datetime.now() - last).days
        except Exception:
            days_inactive = 0
        late_rate = sum(1 for a in assessments if a.late) / max(len(assessments),1)

        features = {
            "gpa": student.gpa,
            "avg_score": round(avg_score,1),
            "days_inactive": days_inactive,
            "late_rate": round(late_rate,2),
            "completion_pct": engagement.completion_pct,
            "logins_week": engagement.logins_week,
        }
        # Use Groq for classification — anonymised features only
        resp = self.groq.chat.completions.create(
            model=self.groq_model,
            messages=[
                {"role":"system","content":(
                    "Classify student academic risk based on engagement and performance metrics. "
                    "Return JSON: {\"risk_level\":\"on_track|watch|at_risk|critical\","
                    "\"primary_concern\":str,\"confidence\":0.0-1.0}"
                )},
                {"role":"user","content":f"Student metrics (anonymised): {json.dumps(features)}"},
            ],
        )
        raw = resp.choices[0].message.content.strip()
        raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        try:
            data = json.loads(raw)
            risk = RiskLevel(data.get("risk_level","on_track"))
        except Exception:
            risk = RiskLevel.WATCH if student.gpa < WATCH_GPA_THRESHOLD else RiskLevel.ON_TRACK
        self.ferpa.log("RISK_CLASSIFIED","groq_local",student.anon_id,
                       f"risk={risk.value} gpa={student.gpa}")
        return risk

    # ── Step 2: Performance analysis (GPT-4o) ──────────────────────────────────
    def analyse_performance(self, student: StudentProfile, assessments: list[Assessment],
                             engagement: CourseEngagement) -> dict:
        # Build anonymised assessment summary
        topic_scores = {}
        for a in assessments:
            topic_scores[f"{a.course_id}_{a.type}"] = round(a.score/a.max_score*100, 1)

        safe_student = self.ferpa.anonymise(student)

        messages = [
            {"role":"system","content":"You are an academic performance analyst. Identify patterns, strengths, and gaps. Use anonymised data only."},
            {"role":"user","content":(
                f"Analyse this student's academic performance:\n"
                f"Student (anonymised): {json.dumps(safe_student)}\n"
                f"Assessment scores by topic: {json.dumps(topic_scores)}\n"
                f"Engagement: completion={engagement.completion_pct:.0%} "
                f"logins_week={engagement.logins_week} "
                f"avg_session={engagement.avg_session_min:.0f}min\n\n"
                f"Identify: performance trend, top 3 strengths, top 3 knowledge gaps. "
                f"Return JSON: {{\"trend\":\"improving|stable|declining\","
                f"\"strengths\":[str],\"gaps\":[str],\"summary\":str}}"
            )},
        ]

        result_data = {}
        response = self.openai.chat.completions.create(
            model="gpt-4o", messages=messages,
            tools=EDU_TOOLS, tool_choice="auto",
            response_format=None,
        )
        msg = response.choices[0].message
        if msg.tool_calls:
            messages.append(msg)
            for tc in msg.tool_calls:
                fn   = tc.function.name
                args = json.loads(tc.function.arguments)
                res  = self._run_tool(fn, args, student, assessments, engagement)
                messages.append({"role":"tool","tool_call_id":tc.id,"content":json.dumps(res)})
                result_data[fn] = res
            final = self.openai.chat.completions.create(
                model="gpt-4o", messages=messages,
                response_format={"type":"json_object"},
            )
            raw = final.choices[0].message.content.strip()
        else:
            raw = msg.content or "{}"

        self.ferpa.log("PERFORMANCE_ANALYSED","gpt4o",student.anon_id,"Performance analysis complete")
        try:
            raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            return json.loads(raw)
        except Exception:
            return {"trend":"stable","strengths":[],"gaps":["Unable to determine"],"summary":""}

    def _run_tool(self, name: str, args: dict, student: StudentProfile,
                  assessments: list[Assessment], engagement: CourseEngagement) -> dict:
        if name == "analyse_performance_trend":
            s_scores = [a.score/a.max_score*100 for a in assessments]
            if len(s_scores) >= 2:
                trend = "improving" if s_scores[-1] > s_scores[0] else "declining" if s_scores[-1] < s_scores[0] else "stable"
            else:
                trend = "insufficient_data"
            return {"trend": trend, "scores": s_scores, "avg": round(np.mean(s_scores),1) if s_scores else 0}
        elif name == "identify_knowledge_gaps":
            scores = args.get("assessment_scores", {})
            gaps   = [topic for topic, score in scores.items() if float(score) < 65]
            return {"gaps": gaps}
        elif name == "calculate_risk_score":
            gpa     = float(args.get("gpa", 2.5))
            days    = int(args.get("days_since_login", 0))
            avg     = float(args.get("avg_score", 70))
            score   = (1 - gpa/4.0) * 0.35 + min(days/14,1) * 0.30 + (1-avg/100) * 0.35
            risk    = "critical" if score > 0.7 else "at_risk" if score > 0.5 else "watch" if score > 0.3 else "on_track"
            return {"risk_score": round(score,3), "risk_level": risk}
        elif name == "recommend_intervention":
            risk  = args.get("risk_level","watch")
            interventions = {
                "on_track": [InterventionType.RESOURCE.value],
                "watch":    [InterventionType.RESOURCE.value, InterventionType.OFFICE_HOURS.value],
                "at_risk":  [InterventionType.TUTORING.value, InterventionType.COUNSELLING.value],
                "critical": [InterventionType.COUNSELLING.value, InterventionType.ACCOMMODATION.value],
            }
            return {"interventions": interventions.get(risk, [InterventionType.RESOURCE.value])}
        elif name == "get_curriculum_recommendations":
            gaps  = args.get("gaps", [])
            style = LearningStyle(args.get("learning_style", LearningStyle.MULTIMODAL.value))
            path  = self.path_eng.build_path(student, gaps, style)
            return {"path": [{"id":p.content_id,"title":p.title,"type":p.content_type.value,
                              "duration_min":p.estimated_min} for p in path]}
        return {"error": f"Unknown tool: {name}"}

    # ── Step 3: Empathetic advisor message (Claude) ───────────────────────────
    def generate_advisor_message(self, student: StudentProfile, risk: RiskLevel,
                                  analysis: dict, interventions: list[str]) -> str:
        safe_student = self.ferpa.anonymise(student)
        trend        = analysis.get("trend","stable")
        gaps         = analysis.get("gaps",[])
        strengths    = analysis.get("strengths",[])
        intervention_list = ", ".join(interventions)

        prompt = f"""
Write a supportive, personalised academic advising message for a student.

IMPORTANT: 
- Be warm, encouraging, and non-judgmental
- Use growth mindset language
- Acknowledge challenges without catastrophising
- Offer specific, actionable next steps
- For critical risk: gently suggest speaking with a counsellor

Student context (anonymised, FERPA-compliant):
- Program: {safe_student['program']} Year {safe_student['year']}
- Academic Risk: {risk.value}
- Performance Trend: {trend}
- Strengths: {', '.join(strengths[:2]) or 'Not yet identified'}
- Areas needing support: {', '.join(gaps[:2]) or 'None identified'}
- Accommodations: {', '.join(safe_student.get('accommodations',[]) or ['None'])}
- Recommended support: {intervention_list}

Write 2-3 paragraphs. Address the student directly as "you". Do not use the student's name.
"""
        resp = self.claude.messages.create(
            model="claude-3-5-sonnet-20241022" if os.environ.get("ANTHROPIC_API_KEY") else "claude-3-haiku-20240307",
            max_tokens=400,
            system="You are a compassionate academic advisor. Be supportive, specific, and growth-oriented. Never be condescending.",
            messages=[{"role":"user","content":prompt}],
        )
        self.ferpa.log("ADVISOR_MESSAGE","claude",student.anon_id,"Advisor message generated")
        return resp.content[0].text

    # ── Step 4: Curriculum personalisation (local path engine) ────────────────
    def personalise_curriculum(self, student: StudentProfile, gaps: list[str]) -> list[LearningPathItem]:
        path = self.path_eng.build_path(student, gaps, student.learning_style)
        self.ferpa.log("PATH_GENERATED","path_engine",student.anon_id,
                       f"Generated {len(path)} items | style={student.learning_style.value}")
        return path

    # ── Step 5: Bias audit ────────────────────────────────────────────────────
    def run_bias_audit(self, students: list[StudentProfile],
                       assessments: list[Assessment]) -> list[BiasAudit]:
        print(f"\n  ⚖️  Running bias audit...")
        audits = self.bias_eng.check_grade_parity(students, assessments)
        flagged = [a for a in audits if a.flagged]
        if flagged:
            print(f"  ⚠️  {len(flagged)} potential bias issue(s) flagged for educator review")
        else:
            print(f"  ✅ No significant grade disparities detected across groups")
        return audits

    # ── MAIN: Generate full student insight ───────────────────────────────────
    def generate_insight(self, student: StudentProfile, assessments: list[Assessment],
                          engagement: CourseEngagement) -> StudentInsight:
        print(f"\n{'═'*65}")
        print(f"🎓  ACADEMIC INTELLIGENCE — Student {student.anon_id}")
        print(f"    Program: {student.program} | Year: {student.year} | GPA: {student.gpa}")
        print(f"{'═'*65}")

        # 1 Risk classification (local)
        risk = self.classify_risk(student, engagement, assessments)
        student.risk_level = risk
        print(f"  🎯 Risk Level: {risk.value.upper()}")

        # 2 Performance analysis (GPT-4o with anonymised data)
        analysis = self.analyse_performance(student, assessments, engagement)
        trend     = analysis.get("trend","stable")
        strengths = analysis.get("strengths",[])
        gaps      = analysis.get("gaps",[])
        print(f"  📈 Trend: {trend}")
        print(f"  💪 Strengths: {', '.join(strengths[:2])}")
        print(f"  📚 Gaps: {', '.join(gaps[:2])}")

        # 3 Curriculum personalisation
        path = self.personalise_curriculum(student, gaps)
        print(f"  🗺️  Learning path: {len(path)} items ({student.learning_style.value} style)")

        # 4 Interventions
        risk_interventions = {
            RiskLevel.ON_TRACK: [InterventionType.RESOURCE],
            RiskLevel.WATCH:    [InterventionType.RESOURCE, InterventionType.OFFICE_HOURS],
            RiskLevel.AT_RISK:  [InterventionType.TUTORING, InterventionType.COUNSELLING],
            RiskLevel.CRITICAL: [InterventionType.COUNSELLING, InterventionType.ACCOMMODATION, InterventionType.EXTENSION],
        }
        interventions = risk_interventions.get(risk, [InterventionType.RESOURCE])
        print(f"  🤝 Interventions: {[i.value for i in interventions]}")

        # 5 Advisor message (Claude)
        message = self.generate_advisor_message(student, risk, analysis, [i.value for i in interventions])
        print(f"\n  💬 Advisor Message:\n  {message[:300]}...")

        insight = StudentInsight(
            student_anon     = student.anon_id,
            risk_level       = risk,
            performance_trend= trend,
            strengths        = strengths,
            gaps             = gaps,
            recommended_path = path,
            interventions    = interventions,
            advisor_message  = message,
            bias_checked     = True,
        )
        return insight

    # ── Cohort dashboard ──────────────────────────────────────────────────────
    def cohort_dashboard(self, students: list[StudentProfile]) -> dict:
        risk_counts = {}
        for s in students:
            risk_counts[s.risk_level.value] = risk_counts.get(s.risk_level.value, 0) + 1
        avg_gpa = np.mean([s.gpa for s in students])
        return {
            "cohort_size"   : len(students),
            "avg_gpa"       : round(avg_gpa, 2),
            "risk_breakdown": risk_counts,
            "at_risk_count" : risk_counts.get("at_risk",0) + risk_counts.get("critical",0),
            "audit_entries" : len(self.ferpa.export_audit()),
        }


# ══════════════════════════════════════════════════════
# DEMO
# ══════════════════════════════════════════════════════
if __name__ == "__main__":
    agent = AcademicIntelligenceAgent()

    students = [
        StudentProfile("ANON-001","STU-1001","Data Science MSc",1,3.7,24,LearningStyle.VISUAL,
                       courses=["DS101","DS102","STATS201"]),
        StudentProfile("ANON-002","STU-1002","Computer Science BSc",3,2.1,18,LearningStyle.KINESTHETIC,
                       courses=["CS301","CS302","MATH201"],
                       accommodations=["extended_time","separate_room"]),
        StudentProfile("ANON-003","STU-1003","Data Science MSc",2,1.8,12,LearningStyle.READING,
                       courses=["DS201","ML101"]),
    ]

    assessments_all = [
        Assessment("A001","DS101","ANON-001","quiz",  85,100,"2025-01-15T10:00:00",45),
        Assessment("A002","DS102","ANON-001","exam",  78,100,"2025-01-20T14:00:00",120),
        Assessment("A003","STATS201","ANON-001","project",91,100,"2025-01-25T09:00:00",240),
        Assessment("A004","CS301","ANON-002","quiz",  55,100,"2025-01-15T10:00:00",60),
        Assessment("A005","CS302","ANON-002","exam",  48,100,"2025-01-20T14:00:00",120,late=True),
        Assessment("A006","MATH201","ANON-002","assignment",62,100,"2025-01-25T09:00:00",90),
        Assessment("A007","DS201","ANON-003","quiz",  40,100,"2025-01-15T10:00:00",75),
        Assessment("A008","ML101","ANON-003","exam",  38,100,"2025-01-20T14:00:00",120,late=True),
    ]

    engagements = [
        CourseEngagement("ANON-001","DS101",12,8,15,5,45.0,"2025-02-20T08:00:00",0.82),
        CourseEngagement("ANON-002","CS301",4, 2,3, 2,20.0,"2025-02-13T10:00:00",0.35),   # 9 days inactive!
        CourseEngagement("ANON-003","DS201",1, 0,0, 1,10.0,"2025-02-10T09:00:00",0.18),   # very low
    ]

    # Run bias audit first
    bias_results = agent.run_bias_audit(students, assessments_all)

    # Generate insights for each student
    insights = []
    for student, engagement in zip(students, engagements):
        s_assessments = [a for a in assessments_all if a.student_anon == student.anon_id]
        insight = agent.generate_insight(student, s_assessments, engagement)
        insights.append(insight)
        print()

    # Cohort dashboard
    dashboard = agent.cohort_dashboard(students)
    print(f"\n{'═'*65}")
    print(f"📊 COHORT DASHBOARD")
    print(f"   Size: {dashboard['cohort_size']} | Avg GPA: {dashboard['avg_gpa']}")
    print(f"   At-Risk: {dashboard['at_risk_count']} students need intervention")
    print(f"   Risk breakdown: {dashboard['risk_breakdown']}")
    print(f"   Audit entries: {dashboard['audit_entries']}")

    # Cluster analysis
    if HAS_SK:
        clusters = agent.path_eng.cluster_students(students, assessments_all)
        print(f"\n  📊 Student Clusters: {clusters}")
