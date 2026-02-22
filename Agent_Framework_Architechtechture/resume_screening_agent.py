"""
10d - Resume Screening Agent
An intelligent HR agent that:
  1. Parses and extracts structured data from resumes
  2. Scores candidates against job requirements
  3. Identifies strengths, gaps, and red flags
  4. Ranks and shortlists candidates
  5. Generates interview questions

Supports: OpenAI (paid) | Groq (open source)
"""

import os
import json
from typing import List, Optional
from dataclasses import dataclass, field
from pydantic import BaseModel, Field
from openai import OpenAI
from groq import Groq


# ── Schemas ───────────────────────────────────────────────────────────────────
class ParsedResume(BaseModel):
    name: str
    email: str = ""
    phone: str = ""
    years_of_experience: float
    education: List[str]
    skills: List[str]
    certifications: List[str] = Field(default_factory=list)
    languages: List[str] = Field(default_factory=list)
    previous_roles: List[str]
    notable_projects: List[str] = Field(default_factory=list)
    summary: str


class CandidateScore(BaseModel):
    candidate_name: str
    overall_score: float = Field(..., ge=0, le=100)
    skills_match: float = Field(..., ge=0, le=100)
    experience_match: float = Field(..., ge=0, le=100)
    education_match: float = Field(..., ge=0, le=100)
    strengths: List[str]
    gaps: List[str]
    red_flags: List[str]
    recommendation: str  # 'STRONG_YES' | 'YES' | 'MAYBE' | 'NO'
    reasoning: str


class JobRequirement(BaseModel):
    title: str
    required_skills: List[str]
    preferred_skills: List[str] = Field(default_factory=list)
    min_years_experience: float = 0
    education_required: str = "Any"
    must_haves: List[str] = Field(default_factory=list)
    nice_to_haves: List[str] = Field(default_factory=list)


# ── LLM Helper ───────────────────────────────────────────────────────────────
def get_client(provider: str):
    if provider == "openai":
        return OpenAI(api_key=os.environ["OPENAI_API_KEY"]), "gpt-4o"
    return Groq(api_key=os.environ["GROQ_API_KEY"]), "llama-3.3-70b-versatile"


def llm_json(client, model: str, system: str, user: str) -> dict:
    use_json_mode = "gpt" in model
    kwargs = {"response_format": {"type": "json_object"}} if use_json_mode else {}
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        **kwargs,
    )
    raw = response.choices[0].message.content.strip()
    raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return json.loads(raw)


# ── Sample Resumes (Raw Text) ─────────────────────────────────────────────────
SAMPLE_RESUMES = [
    {
        "name": "Alice Chen",
        "text": """
Alice Chen | alice@email.com | +1-555-0101
Senior ML Engineer | 7 years experience

SKILLS: Python, TensorFlow, PyTorch, Scikit-learn, SQL, Spark, Kubernetes, Docker, AWS, GCP
EDUCATION: MS Computer Science - Stanford University (2017)
CERTIFICATIONS: AWS Solutions Architect, Google Professional ML Engineer

EXPERIENCE:
• ML Lead @ TechCorp (2020-2024): Led team of 5, deployed 12 production ML models, 40% revenue increase
• Senior Data Scientist @ DataCo (2018-2020): Built NLP pipelines processing 10M docs/day
• ML Engineer @ StartupX (2017-2018): Developed recommendation system, 25% CTR improvement

PROJECTS: Built real-time fraud detection system (99.2% accuracy), Published 3 ML papers
"""
    },
    {
        "name": "Bob Smith",
        "text": """
Bob Smith | bob.smith@email.com | 555-0102
Data Analyst | 3 years

SKILLS: Python, R, Tableau, Excel, SQL, basic ML
EDUCATION: BS Statistics - State University (2021)

EXPERIENCE:
• Data Analyst @ RetailCo (2022-2024): Created dashboards, basic reporting
• Junior Analyst @ Agency (2021-2022): Assisted with data cleaning

No significant ML or deep learning experience.
"""
    },
    {
        "name": "Carol Rodriguez",
        "text": """
Dr. Carol Rodriguez | carol@email.com
AI Research Scientist | 5 years | PhD AI

SKILLS: Python, TensorFlow, JAX, Transformers, LLMs, RLHF, PyTorch, CUDA, C++, Rust
EDUCATION: PhD Artificial Intelligence - MIT (2019) | BS CS - CalTech (2014)
PUBLICATIONS: 15 peer-reviewed papers (NeurIPS, ICML, ICLR), h-index: 12

EXPERIENCE:
• Research Scientist @ OpenAI (2022-2024): LLM alignment research, contributed to GPT-4
• AI Researcher @ DeepMind (2019-2022): Reinforcement learning, game AI
• PhD Research (2014-2019): Novel attention mechanisms

NOTABLE: Filed 3 patents, 2M+ citations, keynote speaker at NeurIPS 2023
"""
    },
    {
        "name": "David Park",
        "text": """
David Park | dpark@email.com
Software Engineer (Backend) | 6 years

SKILLS: Java, Spring Boot, Kubernetes, AWS, PostgreSQL, Redis, Kafka
EDUCATION: BS Software Engineering - UC Berkeley (2018)

EXPERIENCE:
• Senior Backend Engineer @ FinTech Inc (2021-2024): Scaled payment processing to 1M TPS
• Backend Developer @ WebCo (2018-2021): REST APIs, microservices

LIMITED ML experience: basic scikit-learn, no deep learning framework experience
"""
    },
]


# ── Resume Screening Agent ────────────────────────────────────────────────────
class ResumeScreeningAgent:
    def __init__(self, provider: str = "openai"):
        self.client, self.model = get_client(provider)

    def parse_resume(self, resume_text: str) -> ParsedResume:
        """Extract structured data from raw resume text."""
        data = llm_json(
            self.client, self.model,
            system=(
                "You are an expert HR tech system. Parse resumes into structured JSON. "
                "Extract all information accurately. Return valid JSON only."
            ),
            user=f"""Parse this resume into JSON with these exact fields:
{{
  "name": str,
  "email": str,
  "phone": str,
  "years_of_experience": float,
  "education": [str],
  "skills": [str],
  "certifications": [str],
  "languages": [str],
  "previous_roles": [str],
  "notable_projects": [str],
  "summary": str
}}

Resume:
{resume_text}""",
        )
        return ParsedResume(**data)

    def score_candidate(self, parsed: ParsedResume, job: JobRequirement) -> CandidateScore:
        """Score a parsed resume against job requirements."""
        data = llm_json(
            self.client, self.model,
            system=(
                "You are an expert recruiter. Score candidates objectively based on job requirements. "
                "Be fair but strict. Return valid JSON only."
            ),
            user=f"""Score this candidate against the job requirements.

JOB: {job.title}
Required Skills: {', '.join(job.required_skills)}
Preferred Skills: {', '.join(job.preferred_skills)}
Min Experience: {job.min_years_experience} years
Education Required: {job.education_required}
Must Haves: {', '.join(job.must_haves)}
Nice to Haves: {', '.join(job.nice_to_haves)}

CANDIDATE:
Name: {parsed.name}
Experience: {parsed.years_of_experience} years
Skills: {', '.join(parsed.skills)}
Education: {', '.join(parsed.education)}
Roles: {', '.join(parsed.previous_roles)}
Certifications: {', '.join(parsed.certifications)}

Return JSON:
{{
  "candidate_name": str,
  "overall_score": float (0-100),
  "skills_match": float (0-100),
  "experience_match": float (0-100),
  "education_match": float (0-100),
  "strengths": [str],
  "gaps": [str],
  "red_flags": [str],
  "recommendation": "STRONG_YES|YES|MAYBE|NO",
  "reasoning": str
}}""",
        )
        return CandidateScore(**data)

    def generate_interview_questions(self, parsed: ParsedResume, job: JobRequirement, score: CandidateScore) -> List[str]:
        """Generate tailored interview questions for the candidate."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are a senior technical recruiter. Generate targeted interview questions."},
                {"role": "user", "content": f"""Generate 5 targeted interview questions for:

Candidate: {parsed.name} ({parsed.years_of_experience}yr exp)
Role: {job.title}
Strengths: {', '.join(score.strengths[:3])}
Gaps: {', '.join(score.gaps[:3])}
Red flags: {', '.join(score.red_flags[:2]) if score.red_flags else 'None'}

Mix technical depth, behavioral, and gap-probing questions."""},
            ],
        )
        questions_text = response.choices[0].message.content
        questions = [q.strip() for q in questions_text.split("\n") if q.strip() and any(c.isdigit() for c in q[:3])]
        return questions[:5]

    def screen_batch(self, resumes: List[dict], job: JobRequirement, top_n: int = 3) -> dict:
        print(f"\n{'='*60}")
        print(f"📋 Resume Screening Agent")
        print(f"Role: {job.title}")
        print(f"Screening {len(resumes)} candidates...")
        print(f"{'='*60}")

        results = []
        for resume_data in resumes:
            print(f"\n🔍 Processing: {resume_data['name']}")
            parsed = self.parse_resume(resume_data["text"])
            score = self.score_candidate(parsed, job)
            results.append({
                "parsed": parsed,
                "score": score,
            })
            print(f"   Overall: {score.overall_score:.1f}/100 | Recommendation: {score.recommendation}")

        # Sort by overall score
        results.sort(key=lambda x: x["score"].overall_score, reverse=True)
        shortlist = results[:top_n]

        print(f"\n{'='*60}")
        print(f"🏆 SHORTLISTED CANDIDATES (Top {top_n})")
        print(f"{'='*60}")

        final_output = []
        for i, r in enumerate(shortlist):
            score = r["score"]
            parsed = r["parsed"]
            questions = self.generate_interview_questions(parsed, job, score)

            print(f"\n#{i+1}: {score.candidate_name}")
            print(f"  Score: {score.overall_score:.1f}/100 | {score.recommendation}")
            print(f"  Skills: {score.skills_match:.0f}% | Exp: {score.experience_match:.0f}% | Edu: {score.education_match:.0f}%")
            print(f"  Strengths: {', '.join(score.strengths[:2])}")
            print(f"  Gaps: {', '.join(score.gaps[:2])}")
            print(f"  Interview Qs: {len(questions)} generated")

            final_output.append({
                "rank": i + 1,
                "name": score.candidate_name,
                "score": score.overall_score,
                "recommendation": score.recommendation,
                "strengths": score.strengths,
                "gaps": score.gaps,
                "red_flags": score.red_flags,
                "interview_questions": questions,
                "reasoning": score.reasoning,
            })

        return {
            "job": job.title,
            "total_screened": len(resumes),
            "shortlisted": len(shortlist),
            "candidates": final_output,
        }


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="openai", choices=["openai", "groq"])
    args = parser.parse_args()

    job = JobRequirement(
        title="Senior ML Engineer",
        required_skills=["Python", "TensorFlow", "PyTorch", "SQL", "Docker"],
        preferred_skills=["Kubernetes", "LLMs", "AWS", "Spark"],
        min_years_experience=4.0,
        education_required="Bachelor's in CS or related field",
        must_haves=["Production ML experience", "Team leadership or mentoring"],
        nice_to_haves=["Publications", "Open source contributions", "PhD"],
    )

    agent = ResumeScreeningAgent(provider=args.provider)
    results = agent.screen_batch(SAMPLE_RESUMES, job, top_n=3)

    print(f"\n\n{'='*60}")
    print("📊 FINAL RESULTS")
    print(f"{'='*60}")
    for c in results["candidates"]:
        print(f"\n#{c['rank']} {c['name']} — {c['score']:.1f}/100 [{c['recommendation']}]")
        print(f"  Interview Questions:")
        for q in c["interview_questions"]:
            print(f"    {q}")
