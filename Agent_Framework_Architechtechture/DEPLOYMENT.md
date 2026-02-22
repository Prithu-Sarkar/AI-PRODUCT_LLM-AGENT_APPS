# Deployment Guide — LLM Agent Showcase

## Prerequisites

```bash
git clone <repo>
cd llm-agent-showcase
pip install -r requirements.txt
cp .env.example .env  # Fill in your API keys
```

**.env.example**
```
OPENAI_API_KEY=sk-...
GROQ_API_KEY=gsk_...
ANTHROPIC_API_KEY=sk-ant-...
GOOGLE_API_KEY=AIza...
```

---

## Choosing a Provider

| Provider | Model | Cost | Use Case |
|---|---|---|---|
| `openai` | gpt-4o | Paid | Production, best quality |
| `groq` | llama-3.3-70b | Free tier | Dev/testing, fast |
| `anthropic` | claude-3-5-sonnet | Paid | Long context, nuance |
| `ollama` | llama3.2 | Free | Fully local, private |

All agents accept `--provider openai` or `--provider groq`.

---

## Running Each Agent Locally

### 01 — OpenAI ADK Agent
```bash
python 01_openai_adk/openai_adk_agent.py --provider openai
python 01_openai_adk/openai_adk_agent.py --provider groq
```

### 02 — Google ADK Agent
```bash
python 02_google_adk/google_adk_agent.py --provider google
python 02_google_adk/google_adk_agent.py --provider groq   # fallback
```

### 03 — Plugin Agent
```bash
python 03_plugins/plugin_agent.py --provider openai
python 03_plugins/plugin_agent.py --provider groq
```

### 04 — Callback Agent
```bash
python 04_callbacks/callback_agent.py --provider openai
```

### 05 — Tool Call Agent
```bash
python 05_tool_calls/tool_call_agent.py --provider openai
python 05_tool_calls/tool_call_agent.py --provider groq
```

### 06 — Memory Agent
```bash
# First run: creates memory files
python 06_memory/memory_agent.py --provider openai

# Subsequent runs: loads persisted memory
python 06_memory/memory_agent.py --provider groq
```

### 07 — Structured Output Agent
```bash
python 07_structured_output/structured_output_agent.py --provider openai
python 07_structured_output/structured_output_agent.py --provider groq
```

### 08 — Model-Agnostic Agent
```bash
# Auto-selects best available provider
python 08_model_agnostic/model_agnostic_agent.py

# Force specific provider
python 08_model_agnostic/model_agnostic_agent.py --provider groq
```

### 09 — Multi-Agent System
```bash
# Sequential pipeline
python 09_multi_agent/multi_agent.py --provider openai --mode pipeline

# Parallel execution
python 09_multi_agent/multi_agent.py --provider groq --mode parallel --topic "Climate change solutions"
```

### 10a — Deep Research Agent
```bash
python 10_example_agents/deep_research/deep_research_agent.py \
  --provider openai \
  --question "What are the long-term effects of remote work on productivity?"
```

### 10b — Reranking & Fusion Agent
```bash
python 10_example_agents/reranking_fusion/reranking_fusion_agent.py --provider openai
```

### 10c — Trading Agent
```bash
# Paper trading only — educational use
python 10_example_agents/trading/trading_agent.py --provider openai --risk medium
python 10_example_agents/trading/trading_agent.py --provider groq --risk low
```

### 10d — Resume Screening Agent
```bash
python 10_example_agents/resume_screening/resume_screening_agent.py --provider openai
```

---

## Deploying as a FastAPI Service

Create `app.py` at root level:

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import sys, os
sys.path.insert(0, ".")

app = FastAPI(title="LLM Agent Showcase API")

class QueryRequest(BaseModel):
    message: str
    provider: str = "groq"

@app.post("/research")
def research(req: QueryRequest):
    from deep_research.deep_research_agent import DeepResearchAgent
    agent = DeepResearchAgent(provider=req.provider)
    return agent.research(req.message)

@app.post("/screen-resumes")
def screen(req: QueryRequest):
    # ...similar pattern
    pass
```

```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
# API docs: http://localhost:8000/docs
```

---

## Docker Deployment

**Dockerfile:**
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
```

```bash
docker build -t llm-agent-showcase .
docker run -p 8000:8000 \
  -e OPENAI_API_KEY=$OPENAI_API_KEY \
  -e GROQ_API_KEY=$GROQ_API_KEY \
  llm-agent-showcase
```

---

## Cloud Deployment

### AWS Lambda (Serverless)
```bash
pip install mangum
# Wrap FastAPI with Mangum handler
# Deploy with AWS SAM or Serverless Framework
```

### Google Cloud Run
```bash
gcloud run deploy llm-agents \
  --source . \
  --region us-central1 \
  --set-env-vars OPENAI_API_KEY=$OPENAI_API_KEY,GROQ_API_KEY=$GROQ_API_KEY \
  --allow-unauthenticated
```

### Railway / Render / Fly.io
```bash
# Railway
railway up

# Render — connect GitHub repo, set env vars in dashboard

# Fly.io
fly launch
fly secrets set OPENAI_API_KEY=sk-...  GROQ_API_KEY=gsk_...
fly deploy
```

---

## Environment Variables Reference

| Variable | Required | Description |
|---|---|---|
| `OPENAI_API_KEY` | For openai provider | OpenAI API key |
| `GROQ_API_KEY` | For groq provider | Groq API key (free tier) |
| `ANTHROPIC_API_KEY` | For anthropic provider | Anthropic API key |
| `GOOGLE_API_KEY` | For google provider | Google AI API key |

---

## Cost Estimation

| Agent | Provider | Est. Cost / Run |
|---|---|---|
| Simple chat | Groq (Llama 3.3) | **Free** |
| Multi-agent pipeline | OpenAI GPT-4o | ~$0.05–0.20 |
| Deep research | OpenAI GPT-4o | ~$0.10–0.50 |
| Resume screening (4 resumes) | OpenAI GPT-4o | ~$0.05–0.15 |
| Trading analysis | OpenAI GPT-4o | ~$0.03–0.10 |

**Tip:** Use `--provider groq` during development to minimize costs.
