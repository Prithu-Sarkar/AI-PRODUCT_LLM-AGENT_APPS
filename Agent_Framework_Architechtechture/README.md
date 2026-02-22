# 🤖 LLM Agent Showcase

A complete, production-ready collection of LLM agent patterns and example agents. Every agent supports **OpenAI GPT-4o** (paid) and **Groq Llama 3.3** (free/open source) via a simple `--provider` flag.

---

## 📁 Project Structure

```
llm-agent-showcase/
│
├── 01_openai_adk/            # OpenAI Agents SDK pattern
├── 02_google_adk/            # Google ADK (Gemini) pattern
├── 03_plugins/               # Plugin/tool registry system
├── 04_callbacks/             # Lifecycle hooks & guardrails
├── 05_tool_calls/            # Function calling (parallel tools)
├── 06_memory/                # Short-term + Long-term + Semantic memory
├── 07_structured_output/     # Pydantic-validated JSON responses
├── 08_model_agnostic/        # Unified multi-provider abstraction
├── 09_multi_agent/           # Orchestrator + specialist agents
│
├── 10_example_agents/
│   ├── deep_research/        # Autonomous multi-step research
│   ├── reranking_fusion/     # RAG + RRF + LLM reranking
│   ├── trading/              # Paper trading agent (educational)
│   └── resume_screening/     # HR candidate screening
│
├── requirements.txt
├── DEPLOYMENT.md
└── README.md  ← you are here
```

---

## 🚀 Quick Start

```bash
# 1. Clone & install
pip install -r requirements.txt

# 2. Set your API keys (.env file or shell exports)
export OPENAI_API_KEY="sk-..."     # Paid — best quality
export GROQ_API_KEY="gsk_..."      # Free tier — great for dev

# 3. Run any agent
python 01_openai_adk/openai_adk_agent.py --provider groq
```

---

## 🧩 Core Patterns

| # | Pattern | Key Concept | File |
|---|---|---|---|
| 01 | **OpenAI ADK** | Chat loop, message history | `01_openai_adk/` |
| 02 | **Google ADK** | Gemini sessions + fallback | `02_google_adk/` |
| 03 | **Plugins** | Decorator-based tool registry | `03_plugins/` |
| 04 | **Callbacks** | `on_start`, `on_response`, guardrails | `04_callbacks/` |
| 05 | **Tool Calls** | Parallel function execution | `05_tool_calls/` |
| 06 | **Memory** | Short + Long + Semantic (ChromaDB) | `06_memory/` |
| 07 | **Structured Output** | Pydantic schemas, JSON mode | `07_structured_output/` |
| 08 | **Model Agnostic** | Provider abstraction + auto-fallback | `08_model_agnostic/` |
| 09 | **Multi-Agent** | Orchestrator + pipeline + parallel | `09_multi_agent/` |

---

## 🏗️ Example Agents

### 🔬 Deep Research Agent (`10a`)
- Decomposes questions → sub-questions
- Searches & gathers info per sub-question
- Synthesizes into structured report
- Self-critique & refinement loop

```bash
python 10_example_agents/deep_research/deep_research_agent.py \
  --provider groq \
  --question "What is the future of quantum computing?"
```

### 🔄 Reranking & Fusion Agent (`10b`)
- Multi-query expansion (3 query variants)
- Reciprocal Rank Fusion (RRF) across retrievals
- LLM-based semantic reranking (cross-encoder style)
- RAG answer generation from top documents

```bash
python 10_example_agents/reranking_fusion/reranking_fusion_agent.py --provider openai
```

### 📈 Trading Agent (`10c`) ⚠️ Educational Only
- Technical analysis (SMA, RSI, MACD, Bollinger Bands)
- LLM-based signal generation
- Risk-managed position sizing
- Paper trading with PnL tracking

```bash
python 10_example_agents/trading/trading_agent.py --provider groq --risk medium
```

### 📋 Resume Screening Agent (`10d`)
- Parse raw resume text → structured profiles
- Score candidates against job requirements
- Identify strengths, gaps, red flags
- Generate tailored interview questions
- Rank & shortlist candidates

```bash
python 10_example_agents/resume_screening/resume_screening_agent.py --provider openai
```

---

## 🔀 Provider Comparison

| Feature | OpenAI (Paid) | Groq (Free) |
|---|---|---|
| Model | GPT-4o | Llama 3.3 70B |
| JSON mode | ✅ Native | 🔧 Prompt-based |
| Speed | Medium | ⚡ Very fast |
| Cost | ~$5–15/M tokens | Free tier |
| Best for | Production | Development |

---

## 🧠 Memory Architecture (Module 06)

```
┌─────────────────────────────────────────────┐
│              Memory Agent                   │
│                                             │
│  ┌──────────────┐  ┌───────────────────┐   │
│  │  Short-Term  │  │   Long-Term       │   │
│  │  (5-turn     │  │   (JSON file,     │   │
│  │   sliding    │  │    persists       │   │
│  │   window)    │  │    across runs)   │   │
│  └──────────────┘  └───────────────────┘   │
│                                             │
│  ┌─────────────────────────────────────┐   │
│  │   Semantic Memory (ChromaDB)        │   │
│  │   Vector similarity retrieval      │   │
│  └─────────────────────────────────────┘   │
└─────────────────────────────────────────────┘
```

---

## 🔌 Plugin System (Module 03)

```python
registry = PluginRegistry()

@registry.register(description="Add two numbers.")
def add_numbers(a: float, b: float) -> str:
    return str(a + b)

# Agent auto-discovers all registered plugins
agent = PluginAgent(provider="groq")
agent.run("What is 42 + 58?")
```

---

## 🏭 Multi-Agent Pipeline (Module 09)

```
User Query
    ↓
ResearchAgent → raw facts
    ↓
AnalysisAgent → insights (uses research context)
    ↓
WriterAgent → draft report
    ↓
CriticAgent → review & improvements
    ↓
SummarizerAgent → executive summary
    ↓
Final Output
```

---

## 📦 Dependencies Overview

- **`openai`** — OpenAI client
- **`groq`** — Groq client (Llama 3.3, Mixtral)
- **`pydantic`** — Structured output & validation
- **`chromadb`** — Vector store for semantic memory
- **`fastapi`** — REST API deployment
- **`python-dotenv`** — Environment variable management

See `requirements.txt` for full list with versions.

---

## 🚢 Deployment

See **[DEPLOYMENT.md](DEPLOYMENT.md)** for:
- Running locally
- FastAPI REST service
- Docker containerization
- Cloud deployment (AWS, GCP, Railway, Fly.io)
- Cost estimates per agent

---

## ⚠️ Disclaimers

- **Trading Agent**: For educational purposes only. Not financial advice.
- **Resume Screening**: AI scoring should supplement, not replace, human judgment.
- **API Costs**: Use `--provider groq` during development to stay on free tier.

---

## 📄 License

MIT License — use freely for learning and production.
