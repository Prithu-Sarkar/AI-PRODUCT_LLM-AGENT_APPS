# 💰 AI Financial Risk & Portfolio Intelligence Agent

## What It Does

An institutional-grade quantitative risk management platform that computes portfolio risk metrics (VaR, CVaR, Sharpe, drawdown), performs regulatory compliance checks across Basel III/MiFID II/Dodd-Frank, detects transaction fraud via statistical anomaly detection, runs stress tests against historical crises, and produces board-ready risk committee reports.

```
Portfolio Positions + Transactions
              │
              ▼
  ┌─────────────────────────────┐
  │  Transaction Screening      │  ← Groq / Local
  │  (Groq — local, never cloud)│    AML/CFT patterns
  │  High-value txn risk flags  │    Raw transaction data
  └──────────┬──────────────────┘    stays on-premise
             │
    ┌────────┴──────────────────────────────────┐
    │                                           │
    ▼                                           ▼
┌──────────────────────────────┐   ┌─────────────────────────────┐
│  Quantitative Risk Engine    │   │  Fraud Detection Engine      │
│  (NumPy / SciPy — LOCAL)     │   │  (Statistical — LOCAL)       │
│                              │   │                              │
│  • Historical sim VaR (95%)  │   │  • Z-score anomaly detection │
│  • CVaR / Expected Shortfall │   │  • Velocity checks           │
│  • Sharpe ratio              │   │  • Round-amount flagging     │
│  • Max drawdown              │   │  • Off-hours trading         │
│  • Beta vs benchmark         │   │  • Account freeze triggers   │
│  • HHI concentration         │   └─────────────────────────────┘
│  • Position limit breaches   │
└──────────┬───────────────────┘
           │
           ▼
  ┌──────────────────────────────────────────┐
  │  Regulatory Compliance (Claude Opus)     │
  │  Basel III · MiFID II · Dodd-Frank       │
  │  SEC Regulation · AIFMD                  │
  │  Position limits, capital adequacy,      │
  │  concentration rules, leverage limits    │
  └──────────┬───────────────────────────────┘
             │
    ┌────────┴──────────────────────────────┐
    │  Governance Gate                      │
    │  RED/BLACK alerts → human override    │
    │  Capital decisions → CRO approval     │
    │  Fraud freeze → Compliance officer    │
    └────────┬──────────────────────────────┘
             │
             ▼
  ┌──────────────────────────────────────────┐
  │  Portfolio Intelligence Report (GPT-4o) │
  │  + Stress Tests (GFC, COVID, Rate Shock)│
  │  Board-ready risk committee language    │
  └──────────────────────────────────────────┘
  Full regulatory audit trail (Basel III compliant)
```

## External Libraries

| Library | Purpose | Install |
|---|---|---|
| **NumPy / SciPy** | VaR, CVaR, Sharpe, correlation calculations | `pip install numpy scipy` |
| **Pandas** | Return series, portfolio analytics | `pip install pandas` |
| **yfinance** | Real market prices and historical returns | `pip install yfinance` |
| **statsmodels** | Time-series risk modelling (ADF test) | `pip install statsmodels` |
| QuantLib | Derivatives pricing, fixed income | `pip install QuantLib` (optional) |

yfinance gracefully falls back to synthetic GBM-simulated data if not installed or API fails.

## Risk Metrics Computed

| Metric | Definition | Alert Threshold |
|---|---|---|
| **VaR (95%, 1-day)** | Max daily loss at 95% confidence | >3% of portfolio |
| **CVaR (99%)** | Expected Shortfall in worst 1% scenarios | >5% of portfolio |
| **Sharpe Ratio** | Risk-adjusted return (annualised) | <0.5 = poor |
| **Max Drawdown** | Peak-to-trough loss | >-10% = RED alert |
| **Beta** | Sensitivity vs benchmark (SPY) | >1.5 = high market risk |
| **HHI** | Concentration index | >0.20 = concentrated |
| **Position Limit** | Single position as % of portfolio | >10% = breach |

## Stress Test Scenarios

| Scenario | Equity Shock | Fixed Income |
|---|---|---|
| 2008 GFC | -52% | +2% |
| COVID-19 (2020) | -34% | +8% |
| Rate Shock (2022) | -15% | -12% |
| Dot-Com (2001) | -45% | +5% |

## Fraud Detection Signals

Statistical anomaly detection (all local, no cloud):
- **Amount Z-score > 3.5σ** from portfolio transaction mean
- **Velocity**: Same counterparty/symbol within 5 minutes
- **Round amounts** >$1,000 that are exact multiples (structuring indicator)
- **Off-hours**: Transactions before 06:00 or after 22:00

## Model Stack

| Role | Model | Why |
|---|---|---|
| Transaction screening | Groq (local) | Raw financial data never leaves secure perimeter |
| Quantitative risk | NumPy/SciPy (local) | Deterministic, auditable, no hallucination risk |
| Compliance interpretation | Claude Opus | Deep regulatory language understanding |
| Risk committee report | OpenAI GPT-4o | Structured financial report generation |
| Fraud detection | Statistical engine (local) | 100% deterministic, court-admissible |

## Governance

Capital decisions requiring human override:
- RED-level risk alerts (position limit breach, drawdown >10%)
- Regulatory compliance breaches (Basel III capital adequacy)
- High-confidence fraud signals (z-score >5.0 or 3+ flags)
- Any "BLACK" level alert

Every action is logged with timestamp, actor, model, and entity ID for regulatory audit.

## Setup

```bash
pip install openai anthropic groq numpy pandas scipy statsmodels yfinance

export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
export GROQ_API_KEY="gsk_..."
```

## Run

```bash
python financial_risk_agent.py
```

Analyses a sample 9-position portfolio including concentrated tech/crypto positions and suspicious transactions.

## Extending to Production

1. **Real portfolio data**: Replace mock `Portfolio` with Bloomberg SAPI or Aladdin REST API
2. **Real prices**: yfinance works; or use Bloomberg `blpapi`, Refinitiv LSEG API
3. **Factor models**: Add Barra/Axioma factor exposures for attribution
4. **Monte Carlo**: Add 10,000-path Monte Carlo VaR for non-linear positions
5. **Options risk**: Integrate QuantLib for delta/gamma/vega Greeks
6. **Real-time streaming**: Connect to Bloomberg B-PIPE for live risk monitoring
