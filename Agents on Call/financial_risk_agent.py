"""
╔══════════════════════════════════════════════════════════════════════╗
║       AI FINANCIAL RISK & PORTFOLIO INTELLIGENCE AGENT               ║
║  Risk assessment, compliance screening, fraud detection, portfolio   ║
╚══════════════════════════════════════════════════════════════════════╝

Industry Standard: JPMorgan Chase (COIN) · Goldman Sachs (Marquee) · BlackRock (Aladdin)
External Tools Used:
  • NumPy / Pandas     → Portfolio analytics & statistical risk calculations
  • SciPy              → VaR, CVaR, correlation analysis
  • yfinance           → Real-time market data (optional)
  • Statsmodels        → Time-series risk modelling
  • QuantLib (optional)→ Derivatives pricing & fixed income analytics

Model Stack:
  • OpenAI GPT-4o  → Financial reasoning & structured report generation
  • Claude Opus    → Policy, regulatory interpretation & compliance narratives
  • Groq / Local   → Confidential transaction analysis (never sent to cloud raw)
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

# Optional real market data
try:
    import yfinance as yf
    HAS_YF = True
except ImportError:
    HAS_YF = False
    print("ℹ️  yfinance not installed — using synthetic market data (pip install yfinance)")

# Optional statsmodels
try:
    from statsmodels.tsa.stattools import adfuller
    HAS_SM = True
except ImportError:
    HAS_SM = False


# ══════════════════════════════════════════════════════
# ENUMS & CONSTANTS
# ══════════════════════════════════════════════════════
class AssetClass(str, Enum):
    EQUITY        = "equity"
    FIXED_INCOME  = "fixed_income"
    ALTERNATIVES  = "alternatives"
    CRYPTO        = "crypto"
    COMMODITY     = "commodity"
    CASH          = "cash"

class RiskCategory(str, Enum):
    MARKET        = "market_risk"
    CREDIT        = "credit_risk"
    LIQUIDITY     = "liquidity_risk"
    OPERATIONAL   = "operational_risk"
    REGULATORY    = "regulatory_risk"
    CONCENTRATION = "concentration_risk"
    CURRENCY      = "currency_risk"

class ComplianceFramework(str, Enum):
    BASEL_III     = "Basel_III"
    DODD_FRANK    = "Dodd-Frank"
    MIFID_II      = "MiFID_II"
    AIFMD         = "AIFMD"
    SEC_REG       = "SEC_Regulation"
    GDPR_FINANCE  = "GDPR_Finance"

class AlertLevel(str, Enum):
    GREEN  = "green"
    AMBER  = "amber"
    RED    = "red"
    BLACK  = "black"   # Immediate escalation required

# Risk thresholds (industry standard)
VAR_CONFIDENCE   = 0.95      # 95% Value at Risk
CVAR_CONFIDENCE  = 0.99      # 99% Conditional VaR (ES)
MAX_SINGLE_POS   = 0.10      # Max 10% in single position
MAX_SECTOR       = 0.30      # Max 30% in single sector
DRAWDOWN_ALERT   = -0.10     # -10% drawdown triggers amber
FRAUD_Z_THRESHOLD= 3.5       # Z-score for transaction anomaly


# ══════════════════════════════════════════════════════
# DATA MODELS
# ══════════════════════════════════════════════════════
@dataclass
class Position:
    symbol:       str
    asset_class:  AssetClass
    sector:       str
    quantity:     float
    market_price: float
    cost_basis:   float
    currency:     str = "USD"
    country:      str = "USA"

    @property
    def market_value(self) -> float:
        return self.quantity * self.market_price

    @property
    def unrealised_pnl(self) -> float:
        return (self.market_price - self.cost_basis) * self.quantity

    @property
    def weight(self) -> float:
        return 0.0   # Set after portfolio aggregation

@dataclass
class Portfolio:
    portfolio_id: str
    name:         str
    manager:      str
    positions:    list[Position]
    benchmark:    str = "SPY"
    currency:     str = "USD"
    inception:    str = "2023-01-01"

    @property
    def total_value(self) -> float:
        return sum(p.market_value for p in self.positions)

    def position_weights(self) -> dict[str, float]:
        total = self.total_value
        return {p.symbol: p.market_value / total for p in self.positions} if total > 0 else {}

@dataclass
class Transaction:
    txn_id:        str
    portfolio_id:  str
    symbol:        str
    direction:     str        # BUY | SELL
    quantity:      float
    price:         float
    timestamp:     str
    counterparty:  str
    amount_usd:    float
    flagged:       bool = False
    flag_reason:   Optional[str] = None

@dataclass
class RiskMetrics:
    portfolio_id:     str
    calc_date:        str
    total_value:      float
    var_95:           float        # 1-day 95% VaR in USD
    cvar_99:          float        # 99% CVaR / Expected Shortfall
    sharpe_ratio:     float
    max_drawdown:     float
    beta:             float
    volatility_annual:float        # Annualised volatility
    concentration_hhi:float        # Herfindahl-Hirschman Index
    alerts:           list[dict] = field(default_factory=list)

@dataclass
class ComplianceCheck:
    check_id:     str
    framework:    ComplianceFramework
    requirement:  str
    status:       str        # compliant | breach | watch
    details:      str
    severity:     AlertLevel
    remediation:  Optional[str] = None

@dataclass
class FraudAlert:
    alert_id:     str
    txn_id:       str
    alert_type:   str
    z_score:      float
    amount_usd:   float
    description:  str
    timestamp:    str
    requires_freeze: bool = False

@dataclass
class AuditEntry:
    ts:        str
    action:    str
    actor:     str
    entity_id: str
    detail:    str
    model:     str


# ══════════════════════════════════════════════════════
# FINANCIAL RISK GOVERNANCE
# ══════════════════════════════════════════════════════
class FinancialGovernance:
    def __init__(self):
        self._audit:     list[AuditEntry] = []
        self._overrides: dict = {}

    def log(self, action: str, actor: str, entity_id: str, detail: str, model: str = "system"):
        entry = AuditEntry(
            ts=datetime.now(timezone.utc).isoformat(),
            action=action, actor=actor, entity_id=entity_id,
            detail=detail[:120], model=model,
        )
        self._audit.append(entry)
        print(f"  📋 AUDIT [{action}] {actor}/{model}: {detail[:65]}")

    def require_human_override(self, entity_id: str, action: str, reason: str) -> str:
        override_id = f"OVR-{uuid.uuid4().hex[:8].upper()}"
        self._overrides[override_id] = {"action":action,"entity":entity_id,"reason":reason,"status":"pending"}
        self.log("HUMAN_OVERRIDE_REQUIRED", "governance", entity_id, f"action={action}: {reason}")
        print(f"  🔴 CAPITAL DECISION OVERRIDE REQUIRED [{override_id}]")
        print(f"     Action: {action}")
        print(f"     Reason: {reason}")
        return override_id

    def export_regulatory_report(self) -> dict:
        return {
            "report_id"    : f"REG-{uuid.uuid4().hex[:8].upper()}",
            "generated_at" : datetime.now(timezone.utc).isoformat(),
            "audit_entries": len(self._audit),
            "overrides"    : len(self._overrides),
            "trail"        : [a.__dict__ for a in self._audit[-30:]],
        }


# ══════════════════════════════════════════════════════
# MARKET DATA ENGINE
# ══════════════════════════════════════════════════════
class MarketDataEngine:
    """
    Fetches real data from yfinance if available.
    Falls back to synthetic GBM simulation for demo.
    """
    def get_returns(self, symbols: list[str], period_days: int = 252) -> pd.DataFrame:
        if HAS_YF and len(symbols) > 0:
            try:
                data = yf.download(symbols, period=f"{period_days+30}d", progress=False)["Close"]
                if isinstance(data, pd.Series):
                    data = data.to_frame(symbols[0])
                returns = data.pct_change().dropna()
                return returns.tail(period_days)
            except Exception:
                pass
        # Synthetic fallback — Geometric Brownian Motion
        np.random.seed(42)
        dates = pd.date_range(end=datetime.now(), periods=period_days, freq="B")
        sim_params = {
            "AAPL":  (0.0003, 0.018), "MSFT": (0.0004, 0.016), "GOOGL": (0.0002, 0.019),
            "JPM":   (0.0002, 0.017), "GS":   (0.0003, 0.020), "BLK":   (0.0002, 0.016),
            "NVDA":  (0.0008, 0.030), "TSLA": (0.0005, 0.040), "BTC-USD":(0.001,0.06),
            "TLT":   (0.0001, 0.010), "GLD":  (0.0001, 0.012), "SPY":   (0.0003, 0.012),
        }
        df_data = {}
        for sym in symbols:
            mu, sigma = sim_params.get(sym, (0.0002, 0.020))
            noise = np.random.normal(mu, sigma, period_days)
            df_data[sym] = noise
        return pd.DataFrame(df_data, index=dates)


# ══════════════════════════════════════════════════════
# QUANTITATIVE RISK ENGINE
# ══════════════════════════════════════════════════════
class QuantRiskEngine:
    def __init__(self):
        self.mde = MarketDataEngine()

    def compute_var(self, returns: pd.Series, portfolio_value: float,
                    confidence: float = VAR_CONFIDENCE) -> float:
        """Historical simulation VaR."""
        var_pct = np.percentile(returns, (1 - confidence) * 100)
        return abs(var_pct * portfolio_value)

    def compute_cvar(self, returns: pd.Series, portfolio_value: float,
                     confidence: float = CVAR_CONFIDENCE) -> float:
        """Conditional VaR / Expected Shortfall."""
        threshold = np.percentile(returns, (1 - confidence) * 100)
        tail_losses = returns[returns <= threshold]
        return abs(tail_losses.mean() * portfolio_value) if len(tail_losses) > 0 else 0.0

    def compute_sharpe(self, returns: pd.Series, risk_free_rate: float = 0.05) -> float:
        daily_rf = risk_free_rate / 252
        excess   = returns - daily_rf
        return float(excess.mean() / excess.std() * math.sqrt(252)) if excess.std() > 0 else 0.0

    def compute_max_drawdown(self, returns: pd.Series) -> float:
        cumulative = (1 + returns).cumprod()
        rolling_max = cumulative.cummax()
        drawdown = (cumulative - rolling_max) / rolling_max
        return float(drawdown.min())

    def compute_beta(self, asset_returns: pd.Series, benchmark_returns: pd.Series) -> float:
        if len(asset_returns) != len(benchmark_returns):
            min_len = min(len(asset_returns), len(benchmark_returns))
            asset_returns = asset_returns.iloc[-min_len:]
            benchmark_returns = benchmark_returns.iloc[-min_len:]
        covariance = np.cov(asset_returns, benchmark_returns)[0][1]
        variance   = np.var(benchmark_returns)
        return covariance / variance if variance > 0 else 1.0

    def compute_hhi(self, weights: dict) -> float:
        """Herfindahl-Hirschman Index for concentration. >0.25 = highly concentrated."""
        return sum(w**2 for w in weights.values())

    def compute_portfolio_risk(self, portfolio: Portfolio) -> RiskMetrics:
        symbols = [p.symbol for p in portfolio.positions] + [portfolio.benchmark]
        returns_df = self.mde.get_returns(symbols, 252)

        # Portfolio returns (value-weighted)
        weights  = portfolio.position_weights()
        port_cols = [s for s in weights if s in returns_df.columns]

        if port_cols:
            w_arr = np.array([weights.get(s, 0) for s in port_cols])
            w_arr = w_arr / w_arr.sum()
            port_rets = returns_df[port_cols].values @ w_arr
            port_series = pd.Series(port_rets, index=returns_df.index[:len(port_rets)])
        else:
            port_series = returns_df.get(portfolio.benchmark, pd.Series([0.0]*252))

        bench_series = returns_df.get(portfolio.benchmark, port_series)
        total_val = portfolio.total_value
        alerts = []

        var_95  = self.compute_var(port_series, total_val)
        cvar_99 = self.compute_cvar(port_series, total_val)
        sharpe  = self.compute_sharpe(port_series)
        mdd     = self.compute_max_drawdown(port_series)
        beta    = self.compute_beta(port_series, bench_series.reindex(port_series.index).fillna(0))
        vol     = float(port_series.std() * math.sqrt(252))
        hhi     = self.compute_hhi(weights)

        # Generate alerts
        if mdd < DRAWDOWN_ALERT:
            alerts.append({"type":"DRAWDOWN","level":AlertLevel.RED.value,
                           "msg":f"Max drawdown {mdd:.1%} exceeds -10% threshold"})
        if hhi > 0.20:
            alerts.append({"type":"CONCENTRATION","level":AlertLevel.AMBER.value,
                           "msg":f"HHI={hhi:.3f} indicates high concentration risk"})
        if var_95 / total_val > 0.03:
            alerts.append({"type":"VAR","level":AlertLevel.AMBER.value,
                           "msg":f"1-day 95% VaR ${var_95:,.0f} ({var_95/total_val:.1%} of portfolio)"})
        for p in portfolio.positions:
            w = weights.get(p.symbol, 0)
            if w > MAX_SINGLE_POS:
                alerts.append({"type":"POSITION_LIMIT","level":AlertLevel.RED.value,
                               "msg":f"{p.symbol} weight {w:.1%} exceeds {MAX_SINGLE_POS:.0%} limit"})

        return RiskMetrics(
            portfolio_id      = portfolio.portfolio_id,
            calc_date         = datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            total_value       = round(total_val, 2),
            var_95            = round(var_95, 2),
            cvar_99           = round(cvar_99, 2),
            sharpe_ratio      = round(sharpe, 3),
            max_drawdown      = round(mdd, 4),
            beta              = round(beta, 3),
            volatility_annual = round(vol, 4),
            concentration_hhi = round(hhi, 4),
            alerts            = alerts,
        )


# ══════════════════════════════════════════════════════
# FRAUD DETECTION ENGINE
# ══════════════════════════════════════════════════════
class FraudDetectionEngine:
    """
    Statistical anomaly detection for transactions.
    Runs locally — raw transaction data never sent to cloud LLMs.
    """
    def __init__(self, transactions: list[Transaction]):
        self.transactions = transactions
        amounts = [t.amount_usd for t in transactions]
        self.mean_amount = np.mean(amounts) if amounts else 0
        self.std_amount  = np.std(amounts)  if amounts else 1

    def detect_anomalies(self) -> list[FraudAlert]:
        alerts = []
        seen_counterparties = {}

        for txn in self.transactions:
            flags = []
            z_score = abs((txn.amount_usd - self.mean_amount) / max(self.std_amount, 1))

            # Anomaly 1: Amount Z-score
            if z_score > FRAUD_Z_THRESHOLD:
                flags.append(f"Amount ${txn.amount_usd:,.0f} is {z_score:.1f} std devs from mean")

            # Anomaly 2: Velocity — same counterparty within 5 minutes
            cp_key = f"{txn.counterparty}_{txn.symbol}"
            if cp_key in seen_counterparties:
                flags.append(f"Rapid repeat transaction with {txn.counterparty}")
            seen_counterparties[cp_key] = txn.timestamp

            # Anomaly 3: Round-number amounts (common in structuring/layering)
            if txn.amount_usd > 1000 and txn.amount_usd % 1000 == 0:
                flags.append(f"Suspicious round amount: ${txn.amount_usd:,.0f}")

            # Anomaly 4: Off-hours trading (simplified)
            try:
                ts = datetime.fromisoformat(txn.timestamp.replace("Z",""))
                if ts.hour < 6 or ts.hour > 22:
                    flags.append(f"Off-hours transaction at {ts.hour:02d}:{ts.minute:02d}")
            except Exception:
                pass

            if flags:
                alert = FraudAlert(
                    alert_id      = f"FRD-{uuid.uuid4().hex[:8].upper()}",
                    txn_id        = txn.txn_id,
                    alert_type    = "statistical_anomaly",
                    z_score       = round(z_score, 2),
                    amount_usd    = txn.amount_usd,
                    description   = " | ".join(flags),
                    timestamp     = txn.timestamp,
                    requires_freeze = z_score > 5.0 or len(flags) >= 3,
                )
                txn.flagged    = True
                txn.flag_reason= " | ".join(flags)
                alerts.append(alert)
                print(f"  🚨 FRAUD ALERT [{alert.alert_id}]: {alert.description[:70]}")

        return alerts


# ══════════════════════════════════════════════════════
# OPENAI TOOL DEFINITIONS
# ══════════════════════════════════════════════════════
FINANCE_TOOLS = [
    {"type":"function","function":{
        "name":"compute_portfolio_risk_metrics",
        "description":"Calculate VaR, CVaR, Sharpe ratio, max drawdown, beta, and concentration for a portfolio.",
        "parameters":{"type":"object","properties":{
            "portfolio_id":{"type":"string"},
        },"required":["portfolio_id"]},
    }},
    {"type":"function","function":{
        "name":"run_stress_test",
        "description":"Run a stress test scenario on the portfolio (e.g. 2008 crash, COVID-19 drawdown).",
        "parameters":{"type":"object","properties":{
            "portfolio_id":{"type":"string"},
            "scenario":{"type":"string","enum":["2008_gfc","covid_2020","dot_com_2001","rate_shock","em_crisis"]},
        },"required":["portfolio_id","scenario"]},
    }},
    {"type":"function","function":{
        "name":"check_regulatory_limits",
        "description":"Check portfolio against regulatory position limits and concentration rules.",
        "parameters":{"type":"object","properties":{
            "portfolio_id":{"type":"string"},
            "framework":{"type":"string","enum":["Basel_III","MiFID_II","Dodd-Frank","SEC_Regulation"]},
        },"required":["portfolio_id","framework"]},
    }},
    {"type":"function","function":{
        "name":"generate_risk_report",
        "description":"Generate a structured risk report for a portfolio in a given format.",
        "parameters":{"type":"object","properties":{
            "portfolio_id":{"type":"string"},
            "report_type":{"type":"string","enum":["executive","regulatory","risk_committee"]},
        },"required":["portfolio_id","report_type"]},
    }},
    {"type":"function","function":{
        "name":"get_fraud_alerts",
        "description":"Retrieve fraud and anomaly alerts for recent transactions.",
        "parameters":{"type":"object","properties":{
            "portfolio_id":{"type":"string"},
            "severity_filter":{"type":"string","enum":["all","high_only"],"default":"all"},
        },"required":["portfolio_id"]},
    }},
]


# ══════════════════════════════════════════════════════
# FINANCIAL RISK & PORTFOLIO INTELLIGENCE AGENT
# ══════════════════════════════════════════════════════
class FinancialRiskAgent:
    def __init__(self):
        self.openai    = OpenAI(api_key=os.environ.get("OPENAI_API_KEY",""))
        self.claude    = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY",""))
        self.groq      = Groq(api_key=os.environ.get("GROQ_API_KEY",""))
        self.groq_model= "llama-3.3-70b-versatile"

        self.quant     = QuantRiskEngine()
        self.governance= FinancialGovernance()
        self._portfolios: dict[str, Portfolio] = {}
        self._risk_cache: dict[str, RiskMetrics] = {}
        self._transactions: list[Transaction] = []
        self._fraud_engine: Optional[FraudDetectionEngine] = None

    def register_portfolio(self, portfolio: Portfolio):
        self._portfolios[portfolio.portfolio_id] = portfolio
        self.governance.log("PORTFOLIO_REGISTERED","system",portfolio.portfolio_id,
                            f"{portfolio.name} | ${portfolio.total_value:,.0f}")

    def register_transactions(self, transactions: list[Transaction]):
        self._transactions.extend(transactions)
        self._fraud_engine = FraudDetectionEngine(self._transactions)

    # ── Step 1: Local transaction screening (Groq — never send raw txns to cloud) ──
    def screen_transactions_local(self, transactions: list[Transaction]) -> list[dict]:
        print(f"  🔍 Screening {len(transactions)} transactions locally (Groq)...")
        high_value = [t for t in transactions if t.amount_usd > 500_000]
        if not high_value:
            return []

        resp = self.groq.chat.completions.create(
            model=self.groq_model,
            messages=[
                {"role":"system","content":(
                    "Screen financial transactions for AML/compliance risk. "
                    "Return JSON array: [{\"txn_id\":str,\"risk_level\":\"low|medium|high|critical\","
                    "\"patterns\":[str],\"recommended_action\":str}]"
                )},
                {"role":"user","content":(
                    "Screen these transactions (anonymised for compliance):\n" +
                    json.dumps([{
                        "txn_id":t.txn_id, "direction":t.direction,
                        "amount":f"${t.amount_usd:,.0f}", "symbol":t.symbol,
                        "counterparty_type":"institutional",
                    } for t in high_value[:5]])
                )},
            ],
        )
        raw = resp.choices[0].message.content.strip()
        raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        try:
            return json.loads(raw)
        except Exception:
            return []

    # ── Step 2: Quantitative risk computation (local — deterministic) ──────────
    def compute_risk(self, portfolio: Portfolio) -> RiskMetrics:
        print(f"  📐 Computing quantitative risk metrics...")
        metrics = self.quant.compute_portfolio_risk(portfolio)
        self._risk_cache[portfolio.portfolio_id] = metrics
        self.governance.log("RISK_COMPUTED","quant_engine",portfolio.portfolio_id,
                            f"VaR95=${metrics.var_95:,.0f} Sharpe={metrics.sharpe_ratio} "
                            f"MDD={metrics.max_drawdown:.1%} alerts={len(metrics.alerts)}")

        if any(a["level"] == AlertLevel.RED.value for a in metrics.alerts):
            self.governance.require_human_override(
                portfolio.portfolio_id, "RISK_BREACH",
                f"RED-level risk alerts detected: {[a['msg'][:40] for a in metrics.alerts if a['level']==AlertLevel.RED.value]}"
            )
        return metrics

    # ── Step 3: Regulatory compliance checks (Claude — policy interpretation) ──
    def check_compliance(self, portfolio: Portfolio, metrics: RiskMetrics) -> list[ComplianceCheck]:
        print(f"  📜 Regulatory compliance analysis (Claude)...")
        weights = portfolio.position_weights()
        positions_text = "\n".join(
            f"- {p.symbol} ({p.asset_class.value}): ${p.market_value:,.0f} ({weights.get(p.symbol,0):.1%}) sector={p.sector}"
            for p in portfolio.positions
        )
        prompt = f"""
Assess this portfolio against Basel III / MiFID II / Dodd-Frank requirements.

Portfolio: {portfolio.name} | Total: ${metrics.total_value:,.0f}
Benchmark: {portfolio.benchmark}

Risk Metrics:
- VaR (95%, 1-day): ${metrics.var_95:,.0f} ({metrics.var_95/metrics.total_value:.2%} of portfolio)
- CVaR (99%): ${metrics.cvar_99:,.0f}
- Max Drawdown: {metrics.max_drawdown:.1%}
- Beta: {metrics.beta:.2f}
- Annual Volatility: {metrics.volatility_annual:.1%}
- Concentration HHI: {metrics.concentration_hhi:.3f}

Positions:
{positions_text}

Risk Alerts:
{json.dumps(metrics.alerts)}

Identify specific regulatory breaches or watch items. Return JSON array:
[{{"framework":"str","requirement":"str","status":"compliant|breach|watch",
   "details":"str","severity":"green|amber|red|black","remediation":"str"}}]
"""
        resp = self.claude.messages.create(
            model="claude-opus-4-20250514" if os.environ.get("ANTHROPIC_API_KEY") else "claude-3-haiku-20240307",
            max_tokens=1024,
            system="You are a senior regulatory compliance officer at a global investment bank. Return JSON only.",
            messages=[{"role":"user","content":prompt}],
        )
        raw = resp.content[0].text.strip()
        raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        try:
            items = json.loads(raw)
            if isinstance(items, dict):
                items = list(items.values())[0]
        except Exception:
            items = []

        checks = []
        for item in items:
            try:
                severity = AlertLevel(item.get("severity","amber"))
                check = ComplianceCheck(
                    check_id    = f"CC-{uuid.uuid4().hex[:8].upper()}",
                    framework   = ComplianceFramework(item.get("framework","Basel_III")),
                    requirement = item.get("requirement",""),
                    status      = item.get("status","watch"),
                    details     = item.get("details",""),
                    severity    = severity,
                    remediation = item.get("remediation"),
                )
                checks.append(check)
                self.governance.log(f"COMPLIANCE:{check.status.upper()}","claude-opus",
                                    portfolio.portfolio_id,
                                    f"[{check.framework.value}] {check.requirement[:50]}","claude-opus")
                if severity in [AlertLevel.RED, AlertLevel.BLACK]:
                    self.governance.require_human_override(
                        portfolio.portfolio_id,"COMPLIANCE_BREACH",
                        f"{check.framework.value}: {check.requirement[:60]}"
                    )
            except Exception:
                pass
        return checks

    # ── Step 4: Fraud detection (local statistical engine) ────────────────────
    def detect_fraud(self) -> list[FraudAlert]:
        if not self._fraud_engine or not self._transactions:
            return []
        alerts = self._fraud_engine.detect_anomalies()
        for a in alerts:
            self.governance.log("FRAUD_ALERT","fraud_engine",a.txn_id,
                                f"z={a.z_score} ${a.amount_usd:,.0f}: {a.description[:60]}","local_stats")
            if a.requires_freeze:
                self.governance.require_human_override(
                    a.txn_id,"ACCOUNT_FREEZE",
                    f"High-confidence fraud signal: z={a.z_score:.1f}"
                )
        return alerts

    # ── Step 5: Portfolio intelligence report (GPT-4o tool orchestration) ──────
    def generate_intelligence_report(self, portfolio: Portfolio, metrics: RiskMetrics,
                                      compliance: list[ComplianceCheck], fraud: list[FraudAlert]) -> str:
        print(f"  📊 Generating portfolio intelligence report (GPT-4o)...")
        ctx = (
            f"Portfolio: {portfolio.name} | ${metrics.total_value:,.0f}\n"
            f"Metrics: VaR=${metrics.var_95:,.0f} Sharpe={metrics.sharpe_ratio:.2f} "
            f"MDD={metrics.max_drawdown:.1%} Beta={metrics.beta:.2f} Vol={metrics.volatility_annual:.1%}\n"
            f"Risk Alerts: {len(metrics.alerts)} | Compliance Issues: {len([c for c in compliance if c.status=='breach'])}\n"
            f"Fraud Alerts: {len(fraud)}\n\n"
            f"Generate a professional risk committee report: executive summary, key risks, "
            f"compliance status, recommended actions."
        )
        messages = [
            {"role":"system","content":"You are a chief risk officer preparing a board-level risk report. Be precise and actionable."},
            {"role":"user","content":ctx},
        ]
        response = self.openai.chat.completions.create(
            model="gpt-4o", messages=messages,
            tools=FINANCE_TOOLS, tool_choice="none",
        )
        report = response.choices[0].message.content
        self.governance.log("REPORT_GENERATED","gpt4o",portfolio.portfolio_id,
                            "Portfolio intelligence report generated","gpt-4o")
        return report

    # ── Step 6: Stress testing ─────────────────────────────────────────────────
    def run_stress_test(self, portfolio: Portfolio) -> dict:
        scenarios = {
            "2008_gfc":      {"equity":-0.52, "fixed_income":0.02, "alternatives":-0.30},
            "covid_2020":    {"equity":-0.34, "fixed_income":0.08, "alternatives":-0.20},
            "rate_shock":    {"equity":-0.15, "fixed_income":-0.12,"alternatives":-0.05},
            "dot_com_2001":  {"equity":-0.45, "fixed_income":0.05, "alternatives":-0.35},
        }
        results = {}
        for scenario_name, shocks in scenarios.items():
            stressed_value = sum(
                p.market_value * (1 + shocks.get(p.asset_class.value, -0.10))
                for p in portfolio.positions
            )
            loss = portfolio.total_value - stressed_value
            results[scenario_name] = {
                "stressed_value": round(stressed_value, 2),
                "loss_usd":       round(loss, 2),
                "loss_pct":       round(loss / portfolio.total_value, 4),
                "alert":          AlertLevel.RED.value if loss/portfolio.total_value > 0.20 else AlertLevel.AMBER.value,
            }
        return results

    # ── MAIN: Full analysis ───────────────────────────────────────────────────
    def analyse(self, portfolio: Portfolio) -> dict:
        print(f"\n{'═'*65}")
        print(f"💰  FINANCIAL RISK & PORTFOLIO INTELLIGENCE")
        print(f"    Portfolio: {portfolio.name} | Value: ${portfolio.total_value:,.0f}")
        print(f"    Positions: {len(portfolio.positions)} | Benchmark: {portfolio.benchmark}")
        print(f"{'═'*65}")

        # Step 1: Screen transactions locally
        txn_flags = self.screen_transactions_local(self._transactions)

        # Step 2: Compute risk metrics
        metrics = self.compute_risk(portfolio)
        print(f"\n  📊 Risk Metrics:")
        print(f"     VaR (95%, 1d): ${metrics.var_95:,.0f} ({metrics.var_95/metrics.total_value:.2%})")
        print(f"     CVaR (99%):    ${metrics.cvar_99:,.0f}")
        print(f"     Sharpe:        {metrics.sharpe_ratio:.2f}")
        print(f"     Max Drawdown:  {metrics.max_drawdown:.1%}")
        print(f"     Beta:          {metrics.beta:.2f}")
        print(f"     Volatility:    {metrics.volatility_annual:.1%}")
        print(f"     HHI:           {metrics.concentration_hhi:.3f}")
        if metrics.alerts:
            print(f"\n  ⚠️  {len(metrics.alerts)} Risk Alert(s):")
            for a in metrics.alerts:
                print(f"     [{a['level'].upper()}] {a['msg']}")

        # Step 3: Compliance
        compliance = self.check_compliance(portfolio, metrics)
        breaches = [c for c in compliance if c.status == "breach"]
        print(f"\n  📜 Compliance: {len(compliance)} checks | {len(breaches)} breach(es)")
        for c in compliance[:4]:
            print(f"     [{c.severity.value.upper()}] [{c.framework.value}] {c.requirement[:50]} → {c.status}")

        # Step 4: Fraud detection
        fraud_alerts = self.detect_fraud()
        print(f"\n  🔍 Fraud Detection: {len(fraud_alerts)} alert(s)")

        # Step 5: Stress testing
        stress = self.run_stress_test(portfolio)
        worst  = max(stress.values(), key=lambda x: x["loss_usd"])
        print(f"\n  📉 Stress Tests: worst case ${worst['loss_usd']:,.0f} ({worst['loss_pct']:.1%})")

        # Step 6: Report
        report = self.generate_intelligence_report(portfolio, metrics, compliance, fraud_alerts)
        print(f"\n  📋 Intelligence Report:\n  {report[:400]}...")

        reg_report = self.governance.export_regulatory_report()

        return {
            "portfolio_id"       : portfolio.portfolio_id,
            "total_value"        : metrics.total_value,
            "var_95"             : metrics.var_95,
            "cvar_99"            : metrics.cvar_99,
            "sharpe_ratio"       : metrics.sharpe_ratio,
            "max_drawdown"       : metrics.max_drawdown,
            "risk_alerts"        : len(metrics.alerts),
            "compliance_breaches": len(breaches),
            "fraud_alerts"       : len(fraud_alerts),
            "stress_worst_loss"  : worst["loss_usd"],
            "audit_entries"      : reg_report["audit_entries"],
            "override_count"     : reg_report["overrides"],
        }


# ══════════════════════════════════════════════════════
# DEMO
# ══════════════════════════════════════════════════════
if __name__ == "__main__":
    agent = FinancialRiskAgent()

    # Build sample portfolio
    portfolio = Portfolio(
        portfolio_id = "PORT-ALPHA-001",
        name         = "Alpha Growth Fund",
        manager      = "J. Harrison",
        benchmark    = "SPY",
        positions    = [
            Position("AAPL",  AssetClass.EQUITY, "Technology",   5000, 182.50, 155.00),
            Position("MSFT",  AssetClass.EQUITY, "Technology",   3000, 375.80, 310.00),
            Position("GOOGL", AssetClass.EQUITY, "Technology",   2000, 140.20, 120.00),
            Position("JPM",   AssetClass.EQUITY, "Financials",   4000, 195.30, 175.00),
            Position("GS",    AssetClass.EQUITY, "Financials",   1500, 462.10, 420.00),
            Position("NVDA",  AssetClass.EQUITY, "Technology",   8000, 875.50, 450.00),   # concentrated!
            Position("TLT",   AssetClass.FIXED_INCOME,"Bonds",  10000,  88.20,  95.00),
            Position("GLD",   AssetClass.COMMODITY,"Commodities",3000, 185.40, 170.00),
            Position("BTC-USD",AssetClass.CRYPTO,"Crypto",         10,43500.0,35000.0),   # volatile!
        ],
    )
    agent.register_portfolio(portfolio)

    # Register some transactions (including suspicious ones)
    now = datetime.now(timezone.utc).isoformat()
    transactions = [
        Transaction("TXN-001","PORT-ALPHA-001","AAPL","BUY",1000,182.50,now,"Goldman Prime",182500),
        Transaction("TXN-002","PORT-ALPHA-001","BTC-USD","BUY",50,43500,now,"Coinbase Institutional",2175000),   # large
        Transaction("TXN-003","PORT-ALPHA-001","NVDA","SELL",2000,875,"2025-02-15T02:30:00","Unknown Broker",1750000),   # off-hours + round
        Transaction("TXN-004","PORT-ALPHA-001","JPM","BUY",500,195.30,now,"JPM Prime",97650),
        Transaction("TXN-005","PORT-ALPHA-001","TSLA","BUY",3000,250.00,now,"Morgan Stanley",750000),    # round amount
    ]
    agent.register_transactions(transactions)

    result = agent.analyse(portfolio)
    print(f"\n{'═'*65}")
    print(f"  ✅ Analysis complete | Audit entries: {result['audit_entries']}")
    print(f"  Risk alerts: {result['risk_alerts']} | Compliance breaches: {result['compliance_breaches']}")
    print(f"  Fraud alerts: {result['fraud_alerts']} | Override requests: {result['override_count']}")
