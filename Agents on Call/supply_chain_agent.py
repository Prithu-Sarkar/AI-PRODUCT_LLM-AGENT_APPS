"""
╔══════════════════════════════════════════════════════════════════════╗
║          SUPPLY CHAIN CONTROL TOWER AGENT (SCM)                      ║
║  Real-time disruption monitoring, demand forecasting, supplier risk  ║
╚══════════════════════════════════════════════════════════════════════╝

Industry Standard Platforms: SAP IBP · Oracle Supply Chain Cloud · Blue Yonder
External Tools Used:
  • Prophet (Facebook)      → Time-series demand forecasting
  • OR-Tools (Google)       → Route optimization / scenario simulation
  • NetworkX                → Supplier graph risk analysis
  • Pandas / NumPy          → Signal processing and aggregation

Model Stack:
  • OpenAI GPT-4o  → Multi-step scenario reasoning & simulation
  • Claude Opus    → Long-context policy, contract, SLA interpretation
  • Groq / Local   → Sensitive ERP & supplier data classification
"""

import os
import json
import uuid
import math
import random
import warnings
from datetime import datetime, timezone, timedelta
from typing import Optional
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import pandas as pd

from openai import OpenAI
from anthropic import Anthropic
from groq import Groq

warnings.filterwarnings("ignore")

# ── Try importing optional optimisation libs ──────────────────────────────────
try:
    import networkx as nx
    HAS_NX = True
except ImportError:
    HAS_NX = False
    print("ℹ️  networkx not installed — supplier graph disabled (pip install networkx)")

try:
    from prophet import Prophet
    HAS_PROPHET = True
except ImportError:
    HAS_PROPHET = False
    print("ℹ️  prophet not installed — using fallback forecasting (pip install prophet)")


# ══════════════════════════════════════════════════════
# ENUMS & CONSTANTS
# ══════════════════════════════════════════════════════
class DisruptionType(str, Enum):
    PORT_CONGESTION    = "port_congestion"
    WEATHER_EVENT      = "weather_event"
    SUPPLIER_FAILURE   = "supplier_failure"
    DEMAND_SPIKE       = "demand_spike"
    RAW_MATERIAL       = "raw_material_shortage"
    GEOPOLITICAL       = "geopolitical_event"
    LOGISTICS_DELAY    = "logistics_delay"
    QUALITY_ISSUE      = "quality_issue"

class RiskLevel(str, Enum):
    LOW      = "low"
    MEDIUM   = "medium"
    HIGH     = "high"
    CRITICAL = "critical"

class MitigationAction(str, Enum):
    REROUTE          = "reroute_shipment"
    SAFETY_STOCK     = "increase_safety_stock"
    ALTERNATE_SUPPLIER = "activate_alternate_supplier"
    EXPEDITE         = "expedite_production"
    DEMAND_SHAPING   = "demand_shaping_promotion"
    HOLD_SHIPMENT    = "hold_shipment"
    ESCALATE         = "escalate_to_human"

# OTIF threshold (industry standard KPI)
OTIF_TARGET    = 0.95      # 95% On-Time-In-Full
SAFETY_STOCK_Z = 1.65      # 95% service level z-score
LEAD_TIME_DAYS = {"sea": 28, "air": 3, "rail": 10, "road": 2}

APPROVAL_REQUIRED_ACTIONS = [
    MitigationAction.REROUTE,
    MitigationAction.ALTERNATE_SUPPLIER,
    MitigationAction.EXPEDITE,
]


# ══════════════════════════════════════════════════════
# DATA MODELS
# ══════════════════════════════════════════════════════
@dataclass
class Supplier:
    supplier_id:   str
    name:          str
    country:       str
    tier:          int           # 1=direct, 2=sub-supplier, 3=sub-sub
    categories:    list[str]
    lead_time_days:int
    reliability:   float         # 0-1 historical on-time rate
    capacity_used: float         # 0-1 current utilisation
    risk_score:    float = 0.5   # composite risk 0-1
    alternate_ids: list[str] = field(default_factory=list)

@dataclass
class Shipment:
    shipment_id:    str
    origin:         str
    destination:    str
    supplier_id:    str
    sku:            str
    quantity:       int
    mode:           str         # sea|air|rail|road
    eta:            str
    status:         str         # in_transit|delayed|arrived|customs_hold
    value_usd:      float
    delay_days:     int = 0
    disruptions:    list = field(default_factory=list)

@dataclass
class DemandSignal:
    sku:           str
    region:        str
    signal_source: str          # erp|ecommerce|pos|forecast
    actual_demand: float
    forecast:      float
    variance_pct:  float
    timestamp:     str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

@dataclass
class Disruption:
    disruption_id: str
    type:          DisruptionType
    location:      str
    affected_skus: list[str]
    severity:      RiskLevel
    eta_impact_days:int
    cost_impact_usd:float
    description:   str
    detected_at:   str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

@dataclass
class ScenarioResult:
    scenario_id:   str
    name:          str
    action:        MitigationAction
    cost_delta_usd:float
    time_delta_days:int
    otif_impact:   float
    co2_impact_kg: float
    recommendation:str
    confidence:    float
    requires_approval: bool

@dataclass
class AuditEntry:
    ts:         str
    action:     str
    actor:      str
    entity_id:  str
    detail:     str
    approved:   Optional[bool] = None


# ══════════════════════════════════════════════════════
# GOVERNANCE LAYER
# ══════════════════════════════════════════════════════
class SCMGovernance:
    def __init__(self):
        self._log: list[AuditEntry] = []
        self._pending_approvals: dict[str, dict] = {}

    def log(self, action: str, actor: str, entity_id: str, detail: str):
        entry = AuditEntry(
            ts=datetime.now(timezone.utc).isoformat(),
            action=action, actor=actor,
            entity_id=entity_id, detail=detail[:120],
        )
        self._log.append(entry)
        print(f"  📋 AUDIT [{action}] {actor}: {detail[:70]}")

    def request_approval(self, action: MitigationAction, entity_id: str, rationale: str,
                         cost_impact: float) -> str:
        aprid = f"APR-{uuid.uuid4().hex[:8].upper()}"
        self._pending_approvals[aprid] = {
            "action": action.value, "entity_id": entity_id,
            "rationale": rationale, "cost_impact": cost_impact,
            "status": "pending",
        }
        self.log("APPROVAL_REQUESTED", "system", entity_id,
                 f"Action={action.value} cost_impact=${cost_impact:,.0f}")
        print(f"  🔐 APPROVAL REQUIRED [{aprid}]")
        print(f"     Action: {action.value}")
        print(f"     Cost impact: ${cost_impact:,.0f}")
        print(f"     (Production: Slack/email sent to supply chain director)")
        return aprid

    def auto_approve_for_demo(self, aprid: str):
        if aprid in self._pending_approvals:
            self._pending_approvals[aprid]["status"] = "approved"
            self.log("APPROVAL_GRANTED", "demo_auto", aprid, "auto-approved for demo")

    def export(self) -> list[dict]:
        return [e.__dict__ for e in self._log]


# ══════════════════════════════════════════════════════
# DEMAND FORECASTING (Prophet + fallback)
# ══════════════════════════════════════════════════════
class DemandForecaster:
    """
    Uses Facebook Prophet for production-grade time-series forecasting.
    Falls back to exponential smoothing if Prophet is not installed.
    """

    @staticmethod
    def generate_synthetic_history(sku: str, days: int = 90) -> pd.DataFrame:
        np.random.seed(hash(sku) % 2**31)
        dates = pd.date_range(end=datetime.now(), periods=days, freq="D")
        trend  = np.linspace(100, 130, days)
        seasonal = 20 * np.sin(2 * np.pi * np.arange(days) / 7)   # weekly seasonality
        noise  = np.random.normal(0, 8, days)
        demand = np.maximum(trend + seasonal + noise, 0)
        return pd.DataFrame({"ds": dates, "y": demand})

    def forecast(self, sku: str, horizon_days: int = 14) -> dict:
        history = self.generate_synthetic_history(sku)

        if HAS_PROPHET:
            m = Prophet(
                daily_seasonality=False,
                weekly_seasonality=True,
                yearly_seasonality=False,
                changepoint_prior_scale=0.05,
            )
            m.fit(history)
            future = m.make_future_dataframe(periods=horizon_days)
            forecast_df = m.predict(future).tail(horizon_days)
            mean_forecast = float(forecast_df["yhat"].mean())
            upper = float(forecast_df["yhat_upper"].mean())
            lower = float(forecast_df["yhat_lower"].mean())
            method = "prophet"
        else:
            # Exponential smoothing fallback
            alpha = 0.3
            smoothed = float(history["y"].iloc[-1])
            for val in history["y"].tail(7):
                smoothed = alpha * val + (1 - alpha) * smoothed
            mean_forecast = smoothed * (1 + random.uniform(-0.05, 0.10))
            upper = mean_forecast * 1.15
            lower = mean_forecast * 0.85
            method = "exponential_smoothing"

        historical_std = float(history["y"].std())
        safety_stock = math.ceil(SAFETY_STOCK_Z * historical_std * math.sqrt(14))

        return {
            "sku":             sku,
            "horizon_days":    horizon_days,
            "mean_forecast":   round(mean_forecast, 1),
            "upper_bound":     round(upper, 1),
            "lower_bound":     round(lower, 1),
            "safety_stock_rec":safety_stock,
            "confidence_interval": "95%",
            "method":          method,
        }


# ══════════════════════════════════════════════════════
# SUPPLIER RISK GRAPH (NetworkX)
# ══════════════════════════════════════════════════════
class SupplierRiskGraph:
    """
    Models supplier dependencies as a directed graph.
    Identifies single-points-of-failure and cascade risk.
    """
    def __init__(self, suppliers: list[Supplier]):
        self.suppliers = {s.supplier_id: s for s in suppliers}
        if HAS_NX:
            self.G = nx.DiGraph()
            self._build_graph(suppliers)

    def _build_graph(self, suppliers: list[Supplier]):
        for s in suppliers:
            self.G.add_node(s.supplier_id, **{
                "name": s.name, "tier": s.tier,
                "risk": s.risk_score, "country": s.country,
            })
        for s in suppliers:
            for alt_id in s.alternate_ids:
                if alt_id in self.suppliers:
                    self.G.add_edge(s.supplier_id, alt_id, type="alternate")

    def identify_critical_nodes(self) -> list[dict]:
        """Single points of failure: high-tier suppliers with no alternates."""
        critical = []
        for sid, s in self.suppliers.items():
            if s.tier == 1 and len(s.alternate_ids) == 0:
                critical.append({
                    "supplier_id": sid, "name": s.name,
                    "country": s.country, "risk_score": s.risk_score,
                    "risk_reason": "Tier-1 supplier with NO alternate — single point of failure",
                })
            elif s.risk_score >= 0.7:
                critical.append({
                    "supplier_id": sid, "name": s.name,
                    "country": s.country, "risk_score": s.risk_score,
                    "risk_reason": f"High composite risk score: {s.risk_score:.2f}",
                })
        if HAS_NX and len(self.G.nodes) > 0:
            centrality = nx.betweenness_centrality(self.G)
            for sid, score in centrality.items():
                if score > 0.3 and sid not in [c["supplier_id"] for c in critical]:
                    s = self.suppliers[sid]
                    critical.append({
                        "supplier_id": sid, "name": s.name,
                        "country": s.country, "risk_score": s.risk_score,
                        "risk_reason": f"High network centrality ({score:.2f}) — cascade risk",
                    })
        return critical

    def compute_composite_risk(self, supplier_id: str) -> float:
        s = self.suppliers.get(supplier_id)
        if not s:
            return 0.5
        geopolitical_risk = {"China": 0.6, "Russia": 0.9, "Taiwan": 0.65,
                             "Vietnam": 0.4, "Germany": 0.2, "USA": 0.15}.get(s.country, 0.35)
        concentration_risk = 0.8 if not s.alternate_ids else 0.2
        utilisation_risk   = s.capacity_used * 0.5
        return round(min(
            s.risk_score * 0.3 +
            geopolitical_risk * 0.3 +
            concentration_risk * 0.2 +
            utilisation_risk * 0.2,
            1.0
        ), 3)


# ══════════════════════════════════════════════════════
# MOCK ERP / SAP CONNECTOR
# ══════════════════════════════════════════════════════
class ERPConnector:
    """
    Mock SAP/Oracle connector.
    In production: replace with SAP BAPI calls or Oracle REST API.
    All sensitive ERP data is classified locally before cloud LLM.
    """
    def get_inventory_positions(self) -> list[dict]:
        return [
            {"sku": "SKU-A1", "on_hand": 450, "in_transit": 200, "safety_stock": 300, "reorder_point": 500},
            {"sku": "SKU-B2", "on_hand": 80,  "in_transit": 0,   "safety_stock": 150, "reorder_point": 200},
            {"sku": "SKU-C3", "on_hand": 1200,"in_transit": 400,  "safety_stock": 600, "reorder_point": 800},
            {"sku": "SKU-D4", "on_hand": 20,  "in_transit": 0,   "safety_stock": 100, "reorder_point": 150},
        ]

    def get_open_purchase_orders(self) -> list[dict]:
        base = datetime.now(timezone.utc)
        return [
            {"po_id": "PO-001", "supplier": "SUPP-01", "sku": "SKU-A1", "qty": 500,
             "expected_delivery": (base + timedelta(days=5)).strftime("%Y-%m-%d"), "status": "in_transit"},
            {"po_id": "PO-002", "supplier": "SUPP-02", "sku": "SKU-B2", "qty": 300,
             "expected_delivery": (base + timedelta(days=12)).strftime("%Y-%m-%d"), "status": "delayed_7d"},
            {"po_id": "PO-003", "supplier": "SUPP-03", "sku": "SKU-D4", "qty": 200,
             "expected_delivery": (base + timedelta(days=3)).strftime("%Y-%m-%d"), "status": "on_track"},
        ]

    def get_otif_metrics(self) -> dict:
        return {
            "current_otif": 0.87,
            "target_otif":  OTIF_TARGET,
            "at_risk_orders": 14,
            "delayed_shipments": 6,
            "period": "last_30_days",
        }


# ══════════════════════════════════════════════════════
# OPENAI TOOL DEFINITIONS
# ══════════════════════════════════════════════════════
SCM_TOOLS = [
    {"type":"function","function":{
        "name":"run_scenario_simulation",
        "description": "Simulate a mitigation scenario: cost vs time trade-off.",
        "parameters":{"type":"object","properties":{
            "disruption_id":{"type":"string"},
            "scenario_name":{"type":"string"},
            "action":{"type":"string","enum":[a.value for a in MitigationAction]},
            "parameters":{"type":"object","description":"Scenario-specific parameters"},
        },"required":["disruption_id","scenario_name","action"]},
    }},
    {"type":"function","function":{
        "name":"get_inventory_positions",
        "description":"Retrieve current inventory positions from ERP for all SKUs.",
        "parameters":{"type":"object","properties":{}},
    }},
    {"type":"function","function":{
        "name":"get_open_purchase_orders",
        "description":"Get all open purchase orders and their delivery status.",
        "parameters":{"type":"object","properties":{}},
    }},
    {"type":"function","function":{
        "name":"forecast_demand",
        "description":"Run demand forecast for a SKU over a horizon period.",
        "parameters":{"type":"object","properties":{
            "sku":{"type":"string"},
            "horizon_days":{"type":"integer","default":14},
        },"required":["sku"]},
    }},
    {"type":"function","function":{
        "name":"assess_supplier_risk",
        "description":"Assess composite risk score for a supplier.",
        "parameters":{"type":"object","properties":{
            "supplier_id":{"type":"string"},
        },"required":["supplier_id"]},
    }},
    {"type":"function","function":{
        "name":"get_otif_metrics",
        "description":"Get current OTIF (On-Time-In-Full) metrics vs target.",
        "parameters":{"type":"object","properties":{}},
    }},
    {"type":"function","function":{
        "name":"recommend_mitigation",
        "description":"Generate a ranked list of mitigation actions for a disruption.",
        "parameters":{"type":"object","properties":{
            "disruption_id":{"type":"string"},
            "severity":{"type":"string"},
            "affected_skus":{"type":"array","items":{"type":"string"}},
        },"required":["disruption_id","severity","affected_skus"]},
    }},
]


# ══════════════════════════════════════════════════════
# SUPPLY CHAIN CONTROL TOWER AGENT
# ══════════════════════════════════════════════════════
class SupplyChainControlTower:
    def __init__(self):
        self.openai    = OpenAI(api_key=os.environ.get("OPENAI_API_KEY",""))
        self.claude    = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY",""))
        self.groq      = Groq(api_key=os.environ.get("GROQ_API_KEY",""))
        self.groq_model= "llama-3.3-70b-versatile"

        self.erp       = ERPConnector()
        self.forecaster= DemandForecaster()
        self.governance= SCMGovernance()

        # Build supplier network
        self.suppliers_list = self._seed_suppliers()
        self.risk_graph     = SupplierRiskGraph(self.suppliers_list)

        # Active disruptions queue
        self.disruptions: list[Disruption] = []

    def _seed_suppliers(self) -> list[Supplier]:
        return [
            Supplier("SUPP-01","YangTze Electronics","China",1,["electronics","components"],28,0.82,0.91,0.55,["SUPP-05"]),
            Supplier("SUPP-02","Pacific Freight Co","Vietnam",1,["logistics"],14,0.76,0.88,0.62,[]),
            Supplier("SUPP-03","EuroPlastics GmbH","Germany",1,["packaging","plastics"],10,0.94,0.65,0.22,["SUPP-06"]),
            Supplier("SUPP-04","Texas Semis LLC","USA",1,["semiconductors"],7,0.89,0.78,0.28,["SUPP-07"]),
            Supplier("SUPP-05","Seoul Parts Co","South Korea",2,["electronics"],21,0.85,0.70,0.38,[]),
            Supplier("SUPP-06","PolyStar Poland","Poland",2,["packaging"],8,0.91,0.55,0.18,[]),
            Supplier("SUPP-07","Microchip APAC","Taiwan",2,["semiconductors"],14,0.88,0.82,0.65,[]),
        ]

    # ── Step 1: Ingest & classify disruptions (Groq — local safe) ─────────────
    def classify_disruption(self, raw_event: dict) -> Disruption:
        resp = self.groq.chat.completions.create(
            model=self.groq_model,
            messages=[
                {"role":"system","content":(
                    "Classify supply chain disruptions. Return JSON: "
                    '{"type":"port_congestion|weather_event|supplier_failure|demand_spike|raw_material_shortage|geopolitical_event|logistics_delay|quality_issue",'
                    '"severity":"low|medium|high|critical",'
                    '"eta_impact_days":int,'
                    '"cost_impact_usd":float,'
                    '"affected_skus":[str]}'
                )},
                {"role":"user","content":f"Classify: {json.dumps(raw_event)}"},
            ],
        )
        raw = resp.choices[0].message.content.strip()
        raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        data = json.loads(raw)
        d = Disruption(
            disruption_id = f"DIS-{uuid.uuid4().hex[:8].upper()}",
            type          = DisruptionType(data.get("type","logistics_delay")),
            location      = raw_event.get("location","unknown"),
            affected_skus = data.get("affected_skus", raw_event.get("affected_skus",[])),
            severity      = RiskLevel(data.get("severity","medium")),
            eta_impact_days = int(data.get("eta_impact_days",3)),
            cost_impact_usd = float(data.get("cost_impact_usd",50000)),
            description   = raw_event.get("description",""),
        )
        self.disruptions.append(d)
        self.governance.log("DISRUPTION_DETECTED", "groq_local", d.disruption_id,
                            f"type={d.type.value} severity={d.severity.value}")
        return d

    # ── Step 2: Run scenario simulation (OpenAI — multi-step reasoning) ────────
    def run_scenario_analysis(self, disruption: Disruption) -> list[ScenarioResult]:
        print(f"\n  🔬 Running scenario analysis (GPT-4o)...")
        scenarios_ctx = (
            f"Disruption: {disruption.description}\n"
            f"Type: {disruption.type.value} | Severity: {disruption.severity.value}\n"
            f"ETA impact: {disruption.eta_impact_days} days | Cost: ${disruption.cost_impact_usd:,.0f}\n"
            f"Affected SKUs: {', '.join(disruption.affected_skus)}\n\n"
            f"OTIF Target: {OTIF_TARGET*100:.0f}%\n"
            f"Lead times: Sea=28d, Air=3d, Rail=10d, Road=2d\n\n"
            f"Generate 3 distinct mitigation scenarios (cost vs speed trade-offs). "
            f"For each: name, action, cost_delta_usd, time_delta_days (negative=faster), "
            f"otif_impact, co2_impact_kg, recommendation, confidence (0-1)."
        )
        messages = [
            {"role":"system","content":"You are a supply chain optimization expert. Reason through scenarios step-by-step. Return only valid JSON."},
            {"role":"user","content":scenarios_ctx},
        ]
        response = self.openai.chat.completions.create(
            model="gpt-4o",
            messages=messages,
            tools=SCM_TOOLS,
            tool_choice="none",
            response_format={"type":"json_object"},
        )
        raw = response.choices[0].message.content.strip()
        data = json.loads(raw)
        raw_scenarios = data if isinstance(data, list) else list(data.values())[0]

        results = []
        for i, s in enumerate(raw_scenarios[:3]):
            try:
                action = MitigationAction(s.get("action","escalate_to_human"))
            except ValueError:
                action = MitigationAction.ESCALATE
            requires_approval = action in APPROVAL_REQUIRED_ACTIONS

            result = ScenarioResult(
                scenario_id        = f"SCN-{disruption.disruption_id}-{i+1}",
                name               = s.get("name", f"Scenario {i+1}"),
                action             = action,
                cost_delta_usd     = float(s.get("cost_delta_usd", 0)),
                time_delta_days    = int(s.get("time_delta_days", 0)),
                otif_impact        = float(s.get("otif_impact", 0)),
                co2_impact_kg      = float(s.get("co2_impact_kg", 0)),
                recommendation     = s.get("recommendation",""),
                confidence         = float(s.get("confidence",0.7)),
                requires_approval  = requires_approval,
            )
            results.append(result)
            self.governance.log("SCENARIO_SIMULATED", "gpt4o", result.scenario_id,
                                f"action={action.value} cost_delta=${result.cost_delta_usd:,.0f}")
        return results

    # ── Step 3: Interpret supplier contracts/SLAs (Claude — long context) ──────
    def interpret_supplier_policy(self, disruption: Disruption, scenario: ScenarioResult) -> str:
        # Find affected suppliers
        relevant_suppliers = [
            s for s in self.suppliers_list
            if any(sku in disruption.affected_skus for sku in s.categories)
        ][:2]

        supplier_info = "\n".join(
            f"- {s.name} ({s.country}): lead_time={s.lead_time_days}d, "
            f"reliability={s.reliability:.0%}, tier={s.tier}, risk={s.risk_score:.2f}"
            for s in relevant_suppliers
        )
        prompt = f"""
Analyse this supply chain scenario and provide:
1. SLA breach risk assessment for the selected mitigation action
2. Contract clause implications (force majeure, penalties, liability caps)  
3. Regulatory compliance considerations (customs, trade law, sanctions)
4. Recommended supplier communication strategy

Disruption: {disruption.description}
Severity: {disruption.severity.value} | ETA impact: {disruption.eta_impact_days} days
Proposed action: {scenario.action.value}
Cost delta: ${scenario.cost_delta_usd:,.0f}

Affected suppliers:
{supplier_info}

Be specific and actionable. 2-3 paragraphs.
"""
        resp = self.claude.messages.create(
            model="claude-opus-4-20250514" if os.environ.get("ANTHROPIC_API_KEY") else "claude-3-haiku-20240307",
            max_tokens=600,
            system="You are a supply chain legal and operations expert. Provide concise, actionable analysis.",
            messages=[{"role":"user","content":prompt}],
        )
        self.governance.log("POLICY_INTERPRETED", "claude-opus",
                            disruption.disruption_id, "SLA/contract analysis completed")
        return resp.content[0].text

    # ── Step 4: Execute recommended action (OpenAI tool-loop) ─────────────────
    def execute_response_workflow(self, disruption: Disruption, best_scenario: ScenarioResult) -> list[dict]:
        print(f"\n  ⚙️  Executing response workflow (GPT-4o tool loop)...")
        if best_scenario.requires_approval:
            aprid = self.governance.request_approval(
                best_scenario.action, disruption.disruption_id,
                best_scenario.recommendation, best_scenario.cost_delta_usd,
            )
            # Demo: auto-approve
            self.governance.auto_approve_for_demo(aprid)

        # Run multi-step tool orchestration
        messages = [
            {"role":"system","content":"You are an SCM execution agent. Use tools to gather intelligence and execute the mitigation plan."},
            {"role":"user","content":(
                f"Execute response for disruption {disruption.disruption_id}.\n"
                f"Action: {best_scenario.action.value}\n"
                f"Affected SKUs: {', '.join(disruption.affected_skus)}\n"
                f"Steps: 1) Get inventory positions 2) Get open POs 3) Get OTIF metrics "
                f"4) Forecast demand for affected SKUs 5) Assess supplier risks"
            )},
        ]
        actions_taken = []
        for _ in range(6):   # max 6 tool calls
            response = self.openai.chat.completions.create(
                model="gpt-4o", messages=messages,
                tools=SCM_TOOLS, tool_choice="auto",
            )
            msg = response.choices[0].message
            if not msg.tool_calls:
                break
            messages.append(msg)
            for tc in msg.tool_calls:
                fn   = tc.function.name
                args = json.loads(tc.function.arguments)
                result = self._run_tool(fn, args, disruption)
                print(f"    🔧 {fn} → {str(result)[:80]}...")
                actions_taken.append({"tool": fn, "result": result})
                self.governance.log(f"TOOL:{fn}", "gpt4o", disruption.disruption_id, str(args)[:80])
                messages.append({"role":"tool","tool_call_id":tc.id,"content":json.dumps(result)})
        return actions_taken

    def _run_tool(self, name: str, args: dict, disruption: Disruption) -> dict:
        if name == "get_inventory_positions":
            return self.erp.get_inventory_positions()
        elif name == "get_open_purchase_orders":
            return self.erp.get_open_purchase_orders()
        elif name == "get_otif_metrics":
            return self.erp.get_otif_metrics()
        elif name == "forecast_demand":
            return self.forecaster.forecast(args["sku"], args.get("horizon_days",14))
        elif name == "assess_supplier_risk":
            score = self.risk_graph.compute_composite_risk(args["supplier_id"])
            return {"supplier_id": args["supplier_id"], "composite_risk": score}
        elif name == "run_scenario_simulation":
            return {"simulated": True, "action": args.get("action"), "status": "complete"}
        elif name == "recommend_mitigation":
            return {"recommendations": [a.value for a in APPROVAL_REQUIRED_ACTIONS[:3]]}
        return {"error": f"Unknown tool: {name}"}

    # ── Step 5: Generate control tower dashboard summary ──────────────────────
    def generate_dashboard_summary(self) -> dict:
        otif   = self.erp.get_otif_metrics()
        inventory = self.erp.get_inventory_positions()
        critical_suppliers = self.risk_graph.identify_critical_nodes()
        stockouts = [i for i in inventory if i["on_hand"] < i["safety_stock"]]
        return {
            "timestamp"         : datetime.now(timezone.utc).isoformat(),
            "otif_current"      : f"{otif['current_otif']*100:.1f}%",
            "otif_target"       : f"{otif['target_otif']*100:.1f}%",
            "otif_gap"          : f"{(otif['target_otif']-otif['current_otif'])*100:.1f}pp",
            "active_disruptions": len(self.disruptions),
            "at_risk_orders"    : otif["at_risk_orders"],
            "stockout_skus"     : [i["sku"] for i in stockouts],
            "critical_suppliers": len(critical_suppliers),
            "audit_entries"     : len(self.governance.export()),
        }

    # ── MAIN: Process a disruption end-to-end ─────────────────────────────────
    def handle_disruption(self, raw_event: dict) -> dict:
        print(f"\n{'═'*65}")
        print(f"🏭  SUPPLY CHAIN CONTROL TOWER — DISRUPTION DETECTED")
        print(f"{'═'*65}")

        # 1 Classify
        disruption = self.classify_disruption(raw_event)
        print(f"  ⚠️  {disruption.type.value} | {disruption.severity.value.upper()}")
        print(f"      ETA impact: {disruption.eta_impact_days}d | Cost: ${disruption.cost_impact_usd:,.0f}")

        # 2 Scenario simulation
        scenarios = self.run_scenario_analysis(disruption)
        best = max(scenarios, key=lambda s: s.confidence)
        print(f"\n  📊 {len(scenarios)} scenarios simulated. Best: {best.name}")
        print(f"     Action: {best.action.value}")
        print(f"     Cost delta: ${best.cost_delta_usd:,.0f} | Time: {best.time_delta_days:+d}d")
        print(f"     OTIF impact: {best.otif_impact:+.1%} | Confidence: {best.confidence:.0%}")

        # 3 Policy / SLA interpretation
        policy = self.interpret_supplier_policy(disruption, best)
        print(f"\n  📜 Policy Analysis (Claude):\n  {policy[:300]}...")

        # 4 Execute response
        actions = self.execute_response_workflow(disruption, best)
        print(f"\n  ✅ {len(actions)} execution steps completed")

        # 5 Dashboard
        dashboard = self.generate_dashboard_summary()
        print(f"\n  📈 CONTROL TOWER DASHBOARD")
        print(f"     OTIF: {dashboard['otif_current']} / Target: {dashboard['otif_target']} (gap {dashboard['otif_gap']})")
        print(f"     Active disruptions: {dashboard['active_disruptions']}")
        print(f"     At-risk orders: {dashboard['at_risk_orders']}")
        print(f"     Stockout SKUs: {dashboard['stockout_skus']}")
        print(f"     Critical suppliers: {dashboard['critical_suppliers']}")

        return {
            "disruption_id"   : disruption.disruption_id,
            "type"            : disruption.type.value,
            "severity"        : disruption.severity.value,
            "best_scenario"   : best.name,
            "recommended_action": best.action.value,
            "requires_approval": best.requires_approval,
            "scenarios"       : [{"name":s.name,"action":s.action.value,
                                  "cost":s.cost_delta_usd,"days":s.time_delta_days} for s in scenarios],
            "execution_steps" : len(actions),
            "dashboard"       : dashboard,
            "audit_trail"     : len(self.governance.export()),
        }


# ══════════════════════════════════════════════════════
# DEMO
# ══════════════════════════════════════════════════════
if __name__ == "__main__":
    tower = SupplyChainControlTower()

    events = [
        {
            "description": "Major typhoon Saola has closed Port of Shanghai for estimated 5-7 days. "
                           "50+ container ships diverted. Affecting electronics and semiconductor shipments.",
            "location": "Shanghai, China",
            "affected_skus": ["SKU-A1","SKU-B2"],
            "source": "Lloyd's maritime intelligence",
        },
        {
            "description": "Tier-1 semiconductor supplier YangTze Electronics reports 30% capacity reduction "
                           "due to factory fire. Alternative Taiwan fab has 4-week lead time.",
            "location": "Shenzhen, China",
            "affected_skus": ["SKU-A1","SKU-D4"],
            "source": "Supplier ERP alert",
        },
    ]

    for event in events:
        result = tower.handle_disruption(event)
        print(f"\n  Final: {result['disruption_id']} → {result['recommended_action']}\n")
        print("─"*65)
