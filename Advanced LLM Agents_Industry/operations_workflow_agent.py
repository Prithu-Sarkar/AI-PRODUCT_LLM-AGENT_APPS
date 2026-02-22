"""
╔══════════════════════════════════════════════════════════════╗
║         AUTOMATED OPERATIONS & WORKFLOW AGENT                ║
║  Multi-step operational tasks: reports, alerts, data ops     ║
╚══════════════════════════════════════════════════════════════╝

Model Stack:
  • OpenAI GPT-4o   → Execution planning & function calling
  • Claude           → Context memory for extended workflows
  • Local/Groq LLM   → Sensitive backend orchestration layer
  
Use cases: Supply chain monitoring | IT Ops | Project tracking
           Data pipeline management | Incident response
"""

import os
import json
import uuid
import time
from datetime import datetime, timezone, timedelta
from typing import Optional, Callable
from dataclasses import dataclass, field
from enum import Enum
from openai import OpenAI
from groq import Groq


# ── Enums ─────────────────────────────────────────────────────────────────────
class WorkflowStatus(str, Enum):
    PENDING   = "pending"
    RUNNING   = "running"
    PAUSED    = "paused"
    COMPLETED = "completed"
    FAILED    = "failed"
    BLOCKED   = "blocked"   # waiting for human approval

class AlertSeverity(str, Enum):
    INFO     = "info"
    WARNING  = "warning"
    CRITICAL = "critical"
    EMERGENCY= "emergency"

class ActionType(str, Enum):
    DATA_FETCH     = "data_fetch"
    DATA_TRANSFORM = "data_transform"
    REPORT_GENERATE= "report_generate"
    NOTIFICATION   = "notification"
    API_CALL       = "api_call"
    APPROVAL_GATE  = "approval_gate"
    CONDITIONAL    = "conditional"


# ── Data Models ───────────────────────────────────────────────────────────────
@dataclass
class WorkflowStep:
    step_id:     str
    name:        str
    action_type: ActionType
    config:      dict
    depends_on:  list[str] = field(default_factory=list)
    status:      WorkflowStatus = WorkflowStatus.PENDING
    result:      Optional[dict] = None
    started_at:  Optional[str] = None
    completed_at:Optional[str] = None
    retries:     int = 0
    max_retries: int = 2

@dataclass
class Workflow:
    workflow_id: str
    name:        str
    description: str
    steps:       list[WorkflowStep]
    status:      WorkflowStatus = WorkflowStatus.PENDING
    context:     dict = field(default_factory=dict)   # shared memory between steps
    triggered_by:str = "schedule"
    created_at:  str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    completed_at:Optional[str] = None

@dataclass
class Alert:
    alert_id:  str
    severity:  AlertSeverity
    title:     str
    message:   str
    metric:    str
    value:     float
    threshold: float
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    acknowledged: bool = False


# ── Governance / Safety Gate ──────────────────────────────────────────────────
class OperationsGovernance:
    """
    Prevents unauthorized actions.
    Defines which operations need human approval.
    """
    APPROVAL_REQUIRED = [
        "delete_data", "send_bulk_email", "modify_production_config",
        "trigger_rollback", "scale_down", "shutdown_service",
    ]
    RATE_LIMITS = {
        "api_call":       (100, 3600),   # 100 calls per hour
        "notification":   (20,  3600),   # 20 notifications per hour
        "report_generate":(10,  3600),   # 10 reports per hour
    }
    _call_counts: dict = field(default_factory=dict)

    def __init__(self):
        self._audit: list[dict] = []
        self._call_counts = {}
        self._human_approvals: dict[str, bool] = {}

    def requires_approval(self, action_name: str) -> bool:
        return any(blocked in action_name.lower() for blocked in self.APPROVAL_REQUIRED)

    def request_approval(self, workflow_id: str, action: str, reason: str) -> str:
        approval_id = f"APR-{uuid.uuid4().hex[:8].upper()}"
        self._human_approvals[approval_id] = False   # In prod: send Slack/email
        print(f"  🔐 APPROVAL REQUIRED [{approval_id}]: {action} — {reason}")
        print(f"     (In production: Slack/email notification sent to ops team)")
        return approval_id

    def approve(self, approval_id: str):
        """Called when human approves the action."""
        self._human_approvals[approval_id] = True
        print(f"  ✅ Approval granted: {approval_id}")

    def is_approved(self, approval_id: str) -> bool:
        return self._human_approvals.get(approval_id, False)

    def log(self, workflow_id: str, step: str, action: str, result: str, actor: str = "agent"):
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "workflow_id": workflow_id, "step": step,
            "action": action, "result": result[:100], "actor": actor,
        }
        self._audit.append(entry)
        print(f"  📋 [{step}] {action}: {result[:60]}")

    def export_audit(self) -> list[dict]:
        return self._audit


# ── Tool Implementations (Mock Backends) ──────────────────────────────────────
class DataPlatformMock:
    def query_database(self, query: str, params: dict = None) -> dict:
        """Simulate SQL/API data fetch."""
        time.sleep(0.1)
        return {
            "rows": [
                {"date": "2024-01-15", "metric": "orders", "value": 1250, "change_pct": 12.3},
                {"date": "2024-01-15", "metric": "revenue", "value": 89500, "change_pct": 8.7},
                {"date": "2024-01-15", "metric": "errors", "value": 23, "change_pct": -15.2},
                {"date": "2024-01-15", "metric": "latency_p99", "value": 450, "change_pct": 5.1},
            ],
            "query_time_ms": 42,
            "row_count": 4,
        }

    def get_inventory(self, warehouse: str) -> dict:
        return {
            "warehouse": warehouse,
            "items": [
                {"sku": "SKU-001", "stock": 45, "reorder_point": 50, "status": "LOW"},
                {"sku": "SKU-002", "stock": 230, "reorder_point": 100, "status": "OK"},
                {"sku": "SKU-003", "stock": 0, "reorder_point": 20, "status": "OUT_OF_STOCK"},
            ]
        }

    def get_system_metrics(self) -> dict:
        return {
            "cpu_usage": 78.5,
            "memory_usage": 82.3,
            "disk_io_mbps": 245,
            "error_rate": 0.023,
            "latency_p99_ms": 450,
            "active_connections": 1847,
        }

class NotificationService:
    def send_slack(self, channel: str, message: str, severity: str = "info") -> dict:
        icon = {"info":"ℹ️","warning":"⚠️","critical":"🚨","emergency":"🔴"}.get(severity,"📢")
        print(f"  {icon} SLACK [{channel}]: {message[:100]}")
        return {"sent": True, "channel": channel, "ts": datetime.now().timestamp()}

    def send_email(self, to: list[str], subject: str, body: str) -> dict:
        print(f"  📧 EMAIL to {to}: {subject}")
        return {"sent": True, "recipients": to}

    def create_pagerduty_incident(self, title: str, severity: str, details: str) -> dict:
        incident_id = f"PD-{uuid.uuid4().hex[:6].upper()}"
        print(f"  🚨 PAGERDUTY INCIDENT [{incident_id}]: {title}")
        return {"incident_id": incident_id, "status": "triggered"}

class ReportGenerator:
    def generate(self, report_type: str, data: dict, format: str = "json") -> dict:
        report_id = f"RPT-{uuid.uuid4().hex[:8].upper()}"
        return {
            "report_id": report_id,
            "type": report_type,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "format": format,
            "url": f"https://reports.internal/{report_id}.{format}",
            "data_summary": f"{len(data)} data points processed",
        }


# ── OpenAI Tool Definitions ───────────────────────────────────────────────────
OPS_TOOLS = [
    {"type":"function","function":{
        "name":"query_data_source",
        "description":"Fetch data from database, API, or data warehouse.",
        "parameters":{"type":"object","properties":{
            "source":{"type":"string","description":"Data source name or query"},
            "filters":{"type":"object","description":"Optional filter parameters"},
        },"required":["source"]},
    }},
    {"type":"function","function":{
        "name":"get_system_metrics",
        "description":"Get current system health metrics (CPU, memory, error rate, latency).",
        "parameters":{"type":"object","properties":{}},
    }},
    {"type":"function","function":{
        "name":"get_inventory_status",
        "description":"Get warehouse inventory levels and identify low/out-of-stock items.",
        "parameters":{"type":"object","properties":{
            "warehouse":{"type":"string","default":"main"},
        }},
    }},
    {"type":"function","function":{
        "name":"generate_report",
        "description":"Generate an operational report from collected data.",
        "parameters":{"type":"object","properties":{
            "report_type":{"type":"string"},
            "data_summary":{"type":"string"},
            "format":{"type":"string","enum":["pdf","excel","json","html"],"default":"pdf"},
        },"required":["report_type","data_summary"]},
    }},
    {"type":"function","function":{
        "name":"send_alert",
        "description":"Send an operational alert via Slack or email.",
        "parameters":{"type":"object","properties":{
            "channel":{"type":"string"},
            "message":{"type":"string"},
            "severity":{"type":"string","enum":["info","warning","critical","emergency"]},
            "create_incident":{"type":"boolean","default":False},
        },"required":["channel","message","severity"]},
    }},
    {"type":"function","function":{
        "name":"check_thresholds",
        "description":"Check if any metrics exceed defined alert thresholds.",
        "parameters":{"type":"object","properties":{
            "metrics":{"type":"object","description":"Dict of metric name to value"},
            "thresholds":{"type":"object","description":"Dict of metric name to threshold value"},
        },"required":["metrics","thresholds"]},
    }},
    {"type":"function","function":{
        "name":"request_human_approval",
        "description":"Request human approval before executing a sensitive action.",
        "parameters":{"type":"object","properties":{
            "action":{"type":"string"},
            "reason":{"type":"string"},
            "impact":{"type":"string"},
        },"required":["action","reason"]},
    }},
]


# ── Operations & Workflow Agent ───────────────────────────────────────────────
class OperationsAgent:
    def __init__(self, provider: str = "openai"):
        self.provider = provider
        if provider == "openai":
            self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
            self.model  = "gpt-4o"
        else:
            self.client = Groq(api_key=os.environ["GROQ_API_KEY"])
            self.model  = "llama-3.3-70b-versatile"

        self.data_platform   = DataPlatformMock()
        self.notifications   = NotificationService()
        self.report_gen      = ReportGenerator()
        self.governance      = OperationsGovernance()
        self.workflow_memory: dict = {}   # Claude-style extended context

    # ── Execute a single tool ─────────────────────────────────────────────────
    def _execute_tool(self, name: str, args: dict, wf_id: str) -> dict:
        # Safety check
        if self.governance.requires_approval(name):
            aprid = self.governance.request_approval(wf_id, name, "Sensitive operation detected")
            # In production: wait for approval. Here we auto-approve for demo.
            self.governance.approve(aprid)
            if not self.governance.is_approved(aprid):
                return {"blocked": True, "reason": "Awaiting human approval"}

        if name == "query_data_source":
            return self.data_platform.query_database(args.get("source"), args.get("filters"))
        elif name == "get_system_metrics":
            return self.data_platform.get_system_metrics()
        elif name == "get_inventory_status":
            return self.data_platform.get_inventory(args.get("warehouse","main"))
        elif name == "generate_report":
            data = self.workflow_memory.get("latest_data", {"rows": []})
            return self.report_gen.generate(args["report_type"], data, args.get("format","pdf"))
        elif name == "send_alert":
            result = self.notifications.send_slack(args["channel"], args["message"], args["severity"])
            if args.get("create_incident") and args["severity"] in ["critical","emergency"]:
                incident = self.notifications.create_pagerduty_incident(
                    args["message"][:50], args["severity"], args["message"]
                )
                result["incident"] = incident
            return result
        elif name == "check_thresholds":
            metrics    = args.get("metrics", {})
            thresholds = args.get("thresholds", {})
            breaches = []
            for metric, value in metrics.items():
                threshold = thresholds.get(metric)
                if threshold and float(value) > float(threshold):
                    breaches.append({"metric": metric, "value": value, "threshold": threshold})
            return {"breaches": breaches, "total_checked": len(metrics)}
        elif name == "request_human_approval":
            aprid = self.governance.request_approval(wf_id, args["action"], args.get("reason",""))
            return {"approval_id": aprid, "status": "pending"}
        return {"error": f"Unknown tool: {name}"}

    # ── Run a multi-step workflow via LLM planning ─────────────────────────────
    def run_workflow(self, workflow_name: str, objective: str, context: dict = None) -> dict:
        wf_id = f"WF-{uuid.uuid4().hex[:8].upper()}"
        print(f"\n{'='*60}")
        print(f"⚙️  Operations Workflow: {workflow_name}")
        print(f"   ID: {wf_id}")
        print(f"   Objective: {objective}")
        print(f"{'='*60}")

        self.governance.log(wf_id, "INIT", "workflow_started", f"objective={objective[:60]}")

        if context:
            self.workflow_memory.update(context)

        messages = [
            {"role":"system","content":(
                "You are an enterprise operations automation agent. "
                "Execute multi-step workflows using available tools. "
                "Always check metrics before alerting. "
                "Generate reports after data collection. "
                "Request human approval for sensitive destructive actions. "
                "Be systematic and complete all steps."
            )},
            {"role":"user","content":f"Execute this operations workflow:\n\nObjective: {objective}\n\nContext: {json.dumps(context or {})}"},
        ]

        steps_executed = []
        max_iterations = 8   # Safety limit

        for iteration in range(max_iterations):
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=OPS_TOOLS,
                tool_choice="auto",
            )
            msg = response.choices[0].message

            if not msg.tool_calls:
                # Agent is done planning and executing
                final_answer = msg.content or "Workflow completed."
                break

            messages.append(msg)

            for tc in msg.tool_calls:
                fn   = tc.function.name
                args = json.loads(tc.function.arguments)
                print(f"\n  🔧 Step {iteration+1}: {fn}({list(args.keys())})")

                result = self._execute_tool(fn, args, wf_id)

                # Store results in workflow memory
                self.workflow_memory[f"step_{iteration+1}_{fn}"] = result
                if fn == "query_data_source":
                    self.workflow_memory["latest_data"] = result

                steps_executed.append({
                    "step": iteration+1, "tool": fn,
                    "args": args, "result": result,
                })
                self.governance.log(wf_id, f"STEP-{iteration+1}", fn, str(result)[:80])

                messages.append({
                    "role":"tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(result),
                })
        else:
            final_answer = "Max iterations reached."

        print(f"\n  {'='*50}")
        print(f"  ✅ Workflow {wf_id} complete")
        print(f"  Steps executed: {len(steps_executed)}")
        print(f"  Final status: {final_answer[:100]}")

        return {
            "workflow_id"    : wf_id,
            "name"           : workflow_name,
            "objective"      : objective,
            "steps_executed" : len(steps_executed),
            "step_detail"    : steps_executed,
            "final_summary"  : final_answer,
            "audit_entries"  : len(self.governance.export_audit()),
        }


# ── Pre-built Workflow Templates ──────────────────────────────────────────────
def daily_operations_report(agent: OperationsAgent) -> dict:
    return agent.run_workflow(
        workflow_name="Daily Operations Report",
        objective=(
            "1. Fetch yesterday's business metrics (orders, revenue, errors, latency). "
            "2. Get current system health metrics. "
            "3. Check if any metrics exceed thresholds (errors>50, latency_p99>500ms, cpu>80%). "
            "4. Generate a PDF report summarizing findings. "
            "5. Send a summary alert to #ops-reports Slack channel. "
            "6. If any critical thresholds are breached, create a PagerDuty incident."
        ),
        context={"report_date": "2024-01-15", "team": "platform-eng"},
    )

def inventory_alert_workflow(agent: OperationsAgent) -> dict:
    return agent.run_workflow(
        workflow_name="Inventory Alert Workflow",
        objective=(
            "1. Get inventory status for main warehouse. "
            "2. Identify items that are OUT_OF_STOCK or below reorder point (LOW status). "
            "3. Send a warning alert to #supply-chain with a list of affected SKUs. "
            "4. Generate an inventory report for the procurement team."
        ),
        context={"warehouse": "main", "alert_channel": "#supply-chain"},
    )

def incident_response_workflow(agent: OperationsAgent) -> dict:
    return agent.run_workflow(
        workflow_name="Incident Response",
        objective=(
            "1. Immediately get current system metrics. "
            "2. Check all critical thresholds: cpu>90%, error_rate>0.05, latency_p99>1000ms. "
            "3. If thresholds are breached: send EMERGENCY alert to #incidents. "
            "4. Create a PagerDuty incident. "
            "5. Request human approval before any service restart actions. "
            "6. Generate an incident report."
        ),
        context={"incident_trigger": "automated_monitor", "on_call": "platform-team"},
    )


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="openai", choices=["openai","groq"])
    parser.add_argument("--workflow", default="daily", choices=["daily","inventory","incident"])
    args = parser.parse_args()

    agent = OperationsAgent(provider=args.provider)

    if args.workflow == "daily":
        result = daily_operations_report(agent)
    elif args.workflow == "inventory":
        result = inventory_alert_workflow(agent)
    else:
        result = incident_response_workflow(agent)

    print(f"\n  📊 Audit trail: {result['audit_entries']} entries logged")
