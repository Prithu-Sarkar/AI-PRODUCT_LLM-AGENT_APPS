# ⚙️ Automated Operations & Workflow Agent

## What It Does

Executes complex, multi-step operational workflows autonomously — pulling data, checking thresholds, generating reports, sending alerts, and creating incidents — with a human approval gate for any destructive or sensitive actions.

```
Trigger (schedule / event / alert)
          │
          ▼
  ┌───────────────────────────┐
  │   LLM Planner (OpenAI)    │  Plans the sequence of steps
  │   "What do I need to do?" │  based on the workflow objective
  └────────────┬──────────────┘
               │
       ┌───────┴──────────────────────────────────┐
       │         Tool Execution Loop               │
       │                                           │
       │  query_data_source → get_system_metrics   │
       │  get_inventory_status → check_thresholds  │
       │  generate_report → send_alert             │
       │  request_human_approval (sensitive ops)   │
       └───────┬──────────────────────────────────┘
               │
    ┌──────────┴──────────────┐
    │   Governance Gate       │  Certain actions BLOCKED until approved
    │   - delete_data         │  by human operator (Slack/email)
    │   - shutdown_service    │
    │   - bulk email          │
    └──────────┬──────────────┘
               │
    ┌──────────┴─────────────────────────────────┐
    │   Outputs                                   │
    │   • Slack/Email alerts                      │
    │   • PagerDuty incidents                     │
    │   • PDF/Excel reports                       │
    │   • CRM/ticket updates                      │
    └────────────────────────────────────────────┘
         Full audit trail throughout
```

## Pre-Built Workflow Templates

### 1. Daily Operations Report
- Fetches metrics → checks thresholds → generates PDF → alerts Slack → PagerDuty if critical

### 2. Inventory Alert Workflow
- Gets warehouse status → identifies LOW/OUT_OF_STOCK → alerts supply chain → generates report

### 3. Incident Response
- Grabs system metrics → checks critical thresholds → emergency alerts → PagerDuty → approval gate for restart

## Model Stack

| Role | Model | Why |
|---|---|---|
| Workflow planning + execution | OpenAI GPT-4o | Best multi-step tool-use reasoning |
| Extended workflow context | Claude (optional) | Long-context memory for complex pipelines |
| Sensitive backend ops | Groq / Local | Never expose backend secrets to cloud LLMs |
| Approval gate | Rule engine | 100% deterministic safety layer |

## Governance

Actions in `APPROVAL_REQUIRED` list are **blocked** until a human approves:
- `delete_data`
- `send_bulk_email`
- `modify_production_config`
- `trigger_rollback`
- `scale_down`
- `shutdown_service`

In production, approval requests generate Slack DMs / email to on-call engineer.

## Setup

```bash
pip install openai groq

export OPENAI_API_KEY="sk-..."
export GROQ_API_KEY="gsk_..."
```

## Run

```bash
# Daily operations report (default)
python operations_workflow_agent.py --provider openai --workflow daily

# Inventory alert workflow
python operations_workflow_agent.py --provider groq --workflow inventory

# Incident response
python operations_workflow_agent.py --provider openai --workflow incident
```

## Custom Workflows

```python
from operations_workflow_agent import OperationsAgent

agent = OperationsAgent(provider="openai")
result = agent.run_workflow(
    workflow_name="Weekly SLA Report",
    objective="""
    1. Fetch SLA metrics for all services for the past 7 days.
    2. Calculate uptime percentages.
    3. Identify any SLA breaches (uptime < 99.9%).
    4. Generate an Excel report for leadership.
    5. Email to engineering@company.com and cto@company.com.
    """,
    context={"period": "2024-W03", "sla_target": 0.999},
)
```

## Extending to Production

1. **Real data sources**: Replace `DataPlatformMock` with actual DB queries (SQLAlchemy, BigQuery SDK)
2. **Real notifications**: Wire up `slack_sdk` and `pagerduty-api-client`  
3. **Real scheduling**: Use Airflow, Prefect, or Temporal for cron-triggered workflows
4. **State persistence**: Store workflow state in Redis/Postgres for resumable workflows
5. **Parallel steps**: Use `asyncio.gather()` for independent steps to run concurrently
