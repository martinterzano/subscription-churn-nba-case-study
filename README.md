# Churn, Customer Value and Next Best Action for a B2B SaaS

> A production system that predicts churn risk and future value for every account, then has a team of LLM agents propose one retention action per account for a person to approve.

**Sector:** B2B software sold by subscription · **Stack:** Python, BigQuery, LightGBM, Cloud Run Jobs, Claude API, CRM integration · **Status:** production architecture

Related project work: [lapse prediction](https://github.com/martinterzano/lapse-prediction-case-study), [predictive LTV](https://github.com/martinterzano/pltv-case-study), and [donor churn](https://github.com/martinterzano/churn-donors-case-study).

## Contents

1. [Problem](#1-problem)
2. [Batch pipeline](#2-batch-pipeline)
3. [What code decides and what agents decide](#3-what-code-decides-and-what-agents-decide)
4. [Agent layer in production](#4-agent-layer-in-production)
5. [Measurement and monitoring](#5-measurement-and-monitoring)
6. [Operations and security](#6-operations-and-security)
7. [Operating cost](#7-operating-cost)
8. [Scoping decisions](#8-scoping-decisions)

## 1. Problem

A subscription business keeps billing, product usage, support conversations, and CRM records in separate tools. The customer team needs to know which accounts are leaving, why, and what to do about each one with limited capacity.

## 2. Batch pipeline

| Stage | How it runs |
|---|---|
| Ingestion | A daily job pulls the four sources through their APIs |
| Warehouse | BigQuery, joined on a common account ID |
| Features | SQL builds one row per account and month |
| Models | LightGBM for churn and for future value, trained monthly, run weekly |
| Support signals | An LLM classifies conversations by churn reason, in batch |
| Activation | Predictions and main drivers are written back to the CRM |
| Orchestration | Cloud Scheduler and Cloud Run Jobs, with an alert when a step fails |

Predictions are stored with their date, so any past decision can be reconstructed. A managed Airflow cluster would cost more to keep on than this workload justifies.

The pipeline runs in the company's own cloud account, and model calls are billed to the company's API key.

## 3. What code decides and what agents decide

| Decision | Taken by | Reason |
|---|---|---|
| Who is contacted this week, in what order | Code: risk times value ranking, team capacity, contact caps, exclusions such as an open critical ticket | Resource allocation has to be auditable and repeatable |
| Which playbooks are eligible | Code, from a versioned catalog with segment, channel, cost, and frequency limits | No agent can offer something outside policy |
| Why the account is at risk, and the right tone | Context agent reading recent tickets and emails, with structured output | Reading free text is what the model does well |
| Which eligible playbook fits | Selector agent choosing from the closed list, with its reason | A closed list prevents invented offers |
| The message or call script | Writer agent with retrieval over the company's own manuals | Personalization inside the company's rules |
| Whether the draft respects policy | Fixed rules plus an LLM check of tone | A second layer before a person sees it |
| Whether it is sent | The account owner, in the CRM | Agents read without approval, and nothing is sent without it |

```python
def weekly_queue(accounts, capacity):
    """Deterministic selection that runs before any agent call."""
    eligible = [a for a in accounts if not a.open_critical_ticket and a.days_since_contact >= 14]
    ranked = sorted(eligible, key=lambda a: a.churn_risk * a.future_value, reverse=True)
    return ranked[:capacity]
```

## 4. Agent layer in production

**Triggers.** A weekly run follows the scoring job. An event also re-evaluates a single high-risk account when it opens a ticket or answers an email.

**State.** The orchestrator stores each action as proposed, approved, sent, or resolved.

**Human gate.** Each proposal is a CRM task with the reason, the playbook, and the draft. A low-risk playbook becomes automatic only after measurement shows it works and owners rarely edit it.

**Playbook catalog.** A versioned configuration file that the company writes and approves. Changing policy does not mean editing prompts.

## 5. Measurement and monitoring

Each segment keeps a control group that receives no action. Churn and retained value are compared by playbook every month, and a playbook that does not move them leaves the catalog. Feature drift and probability calibration are checked monthly. With enough history the next step is an uplift model, which estimates who changes behavior because of the action.

## 6. Operations and security

- Every run logs inputs, tools called, output, tokens, cost, and duration.
- An evaluation set runs on every change to code, prompt, or model, and a drop blocks the deploy.
- Models are pinned by exact name.
- Spending is capped on the API key, with alerts for cost spikes and missed jobs.
- Secrets live in the cloud secret manager, and each tool has the minimum permission it needs.
- Ticket and email content is treated as data, never as instructions.

## 7. Operating cost

For about 1,200 accounts a month across four agents, model calls come to roughly USD 35 to 55 at December 2026 list prices. Classifying support conversations in batch costs half the real-time price, and a labeled sample decides whether the smaller model is accurate enough. The larger risk is an out-of-policy offer or a message to an account with an open complaint, which is why the weight goes to the decision layer, the catalog, the verifier, and the approval step.

## 8. Scoping decisions

- A shared account ID across sources comes first. Without it there is no model.
- If playbooks are informal, writing the catalog is the first deliverable.
- With little churn history in a segment, a rule-based health score comes before a model.

---

Martín Terzano · [Hellium](https://www.helliumlab.com)
