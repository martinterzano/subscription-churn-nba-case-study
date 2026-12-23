# Churn, Customer Value and Next Best Action for a B2B SaaS

> A system that predicts churn risk and future value for every account, then has a team of LLM agents propose one retention action per account for a person to approve.

**Sector:** B2B software sold by subscription · **Stack:** Python, BigQuery, LightGBM, Cloud Run Jobs, Claude API, CRM integration · **Status:** the decision and agent core runs in this repository on synthetic data, and the rest is the production design

Related project work: [lapse prediction](https://github.com/martinterzano/lapse-prediction-case-study), [predictive LTV](https://github.com/martinterzano/pltv-case-study), and [donor churn](https://github.com/martinterzano/churn-donors-case-study).

## Contents

1. [Problem](#1-problem)
2. [What is built and what production adds](#2-what-is-built-and-what-production-adds)
3. [Run it](#3-run-it)
4. [Batch pipeline in production](#4-batch-pipeline-in-production)
5. [What code decides and what agents decide](#5-what-code-decides-and-what-agents-decide)
6. [Agent layer in production](#6-agent-layer-in-production)
7. [Measurement and monitoring in production](#7-measurement-and-monitoring-in-production)
8. [Operations and security in production](#8-operations-and-security-in-production)
9. [Operating cost](#9-operating-cost)
10. [Scoping decisions](#10-scoping-decisions)

## 1. Problem

A subscription business keeps billing, product usage, support conversations, and CRM records in separate tools. The customer team needs to know which accounts are leaving, why, and what to do about each one with limited capacity.

## 2. What is built and what production adds

| Piece | Built in this repository | Production design |
|---|---|---|
| Data | Synthetic account-month panel | Daily ingestion of four sources into BigQuery |
| Churn model | LightGBM with an out-of-time test against a simple usage rule | Monthly training and weekly scoring on a schedule |
| Future value | Margin over 12 months if the account stays | A trained model |
| Decision layer | Ranking, exclusions, capacity, stable control group | Same code, plus limits agreed with the company |
| Playbook catalog | Versioned TOML file | Same format, written and approved by the company |
| Agents | Four Claude calls with structured output, and an offline stand-in for tests | Adds retrieval over the company's manuals |
| Verifier | Fixed policy rules and a tone check | Same |
| Approval | State machine that blocks sending without an approver | CRM task for the account owner |
| Measurement | Treated and control comparison with a 95% interval | Monthly report by playbook |
| Operations | Tests on every push | Logging, alerts, spending caps, evaluation gate |

## 3. Run it

```bash
pip install -r requirements.txt
python -m pytest -q
python -m nba.run
```

Once the dependencies are installed, this runs offline. To use Claude, set `ANTHROPIC_API_KEY` or sign in with `ant auth login` ([CLI guide](https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart)), then run `python -m nba.run --agents claude --capacity 5`. Proposals are written to a file and nothing is sent. All accounts, messages, and metrics are synthetic, so the results say nothing about a real business.

## 4. Batch pipeline in production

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

## 5. What code decides and what agents decide

| Decision | Taken by | Reason |
|---|---|---|
| Who is contacted this week, in what order | Code: risk times value ranking, team capacity, contact caps, exclusions such as an open critical ticket | Resource allocation has to be auditable and repeatable |
| Which playbooks are eligible | Code, from a versioned catalog with segment, channel, cost, and frequency limits | No agent can offer something outside policy |
| Why the account is at risk, and the right tone | Context agent reading recent tickets and emails, with structured output | Reading free text is what the model does well |
| Which eligible playbook fits | Selector agent choosing from the closed list, with its reason | A closed list prevents invented offers |
| The message or call script | Writer agent with retrieval over the company's own manuals | Personalization inside the company's rules |
| Whether the draft respects policy | Fixed rules plus an LLM check of tone | A second layer before a person sees it |
| Whether it is sent | The account owner, in the CRM | Agents read without approval, and nothing is sent without it |

The ranking uses the margin an account would bring if it stays. That number leaves churn out, so multiplying it by the risk counts the loss once. The code is in [`nba/decision.py`](nba/decision.py) and the agents are in [`nba/agents.py`](nba/agents.py).

## 6. Agent layer in production

**Triggers.** A weekly run follows the scoring job. An event also re-evaluates a single high-risk account when it opens a ticket or answers an email.

**State.** The orchestrator stores each action as proposed, approved, sent, or resolved.

**Human gate.** Each proposal is a CRM task with the reason, the playbook, and the draft. A low-risk playbook becomes automatic only after measurement shows it works and owners rarely edit it.

**Playbook catalog.** A versioned configuration file that the company writes and approves. Changing policy does not mean editing prompts.

## 7. Measurement and monitoring in production

Each segment keeps a control group that receives no action. Churn and retained value are compared by playbook every month, and a playbook that does not move them leaves the catalog. Feature drift and probability calibration are checked monthly. With enough history the next step is an uplift model, which estimates who changes behavior because of the action.

## 8. Operations and security in production

- Every run logs inputs, tools called, output, tokens, cost, and duration.
- An evaluation set runs on every change to code, prompt, or model, and a drop blocks the deploy.
- Models are pinned by exact name.
- Spending is capped on the API key, with alerts for cost spikes and missed jobs.
- Secrets live in the cloud secret manager, and each tool has the minimum permission it needs.
- Ticket and email content is treated as data, never as instructions.

## 9. Operating cost

For about 1,200 accounts a month across four agents, at about 15,000 input and 1,500 output tokens per account, model calls come to roughly USD 35 to 55 at December 2026 list prices. Classifying support conversations in batch costs half the real-time price, and a labeled sample decides whether the smaller model is accurate enough. The larger risk is an out-of-policy offer or a message to an account with an open complaint, which is why the weight goes to the decision layer, the catalog, the verifier, and the approval step.

## 10. Scoping decisions

- A shared account ID across sources comes first. Without it there is no model.
- If playbooks are informal, writing the catalog is the first deliverable.
- With little churn history in a segment, a rule-based health score comes before a model.

---

Martín Terzano · [Hellium](https://www.helliumlab.com)
