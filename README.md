# ClaimFlow

**Agentic insurance-claim processing: document understanding, policy checks, fraud signals and human-in-the-loop review, built on LangGraph.**

[![CI](https://github.com/krishnakm143/claimflow-docai/actions/workflows/ci.yml/badge.svg)](https://github.com/krishnakm143/claimflow-docai/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-1c3c3c)](https://github.com/langchain-ai/langgraph)

ClaimFlow takes a claim packet of messy, OCR'd documents (claim form, repair estimate or medical bill, police report, policy schedule). It works out what each document is, pulls typed fields out of each one with a confidence score per field, and checks that the documents agree with each other. It then scores fraud risk and either pays the claim, asks the claimant for missing information, or pauses the workflow for an adjuster. When the adjuster decides, the workflow picks up again from its checkpoint, and every step goes into an audit trail.

> **LLM providers:** set `GROQ_API_KEY` (free tier, `openai/gpt-oss-120b`, used first) or `ANTHROPIC_API_KEY` (Claude). `LLM_PROVIDER` picks one, `LLM_OFFLINE=1` forces offline. The Claude instructions below apply to either key.

## Why this matters

Most P&C and health claims are low-value and look much alike. Even so, adjusters still spend most of their time re-keying documents and checking them against each other by hand. The useful automation is **not** "let an LLM decide claims". It is a set of controlled steps:

- **Straight-through processing** for clean claims, with payout math you can explain.
- **Exception routing**, with a short stated reason, for anything inconsistent, excluded or suspicious.
- **A human in the loop** whose decision resumes the exact paused workflow, not a re-run.
- **An audit trail** that a regulator or an SIU (special investigations unit) analyst can replay.

ClaimFlow shows that design end to end, and it runs fully offline, so reviewers can clone it and see real numbers in under a minute.

## Features

| Stage | What it does | How |
|---|---|---|
| **Classify** | Routes each document to one of 5 types (file names are neutral and the order is shuffled) | scikit-learn TF-IDF on character n-grams (robust to `Inv0ice`-style OCR errors) + logistic-loss linear model |
| **Extract** | Fills Pydantic schemas with **per-field confidence** | Claude structured output (`claude-opus-5-5`, strict JSON schema), with a fallback to regex/layout heuristics: fuzzy label matching on OCR-canonical text, digit look-alike repair (`$1,2O5.0O` becomes `1205.00`), and layout cues such as "largest amount = total" |
| **Validate** | Cross-document consistency and coverage | policy-number match, fuzzy claimant-vs-insured name match (`SMITH, JOHN` = `John A. Smith`), loss date inside the policy period, line of business, claimed vs documented amounts, invoice arithmetic, date order, exclusions (LLM with keyword fallback) |
| **Assess** | Fraud signals + proposed payout | duplicate invoices by content hash (survives a new invoice number or date), log-amount z-score against peer claims, claims filed soon after policy start, IsolationForest anomaly score trained on closed claims, all combined with noisy-OR |
| **Decide** | `auto_approve` / `request_info` / `escalate` | Deterministic routing policy: hard failures, high-severity signals or a payout above the auto-approval authority escalate; missing or low-confidence fields request information |
| **Human review** | Pauses until an adjuster decides | LangGraph `interrupt()` + checkpointer; `Command(resume=...)` continues the same thread; supports approve / deny / request info / payout override |
| **Settle** | Final payout + paid-invoice registry | deductible, then coinsurance, then coverage limit; an approved invoice's fingerprint is registered so a later resubmission is caught |
| **Audit** | Append-only event log | each node appends `{ts, node, action, detail, duration_ms}` through a LangGraph reducer, so the log survives interrupts |

## Architecture

```mermaid
flowchart LR
    P[Claim packet<br/>noisy .txt docs] --> C[classify<br/>TF-IDF char n-grams + linear model]
    C --> E[extract<br/>Claude structured output<br/>fallback: regex + layout heuristics]
    E --> V[validate<br/>cross-document rules<br/>exclusions via LLM/keywords]
    V --> A[assess<br/>fraud signals + IsolationForest<br/>proposed payout]
    A --> D{decide}
    D -- auto_approve --> S[settle<br/>payout + invoice registry]
    D -- request_info --> F[finalize]
    D -- escalate --> H[[human_review<br/>interrupt]]
    H -- approve --> S
    H -- deny / request_info --> F
    S --> F
    F --> END((END))

    subgraph State["Checkpointed state (InMemorySaver, swappable for Postgres/SQLite)"]
      AU[(append-only audit trail)]
    end
    H -. POST /claims/id/review<br/>Command resume .-> H
```

## Quickstart

### Offline (no API key, deterministic)

```bash
git clone https://github.com/krishnakm143/claimflow-docai.git && cd claimflow-docai
pip install -e ".[dev]"

claimflow process data/claims/CLM-001                  # one packet, human-readable trace
claimflow process data/claims/CLM-017 --review deny    # escalated -> resume with a human decision
claimflow batch data/claims                            # all 40 packets
python -m claimflow.evaluate                           # metrics on gold labels
python -m pytest -q                                    # 25 tests, all offline
make run                                               # API on :8000 (docs at /docs)
```

### With Claude

```bash
cp .env.example .env    # set ANTHROPIC_API_KEY
export ANTHROPIC_API_KEY=...
claimflow process data/claims/CLM-001   # extraction, exclusion reasoning and adjuster briefs now use Claude
```

When a key is present, `LLMClient` calls `claude-opus-5-5` with a strict JSON schema built from the Pydantic model. If a call fails (network, refusal, schema drift), that call falls back to the heuristic path and is counted in `llm.stats.fallbacks`.

### Docker

```bash
docker compose up --build     # python:3.11-slim, non-root user, healthcheck on /health
```

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | liveness + LLM mode |
| `POST` | `/claims` | submit a packet `{claim_id?, documents: [{filename, text}]}` and run the graph |
| `GET` | `/claims/{id}` | full record: classification, extractions with confidence, checks, signals, payout, audit trail |
| `POST` | `/claims/{id}/review` | human decision `{decision: approve\|deny\|request_info, reviewer, notes, payout_override?}` that resumes the paused graph |
| `GET` | `/queue` | claims waiting for review, highest risk first |

```bash
# submit a packet (build the JSON from a packet directory)
python -c "import json; from claimflow.service import load_packet; \
print(json.dumps({'claim_id': 'CLM-017', 'documents': load_packet('data/claims/CLM-017')}))" > packet.json
curl -s -X POST localhost:8000/claims -H 'content-type: application/json' -d @packet.json

curl -s localhost:8000/queue
curl -s -X POST localhost:8000/claims/CLM-017/review -H 'content-type: application/json' \
     -d '{"decision": "deny", "reviewer": "siu-analyst", "notes": "amount 6x peer median"}'
curl -s localhost:8000/claims/CLM-017 | jq '.status, [.audit[].action]'
```

Real responses captured from the running server:

```text
POST /claims  -> {"claim_id": "CLM-017", "status": "pending_review", "route": "escalate", "risk_score": 0.91,
                  "route_reasons": ["fraud signal: inflated_amount (amount 11,485 is 3.1 sd above health peers (log scale))"]}
GET  /queue   -> {"count": 1, "items": [{"claim_id": "CLM-017", "risk_score": 0.91, "proposed_payout": 8988.18, ...}]}
POST /review  -> status "denied"; audit: classify, extract, validate, assess, decide:routed_escalate,
                 human_review:human_deny, finalize:closed_denied
```

## Sample output

```text
$ claimflow process data/claims/CLM-017
Claim CLM-017  status=pending_review  route=escalate  risk=0.91  handled in 49 ms
Documents:
  doc_01.txt   -> policy_schedule  (0.98)
  doc_02.txt   -> medical_bill     (0.98)
  doc_03.txt   -> claim_form       (0.98)
Checks:
  [PASS] required_documents           all present
  [PASS] required_fields              all readable
  [PASS] policy_number_match          claim form HL-2026-51745 vs schedule HL-2026-51745
  [PASS] claimant_is_insured          'Yara Kowalski' vs insured 'KOWALSKI, YARA' similarity=1.00
  [PASS] loss_within_policy_period    loss 2026-06-20 vs period 2026-01-11..2027-01-10
  [PASS] amounts_reconcile            claimed 11,485.22 vs documented 11,485.22 (diff 0.00)
  [PASS] exclusions                   no exclusion keywords found in loss description
Fraud signals:
  [HIGH  ] inflated_amount    amount 11,485 is 3.1 sd above health peers (log scale)
  [MEDIUM] ml_anomaly         IsolationForest score 0.666 > p98 of history (0.611)
Decision reasons:
  - fraud signal: inflated_amount (amount 11,485 is 3.1 sd above health peers (log scale))
Proposed payout: 8,988.18  (11,485.22 documented - 250.00 deductible = 11,235.22; x 80% insurer share = 8,988.18)
Adjuster brief: Health claim CLM-017 for 11,485.22 documented; fraud risk 0.91; 1 escalation reason(s).  -> recommended: request_info
Audit trail: classify -> extract -> validate -> assess -> decide
```

## Evaluation

`python -m claimflow.evaluate --json reports/metrics.json` runs every packet through the full LangGraph workflow and scores it against gold labels. These are the numbers measured from the shipped code in offline (heuristic) mode:

| Metric | Shipped packets (40, default noise) | Stress set (40, new seed, 2.5x OCR noise) |
|---|---|---|
| Document classification accuracy | **100.0%** (134 docs) | 100.0% |
| Extraction field-level accuracy | **98.9%** (841 fields) | 95.8% (840 fields) |
| &nbsp;&nbsp;claim form / invoice / medical bill / police / policy | 97.0 / 100 / 96.9 / 98.3 / 100% | 95.5 / 95.5 / 95.0 / 89.1 / 97.5% |
| Decision accuracy vs gold route | **100.0%** | 92.5% |
| Straight-through-processing rate | **52.5%** (gold 52.5%) | 47.5% (gold 52.5%) |
| Payout exact to the cent (auto-approved) | 100.0% | 100.0% |
| Fraud-scenario recall (duplicate / inflated / early) | 100.0% | 100.0% |
| Avg / p95 system handling time per claim | **41 ms / 51 ms** | 40 ms / 54 ms |
| Modelled average handling time | **7.0 min** vs 35 min fully manual | 7.0 min |

Classifier 5-fold CV accuracy on its own training corpus: 100.0%. The whole evaluation (both sets) takes about 5 s on a laptop CPU.

**How to read these numbers honestly**

- The data is synthetic and was written by the same author as the extractor, so the default-noise numbers are an upper bound. The **stress set** is the more informative column: it uses a different seed, heavier character noise, and lost key/value separators. Its errors come from the right place. Two clean claims and one amount-mismatch claim fell to `request_info` because the claimed amount became unreadable. **No claim was wrongly auto-approved.** Under noise the system fails safe.
- The remaining extraction errors are mostly OCR corruptions inside names (`Marchetti` scanned as `Marchctti`) that cannot be fixed without context. Name matching across documents is fuzzy, so these errors do not change decisions.
- *Modelled* AHT assumes 18 min for each escalation, 6 min for each info request and 35 min for a fully manual claim (these settings are in `config.MANUAL_MINUTES`). STP claims count only their measured system time. Treat it as a planning estimate, not a measurement.
- Packets cover 12 scenarios: clean, coverage-capped, missing document, illegible field, name mismatch, loss outside the policy period, amount mismatch, duplicate invoice, inflated amount, early claim, excluded peril, above authority. Per-scenario accuracy is printed and saved in `reports/metrics.json`.

## Design decisions and trade-offs

- **The LLM extracts and explains, but does not decide.** Routing is a short deterministic function (`workflow.route_claim`) driven by thresholds in `config.py`. That makes decisions reproducible, testable and defensible to auditors. Claude is used where language understanding pays off: messy extraction, exclusion reasoning and adjuster briefs.
- **Every LLM call has a real fallback.** The heuristic extractor is a working extractor, not a stub: it reaches 98.9% field accuracy by itself. CI runs entirely offline, and an outage of the model provider degrades quality but does not stop the pipeline.
- **Confidence is tracked per field, not per document.** A smudged policy number should trigger "request info" even when the other 20 fields on the page are perfect. Confidence drops when a value needed OCR repair or came from a layout fallback.
- **The interrupt is in the graph, not in the API.** Escalated claims sit in a LangGraph checkpoint, and review resumes the same thread with `Command(resume=...)`. The audit list uses an `operator.add` reducer, so the history from before the interrupt is never lost. State is kept JSON-serialisable so `InMemorySaver` can be swapped for a Postgres or SQLite saver without code changes.
- **Duplicate detection hashes invoice content, not the document.** The fingerprint is vendor + sorted line amounts + total, so a resubmitted invoice with a new number and date still matches. Exact text hashes catch verbatim copies. Only *settled* claims are added to the registry, so a claim that was denied cannot block a legitimate one later.
- **Peer z-scores are computed on log amounts.** Claim severity is roughly lognormal, so a z-score on the raw amount would flag every large but legitimate property claim.
- **Character n-gram TF-IDF instead of an LLM for classification.** It is fast, needs no tokens, is robust to OCR noise and gives a probability that can be used to flag low-confidence routing.
- **Known limitations:** inputs are plain-text OCR output (no PDF/image OCR stage). Claims and checkpoints are kept in memory per process. Thresholds were set by hand rather than learned from labelled outcomes.

## Project structure

```text
claimflow-docai/
├── src/claimflow/
│   ├── api.py           # FastAPI: /claims, /claims/{id}, /claims/{id}/review, /queue, /health
│   ├── cli.py           # `claimflow process|batch|generate|evaluate|serve`
│   ├── workflow.py      # LangGraph StateGraph, routing policy, interrupt/resume, audit trail
│   ├── service.py       # thread-per-claim orchestration over the compiled graph + checkpointer
│   ├── classifier.py    # TF-IDF char n-gram document router
│   ├── extraction.py    # LLM structured extraction + regex/layout heuristic fallback
│   ├── validation.py    # cross-document checks, fuzzy names, exclusions
│   ├── fraud.py         # duplicate hashing, z-scores, early-claim rule, IsolationForest
│   ├── payout.py        # deductible, coinsurance, coverage limit
│   ├── schemas.py       # Pydantic contracts (strict extraction schemas with per-field confidence)
│   ├── config.py        # business thresholds and authority limits
│   ├── generator.py     # deterministic synthetic packets with OCR noise + gold labels
│   ├── evaluate.py      # metrics vs gold (standard + stress set)
│   └── llm.py           # Claude client with deterministic offline fallback
├── data/
│   ├── claims/CLM-001 … CLM-040/   # doc_XX.txt (shuffled, neutral names) + gold.json
│   └── reference/                   # paid_invoices.json, claims_history.csv (peer distribution)
├── reports/metrics.json
├── tests/               # 25 tests: extraction, rules, workflow interrupt/resume, API
├── Dockerfile · docker-compose.yml · Makefile · .github/workflows/ci.yml
└── pyproject.toml
```

## Roadmap

- [ ] OCR/layout front end (PDF and image input through Tesseract or a vision model) that keeps word bounding boxes for layout features
- [ ] Postgres checkpointer + claim store, so escalations survive restarts and can be shared across API replicas
- [ ] Learn routing thresholds and fraud weights from adjuster outcomes (feedback loop from `/review`)
- [ ] Calibrate classifier and extraction confidences on a labelled holdout (reliability curves)
- [ ] SIU network signals (shared vendors, addresses or bank accounts across claimants) using a graph store
- [ ] Reviewer UI on top of `/queue`, with a side-by-side view of document and extracted fields

## License

MIT, see [LICENSE](LICENSE). All people, carriers, vendors and policy numbers in `data/` are fictional.
