# ExpenseGuard AI

ExpenseGuard answers questions about a fictional company's expense rules, looks up synthetic claims and records simulated reimbursements after a human decision. It makes no payments.

**Verified on 2026-12-23.** EXP-01 through EXP-12 and the EXP-29 runtime are integrated. [PR #32](https://github.com/2494-Gen-AI-CN/p2-Team-4/pull/32) merged the live routing and reviewer corrections into `cd6aee5`. All [12 live acceptance cases](scenarios.md) passed on the corrected implementation. The [retrieval experiment](evaluation.md) supports keeping k=3. Both depths retrieved all 11 expected policies, but only 8 of 12 answers met the grounding rules.

## Start here

Use Python 3.12 from the repository root. The commands below use Git Bash on Windows. On Linux or macOS, run `python3.12 -m venv .venv` and `source .venv/bin/activate` instead of the first two lines.

```bash
py -3.12 -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements-dev.txt
EXPENSEGUARD_MODE=mock python -m streamlit run app.py
```

Mock mode uses local examples. Stop with Ctrl+C. For real mode, follow the [integration guide](docs/integration.md) to configure an authorized AWS profile, disable tracing, ingest the policies once and run preflight. Real requests incur Bedrock usage. After setup, use the following launch command.

```bash
EXPENSEGUARD_MODE=real python -m streamlit run app.py
```

Use only the [fictional data](README_DATA.md). Try `Meal expense limit?`, `Show EXP001`, then `What about its receipt?`. In a clean test checkout, try `Submit EXP001` and inspect the proposal before approving or rejecting it. See the [verified approval trace](sample_run.md) and [Streamlit guide](docs/ui.md).

## How a request runs

```mermaid
flowchart TD
  U[Streamlit session] --> I[Mask input and classify intent]
  I -->|policy| R[Retrieve policy evidence]
  I -->|claim lookup| L[Read synthetic claim]
  L --> A[Audit and return]
  I -->|reimbursement| F[Read facts and required policies]
  F --> R
  I -->|unrelated or uncertain| X[Reject or escalate]
  X --> A
  R --> W[Draft with Nova Lite]
  W -->|supported| V[Python rules and independent review]
  W -->|unsupported policy| D[Fixed refusal]
  D --> A
  V -->|one correction| W
  V -->|answer or terminal decision| A
  V -->|eligible request| P[Audit pending proposal and pause]
  P -->|reject| A
  P -->|approve matching action| C[Recheck snapshot and simulate submission]
  C --> A
  T[Titan V2 embeddings] --> B[(Local Chroma)]
  B --> R
```

- **Retrieval.** Titan Text Embeddings V2 (`amazon.titan-embed-text-v2:0`) indexed 24 policies into 24 local 1,024-dimensional vectors. Re-ingestion reused all 24. The application requests three results per search. A recognized category can trigger both a filtered and an unfiltered search. Reimbursements also fetch missing mandatory policy IDs directly.
- **Generation and review.** Amazon Nova Lite (`amazon.nova-lite-v1:0`) provides classification, structured drafting and independent review. Python validates route, identifiers, citations and claim facts. A supported draft gets at most one correction. An unsupported policy question returns exactly `I do not know` without sources.
- **Approval.** A Streamlit session owns one checkpointed LangGraph runtime. Rejection and escalation produce no submission. Approval requires a matching thread and action plus unchanged claim facts. The writer checks the original snapshot again and prevents duplicate claims. A lost response can be checked using the session receipt.
- **Privacy.** Contact details are masked before model calls, chat history and audit storage. Each request has one audit row. Resume updates its pending row. Keep credentials out of chat. Keep logs, stores, credentials and local environments out of Git.
- **Boundaries.** Checkpoints and receipts are in memory. The ledger and audit live in separate local files. Use a single writer process. After an uncertain failure, reconcile the records before considering another action.

### Eligibility

Meals are capped at CAD 40 per meal and one-night hotel stays at CAD 200. Both limits are inclusive. Claims require a receipt and an age of at most 30 days. Alcohol is rejected. Missing receipts, overdue claims and excess amounts escalate. A model response cannot authorize a submission.

## Team and evidence

| Contributors | Scope | Where to verify |
|---|---|---|
| Badr | EXP-01–04, corpus, retrieval, grounded worker and evaluation | [Policies](docs/policies.md), [ingestion](docs/exp-02.md), [worker](docs/exp-03.md), [experiment](evaluation.md) |
| Achint | EXP-05–08, classification, routing, review and approval | [Triage](docs/exp-05.md), [workflow](docs/exp-06.md), [review](docs/exp-07.md), [approval](docs/exp-08.md) |
| Pranav | EXP-09–12, tools, interface, audit and acceptance | [Tools](docs/exp09.md), [UI](docs/ui.md), [audit](docs/exp11.md), [scenarios](docs/exp12.md) |
| Team | EXP-29 and PR #32, integrated runtime and live corrections | [Integration and test commands](docs/integration.md) |

## Shared interface contract

The real UI calls `RealWorkflow` with a session-owned runtime. Programmatic callers can use `runtime = build_runtime()` from `src.runtime`, followed by `runtime.run(message, thread_id)` and `runtime.resume(decision, thread_id, action_id)`. Keep the same runtime across turns. Only the graph passes the verified `approved_claim` snapshot to `submit_claim`.

The public response contains `request_id`, `route`, `outcome`, `answer`, `sources`, `trace`, `action_id` and `proposal`. Only a pending request exposes an action ID and proposal. Invalid or uncertain classification can return a null route with an escalated outcome.

The four routes are `policy_question`, `claim_lookup`, `reimbursement_request` and `out_of_scope`. The outcomes are `answered`, `completed`, `rejected`, `escalated` and `awaiting_approval`.

| Boundary | Functions |
|---|---|
| [Retrieval](src/retrieval.py) and [drafting](src/rag.py) | `retrieve_documents`, `get_policy_documents`, `generate_answer` |
| [Business tools](src/tools.py) and [audit](src/audit.py) | `lookup_claim`, `submit_claim`, `write_log` |
| [Workflow](src/graph.py) and [factory](src/runtime.py) | `run_workflow`, `resume_workflow`, `build_adapters`, `build_runtime` |

## Verification scope

After both live corrections and before the PR #32 commit, the maintainer reran the full offline suite. **1,200 tests passed** (1,192 by default plus eight explicit EXP-12 tests), with 106 additional subtests, three intentional live skips and zero failures. Ruff passed and all 36 Python files were formatted.

The three gated provider checks passed separately in `us-east-1`. All 12 live acceptance cases passed on the corrected source. See [test chronology](docs/integration.md#2-reproduce-the-offline-checks), [scenario history](scenarios.md) and [evaluation results](evaluation.md). The grounded answer score was **8/12 (66.7%)** at both depths.
