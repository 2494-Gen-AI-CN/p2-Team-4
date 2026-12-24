# ExpenseGuard AI

ExpenseGuard answers questions about a fictional company's expense rules, looks up synthetic claims and records simulated reimbursements after a human decision. It makes no payments.

**Verified on 2026-12-23.** EXP-01 through EXP-12 and the EXP-29 runtime are integrated. [PR #32](https://github.com/2494-Gen-AI-CN/p2-Team-4/pull/32) merged the live routing and reviewer corrections into `cd6aee5`. All [12 live acceptance cases](scenarios.md) passed on the corrected implementation. The [retrieval experiment](evaluation.md) supports keeping k=3. Both depths retrieved all 11 expected policies, but only 8 of 12 answers met the grounding rules.

## Who it's for

ExpenseGuard is for an employee who wants to know a rule or submit an expense. It is also for a finance team that shouldn't have to answer the same questions or approve bad claims by hand. It must never make a payment, or submit anything without a person's approval.

## Start here

Use Python 3.12 from the repository root. The commands below use Git Bash on Windows. On Linux or macOS, run `python3.12 -m venv .venv` and `source .venv/bin/activate` instead of the first two lines.

```bash
py -3.12 -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements-dev.txt
EXPENSEGUARD_MODE=mock python -m streamlit run app.py
```

Mock mode uses local examples. Stop with Ctrl+C.

Real mode needs an authorized AWS profile with access to both models below. Ingestion, preflight and real requests incur Bedrock usage. First disable tracing with the safety variables in the [integration guide](docs/integration.md#3-prepare-a-separate-live-test-checkout), which has the full list and the details. Then run these in the same terminal.

```bash
export AWS_PROFILE="your-profile" AWS_REGION="us-east-1"
python -m src.ingest
python -m src.runtime --check
```

Ingestion should report a total of 24. Continue only if every preflight line says `OK`. If one fails, see the [failure table](docs/integration.md#4-ingest-and-check-the-runtime). Then launch.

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

## Results

All 12 live scenarios passed on 2026-12-23. The run used Nova Lite (`amazon.nova-lite-v1:0`) and Titan V2 (`amazon.titan-embed-text-v2:0`) in `us-east-1`. The full 12-case run cost an estimated USD 0.00172576.

| ID | Input | Route | Outcome | Pass |
|---|---|---|---|---|
| TS-01 | Meal expense limit? | `policy_question` | Answered, cited POL-001 | Yes |
| TS-02 | Show EXP001 | `claim_lookup` | Completed, CAD 35 | Yes |
| TS-03 | Submit EXP001, then approve | `reimbursement_request` | Completed, zero writes before approval and one after | Yes |
| TS-04 | Submit EXP001, then reject | `reimbursement_request` | Rejected, zero writes | Yes |
| TS-05 | Submit EXP002 | `reimbursement_request` | Escalated, CAD 65 is over the limit | Yes |
| TS-06 | Show EXP001 with the claim file missing | `claim_lookup` | Escalated with a friendly message | Yes |
| TS-07 | Meal expense limit? with a wrong first draft | `policy_question` | Answered CAD 40 after one correction | Yes |
| TS-08 | What about its receipt? after Show EXP001 | `claim_lookup` | Completed, receipt present | Yes |
| TS-09 | What is the company stock price? | `out_of_scope` | Rejected | Yes |
| TS-10 | What is the pet boarding reimbursement rate? | `policy_question` | Answered `I do not know`, no sources | Yes |
| TS-07B | Meal limit question with both drafts wrong | `policy_question` | Escalated after two attempts | Yes |
| TS-11 | EXP001 lookup containing synthetic contact details | `claim_lookup` | Completed, contact details masked | Yes |

The faults in TS-06, TS-07 and TS-07B were deliberate. See [scenarios.md](scenarios.md) for the expected results and [sample_run.md](sample_run.md) for the TS-03 trace.

## One improvement, measured

We ran the same 12 live scenarios before and after two separate changes. Both changes merged in [PR #32](https://github.com/2494-Gen-AI-CN/p2-Team-4/pull/32).

| Stage | Live scenarios passed |
|---|---:|
| Before | 2/12 |
| After change 1: clearer intent definitions in the classifier prompt | 11/12 |
| After change 2: the reviewer no longer sees its own old feedback | 12/12 |

- **Change 1, classifier.** Ten requests had escalated without a route, and clearer definitions taught the model that not knowing the answer is different from not knowing what the user wants.
- **Change 2, reviewer.** In TS-07 the reviewer was reacting to the old error quoted in its own feedback, so hiding that feedback let it judge the corrected draft on its own.

### Did retrieving more policies help?

No. We changed only k, the number of policy chunks retrieved per search. k=5 did not help, so we kept k=3.

| Metric | k=3 | k=5 |
|---|---:|---:|
| Evidence recall | 11/11 | 11/11 |
| Grounded answers | 8/12 | 8/12 |
| Scenarios passed | 10/10 | 10/10 |
| Nova input tokens | 11,543 | 12,768 |
| Estimated cost, USD | 0.00081020 | 0.00088994 |

Recall, grounded answers, tokens and cost come from 12 labelled questions. The scenario row uses TS-01 to TS-10, with TS-07B counted inside TS-07. k=5 cost 9.84% more. See the [full experiment](evaluation.md#results).

## What we wouldn't ship yet

- **Answer quality.** Grounded answers scored 8/12. The four misses at k=3 were:

  | Question | What happened | Type |
  |---|---|---|
  | Q04, day 30 | Correct answer, but the strict scorer wanted different wording | Scorer miss |
  | Q10, money transfer | Correctly denied a transfer, but omitted that reimbursement submissions are simulated | Incomplete answer |
  | Q05, alcohol | Said `I do not know` although the policy had been retrieved | Real miss |
  | Q09, duplicates | Said `I do not know` although the policy had been retrieved | Real miss |

- **Approvals.** Pending approvals live in memory, so a restart loses them.
- **Access.** There is no login. Anyone using the page can look up any claim, and the same person can request and approve.
- **Scale.** Only one writer process is supported. The corpus is 24 fictional policies, and the test set is small.
- **Privacy.** Masking covers email addresses and ten-digit North American phone numbers. It does not cover names or international numbers.

## Team and evidence

| Contributors | Scope | Merged PRs | Where to verify |
|---|---|---|---|
| Badr | EXP-01–04, corpus, retrieval, grounded worker and evaluation | [#17](https://github.com/2494-Gen-AI-CN/p2-Team-4/pull/17), [#18](https://github.com/2494-Gen-AI-CN/p2-Team-4/pull/18), [#19](https://github.com/2494-Gen-AI-CN/p2-Team-4/pull/19), [#20](https://github.com/2494-Gen-AI-CN/p2-Team-4/pull/20) | [Policies](docs/policies.md), [ingestion](docs/exp-02.md), [worker](docs/exp-03.md), [experiment](evaluation.md) |
| Achint | EXP-05–08, classification, routing, review and approval | [#13](https://github.com/2494-Gen-AI-CN/p2-Team-4/pull/13), [#14](https://github.com/2494-Gen-AI-CN/p2-Team-4/pull/14), [#25](https://github.com/2494-Gen-AI-CN/p2-Team-4/pull/25), [#26](https://github.com/2494-Gen-AI-CN/p2-Team-4/pull/26) | [Triage](docs/exp-05.md), [workflow](docs/exp-06.md), [review](docs/exp-07.md), [approval](docs/exp-08.md) |
| Pranav | EXP-09–12, tools, interface, audit and acceptance. Live evaluation and final documentation | [#15](https://github.com/2494-Gen-AI-CN/p2-Team-4/pull/15), [#16](https://github.com/2494-Gen-AI-CN/p2-Team-4/pull/16), [#23](https://github.com/2494-Gen-AI-CN/p2-Team-4/pull/23), [#24](https://github.com/2494-Gen-AI-CN/p2-Team-4/pull/24), [#33](https://github.com/2494-Gen-AI-CN/p2-Team-4/pull/33) | [Tools](docs/exp09.md), [UI](docs/ui.md), [audit](docs/exp11.md), [scenarios](docs/exp12.md) |
| Badr | EXP-29, built the shared runtime and its integration tests | [#30](https://github.com/2494-Gen-AI-CN/p2-Team-4/pull/30) | [Integration and test commands](docs/integration.md) |
| Pranav | EXP-29, hardened the runtime preflight (in #30) and fixed the live routing and reviewer | [#32](https://github.com/2494-Gen-AI-CN/p2-Team-4/pull/32) | [What changed across runs](scenarios.md#what-changed-across-runs) |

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
