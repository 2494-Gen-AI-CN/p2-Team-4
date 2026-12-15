# ExpenseGuard AI

ExpenseGuard AI is a proposed fictional-company expense-policy assistant. It is
intended to answer policy questions from cited evidence, look up synthetic
claims, and prepare reimbursement requests for explicit human approval. Any
submission is simulated: the project must never make a payment.

> **Project status:** This repository currently contains the synthetic data
> pack and fixtures. The application tickets below are a plan, not completed
> features. No AWS calls, live model results, integration runs, or performance
> improvements are claimed here.

See [README_DATA.md](README_DATA.md) for the data inventory, ownership notes,
provenance, and fixture handling guidance. The implementation sequence and
shared contract below follow the supplied *ExpenseGuard AI Implementation
Tickets* guide; the proposed dates and model choices should be confirmed by
the team.

## What the finished demo should do

1. Accept a masked request in a small Streamlit chat interface.
2. Route policy questions, claim lookups, and reimbursement requests through a
   typed LangGraph workflow.
3. Use policy evidence and verified claim records; do not invent facts or
   citations.
4. Have a separate reviewer check the draft and enforce hard claim rules in
   Python.
5. Pause eligible reimbursement requests for a human decision.
6. Write a local simulated submission only after approval, then record a
   sanitized audit event.

## Planned architecture

```mermaid
flowchart TD
    U[User] --> UI[Streamlit chat]
    UI --> IN[Intake: mask PII, set request ID]
    IN --> TRI[Triage: validate route and claim ID]

    TRI -->|policy question| RET[Policy retrieval]
    RET --> RAG[Grounded answer worker]
    RAG --> REV[Independent reviewer]
    REV -->|retry once| RAG
    REV -->|pass| AUD[Sanitized audit]
    REV -->|invalid, unsupported, or repeated failure| ESC[Escalate / fixed refusal]
    ESC --> AUD

    TRI -->|claim lookup| LOOK[Read synthetic claim]
    LOOK --> ANSWER[Return verified claim facts]
    ANSWER --> AUD

    TRI -->|reimbursement request| LOOK
    LOOK --> REQUIRED[Fetch applicable mandatory policy IDs]
    REQUIRED --> RAG
    REV -->|eligible| PAUSE[Prepare proposal and interrupt for approval]
    PAUSE -->|reject| NO[Reject; no write]
    NO --> AUD
    PAUSE -->|approve| WRITE[Approved-only simulated writer]
    WRITE --> AUD

    TRI -->|out of scope| REFUSE[Fixed out-of-scope response]
    REFUSE --> AUD

    subgraph Knowledge base
      CORPUS[Fictional policy corpus] --> INGEST[Bedrock embeddings and ingestion]
      INGEST --> CHROMA[(Local Chroma store; ignored by Git)]
      CHROMA --> RET
    end
```

### RAG plan

- Validate the policy JSON and preserve stable policy IDs and categories.
- Split only long policies into overlapping chunks; retain each source ID and
  category on every chunk.
- Embed and index with Amazon Titan Text Embeddings V2 through the configured
  AWS profile. Persist the Chroma collection locally, not in Git.
- Retrieve with cosine/similarity search (default `k=3`) and an optional
  category filter. Provide exact-ID retrieval for mandatory policy evidence.
- Draft with Amazon Nova Lite using only retrieved policy documents and
  verified claim facts. Treat document text as evidence, not instructions.
- Validate citations in Python. Unsupported policy questions must return
  **“I do not know”** with no sources. The worker may recommend a simulated
  action, but it cannot approve or submit it.
- Evaluate `k=3` against `k=5` with otherwise identical inputs and settings.
  Record actual results only after running the experiment.

### LangGraph workflow plan

The graph should use typed per-request state, named nodes, conditional routing,
and a per-thread checkpointer. The intended path is:

`intake → triage → retrieve/lookup → draft → review → approval interrupt (when eligible) → action → audit`

Out-of-scope, invalid, missing-record, and unavailable-tool paths should end
with a readable refusal or escalation. A review retry is bounded to two drafts
total. Reimbursement eligibility is determined by code, not by model output:

- Meal maximum: CAD 40 inclusive.
- One-night hotel maximum: CAD 200 inclusive.
- Every claim needs a receipt and must be submitted within 30 days inclusive.
- Alcohol is rejected; missing receipts, late/invalid claims, and over-limit
  claims are escalated.
- Eligible requests still need explicit human approval.
- Rejection and escalation never write a submission.

The approval node should pause before side effects. Resume must match the
pending thread and action ID. Only the approved action node may call the local
simulated writer; it must be idempotent and must not connect to a payment
provider.

## Ticket plan

Implement and review each ticket on its feature branch, keeping the shared
interfaces stable. The data pack already supplies synthetic policies, claims,
and deterministic fixtures; that is not evidence that the application tickets
are done.

| Owner | Ticket | Planned work | Planned completion evidence |
|---|---|---|---|
| Badr — Knowledge & RAG | EXP-01 | Validate and document the fictional policy corpus | At least 20 unique records, all seven baseline policies, corpus tests, example questions with source IDs |
| Badr — Knowledge & RAG | EXP-02 | Bedrock ingestion and Chroma retrieval | Repeat ingestion without duplicate chunks; edit cleanup; retrieval/category/exact-ID tests |
| Badr — Knowledge & RAG | EXP-03 | Grounded answer worker and prompts | Structured output; citation validation; unsupported refusal; worker tests |
| Badr — Knowledge & RAG | EXP-04 | Retrieval experiment (`k=3` vs `k=5`) | Reproducible runner and measured before/after table; do not invent metrics |
| Achint — Agents & Workflow | EXP-05 | Typed state, PII masking, and validated triage | Route/claim-ID validation, follow-up context, reset-state and masking tests |
| Achint — Agents & Workflow | EXP-06 | LangGraph routing and controlled failures | Stubbed tests for all routes, actual node trace, stable public API, no approval bypass |
| Achint — Agents & Workflow | EXP-07 | Independent reviewer and bounded retry | Hard policy checks, invalid-citation checks, at most two drafts, no write on failure |
| Achint — Agents & Workflow | EXP-08 | Human approval, resume, and thread memory | Matching action/thread validation, approve once, reject zero writes, no cross-thread leakage |
| Pranav — Tools, UI & Tests | EXP-09 | Synthetic claim tools | Typed lookup, validated CSV, approval-required idempotent simulated writes |
| Pranav — Tools, UI & Tests | EXP-10 | Streamlit demo | Chat, sources, actual trace, approval controls, masked history, no duplicate rerun actions |
| Pranav — Tools, UI & Tests | EXP-11 | Sanitized audit log | One JSONL record per request; pending record updated on resume; masking and I/O tests |
| Pranav — Tools, UI & Tests | EXP-12 | Scenario suite and acceptance tests | TS-01–TS-10 expectations, actual test results, write counts, retry assertions, sanitized sample run |

### Suggested ownership and integration order

- **Badr — knowledge and RAG:** EXP-01 through EXP-04.
- **Achint — agents and workflow:** EXP-05 through EXP-08.
- **Pranav — tools, UI, and tests:** EXP-09 through EXP-12.
- **All members:** agree the contract first; integrate adapters gradually; run
  the complete scenario suite, review the results, and rehearse from a fresh
  clone.

The guide proposes independent development with mock adapters first, followed
by interface integration. Confirm ownership and dates with the team rather
than treating them as requirements.

## Team Kanban

Planning board based on the implementation guide. The application tickets are
not yet implemented; keep them in **Backlog** until work actually begins.
Move a ticket to **In progress** or **Done** only when the team updates its
status and verifies the corresponding work.

| Owner | Backlog | In progress | Done |
|---|---|---|---|
| **Badr — Person 1: Knowledge & RAG** | [ ] EXP-01 Policy knowledge base<br>[ ] EXP-02 Bedrock ingestion and Chroma retrieval<br>[ ] EXP-03 Grounded worker and answer chain<br>[ ] EXP-04 Retrieval improvement experiment | — | — |
| **Achint — Person 2: Agents & Workflow** | [ ] EXP-05 Typed state, masking, and triage<br>[ ] EXP-06 LangGraph workflow and routing<br>[ ] EXP-07 Reviewer and bounded retry<br>[ ] EXP-08 Human approval and thread memory | — | — |
| **Pranav — Person 3: Tools, UI & Tests** | [ ] EXP-09 Synthetic claims and business tools<br>[ ] EXP-10 Streamlit interface<br>[ ] EXP-11 Audit log and privacy checks<br>[ ] EXP-12 Scenario suite and acceptance tests | — | — |

Use the [ticket plan](#ticket-plan) for the detailed deliverables and
acceptance evidence for each ticket. Update this board as work progresses;
fixture files in the data pack alone do not mark an application ticket done.

## Shared interface contract

The planned Python interfaces are:

```text
retrieve_documents(query, k=3, category=None)
get_policy_documents(ids)
generate_answer(request, documents, facts, feedback)
lookup_claim(claim_id)
submit_claim(claim_id, action_id, approved=False)
write_log(state)
run_workflow(message, thread_id)
resume_workflow(decision, thread_id, action_id)
```

The public workflow result should contain `request_id`, `route`, `outcome`,
`answer`, `sources`, `trace`, `action_id`, and `proposal`. Routes are
`policy_question`, `claim_lookup`, `reimbursement_request`, and `out_of_scope`.
Outcomes are `answered`, `completed`, `rejected`, `escalated`, and
`awaiting_approval`. `sources` and `trace` are lists; `action_id` and `proposal`
are null unless approval is pending.

## Scenario acceptance plan

The final tests should cover the pre-registered scenarios in
[scenarios.md](scenarios.md):

- TS-01 policy answer cites POL-001; TS-02 lookup returns EXP001 facts.
- TS-03 approval writes one simulated row; TS-04 rejection writes none.
- TS-05 over-limit EXP002 escalates; TS-06 lookup failure escalates cleanly.
- TS-07 retries one faulty draft and escalates after a second failure.
- TS-08 a follow-up resolves the prior claim only in the same thread.
- TS-09 an unrelated stock-price question is refused.
- TS-10 unsupported pet-boarding policy returns “I do not know” without a
  citation.

Use fresh threads and temporary runtime paths for tests, except where a
scenario explicitly tests memory or approval resume. Keep mock test results
distinct from live Bedrock measurements.

## Safety, configuration, and repository hygiene

- Mask email addresses and North American phone numbers before model calls,
  stored chat history, and logs.
- Use `AWS_PROFILE` and `AWS_REGION`; never put credentials in code or Git.
  Confirm model access and region before any live Bedrock run.
- Do not ingest `tests/fixtures/` into the production Chroma collection.
- Keep `.venv/`, local Chroma data, runtime logs, simulated submissions, and
  local credentials out of Git. Commit only fictional data and sanitized
  examples.
- Do not claim real reimbursements, payments, successful live model calls, or
  improved metrics unless they have actually been observed.

## Planned setup and demo checklist

The implementation target in the ticket guide is Python 3.12. Once application
dependencies and entry points have been implemented, document and verify these
steps from a fresh clone:

1. Create and activate a Python 3.12 virtual environment.
2. Install the pinned dependencies from `requirements.txt`.
3. Configure an AWS named profile and region, then verify access to the
   selected Bedrock chat and embedding models.
4. Ingest the policy corpus into the local Chroma store.
5. Start the interface with `streamlit run app.py`.
6. Run unit and scenario tests without AWS credentials; run live smoke tests
   separately and record their actual model, region, cost, and limitations.

Before hand-in, verify the full acceptance suite, the `k=3`/`k=5` experiment,
one sanitized scenario trace, a fresh-clone setup, and peer-reviewed changes.
The eventual demo should show one graph trace, one successful lookup or policy
answer, an escalation or rejection, and the explicit human-approval pause.
