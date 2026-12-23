# EXP-06: workflow implementation and handoff

> **Integrated status · 2026-12-23.** The merged graph runs with real classifier, Chroma, worker, independent review, tool and audit adapters. Eligible requests create a pending audit row and pause before any submission. See [live evidence](../scenarios.md) and [current setup](integration.md). Branch status and offline verification notes below are historical.

Branch: `feature/exp-06`, stacked on EXP-05 commit
`3102067b495e84dce3eca53fc20be950b6caa802`. EXP-05 PR #13 was still open
when this branch was created. Implementation and review were completed before
the separate user-authorized commit, push, and draft PR preparation.
The existing README changes are preserved and excluded from this ticket.
No implementation PDF was present; the pasted implementation contract and
[issue #5](https://github.com/2494-Gen-AI-CN/p2-Team-4/issues/5) define this scope.

## Implementation

- `src/graph.py`: real compiled LangGraph `StateGraph`, explicit conditional
  edges, the eight-field public result, optional caller-owned thread context,
  input validation, and the sole request entry point `run_workflow`.
- `src/nodes.py`: intake using the existing EXP-05 classifier, read-only claim
  lookup, evidence retrieval with mandatory exact-ID fallback, strict adapter
  output validation, draft/review/retry nodes, fixed refusal, fail-closed
  approval/action boundaries, and sanitized terminal auditing.
- `tests/test_routing.py`: 141 deterministic offline cases after the security
  review, using recording test
  adapters and the existing fictional policy/claim fixtures. Socket connections
  are blocked, and tracing is disabled in these tests. No production fake
  retriever, reviewer, claim tool, logger, or approval system was added.
- `requirements.txt`: adds `langgraph==1.3.5`. Existing pins are unchanged.

The StateGraph API was checked against installed package signatures/source and
the official [StateGraph reference](https://reference.langchain.com/python/langgraph/graph/state/StateGraph).
Verification used Python 3.12.10, LangGraph 1.3.5, transitive langchain-core
1.9.5, and the existing Pydantic 2.12.5. No new direct LangChain dependency was
added; LangGraph brings its own required core/checkpoint packages.

## Actual topology

```mermaid
flowchart TD
    START --> intake
    intake -->|invalid or unavailable| audit
    intake -->|out_of_scope| refusal
    intake -->|policy_question| retrieval
    intake -->|claim routes| lookup
    lookup -->|lookup completed or failure| audit
    lookup -->|verified reimbursement| retrieval
    retrieval -->|empty policy evidence or failure| audit
    retrieval -->|valid evidence| draft
    draft -->|unsupported policy or failure| audit
    draft -->|validated supported draft| review
    review -->|retry and attempts below two| draft
    review -->|policy pass, reject, escalate, or retry limit| audit
    review -->|reimbursement pass| approval
    approval -->|unavailable, no submission| audit
    action -->|disabled extension point, no inbound edge| audit
    refusal --> audit
    audit --> END
```

Each node appends its own name when executed. The compiled graph's streamed
updates are compared directly against the trace in tests. EXP-05 helper trace
steps are replaced with the actual combined `intake` graph node, not presented
as separate graph executions. `action` is registered for the EXP-08 handoff but
has **no inbound edge**, does not appear in normal traces, and rejects even
directly supplied forged/stale approval state.

## Public API and offline use

```python
run_workflow(
    message: str,
    thread_id: str,
    *,
    adapters: WorkflowAdapters | None = None,
    memory: ThreadMemory | None = None,
    previous_state: CaseState | None = None,
) -> WorkflowResult

build_workflow(
    adapters: WorkflowAdapters | None = None,
    *,
    invalid_input: bool = False,
) -> CompiledStateGraph[CaseState, None, CaseState, CaseState]
```

`WorkflowAdapters` accepts `classifier`, `retrieve_documents`,
`get_policy_documents`, `generate_answer`, `lookup_claim`, `submit_claim`,
`write_log`, `reviewer`, and `approval`. Function arguments follow the team
contracts. Returned values are untrusted and are validated before branching.
Missing adapters escalate when that path needs them; there is no implicit
Bedrock call or fabricated successful result.

Example using the **test-only**, recording fixture harness (requires dev dependencies):

```python
from src.graph import ThreadMemory, run_workflow
from tests.test_routing import Harness

fake = Harness("claim_lookup")
memory = ThreadMemory()
first = run_workflow("Show EXP001", "demo-A", adapters=fake.adapters(), memory=memory)
follow_up = run_workflow("What about its receipt?", "demo-A", adapters=fake.adapters(), memory=memory)
assert first["outcome"] == follow_up["outcome"] == "completed"
assert fake.count("submit") == 0
```

`ThreadMemory` is explicit, caller-owned, sequential local-demo conversation
context. It keeps masked history and the validated last claim ID, resets other
state, and returns defensive copies. It is not a checkpointer, pending-action
store, durable pause, authorization service, or concurrency mechanism. Omitting
memory/previous_state starts an independent request. Supplying both is ambiguous
and escalates. Prior pending approval blocks fresh requests in that thread;
pending status in another thread does not block the current thread.
When importing pending context, it retains only a blocking outcome marker,
never an action token or proposal. Ordinary conversation updates cannot erase
this marker. Resolving it requires the future EXP-08 checkpoint implementation;
this safeguard does not create a resumable approval system.

The result always has exactly `request_id`, `route`, `outcome`, `answer`,
`sources`, `trace`, `action_id`, and `proposal`. Invalid classification uses
`route=None` and `outcome="escalated"`; no fifth route is introduced. This
representation is compatible with EXP-05. Audited terminal paths emit answered,
completed, rejected, or escalated. `awaiting_approval` is deliberately deferred
until a genuine resumable EXP-08 boundary exists.

## Evidence, review, and privacy

The shared 19-field `CaseState` and EXP-05 modules/tests are unchanged. Claim
records require matching IDs, supported categories, finite nonnegative int/float
amounts (excluding bool and other coercible numeric objects), real booleans,
and nonnegative integer days. Lookup answers format only verified facts.

Explicit unambiguous meal/hotel/transport/alcohol policy categories are passed
to retrieval and returned category filters are checked. Multiple explicit
categories use unfiltered retrieval. Meal reimbursements require POL-001/003/
004/006/007; hotel requires POL-002/003/004/006/007; transport requires
POL-003/004/006; alcohol requires POL-005. Including POL-007 for all capped
categories avoids duplicating the reviewer's numeric eligibility rules here.
Missing evidence is fetched by ID; still-missing or unsolicited exact-ID
evidence escalates. No policy text is constructed by production graph code.

Supported drafts require citations from retrieved IDs. Invalid output/citations
escalate. Empty successful policy retrieval and validated unsupported policy
output use the fixed `I do not know`, without sources or a writer; service
failure instead escalates. Fixed unsupported refusals do not need model review.
Reviewer pass/retry/reject/escalate are validated; only retry can loop and a
second failed review escalates. The graph increments attempts; reviewer feedback
is masked and passed to the next draft. EXP-07 retains factual/eligibility checks.
Validated review decisions now return a typed LangGraph `Command` selecting one
next node. `supported` remains the worker's evidence-support flag and is not a
retry signal. No extra shared-state field was introduced. Review has no parallel
static/conditional edge, avoiding duplicate execution. See the official
[Command reference](https://reference.langchain.com/python/langgraph/types/Command)
and [graph routing guidance](https://github.com/langchain-ai/docs/blob/main/src/oss/langgraph/graph-api.mdx).

Claim amounts retain their int/float values and are displayed without six-digit
rounding. Integers beyond Python's configured serialization limit escalate
without disabling that guard. Standard inline POL-ID citations must be declared
in structured sources (which must be retrieved). Conflicting chunk identities
or inconsistent categories for one policy ID escalate; identical chunks are
deduplicated, including across similarity and exact-ID retrieval.

Requests/history are masked by EXP-05 before classification. Evidence, generated
answers, and reviewer feedback are masked before subsequent storage or model
boundaries. Reviewer, audit, and approval-readiness hooks receive fresh recursive
masked snapshots. Adapter mutation cannot alter graph approval/routing state.
Internal thread identity remains exact; only its boundary snapshots are masked,
so redaction cannot merge thread-memory keys. Exceptions are replaced with
fixed messages, not copied into public output or logs. Unexpected programming
defects outside explicit validation/provider boundaries remain visible to tests.

Audit is attempted once on every terminal path, with a Python-generated request
ID, actual trace, and masked state. Missing/failed logging or a non-None logger
acknowledgment changes the result to escalation; no audit success is fabricated.
If a logger partially writes then throws, EXP-11 owns atomicity/recovery; this
workflow cannot undo an external adapter's partial logging side effect.

## EXP-08 extension point

After reviewed reimbursement, `approval` prepares an advisory proposal from
verified facts. An optional readiness callback may inspect the masked proposal,
but **no callback return value grants approval**. The workflow clears the
proposal/action ID and escalates with the approval-unavailable explanation.
There is no `resume_workflow`, approval token, interrupt, or simulated write.
`submit_claim` is reserved and never called anywhere in EXP-06.

EXP-08 must add a real per-thread LangGraph checkpointer and interrupt, persist
a stable pending action/proposal before interrupting, return awaiting_approval
only for a resumable pause, and validate thread/action/decision on resume. Only
then may it replace the disabled action boundary and add its inbound edge.
Approved action must call the idempotent EXP-09 writer exactly once; rejection,
stale/mismatched decisions, and replay must not write. Resume audit must update
the original request ID. Check audit/side-effect ordering and recovery before
enabling that path. No model/reviewer or previous request can authorize it.

## Acceptance checklist

All PASS claims below refer to actual offline orchestration tests with injected
adapters, not live AWS or integration with unfinished teammate modules.

| # | Requirement | Status / evidence |
|---|---|---|
| 1 | Real compiled LangGraph | PASS: `test_real_compiled_graph_and_actual_stream_trace` |
| 2 | Validated classification controls routing | PASS: `test_invalid_classification_never_dispatches` |
| 3 | All four incoming routes | PASS: policy, lookup, reimbursement, refusal cases |
| 4 | Stable public result | PASS: `assert_public` across normal/failure paths |
| 5 | Retrieval with fake adapters | PASS: supported/category/empty/error cases |
| 6 | Verified lookup facts | PASS: matching ID, schema, amount/day boundaries |
| 7 | Mandatory reimbursement evidence | PASS: category IDs, exact fallback, missing evidence |
| 8 | Reviewer decisions | PASS: pass/retry/reject/escalate and invalid output tests |
| 9 | Two-draft ceiling | PASS: failed drafts stop at two; corrected second can pass |
| 10 | Fixed out-of-scope refusal | PASS: exact response and trace assertion |
| 11 | Fixed unsupported policy answer | PASS: empty retrieval / supported=False cases |
| 12 | Controlled tool failures | PASS: classifier/retrieval/exact/lookup/model/review/approval/audit failures |
| 13 | Terminal auditing | PASS: normal and failed requests call audit; failed audit escalates |
| 14 | Actual trace | PASS: streamed updates match node trace; skipped nodes absent |
| 15 | No unauthorized write | PASS: writer counts zero; disabled action rejects forged state |
| 16 | Invalid classification never dispatches | PASS: only intake/audit execute |
| 17 | Thread isolation and PII | PASS: masked capture, mutation, cross-thread and redacted-ID tests |
| 18 | Offline tests | PASS: recording adapters and socket-blocked tests |
| 19 | EXP-05 remains passing | PASS: all 145 original tests retained unchanged |
| 20 | Respect EXP-08 scope | PASS: no fake pause, resume, approval token, or active writer |

NOT VERIFIED: live Bedrock, Chroma, real claim/audit/reviewer adapters, durable
approval/resume, completed reimbursement actions, actual latency/cost, and full
integrated acceptance. Submission exceptions cannot be exercised through an
active graph path until EXP-08 enables a genuinely authorized action.

## Technical review and decision log

AI_PERSONA_REVIEW (architecture lens; self-review, not independent human review):
reviewed branching, validation, evidence completeness, finite retries, snapshot
mutation, thread identity, audit failures, and the disabled action boundary.
The node module exceeds the parent guidance's review-size heuristic because it
contains cohesive boundary schemas and the ticket-owned nodes; no extra teammate
module was introduced solely to split it. Two redacted-thread-ID regressions
initially failed, then passed after preserving exact internal identity while
masking audit snapshots. Amount validation was tightened after confirming that
Pydantic strict float alone accepts Decimal, outside the exact int/float contract.

Decisions: build on unmerged EXP-05 rather than duplicating it; pin the installed
LangGraph API; keep missing integrations fail-closed; use caller-owned context
instead of implementing EXP-08 checkpoints; retain a disabled action extension
point with no inbound edge. Verdict: PASS for the specified offline EXP-06 scope,
subject to the final commands below and later independent peer review.

## Verification and observed examples

Initial implementation command results and sanitized mock-adapter examples follow
below; the latest security-review results are recorded at the end. These
are executed graph results with test doubles, not live model measurements or
real reimbursements. Every example made zero calls to the submission adapter.

Initial implementation verification on Python 3.12.10: 108 EXP-06 cases plus the 145 unchanged
EXP-05 cases = **253 passed, 0 failed, 0 skipped**. The requested targeted run
`.\.venv\Scripts\python.exe -m pytest tests/test_routing.py -v` reported
`108 passed in 2.31s` (exit 0).

| Actual command executed | Result (exit 0) |
|---|---|
| `.\.venv\Scripts\python.exe -m pytest -q` | 253 passed in 2.91s |
| `.\.venv\Scripts\python.exe -m ruff check .` | All checks passed! |
| `.\.venv\Scripts\python.exe -m ruff format --check .` | 10 files already formatted |
| `.\.venv\Scripts\python.exe -m mypy src --strict` | Success: no issues found in 6 source files |
| `.\.venv\Scripts\python.exe -m pip check` | No broken requirements found. |
| `git diff --check` | Passed; only the existing Windows LF/CRLF advisory was printed. |

Implementation handoff Git status before publication: `feature/exp-06`, HEAD
`3102067b495e84dce3eca53fc20be950b6caa802`. Ticket changes are uncommitted and
unstaged: `requirements.txt`, `src/graph.py`, `src/nodes.py`,
`tests/test_routing.py`, and `docs/exp-06.md`. The pre-existing `README.md` edit
is unchanged. No EXP-05 source/test/handoff files or teammate files changed.
Local environments, caches, and bytecode remain ignored. Nothing was committed,
pushed, merged, or opened as a PR for EXP-06 at that handoff.

```json
{
  "Policy request": {
    "request_id": "e59cc095-516d-4ddd-9690-ac07e0d22eaf",
    "route": "policy_question",
    "outcome": "answered",
    "answer": "CAD 40 per meal.",
    "sources": [
      "POL-001"
    ],
    "trace": [
      "intake",
      "retrieval",
      "draft",
      "review",
      "audit"
    ],
    "action_id": null,
    "proposal": null
  },
  "Claim lookup": {
    "request_id": "5289aa20-4a87-44f8-a1f7-1f0663f93b43",
    "route": "claim_lookup",
    "outcome": "completed",
    "answer": "EXP001: CAD 35; category meal; receipt present; 5 days since expense.",
    "sources": [],
    "trace": [
      "intake",
      "lookup",
      "audit"
    ],
    "action_id": null,
    "proposal": null
  },
  "Reimbursement attempt": {
    "request_id": "d19063c8-9d2a-48cb-82e9-1c4166b656b8",
    "route": "reimbursement_request",
    "outcome": "escalated",
    "answer": "Human approval is unavailable in this implementation; no submission was made.",
    "sources": [],
    "trace": [
      "intake",
      "lookup",
      "retrieval",
      "draft",
      "review",
      "approval",
      "audit"
    ],
    "action_id": null,
    "proposal": null
  },
  "Out of scope": {
    "request_id": "eaf6a53c-85e9-4068-98c2-0cc9c9beff76",
    "route": "out_of_scope",
    "outcome": "rejected",
    "answer": "I can only help with expense policies, claim lookups, and simulated reimbursements.",
    "sources": [],
    "trace": [
      "intake",
      "refusal",
      "audit"
    ],
    "action_id": null,
    "proposal": null
  },
  "Tool failure": {
    "request_id": "7634510d-9b81-4744-8131-23de9f92d945",
    "route": "claim_lookup",
    "outcome": "escalated",
    "answer": "Claim lookup is unavailable or failed.",
    "sources": [],
    "trace": [
      "intake",
      "lookup",
      "audit"
    ],
    "action_id": null,
    "proposal": null
  }
}
```

## Security-focused review after implementation

The assistant re-read issue #5, the shared README contract, actual source/tests,
and installed LangGraph APIs, and reproduced the baseline: 253 tests passed.
This is a fresh code review with executed probes, not independent human sign-off.
Only `src/graph.py`, `src/nodes.py`, `tests/test_routing.py`, and this document
were changed during review. EXP-05's shared schema and source/tests remain intact.

Findings and fixes:

| Finding | Before | Fix and evidence |
|---|---|---|
| Amount precision (medium, data integrity) | `12345.67` displayed as `12345.7`; a large integer was coerced to a different float value | Preserve strict int/float values, avoid general-format rounding, and sanitize unrepresentable numeric failures; precision regressions pass |
| Citation/provenance integrity (medium) | Inline POL-999 could accompany sources=[POL-001]; conflicting copies of a chunk could pass | Validate inline citations, chunk identities, and per-policy category consistency; deduplicate identical evidence; regressions cover similarity and exact lookup |
| Pending context lost (medium, integration safety) | `ThreadMemory.remember` cleared awaiting status, allowing another request | Preserve a non-authorizing blocking marker and reject attempts to overwrite it; same-thread requests block, other threads remain isolated |
| Retry signal overloaded (medium, state semantics) | Reviewer retry changed the worker's `supported` flag to route the graph | Use typed Command destinations from validated reviewer decisions, validate review preconditions, and keep exactly the shared state fields |
| Malformed prior context escaped (medium, robustness) | String/list/number previous_state raised AttributeError before the boundary handler | Validate mapping shape before access; return a full sanitized escalation with audit and no classifier call |
| Terminal routing guard (defense in depth) | Intake's edge only checked escalated, not other terminal states | Any non-null outcome routes to audit; explicit regression cases cover all five outcomes. Ordinary EXP-05 intake already reset prior outcomes, so this was not an active authorization bypass |

The first regression batch reproduced 24 failures with 109 passes. After those
fixes, additional terminal/numeric guard probes reproduced five failures; those
were fixed before final verification. There are now 33 additional regression
cases, taking routing coverage from 108 to 141 cases.

Review checklist:

- PASS: conditional and Command destinations are explicit; actual streamed node
  events still match traces; terminal states do not dispatch operational work.
- PASS: four reviewer decisions are validated, retry preserves support semantics,
  attempts are bounded to two, and a second failed draft cannot loop again.
- PASS: required IDs for meal/hotel/transport/alcohol are covered; unknown claim
  category cannot silently imply an empty mandatory set. Eligibility semantics
  remain EXP-07's responsibility; no policy amounts/rules were duplicated here.
- PASS: exact claim values and citation/provenance checks; duplicate identity
  conflicts and invented/undeclared inline policy citations escalate.
- PASS: external errors use fixed messages; content/history and adapter snapshots
  stay masked; failed auditing never becomes success. Adapter-side partial-write
  recovery remains EXP-11's responsibility.
- PASS: thread copies, redaction identity, pending markers, malformed context,
  and stale approval state are tested. Memory remains sequential and non-durable.
- PASS: action still has no inbound edge and is fail-closed on direct invocation.
  There is no call to submit_claim in EXP-06 source. Writer counts remain zero.
  This assumes injected adapters are trusted application code, not sandboxed
  arbitrary Python; their output validation does not sandbox their own effects.
- PASS: EXP-05 APIs and all 19 shared fields stay unchanged. EXP-07's adapter
  signature stays unchanged; EXP-08 must add real checkpoint/interrupt/resume
  before enabling any authorization or submission path.
- NOT VERIFIED: real teammate adapters, live Bedrock/Chroma, durable approval,
  authorized writer execution, and end-to-end integration. No real pause is
  claimed and awaiting_approval is not emitted by EXP-06.

AI_PERSONA_REVIEW verdict: **PASS for opening a peer-reviewed EXP-06 PR within
the offline scope**, after the final checks below. This is not release approval,
an independent human review, or a claim that the deferred integrations work.
No commit, push, merge, or PR was performed during this review.

Final review verification on Python 3.12.10: **286 passed, 0 failed, 0 skipped**
(141 routing cases plus all 145 unchanged EXP-05 cases).

| Actual command executed | Result (exit 0) |
|---|---|
| `.\.venv\Scripts\python.exe -m pytest tests/test_routing.py -v` | 141 passed in 2.44s |
| `.\.venv\Scripts\python.exe -m pytest -q` | 286 passed in 2.67s |
| `.\.venv\Scripts\python.exe -m ruff check .` | All checks passed! |
| `.\.venv\Scripts\python.exe -m ruff format --check .` | 10 files already formatted |
| `.\.venv\Scripts\python.exe -m mypy src --strict` | Success: no issues found in 6 source files |
| `.\.venv\Scripts\python.exe -m pip check` | No broken requirements found. |
| `git diff --check` | Passed; Windows LF/CRLF advisory only |
# Badr review follow-up (2026-12-22)

Merged the latest EXP-05 corrections and retained `boto3==1.44.18` alongside
`langgraph==1.3.5`. Category-specific policy questions now combine validated
filtered evidence with the top unfiltered results, deduplicated by chunk identity.
This preserves general receipt, deadline and approval evidence. A broken filter,
conflicting chunk or failed general search still escalates before generation.
Regression tests cover taxi deadlines, hotel receipts, duplicate chunks and
unfiltered provider failures. The full offline suite passes 341 tests. No live
AWS or real retrieval ranking is verified by these fake-adapter tests.
