# EXP-08 — human approval, safe resume and thread memory

> **Integrated status · 2026-12-23.** The checkpointed runtime resumed TS-03 once, wrote one simulated row and updated its audit record. Rejecting TS-04 wrote no submission. The live UI uses the same session runtime for decisions. See [live evidence](../scenarios.md) and [current setup](integration.md). Branch status and offline verification notes below are historical.

Implements issue #8 on `feature/exp-08`, stacked on EXP-07 PR #25.
PR #26 merged the approval implementation.

The four subtest failures recorded at the end of this branch history were addressed in the integrated [EXP-12 tests](exp12.md#what-the-graph-tests-check). They distinguish changes detected before calling the writer from changes detected inside it. Both paths preserve zero submissions. The maintainer's post-fix rerun passed all eight explicit tests. See [approval and audit boundaries](integration.md#approval-and-audit-boundaries) for the remaining limits.

## Application integration

Create one application-owned `WorkflowRuntime(adapters)` from `src.approval`
and reuse it for `run_workflow(message, thread_id, runtime=runtime)` and
`resume_workflow(decision, thread_id, action_id, runtime=runtime)` from `src.graph`.
All return the existing eight-field public result. The application must
authenticate users and authorize opaque thread IDs; knowing an ID is not an
identity check. No global runtime or model-callable submission tool is created.
Missing runtime fails closed. Existing EXP-06 calls remain submission-disabled.
Inject EXP-07 `review_draft` as the reviewer adapter; inject teammate tools through
`WorkflowAdapters`. This change does not edit teammate worker, UI or tool files.

## Acceptance evidence

- Eligible reviewed claims receive a stable UUID action ID and verified proposal
  before a real LangGraph `interrupt`; zero writer calls before the pause.
- Python eligibility is rechecked even if an injected reviewer incorrectly passes.
  Shared `check_reimbursement` is extracted from EXP-07 without changing its rules.
- Only explicit matching approve resumes the interrupted thread. A separate
  application grant binds request, thread, action and all reviewed claim facts and is consumed
  once by the action node before `submit_claim(..., approved=True)`.
- Reject writes nothing. Pending new requests and invalid/mismatched/stale/repeated
  decisions cannot replace the checkpoint or trigger submission. Per-thread locks
  serialize concurrent approval responses; tests prove one call across eight.
- Replaying the raw graph without the runtime grant cannot submit. Returned
  proposals are copies and cannot mutate stored approval facts.
- Pending and terminal audit calls share request ID, enabling the EXP-09 upsert.
  Pending audit failure prevents the pause/write. Writer errors, malformed/mismatched
  acknowledgments and terminal audit failure escalate with sanitized explanations.
  Uncertain writes require manual reconciliation and are never automatically retried.
- Across completed requests only masked conversation and a valid last claim ID
  are stored in an idle LangGraph checkpoint. Completed execution checkpoints
  (including historical snapshots) are deleted before that neutral context is
  retained; all other typed fields reset. Pending checkpoints necessarily retain
  masked in-flight facts/evidence and the proposal for safe resume. Follow-up IDs
  resolve from their own checkpoint only; the runtime has no shadow conversation store.
- Successful writer acknowledgment describes a simulated submission, never payment.
  Untrusted writer messages are not returned to users.

## Commands and actual results

The historical checks used Python 3.12 from the ticket worktree.

| Command | Result |
| --- | --- |
| `python -m pytest -q -p no:cacheprovider` | 480 passed, 0 failed (103 approval, 72 reviewer, 151 routing, 154 state/privacy/classifier) |
| `python -m ruff check --no-cache .` | All checks passed |
| `python -m ruff format --no-cache --check .` | 15 files already formatted |
| `python -m pip check` | No broken requirements found |
| `python -m mypy src --strict` | Success: no issues found in 9 source files |
| `git diff --check` | Passed |

Technical self-review: PASS WITH CONDITIONS for local Person 2 safeguards; NOT
ready for merge while atomic approval and shared persistence remain unresolved.
Reviewed actual issue, routing, private authorization, replay, exceptions,
masking and Git changes. Added regression tests for eligibility bypass, duplicate
concurrent resumes, forged raw graph resume, proposal mutation, writer failures,
checkpoint cleanup, memory isolation, audit upsert and real EXP-07 integration.
The diff includes only ticket implementation, tests and Person 2 documents; no README,
credentials, real personal records, runtime outputs or generated artifacts.

## Remaining limits

This is a local in-memory runtime. Process restart loses pending state; it does
not provide crash-safe/distributed exactly-once execution. EXP-09 must supply an
idempotent writer keyed by stable action ID for durable production integration.
The original branch checks ran offline. The merged implementation now includes the Streamlit hookup and live integration. It never makes a payment. Keep credentials out of chat.

Historical merge order was #13, #14, #25, then #26. This AI technical self-review is not human approval.


## Local follow-up fixes — uncommitted, not published

Reproduced the audit against HEAD 3dd912e: changing EXP001 amount to 65 and
receipt to false during pause returned completed with one writer call. A
10**30 amount raised TypeError: Integer exceeds 64-bit range, with no audit.

The action now consumes a grant bound to all five reviewed claim fields, reads
only the authoritative lookup adapter, applies the same strict claim schema,
and compares the complete record before calling the legacy writer. Any changed
ID/category/amount/receipt/age, missing record, malformed record or lookup failure
escalates with the original request ID and zero submission calls. Rejection and
invalid thread/action responses do not even refresh the record. Repeated approval
cannot call lookup or submission again.

A fresh probe with actual EXP-09 tools at ea656b44d9503a9945b89f22df015da9c2058255
changed a temporary copy of the CSV during the pause: resume escalated, zero
submission rows, original request ID preserved. No teammate source was changed.

Shared numeric validation rejects booleans, Decimal/string/nonfinite/negative
amounts and integers beyond MessagePack's unsigned 64-bit maximum before graph
state persistence. Age remains a strict nonnegative integer. No float conversion
or rounding is introduced. Tests cover 0, 35, 35.50, 40, 40.01, 200, 200.01,
9007199254740993, uint64 maximum/overflow and huge integers for amount and age.
Reviewer validation uses the same bound.

Runtime checkpoint read/write/serialization/cleanup exceptions produce a fixed
sanitized escalation, revoke grants and attempt auditing outside the failed
checkpointer. A pending fallback cache preserves audit identity but never grants
resume. Completed/canceled cache entries are removed. Cleanup failure or an
uncertain approved submission blocks the thread for application reconciliation;
no automatic replay occurs. There is no public automatic unblock operation.
Before releasing a blocked thread, the application must reconcile authoritative
submission/audit records. If persistence cleanup failed, old checkpoints may
remain, but the runtime refuses further operations and has no authorization grant.
If the logger also fails, no audit success is claimed.

Known policy ID/category mismatches now fail deterministically in graph retrieval
and standalone review. The immutable mapping is tested against all 24 canonical
policy records. This authenticates neither content nor future unknown IDs.
Different legitimate chunks may share a policy ID; semantic contradictions and
corpus provenance still require the Person 1 contract below. No policy text is
hardcoded into these checks.

Strict mypy initially became runnable without any installation or security-policy
change. It found one pre-existing reviewer payload inference error; an explicit
`dict[str, object]` annotation fixed it. The subsequent strict run passed all nine
source files. Prior Windows-blocked runs remain historical, not successful checks.
This verification covers the local working changes, not the unchanged PR head.

A second AI technical review inspected complete diffs, grants, revalidation,
exception cleanup, retry routing, masking, identity and replay. All 407 prior
cases remain present and pass alongside 65 new regression cases. This is not
independent human approval. EXP-05 state/privacy/classifier and graph routing APIs
are unchanged. The narrow EXP-06/07 corrections share numeric/category validation
and fix a demonstrated strict typing error; they exist only in this EXP-08 worktree.

### OPEN integration blockers — not resolved by these fixes

1. **Atomic approval / stale-record race (HIGH):** the legacy writer exposes no
   version, updated timestamp, immutable snapshot or expected-facts argument.
   The regression `test_legacy_writer_cannot_close_mutation_after_revalidation`
   deliberately changes facts inside the writer after the fresh lookup; it still
   completes. This demonstrates an open risk, not an atomicity guarantee. The
   before-resume mutation is blocked; mutation after the check remains possible.
2. **Concurrent shared persistence (HIGH):** per-thread runtime locks serialize
   duplicate responses for one thread, not different threads writing the shared
   submission/audit files. The actual teammate adapters use unprotected
   read-modify-replace operations. Their earlier two-call/one-row reproductions
   remain unresolved. No private replacement tool or global safety claim is added.
3. **Unrouted failures:** `(route=None, outcome="escalated")` remains the safe
   Person 2 contract. Actual audit/UI adapters reject it. Checkpoint failure
   auditing is best-effort; their current rejection may prevent a record.
4. **Policy provenance and live integration:** fake semantic passes do not prove
   grounding, canonical content or real model quality. AWS/UI/retrieval integration
   and dependency reconciliation remain unverified.

### Technical requests for teammates — prepared, not sent

**Pranav (EXP-09/11):** propose
`submit_claim(claim_id, action_id, approved=False, *, expected_facts=...)`.
For approved writes, atomically compare all authoritative claim fields (or a
reliable immutable revision) against the reviewed snapshot, enforce action/claim
uniqueness and insert the submission in the same transaction. Return the existing
`{status, action_id, message}` shape; use escalated for a comparison conflict,
with zero new rows. All claim updates must participate in that consistency model.
The application must not enable a claimed atomic path until writer-level race
and replay tests pass. Also serialize audit upserts across threads/processes;
atomic file replacement alone is insufficient. Keep one pending-to-terminal audit
row for the same request ID. We have not changed or called a new writer signature.

**Pranav (audit/UI) and Achint:** accept nullable route only for unrouted escalated
failures; keep valid out_of_scope/rejected distinct. Preserve the eight-field
public result, empty authorization fields on failure and stable request identity.
Do not add a fifth route or label invalid classification as out of scope.

**Badr (EXP-02/03):** supply trusted canonical corpus revision/provenance with
stable chunk IDs and matching policy categories. A request must not combine
conflicting policy revisions. Confirm how contradictory supplied chunks are
rejected and evaluate semantic review with the actual model. New policy IDs need
an agreed catalog update. No live model or cryptographic provenance is claimed.

### Evidence commands for the local fixes

From the EXP-08 worktree, using the repository Python 3.12 interpreter:

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$py = '.\.venv\Scripts\python.exe'
& $py -m pytest -q -p no:cacheprovider
& $py -m ruff check --no-cache .
& $py -m ruff format --no-cache --check .
& $py -m pip check
& $py -m mypy src --strict
git diff --check
git status --short
```

No commit, stage, push, merge, new branch, PR change, README change or teammate
file modification was performed for this follow-up. Keep the writer-level
vulnerability open until the transactional contract is implemented and verified.


## Batch 1 — checkpoint-memory follow-up

Plan and acceptance criteria: `docs/person2-remediation-plan.md`. Work stops after
this batch. Existing local changes were backed up to a separate temporary folder;
no source, tests, user README or teammate work was discarded. The old numeric,
policy metadata, strict typing and authoritative revalidation fixes are retained.

R-12 now uses the real workflow checkpointer for completed conversation context.
`_retain_context` validates and masks history, keeps the last valid claim ID, clears
all request/action data, removes historical execution checkpoints and uses
LangGraph `update_state(..., as_node="audit")` to write one idle checkpoint. This
maintenance call does not execute the audit node or fabricate a trace; the static
terminal edge schedules no work. The idle state has a blank request ID and neutral
outcome, so it is not a public request result. Every real request is initialized
with a fresh Python UUID and reads context from its thread's checkpoint.

The legacy `ThreadMemory` API is unchanged for existing EXP-06 callers. The EXP-08
runtime no longer uses it. Pending approval retains the real interrupt and cannot
be overwritten by a new message. On completion or cancellation, old action IDs,
proposals, facts, evidence, routes, sources, attempt counts and grants cannot leak
into the next request. Only masked messages and the last valid claim ID carry
business context forward; other typed fields are empty/default bookkeeping.

Eight new tests exercise actual checkpointer contents, no shadow memory, two-claim
thread isolation, fresh request reset, pending-state preservation, removal of old
request/action IDs and context-compaction failures. The older checkpoint-purge
assertions now require exactly one sanitized idle checkpoint rather than no
checkpoint at all. No test case was removed. A persistent checkpoint-read outage
also prevents context compaction; this now quarantines the affected thread and
allows an unaffected thread to continue after provider restoration. Transient
compaction failure is sanitized and can recover. Uncertain approved writes remain
blocked even if compaction subsequently succeeds.

Verification uses real LangGraph StateGraph/interrupt/checkpointer APIs with fake
classifier, retrieval, worker, semantic reviewer, claim lookup, writer and audit
adapters. Provider and compaction failures are injected. These tests establish
Person 2 control flow and checkpoint behavior, not actual writer atomicity, live
Bedrock quality or durable storage. The retained legacy-writer race regression
still demonstrates the open mutation-after-revalidation window. All in-memory
context is lost on process restart; no durability claim is made.

The Person 3 contract proposal above is prepared only, not sent or implemented:
`expected_facts`/revision must be compared inside the same transaction as action
and claim uniqueness checks and insertion. A version conflict must produce zero
new rows. The current legacy signature is unchanged. Its shared-file concurrency
and nullable-route audit/UI gaps remain dependency blockers, not batch 1 fixes.

## Badr review corrections and integration verification (2026-12-22)

Inherited the latest EXP-05/06/07 corrections without discarding the earlier local
approval/checkpoint fixes. The one-use grant binds request/action/thread identity
and all five verified facts. The action forwards a separate deep copy through the
keyword-only `approved_claim` writer contract, after its own fresh-record check.
The writer remains responsible for comparing that approved snapshot under its
persistence lock; no snapshot is reconstructed from the proposal or fresh lookup.

`WorkflowRuntime.get_approval_status(thread_id, request_id, action_id)` returns
a copied session-local receipt for a confirmed completed/rejected decision. It
never calls the graph, writer or audit. Missing, pending, mismatched, cross-session
and uncertain outcomes return None. Failed acknowledgments, audit failures and
checkpoint errors are not converted into completion receipts. Receipts contain
only the masked public result, survive ordinary conversation checkpoint cleanup,
and never authorize replay. Process restart discards them.

`src.graph.build_adapters(**options)` lazily delegates to EXP-29's
`src.runtime.build_adapters`, validates the returned adapter type, and has no mock
fallback. EXP-29 provider dependencies/configuration still need integration; the
wrapper itself makes no implicit live calls. Review escalations now identify the
verified reimbursement claim and amount without exposing raw reviewer feedback.

Verification used Python 3.12.10 and the existing environment, with no installs or
live AWS requests:

- EXP-08 full suite: 542 passed. Ruff lint/format and strict mypy passed before
  final publication checks; installed-environment pip check passed.
- Separate combined checkout with unchanged published EXP-09/10/11/12 files:
  default pytest suite 646 passed, 96 subtests passed.
- EXP-12 offline scenario runner: 12/12 passed, using the actual graph, tools,
  audit and temporary storage with deterministic model/retrieval substitutes.
- Dedicated EXP-12 integration file: seven test methods passed, but four subtests
  fail at tests/exp12_integration.py:133 because they require a writer call for
  changed claims. The earlier graph guard deliberately rejects these before the
  writer (zero calls and zero writes). Do not weaken that guard to satisfy the
  outdated call-count assertion. Pranav's test was left unchanged.
- Additional actual UI/runtime/writer/audit probes recovered lost approve/reject
  responses through the new receipt API without replay. An injected record change
  after the graph check was rejected by the real writer before persistence.

Combined teammate revisions: EXP-09 a488cc09284b7f7122e8e2143b10233603d830de;
EXP-10 4efc4ac28541466b8da043e94c64124aa8c50b1a;
EXP-11 de45add4c2a189e4c3eb3d7ed1b0a65e174a60d5;
EXP-12 23263116a92e44e3ca9715f658f30426011d1dc1.

The combined checks do not establish live Bedrock quality, Chroma retrieval,
AWS retry recovery, restart durability or distributed exactly-once behaviour.
