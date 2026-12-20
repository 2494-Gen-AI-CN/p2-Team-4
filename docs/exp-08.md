# EXP-08 — human approval, safe resume and thread memory

Implements issue #8 on `codex/exp-08`, stacked on EXP-07 PR #21.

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
  application grant binds request, thread, action, claim and amount and is consumed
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
  are remembered. Completed checkpoints (including historical snapshots) are
  deleted. Pending checkpoints necessarily retain masked in-flight facts/evidence
  and the proposal for safe resume. Follow-up IDs resolve in their own thread only.
- Successful writer acknowledgment describes a simulated submission, never payment.
  Untrusted writer messages are not returned to users.

## Commands and actual results

Executed using `C:/Users/User/Downloads/project-2/.venv/Scripts/python.exe`
(Python 3.12), from this ticket worktree:

| Command | Result |
| --- | --- |
| `python -m pytest -q` | 407 passed, 0 failed (40 approval tests; 367 inherited) |
| `python -m ruff check .` | All checks passed |
| `python -m ruff format --check .` | 14 files already formatted |
| `python -m pip check` | No broken requirements found |
| `python -m mypy --strict src` | BLOCKED before analysis: Windows Application Control blocked mypy lookup module |
| `git diff --check` | Passed |

Technical self-review: PASS for opening a draft for human review; NOT ready for
unconditional merge while strict typing and integration remain unverified.
Reviewed actual issue, routing, private authorization, replay, exceptions,
masking and Git changes. Added regression tests for eligibility bypass, duplicate
concurrent resumes, forged raw graph resume, proposal mutation, writer failures,
checkpoint cleanup, memory isolation, audit upsert and real EXP-07 integration.
The diff includes only ticket implementation, tests and this document; no README,
credentials, real personal records, runtime outputs or generated artifacts.

## Remaining limits

This is a local in-memory runtime. Process restart loses pending state; it does
not provide crash-safe/distributed exactly-once execution. EXP-09 must supply an
idempotent writer keyed by stable action ID for durable production integration.
No live AWS/Bedrock test, real payment, Streamlit hookup or end-to-end integration
with unfinished teammate branches is claimed. Offline tests need no API keys.
Do not paste credentials into chat. AWS access, dependency reconciliation and an
approved working type-check environment are later integration prerequisites.

Merge order: PR #13 -> #14 -> #21 -> this PR. Retarget stacked PRs only after
checking the resulting diff. This AI technical self-review is not human approval.
