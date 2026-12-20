# EXP-07 — independent reviewer

Implements issue #7 on `codex/exp-07`, stacked on the corrected EXP-06 branch.
The reviewer is separate from the worker and cannot approve or submit anything.

`review_draft(state, *, reviewer=None)` returns exactly `decision` and
`feedback`. Decisions are pass/retry/escalate/reject. Inject an object with
`review(payload)` for offline tests. With no object, a lazy Bedrock reviewer
uses AWS_PROFILE/AWS_REGION and Nova Lite with a distinct system prompt and
strict review output schema. No network calls occur on import.

Python validates record types, matching claim IDs, finite nonnegative amounts,
integer age, receipts, inclusive CAD 40 meal/CAD 200 hotel caps, day 30, and
mandatory evidence. Alcohol rejects. Missing receipts, late/invalid or over-limit
claims escalate before the semantic model can pass them. Unsupported policies
retain the exact refusal with no sources. Citation and explicit record-amount,
receipt, age and ID contradictions retry once, then escalate at attempt two.
EXP-06 still owns the attempt counter and graph transitions.

The semantic reviewer checks contextual grounding and evidence applicability.
Its real model quality has not been measured; fake passes do not prove natural
language correctness. All model-facing data and returned feedback are masked.
Approval/action fields are excluded from the reviewer payload. Provider errors
and malformed output produce fixed sanitized escalation messages.

## Verification and technical self-review

- Python 3.12: `python -m pytest -q` → **367 passed** (65 reviewer cases plus
  302 existing cases), 0 failed, 0 skipped.
- `python -m ruff check .` passed; files formatted with Ruff; diff check passed.
- Strict mypy could not run: Windows Application Control blocked a compiled
  mypy lookup module. This is not reported as a passed check.
- No live AWS calls, payments, or simulated submissions were performed.

AI technical self-review: PASS for the offline ticket scope, conditional on
human peer review and restoring type-check tooling. Reviewed hard-rule priority,
strict schema, mutation isolation, masking, bounded retries and model failure.
Review found and fixed numeric-format bypasses (negative/scientific amounts),
malformed state handling, and a test that mistook a policy category for an
authorization key. Graph tests use the real review_draft adapter to enforce
over-limit escalation and a corrected second policy draft. Fixture tests cover
EXP001/002/004/005 and inclusive amount/age boundaries.

All issue #7 acceptance cases pass offline. No EXP-08 approval functionality,
teammate worker/retrieval implementation, or live integration is claimed here.
Human review is requested separately; this self-review is not human approval.
