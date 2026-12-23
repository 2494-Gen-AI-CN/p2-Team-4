# EXP-07 — independent reviewer

> **Integrated status · 2026-12-23.** PR #32 prevents the Bedrock reviewer from reconsidering a previous error quoted in correction feedback. The worker still sees that feedback. Live TS-07 corrected the answer in two drafts and TS-07B escalated on the second invalid draft. See [live evidence](../scenarios.md) and [current setup](integration.md). Branch status and offline verification notes below are historical.

Implements issue #7 on `feature/exp-07`, stacked on the corrected EXP-06 branch.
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
The live retry cases exercise specific corrections. They do not measure general
review accuracy. All model-facing data and returned feedback are masked.
Approval/action fields are excluded from the reviewer payload. Provider errors
and malformed output produce fixed sanitized escalation messages.

## Verification and technical self-review

- Python 3.12: `python -m pytest -q` → **374 passed** (72 reviewer cases plus
  302 existing cases), 0 failed, 0 skipped.
- `python -m ruff check .` passed; files formatted with Ruff; diff check passed.
- `python -m mypy src --strict` passed: no issues in 8 source files. Earlier
  Windows-blocked attempts are historical; the current source was analyzed.
- No live AWS calls, payments, or simulated submissions were performed.

AI technical self-review: PASS for the offline ticket scope, conditional on
human peer review and actual teammate/live integration. Reviewed hard-rule priority,
strict schema, mutation isolation, masking, bounded retries and model failure.
Review found and fixed numeric-format bypasses (negative/scientific amounts),
malformed state handling, and a test that mistook a policy category for an
authorization key. Graph tests use the real review_draft adapter to enforce
over-limit escalation and a corrected second policy draft. Fixture tests cover
EXP001/002/004/005 and inclusive amount/age boundaries.

All issue #7 acceptance cases pass offline. No EXP-08 approval functionality,
teammate worker/retrieval implementation, or live integration is claimed here.
Human review is requested separately; this self-review is not human approval.


## Follow-up validation corrections

Known policy ID/category pairs now match the canonical 24-policy catalog before
semantic review. A catalog regression checks that mapping against the repository
corpus; this does not authenticate text or establish semantic grounding.
Amounts and expense ages share checkpoint-safe numeric validation without silent
float conversion. The explicit reviewer payload annotation fixes the strict mypy
inference error. The seven new reviewer regressions cover these corrections.
Approval and transactional writer safety remain EXP-08/EXP-09 responsibilities.

## Badr review corrections (2026-12-22)

Inherited the latest EXP-05/06 fixes and boto3 1.44.18. Reviewer requests now
use only Nova-supported top-level schema fields and three total SDK standard
attempts; local structured-output validation stays strict. Correct policy-limit,
conditional receipt and deadline statements reach semantic review without a false
retry. Explicit wrong claim amounts, receipt status and expense ages still retry;
eligibility hard rules and the two-draft ceiling are unchanged.

The ticket branch passed 423 offline tests with deterministic providers. These checks did not exercise Nova or verify throttling recovery. See the [merged verification history](integration.md#2-reproduce-the-offline-checks) for subsequent checks.
