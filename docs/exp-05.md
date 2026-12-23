# EXP-05 implementation and handoff

> **Integrated status · 2026-12-23.** The classifier now describes each intent explicitly and keeps a null route for genuine uncertainty. PR #32 corrected overuse of null routes on short requests. See [live evidence](../scenarios.md) and [current setup](integration.md). Branch status and offline verification notes below are historical.

Branch: `feature/exp-05`. Python: 3.12. Scope: state, masking, and triage only.
The implementation PDF was not present. The supplied task contract and GitHub
[EXP-05](https://github.com/2494-Gen-AI-CN/p2-Team-4/issues/6) were used.
Existing README edits and teammate-owned data/fixtures are preserved.

## Files and public interfaces

- `src/state.py`: serializable `CaseState` TypedDict, nested document/fact/message/
  proposal types, route/outcome literals, exact claim-ID validation, and
  `new_request_state(thread_id: str, message: str, previous_state: CaseState | None = None) -> CaseState`.
- `src/privacy.py`: `mask_pii(text: str) -> str` for deterministic email and
  North American phone redaction.
- `src/classifier.py`: strict Pydantic `Classification`, injectable
  `ClassifierProtocol.classify(messages: list[Message]) -> object`, lazy
  `BedrockClassifier(client=None)`, and
  `classify_request(message: str, thread_id: str, previous_state: CaseState | None = None, classifier: ClassifierProtocol | None = None) -> CaseState`.
- `tests/test_privacy.py`, `tests/test_state.py`, `tests/test_classifier.py`:
  deterministic tests including the existing shared fixture files.
- Requirements files pin direct runtime/development dependencies; `.gitignore`
  excludes the local environment, caches, credentials, and runtime artifacts.

```python
from src.classifier import classify_request
from src.privacy import mask_pii

class ExampleClassifier:
    def classify(self, messages):
        return {"route": "claim_lookup", "claim_id": "EXP001"}

first = classify_request("Show EXP001", "thread-A", classifier=ExampleClassifier())
second = classify_request(
    "What about its receipt?", "thread-A", first, ExampleClassifier()
)
assert second["claim_id"] == "EXP001"
assert second["approval"] is None
assert mask_pii("qa@example.invalid") == "[EMAIL]"
```

## Validation and privacy decisions

Only the four documented string routes are dispatchable. The structured schema
also permits `route=null` as an explicit uncertainty signal; it always escalates.
Invalid, ambiguous, unavailable, or malformed results return `route=None`,
`outcome="escalated"`, `claim_id=None`, and fixed sanitized `review_feedback`.
A normal out-of-scope classification keeps `route="out_of_scope"` and leaves
`outcome=None` for the future graph to finalize. No fifth route is introduced.

Both output keys are required. Unknown keys, invalid ID types/patterns,
duplicate JSON keys, invalid JSON, and contradictory IDs escalate. Python parses
current IDs independently. A current explicit ID overrides previous context;
model disagreement escalates. Distinct multiple IDs or malformed explicit IDs
prevent fallback. A null model ID can be filled from a valid current ID or a
recognized same-thread follow-up. No lookup or write happens during triage.

Prior claim context is copied only within the same thread, and used for routing
only with recognized follow-up phrases. A narrow, documented command grammar
guards reimbursement classification: questions, negations, conditional or
compound requests cannot be promoted to submissions by model output.

New request state resets all action/review/result fields, creates a Python UUID,
and allocates fresh containers. Only history and a valid same-thread ID persist.
Email/phone masking occurs before state storage, before injected classifiers,
and again in the Bedrock adapter. Copied history is remasked. Model output has
no free-text fields; original provider output/errors are not stored or logged.
The broad exception catch is restricted to the external adapter boundary.

The detector supports ten-digit NANP numbers and optional `1`/`+1`, common
separators and parenthesized area codes. Area/exchange prefixes start at 2.
Seven-digit local numbers, extensions, international formats, and other PII
categories require separate future handling. Tests use reserved example domains
and fictional 555-01xx numbers.

## Offline verification

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest tests/test_privacy.py tests/test_state.py tests/test_classifier.py -v
.\.venv\Scripts\python.exe -m ruff check src tests/test_classifier.py tests/test_state.py tests/test_privacy.py
.\.venv\Scripts\python.exe -m ruff format --check src tests/test_classifier.py tests/test_state.py tests/test_privacy.py
.\.venv\Scripts\python.exe -m mypy src --strict
```

Actual results on Python 3.12.10:

- Original baseline rerun during review: targeted `117 passed in 0.53s`;
  project-wide `117 passed in 0.48s`; 0 failed, 0 skipped.
- Expanded regression suite after review fixes: 145 tests; final command
  results are recorded in the review section below.
- Ruff lint: `All checks passed!`.
- Ruff format check: `7 files already formatted`.
- Strict mypy: `Success: no issues found in 4 source files`.
- `pip check`: `No broken requirements found`.
- No live Bedrock requests were made. There were no pre-existing executable
  tests outside the three added modules; existing JSON fixtures were exercised.

## Acceptance evidence

| Requirement | Status | Evidence |
|---|---|---|
| Four standard request routes | PASS (offline) | `test_shared_classifier_fixtures` |
| Malformed output/routes/IDs rejected; claim routes require ID | PASS (offline) | `test_untrusted_output`, `test_prior_id_is_not_automatic_fallback`, `test_malformed_or_ambiguous_current_ids_do_not_fall_back` |
| Email/phone excluded from model inputs and stored messages | PASS (offline) | `test_masked_boundary_and_mutation_isolation`, `test_bedrock_adapter_contract_offline`, privacy fixtures |
| Same-thread receipt follow-up; no cross-thread leakage | PASS (offline) | `test_follow_up_is_thread_local`, `test_cross_thread_and_invalid_old_id` |
| Explicit ID precedence and fresh action state | PASS (offline) | `test_explicit_id_beats_prior_and_disagreement_escalates`, `test_reset_every_request_field_and_copy_history` |
| Offline operation with fake classifiers; no live AWS required | PASS (offline) | All tests use fake adapters/clients; default without configuration escalates |
| Live Nova classification and AWS access | Verified on the 12 acceptance cases | See [current routing evidence](../scenarios.md) |

## Integration handoff

- **EXP-06:** call `classify_request`, check `outcome == "escalated"` before
  routing, and never dispatch `route=None`. Triage adds only its executed
  `intake`/`triage` trace entries. Inject a classifier for tests; forward the
  state to retrieval/lookup/draft nodes. Fill public workflow result fields
  later; no `run_workflow` or `resume_workflow` is implemented here.
- **EXP-07:** consume documents/facts/draft/sources/supported/review_feedback/
  attempts. Those fields start empty for each request. Review rules and retries
  remain in that ticket. Call `mask_pii` at new model/free-text boundaries.
- **EXP-08:** checkpoint only masked conversation plus the validated claim ID.
  Resolve the appropriate thread before passing previous state. Block new
  requests while approval is pending **before** initializing a new state.
  Approval/action/proposal reset here and never constitute authorization.
  Malformed checkpoint message roles/content now raise a sanitized
  `InvalidHistoryError`; the classifier catches it, drops inherited context,
  and returns an escalation without calling a model. The same validation is
  repeated by the Bedrock adapter, even when invoked directly.
- **EXP-11:** reuse `mask_pii` before persisting free text; this ticket creates
  no audit writer. Future modules remain responsible for their own boundaries.

For a live classifier, configure `AWS_PROFILE` and `AWS_REGION` and explicitly
invoke the default adapter. It lazily creates a named-profile Bedrock client
using `amazon.nova-lite-v1:0`; no credentials/model calls occur on import.
The sole tool schema is classification output and is never executed as an action.
See [AWS Nova tool choice](https://docs.aws.amazon.com/nova/latest/userguide/tool-choice.html)
and [Boto3 Converse](https://docs.aws.amazon.com/boto3/latest/reference/services/bedrock-runtime/client/converse.html).
That offline run did not measure model access, cost or quality.

## Decision log and technical review

2026-12-18: chose TypedDict state for later LangGraph integration, Pydantic for
strict untrusted output, and direct lazy Boto3 Converse rather than introducing
LangChain solely for classification. The injectable adapter supports independent
development. The existing README change remains outside this ticket.

AI_PERSONA_REVIEW (architecture lens; self-review, not independent human review):
reviewed thread isolation, fresh action state, uncertain output, explicit/malformed
ID handling, action-intent escalation, masking, provider failures, and dependency
scope. Initial review tightened follow-up matching to avoid treating incidental
"it" as claim context and added an explicit null-route uncertainty signal with
regression tests. No graph, claim writer, or other teammate implementation was
added. The original **PASS for EXP-05 offline scope** covered conservative language
handling and a limited set of PII patterns. It did not evaluate live AWS behavior
or establish independent human approval.

Git handoff: new files are `.gitignore`, `requirements.txt`,
`requirements-dev.txt`, `src/__init__.py`, `src/state.py`, `src/privacy.py`,
`src/classifier.py`, the three test modules, and this document. The pre-existing
`README.md` modification is preserved. At the offline review handoff, no commit,
push, merge, or PR had been made. Publication is a separate user-authorized step.

## Code review against issue #6 and shared contract

Review date: 2026-12-18. This is an actual code/test reinspection by the coding
assistant, not independent human approval. Branch: `feature/exp-05`.

The 117-test completion claim was reproduced before changes. It was insufficient
to establish all edge cases: adding regressions initially produced **19 failures
and 120 passes**. The review then fixed only EXP-05 modules and their tests.

| Finding | Reproduction before fix | Resolution |
|---|---|---|
| Malformed ID silently reused prior claim (high) | With prior EXP001, `What about EXPABC and its receipt?`, `EXP001.5`, `EXP001-`, `EXP001/2`, or `ABC01` could return claim_lookup/EXP001 | Consume malformed suffixes and alphabetic ID-like tokens; reject before adapter invocation. Mixed-case numeric IDs also reject. Ordinary expense vocabulary remains usable. |
| Common phone spacing bypassed masking (high) | `(416)  555-0100`, tab-separated and nonbreaking-space-separated numbers remained raw | Support horizontal Unicode whitespace and spaces around separators; preserve the full formatted match. |
| Invalid history role reached model input (high) | A checkpoint role containing a fictional email was copied into model-facing JSON unchanged | Shared `masked_history` validates user/assistant roles and string content, remasks content, copies fresh messages, and rejects invalid history before invocation. |
| Deep malformed JSON escaped escalation (medium) | Standard decoder raises RecursionError for 20,000 nested arrays | Catch decoder RecursionError at the validation boundary and return fixed sanitized escalation. |

Acceptance checklist after fixes:

- PASS: all 19 shared state fields, route/outcome literals, UUID generation,
  fresh containers, and reset of every request-local action/review field.
- PASS: the four route scenarios, exact claim IDs, explicit-ID precedence,
  model disagreement, missing IDs, multiple IDs, invalid routes, unknown fields,
  duplicate JSON fields, malformed JSON, and null-route uncertainty handling.
- PASS within documented detector scope: emails/phones are masked in stored
  content, copied history, injected-classifier messages, and Bedrock payloads;
  malformed role/content cannot become an unmasked payload.
- PASS: same-thread receipt follow-up; no history/claim leakage across threads;
  corrupted history in another thread is never inspected or inherited.
- PASS: no approval/action can be inherited or authorized by classification;
  EXP-05 contains no writer, workflow action, graph, retrieval, or UI.
- PASS by static contract review: existing signatures and nested state types
  can be consumed by EXP-06/07/08. The future graph must handle `route=None`
  and escalations before dispatch. EXP-08 must gate pending approvals before
  starting a fresh request. No end-to-end workflow guarantee is claimed.
- NOT VERIFIED: live AWS access/model quality, actual future graph dispatch,
  approval resume, or integrated reviewer behavior. These require later tickets.

Remaining limits: email/NANP detection is not a complete PII detector. Local
seven-digit numbers, international formats, and extensions remain outside scope.
Follow-up and submission language recognition is intentionally conservative;
unsupported/ambiguous phrasing can escalate. State is a TypedDict: future code
must preserve its validated invariants rather than treating annotations as
runtime authorization. Invalid request argument types are caller programming
errors; checkpoint message errors are explicitly handled at the triage boundary.

Review-modified files: `src/state.py`, `src/privacy.py`, `src/classifier.py`,
`tests/test_state.py`, `tests/test_privacy.py`, `tests/test_classifier.py`,
and this handoff/review document. No unrelated files were edited.

Final commands and actual results after all code changes:

- `.\.venv\Scripts\python.exe -m pytest tests/test_privacy.py tests/test_state.py tests/test_classifier.py -v` — exit 0; 145 passed in 1.40s.
- `.\.venv\Scripts\python.exe -m pytest -q` — exit 0; 145 passed in 1.31s.
- `.\.venv\Scripts\python.exe -m ruff check .` — exit 0; All checks passed!
- `.\.venv\Scripts\python.exe -m ruff format --check .` — exit 0; 7 files already formatted.
- `.\.venv\Scripts\python.exe -m mypy src --strict` — exit 0; Success: no issues found in 4 source files.
- `.\.venv\Scripts\python.exe -m pip check` — exit 0; No broken requirements found.
- `git diff --check` — exit 0; no whitespace errors.


## Follow-up audit fixes

Reject additional noncanonical current IDs before stale-context fallback and validate malformed checkpoint shapes with sanitized escalation. All 154 offline EXP-05 cases pass; no live AWS calls were made. AI self-review: PASS for offline scope, pending human review.

## Badr review corrections (2026-12-22)

Local corrections responding to PR #13's five inline review comments:

- Pin `boto3==1.44.18` to align with Person 1's `langchain-aws==1.10.0`
  dependency requirement. No packages were installed during this correction;
  the approved environment still contains boto3 1.42.14, so installation with
  the new pin has not been verified. A passing `pip check` describes only that
  existing environment.
- Send only `type`, `properties`, and `required` at the top level of the Nova
  tool input schema, as required by the
  [Nova tool definition documentation](https://docs.aws.amazon.com/nova/latest/userguide/tool-use-definition.html).
  Keep strict local Pydantic validation, including rejection of extra fields.
- Normalize valid case-insensitive user claim references to canonical uppercase
  IDs before comparing references. Model outputs, stored IDs and state validation
  remain canonical. This supersedes the earlier conservative rejection of valid
  lowercase user references; malformed IDs, different IDs and model disagreement
  still escalate.
- Treat `CAD40` and ordinary expense/expiry vocabulary as policy text rather than
  malformed claim IDs. These requests now reach the injected classifier; their
  live model classification quality has not been verified.
- Allow a trailing `please` in the bounded submission grammar and same-thread
  `submit it please` follow-ups. Questions, negations, compound actions and
  missing/cross-thread context still cannot authorize a submission. Triage only
  classifies intent and never grants approval or performs a write.
- Configure bounded SDK standard retries with three total attempts, retaining
  five-second connection and 30-second read timeouts. The offline client-factory
  test checks the supplied configuration; actual SDK retry timing, recovery from
  throttling and live service access have not been exercised.

Verification using the existing Python 3.12.10 environment:

- Classifier tests: 133 passed.
- Full EXP-05 suite: 189 passed (154 previously, 35 net additional cases).
- Ruff lint and format checks passed; seven Python files formatted.
- Strict mypy passed for four source files.
- Installed-environment `pip check` passed; `git diff --check` passed.

Offline verification used no live AWS requests or package installation. Publication
of these corrections is separately user-authorized; no review-thread replies or
automatic thread resolutions are included. Follow-up propagation
to EXP-06/07/08 dependency pins and the EXP-07 reviewer wire schema remains
separate from this EXP-05 change; their existing local work is preserved.
