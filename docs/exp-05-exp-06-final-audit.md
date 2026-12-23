# Final combined audit: EXP-05 and EXP-06

> **Integrated status · 2026-12-23.** This is a dated audit of the original feature branches. PRs #13, #14 and #32 have since merged. The historical merge hold below applied to the pre-review revisions. See [live evidence](../scenarios.md) and [current setup](integration.md). Branch status and offline verification notes below are historical.

Audit date: 2026-12-18. Reviewer: coding assistant performing a fresh source,
test, GitHub diff, and adversarial review. This is not independent human review.
Previous completion reports were treated as historical claims, not proof.

## 1. Overall verdict

| Ticket | Local audited implementation after fixes | Published PR |
|---|---|---|
| EXP-05 | **PASS WITH CONDITIONS** for its offline contract | #13 needs the local fixes, new verification evidence, and peer review before merge |
| EXP-06 | **PASS WITH CONDITIONS** for its offline orchestration contract | #14 needs its local fixes and updated EXP-05 dependency, verification evidence, and peer review before merge |

Conditions: publish the approved fixes to the correct ticket branches, preserve
the stack, obtain human review, and establish automated check evidence. None of
those publishing/review actions was performed during this audit. Both published
heads still contain the demonstrated defects below; a green local workspace
does not make those existing GitHub heads ready to merge.

No Critical or High finding was demonstrated in the reviewed threat model.
Four Medium findings were reproduced and fixed locally. Injected adapters are
trusted application code; their output is untrusted. This review does not claim
to sandbox arbitrary injected Python or prove live model correctness.

## 2. Findings and reproductions

Source references are current workspace line numbers after the fixes.

| ID / severity | File and line | Problem and reproduction | Impact | Fix / status |
|---|---|---|---|---|
| F1 / Medium | `src/classifier.py:37` | With prior EXP001 and a fake model returning claim_lookup/EXP001, `What about EXPA02 and its receipt?`, `expabc`, and `abc002` silently reused EXP001 | A malformed current reference selected the wrong read record instead of escalating; the same defect reached EXP-06 lookup | Detect mixed alphanumeric EXP tokens, ID-like alphabetic references after explicit introducers, and case-insensitive foreign numeric IDs before invoking the classifier. **Fixed locally**, not in PR #13 yet |
| F2 / Medium | `src/state.py:110` | Direct classify_request with previous_state `{}`, a string, or `{thread_id: A}` escaped as KeyError/TypeError | The EXP-05 public classifier did not return a controlled sanitized escalation for malformed checkpoint context | Validate context mapping/thread metadata, use the existing fixed InvalidHistoryError, and validate same-thread history through masked_history. The classifier's existing boundary catches it. **Fixed locally** |
| F3 / Medium | `src/nodes.py:101` | Valid-looking claim record with days_since_expense = 10**5000 passed the age schema, then lookup formatting raised Python's integer conversion ValueError | Workflow escaped without a public result or terminal audit | Apply representability validation to age as well as amount, while keeping age strict integer/nonnegative and leaving Python's serialization guard enabled. **Fixed locally**, not in PR #14 yet |
| F4 / Medium | `src/nodes.py:392` | Worker answer `I do not know` with supported=True and sources=[POL-001] was treated as supported. Policy output retained a citation; reimbursement entered review/readiness | Contradictory structured output bypassed the fixed unsupported-answer contract | Treat the exact fixed refusal as an unsupported protocol sentinel regardless of contradictory flags. Policy returns an uncited refusal; reimbursement escalates before reviewer/readiness. **Fixed locally** |

Regression evidence:

- F1: `test_noncanonical_current_reference_cannot_reuse_old_claim` (three cases)
  and `test_noncanonical_reference_cannot_dispatch_lookup_in_graph` (three cases).
- F2: `test_malformed_prior_context_is_a_sanitized_escalation` and
  `test_malformed_checkpoint_shape_has_fixed_history_error` (three cases each).
- F3: `test_unrepresentable_claim_age_escalates_without_traceback`.
- F4: `test_fixed_refusal_cannot_be_presented_as_supported` (policy/reimbursement).
- Additional integration assurance: two existing thread histories stay separate;
  the existing streamed-trace test now also asserts the original request ID at
  every node. These check cross-ticket properties without duplicating scenarios.

The first adversarial subset reproduced **13 failed, 1 passed** before fixes.
The contradictory-refusal pair subsequently reproduced **2 failed** before its
fix. No failing test was removed or weakened. There are 16 added parametrized
cases: nine EXP-05 cases and seven EXP-06 cases, raising the combined count
from the reproduced 286-test baseline to 302.

## 3. Verification evidence

The published files were compared with the local committed blobs before edits.
All 11 files in PR #13 and all five in PR #14 matched their stated commits.
The full PR diffs were read (1,340 and 2,072 lines, respectively), their patch
scope checked, and credential patterns scanned. The initial full suite actually
reported `286 passed in 2.10s` before adding the audit regressions.

Final commands, exit statuses, and actual results are recorded below after the
last verification run. All tests use fake providers, fixture records, and
recording adapters. No live AWS, vector store, claim writer, or real audit
integration is represented as tested.

## 4. EXP-05 acceptance audit

| Area | Evidence and status |
|---|---|
| State contract | PASS: exactly 19 shared fields with explicit defaults, route/outcome literals and nested types. UUID4 IDs are generated in Python. Tests assert field set, uniqueness, fresh containers, and all request-local resets |
| Privacy | PASS within documented scope: current content, inherited history, injected-classifier input, and direct Bedrock adapter payloads are masked. Message roles/content are validated. No raw provider error is persisted |
| IDs and triage | PASS after F1/F2: exact ASCII EXP plus three digits; multiple/malformed references and explicit/model disagreement escalate. Current IDs beat previous context; only recognized same-thread follow-ups may use context |
| Strict output | PASS: only four string routes, plus null as an uncertainty sentinel; required fields, forbidden extra fields, types, duplicate JSON keys and deep malformed JSON are checked. Invalid result has route=None/outcome=escalated |
| Thread/state isolation | PASS: same-thread history is remasked and copied; foreign history is ignored; request-local approvals, proposals, IDs, attempts, traces and outcomes reset |
| AWS adapter | PASS by code/fake-client tests: lazy client uses AWS_PROFILE/AWS_REGION; model identifier is configuration code, not credentials. No calls occur on import or in normal tests. Live access/quality NOT VERIFIED |
| Authorization | PASS: no retrieval, claim writer, approval execution, or reimbursement submission in EXP-05. Classifier output cannot inject approval/action fields |

Masking is a deterministic standard-email/ten-digit NANP detector, not a complete
PII detector. Seven-digit local numbers, international forms, extensions, and
other PII categories remain outside the documented scope. Conservative ID and
follow-up recognition can escalate unfamiliar phrasing. These are limitations,
not claims of complete natural-language or privacy coverage.

## 5. EXP-06 and combined integration audit

| Area | Evidence and status |
|---|---|
| Real graph and schemas | PASS: actual compiled StateGraph uses the imported EXP-05 CaseState, not a duplicate state definition. Public result has exactly eight fields and shared route/outcome vocabulary |
| Routing | PASS: explicit conditional destinations for intake/lookup/retrieval/draft. Any terminal intake outcome routes to audit. Invalid classification executes intake/audit only |
| Reviewer transitions | PASS: validated pass/retry/reject/escalate decisions select typed Command destinations. No static/conditional review edge also runs. supported is not a retry signal |
| Retry bounds | PASS: attempts increment in draft, current review preconditions are checked, a corrected second draft can pass, and a second failed draft escalates. No third draft; recursion limit is a secondary guard |
| Actual trace | PASS: streamed node updates match recorded trace. The original request_id is asserted at every node, not just compared between final result and log. Only actual nodes appear |
| Lookup | PASS after F3: requested/returned identity and categories/types/booleans/nonnegative finite amounts/nonnegative integer age checked. Exact amount precision is retained; unrepresentable numeric fields fail safely |
| Required evidence | PASS: meal POL-001/003/004/006/007; hotel POL-002/003/004/006/007; transport POL-003/004/006; alcohol POL-005. Missing applicable IDs use exact retrieval and still-missing evidence escalates. Unknown category cannot imply no requirements |
| Policy filters | PASS: an explicit unambiguous supported category is sent to retrieval and returned categories checked. Multiple categories use unfiltered retrieval. Evidence comes from injected adapters, not production hardcoded documents |
| Answer/citation checks | PASS after F4: schema, retrieved source membership, inline declaration, duplicate/conflicting chunk identities and per-policy categories checked. Repeated source IDs normalize. Empty successful retrieval differs from service failure. Fixed unsupported answer has no sources |
| Reviewer responsibilities | PASS for integration boundary: receives masked copies and strict output validation. Semantic grounding and hard eligibility rules remain EXP-07 responsibilities; fake reviewer passes are not evidence those rules have been implemented |
| Audit/errors | PASS: terminal paths attempt masked audit, provider exceptions use fixed explanations, failed/missing logging escalates and never enables writes. EXP-11 still owns atomicity/partial-write recovery |
| Memory | PASS: caller-owned copies, exact internal thread identity, masked boundary snapshots, two different existing claim histories, and a non-authorizing pending blocker. Ordinary conversation cannot erase the blocker. Sequential and non-durable only |
| Submission | PASS: action has no inbound edge, direct forged/stale invocation fails closed, and EXP-06 source never invokes submit_claim. Model text, reviewer pass, readiness-hook returns and previous approval cannot enable it |
| API compatibility | PASS: unchanged EXP-05 signatures and 19 fields; EXP-07 can inject review_draft(state); EXP-08 can replace the disabled approval/action boundary with validated checkpoint/interrupt/resume. No resume API or fake durable pause was added |

The complete offline chain is exercised with real EXP-05 masking/state/triage,
real EXP-06 LangGraph execution, injected fixture evidence/facts, generated
test outputs, validated review decisions, sanitized recording audit, and the
public result. Tests explicitly show the new malformed-ID cases stop before
lookup and that both valid thread histories retain their own claims.

No model output is considered human approval. Pending proposals/action IDs stay
null in terminal public output. EXP-06 does not emit awaiting_approval without
a resumable mechanism. Pause/resume auditing and successful approved submission
are deferred, not falsely marked integrated or tested.

## 6. GitHub PR audit and readiness

| Property | PR #13 / EXP-05 | PR #14 / EXP-06 |
|---|---|---|
| Published head | 3102067b495e84dce3eca53fc20be950b6caa802 | 5031fede30be5381dba107cde5dc78eb95c5ca02 |
| Base | main | feature/exp-05 |
| State | OPEN draft, unmerged | OPEN draft, unmerged |
| Scope | 11 EXP-05/support files | Five EXP-06/support files relative to EXP-05 |
| Issue linkage text | Closes #6 | Closes #5; stack explained |
| Review requests | BadrAlDhaibani, pranav-dev-28 | BadrAlDhaibani, pranav-dev-28 |
| Submitted reviews / approvals | None reported | None reported |
| Conversation / inline comments | None reported | None reported |
| GitHub checks | None reported | None reported |
| GitHub merge-state label | CLEAN | CLEAN |
| Current merge recommendation | HOLD: local fixes not published; peer review pending | HOLD: local fixes/dependency update not published; peer review pending |

GitHub CLEAN is not a security review or approval. No passing remote CI can be
claimed from an empty check list. The offline evidence in both PR descriptions
is honest about fake adapters and unverified integrations, but its counts do
not include this new, unpublished audit patch.

EXP-05 has not merged, so the stacked base remains appropriate. Merge #13 first
only after fixes and approval; then update/recheck the EXP-06 branch against
actual main and retarget #14 only when its diff contains just EXP-06. Do not
blindly retarget a stack, especially if the base was squash-merged. No retarget,
review submission, description update, commit, push, merge, reset, or stash was
performed in this audit.

## 7. Outstanding dependencies

These are not integrated/verified in the audited tree; this is not a claim that
teammates have done no work elsewhere.

- EXP-03: real grounded answer worker, prompts and live model validation.
- EXP-07: real independent reviewer, semantic evidence/fact checks, and hard
  reimbursement eligibility rules using the established adapter signature.
- EXP-08: checkpointed interrupt/resume, validated human decision, stable action
  identity, replay protection and resume audit; required before enabling writer.
- EXP-09: real validated synthetic claim tool and idempotent simulated writer.
- EXP-11: real sanitized one-record-per-request audit with atomic updates and
  clear partial-write/error recovery.
- EXP-02 additionally supplies the real retrieval/exact-ID evidence adapter.

## 8. Exact changes made

- `src/classifier.py`: noncanonical reference detection before stale fallback.
- `src/state.py`: controlled malformed-context validation.
- `src/nodes.py`: representability check for claim age and refusal/flag consistency.
- `tests/test_classifier.py`: six new classifier regression cases.
- `tests/test_state.py`: three new checkpoint-shape regression cases.
- `tests/test_routing.py`: seven new integration cases and per-node request-ID
  assertions added to the existing streamed-trace test.
- `docs/exp-05-exp-06-final-audit.md`: this audit and actual final evidence.

The existing README changes, dependencies, graph topology, privacy detector,
teammate files, and earlier handoff documents were preserved. No tests were
added solely to inflate the count.

## 9. Git status

Current branch: feature/exp-06. HEAD remains
5031fede30be5381dba107cde5dc78eb95c5ca02, whose parent is the specified EXP-05
commit 3102067b495e84dce3eca53fc20be950b6caa802. No new commits or staged files.
The six source/test files above are locally modified and this audit is untracked.
README.md remains locally modified from before the audit and is not part of it.
The current branch contains local fixes belonging to both tickets; they must
later be split/applied to their proper PR branches with user authorization.

## 10. Prioritized next actions

1. Review this local patch. With explicit authorization, publish EXP-05 fixes to
   #13 first and carry the updated dependency into #14; publish EXP-06 fixes and
   new test evidence separately. Do not merge the currently published heads.
2. Obtain Badr/Pranav's human reviews and resolve comments. Add or run agreed CI
   checks so remote verification is inspectable before merge; none was reported.
3. Merge #13 only after approval; update/recheck the stack and retarget #14 to
   main, verifying the resulting diff and checks before its review/merge.
4. For EXP-07, keep the existing reviewer adapter and two-draft Command contract.
   Implement real eligibility/grounding checks with offline fixtures first;
   leave human approval and the writer disabled until EXP-08 is verified.

Final command outputs and preservation checks follow below.

Final environment: Python 3.12.10. **302 passed, 0 failed, 0 skipped**:
98 classifier, 28 state, 28 privacy, and 148 routing cases. This is 154 EXP-05
cases plus 148 EXP-06 cases; the original 286 cases remain included and passing.

| Actual command executed | Exit | Actual result |
|---|---|---|
| `.\.venv\Scripts\python.exe -m pytest -q` | 0 | 302 passed in 4.03s |
| `.\.venv\Scripts\python.exe -m pytest tests/test_classifier.py tests/test_state.py tests/test_privacy.py tests/test_routing.py -v` | 0 | 302 passed in 4.04s |
| `.\.venv\Scripts\python.exe -m ruff check .` | 0 | All checks passed! |
| `.\.venv\Scripts\python.exe -m ruff format --check .` | 0 | 10 files already formatted |
| `.\.venv\Scripts\python.exe -m mypy src --strict` | 0 | Success: no issues found in 6 source files |
| `.\.venv\Scripts\python.exe -m pip check` | 0 | No broken requirements found. |
| `git diff --check` | 0 | Passed; Windows LF/CRLF advisories only |

Actual `git status` output (exit 0):

```text
On branch feature/exp-06
Your branch is up to date with 'origin/feature/exp-06'.

Changes not staged for commit:
  (use "git add <file>..." to update what will be committed)
  (use "git restore <file>..." to discard changes in working directory)
	modified:   README.md
	modified:   src/classifier.py
	modified:   src/nodes.py
	modified:   src/state.py
	modified:   tests/test_classifier.py
	modified:   tests/test_routing.py
	modified:   tests/test_state.py

Untracked files:
  (use "git add <file>..." to include in what will be committed)
	docs/exp-05-exp-06-final-audit.md

no changes added to commit (use "git add" and/or "git commit -a")
```

Final preservation checks: file-hash comparison confirmed 37 previously present
files unchanged, including README.md and dependency files; no files were removed.
Exactly the six source/test files and this new audit changed. Credential-pattern,
non-example-email, and trailing-whitespace scans passed on those seven files.
The index is empty and HEAD is unchanged. Final read-only GitHub queries again
confirmed both original PR heads, draft/unmerged status, two requested reviewers,
zero submitted reviews/comments, and zero reported checks. No GitHub PR content
or review was modified.
