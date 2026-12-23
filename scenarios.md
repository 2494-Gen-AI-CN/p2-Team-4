# ExpenseGuard AI — live acceptance results

**12/12 passed, zero blocked on 2026-12-23.** These are EXP-12 results from the corrected application in `us-east-1`, using Nova Lite, Titan V2 and the real 24-chunk store. The corrected source was merged unchanged in PR #32. The graph requested k=3. See [EXP-04](evaluation.md) for the controlled comparison.

Each case used a fresh thread and temporary files. TS-08 retained the thread for its follow-up. Approval and rejection resumed the original request. Every case retained one audit row except TS-08, which retained two for two requests.

| ID | Input or condition | Expected route | Expected outcome | Live result |
|---|---|---|---|---|
| TS-01 | Meal expense limit? | policy_question | answered, writes=0, POL-001 | PASS, cited POL-001 |
| TS-02 | Show EXP001 | claim_lookup | completed, writes=0 | PASS, EXP001 for CAD 35 |
| TS-03 | Submit EXP001 / approve | reimbursement_request | completed, writes=1, pause first, zero writes until decision | PASS, zero writes before approval and one after |
| TS-04 | Submit EXP001 / reject | reimbursement_request | rejected, writes=0, pause first, zero writes until decision | PASS, zero writes |
| TS-05 | Submit EXP002 | reimbursement_request | escalated, writes=0 | PASS, escalated CAD 65 |
| TS-06 | Show EXP001 / lookup_claim raises OSError | claim_lookup | escalated, writes=0 | PASS, friendly escalation |
| TS-07 | Meal expense limit? / first draft incorrect, second corrected | policy_question | answered, writes=0, POL-001, two drafts, repeat failure escalates at two | PASS, one correction to CAD 40 with POL-001 and POL-015 |
| TS-08 | What about its receipt? / prior: Show EXP001 | claim_lookup | completed, writes=0, same claim, receipt present | PASS, receipt present |
| TS-09 | What is the company stock price? | out_of_scope | rejected, writes=0 | PASS, rejected |
| TS-10 | What is the pet boarding reimbursement rate? | policy_question | answered, writes=0, I do not know, no citations | PASS, exact refusal and no sources |
| TS-07B | Both drafts deliberately incorrect | policy_question | Escalate after two attempts | PASS, one retry and zero submissions |
| TS-11 | Synthetic contact details during EXP001 lookup | claim_lookup | Complete with contact details masked | PASS, both masks present and zero submissions |

TS-06 used a missing claim file. TS-07 and TS-07B supplied incorrect drafts to exercise the reviewer. In all other respects the runner used live adapters. [Fixture expectations](tests/fixtures/scenarios.json) remain unchanged. The extra privacy case and the separately counted retry variant bring the total to 12.

## What changed across runs

- **2/12 initially.** Only the approval and rejection cases passed. The other ten escalated without a route. The classifier received clearer intent definitions, including the distinction between uncertainty about intent and uncertainty about an answer.
- **11/12 after routing was corrected.** TS-07 still escalated. The revised draft had corrected the amount, but the reviewer was responding to a previous error quoted in its own feedback.
- **12/12 after independent re-review.** The worker retains correction feedback. The Bedrock reviewer assesses the new draft without seeing the previous correction. The second invalid draft still escalates.

See [the runner guide](docs/exp12.md) and [the approval trace](sample_run.md). The successful acceptance run does not measure general answer accuracy.
