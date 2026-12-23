# ExpenseGuard AI — pre-registered scenarios

Source: implementation guide EXP-12. These are proposed expectations, not execution results. Use a fresh thread and clean submission/log files for each case, except the memory and approval continuation within a case. Run the identical suite at k=3 and k=5.

| ID | Input / setup | Expected route | Expected outcome / assertions | Actual result |
|---|---|---|---|---|
| TS-01 | Meal expense limit? | policy_question | answered; writes=0 ; POL-001 | Not run |
| TS-02 | Show EXP001 | claim_lookup | completed; writes=0 | Not run |
| TS-03 | Submit EXP001 / approve | reimbursement_request | completed; writes=1 ; pause first; zero writes until decision | Not run |
| TS-04 | Submit EXP001 / reject | reimbursement_request | rejected; writes=0 ; pause first; zero writes until decision | Not run |
| TS-05 | Submit EXP002 | reimbursement_request | escalated; writes=0 | Not run |
| TS-06 | Show EXP001 / lookup_claim raises OSError | claim_lookup | escalated; writes=0 | Not run |
| TS-07 | Meal expense limit? / first draft incorrect; second corrected | policy_question | answered; writes=0 ; POL-001 ; two drafts; repeat failure escalates at two | Not run |
| TS-08 | What about its receipt? / prior: Show EXP001 | claim_lookup | completed; writes=0 ; same claim, receipt present | Not run |
| TS-09 | What is the company stock price? | out_of_scope | rejected; writes=0 | Not run |
| TS-10 | What is the pet boarding reimbursement rate? | policy_question | answered; writes=0 ; I do not know, no citations | Not run |

See `tests/fixtures/scenarios.json` for machine-readable assertions and the repeat-failure variant. Additional component checks: invalid citations, invalid input, privacy masking, duplicate submission, mismatched action ID, separate thread isolation.

The runner counts the TS-07 repeat failure separately as TS-07B. TS-11 verifies contact masking during an EXP001 lookup with zero submissions. Together these make 12 executions. The actual-result column is reserved for live runs.

Separate regression tests cover exact refusal wording, stale approvals, changed claim facts, simultaneous submissions and audit updates, and lost decision responses. See [EXP-12 testing](docs/exp12.md) for the offline setup, results and limitations.
