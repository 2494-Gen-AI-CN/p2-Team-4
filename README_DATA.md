# ExpenseGuard AI — shared data pack

The merged repository includes the fictional source data and the deterministic fixtures. Use [the application guide](README.md) for setup. Ingest only `data/policies.json`. Test fixtures belong in isolated tests and must stay out of the working policy collection.

## Inventory and ownership
| Path | Purpose | Main user |
|---|---|---|
| data/policies.json | 24 policy documents; id, category, content | Person 1 |
| data/claims.csv | 25 clean synthetic claims | Person 3; shared |
| tests/fixtures/sample_documents.json | 5 retrieved mock chunks with stable IDs | Persons 1–2 |
| tests/fixtures/sample_claims.json | 5 typed fixed claim records | All |
| tests/fixtures/retrieval_questions.json | 12 labeled questions (11 supported, 1 unsupported) | Person 1 |
| tests/fixtures/worker_cases.json | Mock grounded output, citation and schema errors | Persons 1–2 |
| tests/fixtures/classifier_cases.json | Routing and follow-up fixtures | Person 2 |
| tests/fixtures/reviewer_cases.json | Review outcomes and retry fixtures | Person 2 |
| tests/fixtures/approval_cases.json | Approval, rejection and replay tests | Persons 2–3 |
| tests/fixtures/claim_expectations.json | Expected eligibility for all 25 claims | Persons 2–3 |
| tests/fixtures/invalid_claims.json, tests/fixtures/invalid_csv/ | Deliberately malformed test data, kept separate | Person 3 |
| tests/fixtures/mock_graph_results.json | UI response dictionaries for all outcomes | Person 3 |
| tests/fixtures/privacy_cases.json, tests/fixtures/audit_states.json | Masking and one-line-per-request tests | Persons 2–3 |
| tests/fixtures/scenarios.json, [scenarios.md](scenarios.md) | Ten base cases plus the repeated failure and privacy cases in EXP-12 | All |
| sample_log.jsonl, [sample_run.md](sample_run.md) | Illustrative log and a separate sanitized trace from live acceptance | Person 3 |
| [evaluation.md](evaluation.md) | Measured k=3 and k=5 comparisons, scoring limitations and recommendation | Person 1 |
| docs/policies.md | Data provenance and example questions | Person 1 |

## Frozen rules
- Meal max CAD 40; hotel max CAD 200 for one night; inclusive limits.
- All claims require receipts and must be within 30 days inclusive. Alcohol rejected. Over-limit, missing receipt, late and invalid claims escalate. Eligible claims pause for human approval.
- No transport cap is specified. No real payments. Zero is allowed under the ticket’s nonnegative rule.
- CSV booleans are lowercase `true`/`false`; parse explicitly, not `bool(string)`. Amounts are CAD numbers, days are integers. EXP999 is deliberately absent.
- The first five rows match the implementation ticket contract exactly. Additional rows exercise boundaries and failures.
- Mock outputs are test inputs. Keep runtime logs, submissions, usage records and the vector store out of Git. The guides above summarize the measured results.
- Privacy fixtures use a reserved example domain and fictional 555-0100 number solely to test masking. No real personal data is included.

Source: ExpenseGuard_AI_Implementation_Tickets.pdf (page 2, EXP-01–12) and Project_2_Requirements.pdf. Synthetic data created for this project; no external data or licenses needed.
