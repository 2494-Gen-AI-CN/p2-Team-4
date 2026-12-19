Run from the project root: `python -m unittest discover -s tests -p "test_tools.py" -v`.

- `lookup_claim(claim_id)` reads `data/claims.csv`, returns typed claim fields or None for an absent ID. Malformed data raises ToolDataError (ValueError); I/O failures raise OSError subclasses.
- `submit_claim(claim_id, action_id, approved=False)` returns status, action_id, message. Statuses proposed: completed, rejected, escalated. Only an exact True approval from validated graph state allows a write. Same action and claim returns original success; new action on already submitted claim or action-ID collision is rejected. Invalid claim/action escalates. I/O or invalid persisted records raise errors for graph handling. No actual payment.
- Optional keyword-only paths support temporary files for tests. Default runtime/submissions.jsonl must be ignored by Git. Atomic replacement prevents partially written files; the prototype assumes a single process, not concurrent production writes.
- The graph owns eligibility checks, approval identity and authorization; the write tool must not be exposed directly to the LLM. The approval boolean is a defense-in-depth check, not standalone authentication.
- Uses only Python standard library. No AWS calls. Confirm the status meanings with Person 2 before integration.
- Use the shared data pack; do not regenerate the existing claims CSV.
