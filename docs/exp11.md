# EXP-11 — Audit logging and privacy

## Setup and usage
Run from the repository root with Python 3.12. Standard library only. The two shared test fixtures (`tests/fixtures/audit_states.json`, `tests/fixtures/privacy_cases.json`) come from the original data pack. `sample_log.jsonl` is the existing illustrative sample; it is not evidence of an integrated run.

```bash
python -m unittest discover -s tests -p "test_audit.py" -v
```

`src.audit.write_log(state)` accepts the internal graph state with `request_id`, `masked_message`, `route`, `documents` (list of dicts with `id`) and `outcome`. It returns `None` and writes to `runtime/audit.jsonl`. Use `log_path=` in tests. Only timestamp (UTC), request ID, masked message, route, unique retrieved IDs and outcome are persisted. No raw document content, prompt or arbitrary state fields are written. The local mask handles the supplied email/phone fixtures and common credential patterns; this is not a comprehensive personal data or secret detector.

## Integration (Person 2)
Call `write_log` once at the pending approval boundary and again at the terminal outcome (also for refusals and failures). Use the same internal request ID, original masked message and route after resume. The logger preserves the original timestamp and message and combines retrieved IDs, with one line per request. Repeated terminal outcomes are no-ops; conflicting terminal outcomes raise `AuditDataError`. Pass `mask=mask_pii` if using the shared graph privacy helper. The local defensive mask is always applied. The graph must mask inputs **before any model call**; logging cannot retroactively protect a model input. Catch `AuditDataError` or `AuditIOError` and report a readable audit failure rather than claiming success. Do not repeatedly attempt a failing audit node. Do not retry a side-effect merely because logging failed. The logger is not an approval mechanism.

## Git exclusions
Append missing patterns to the existing `.gitignore` (coordinate shared paths; never replace teammates' patterns):

```gitignore
.venv/
__pycache__/
*.pyc
runtime/
chroma_db/
chroma_store/
chroma_data/
.env
.env.*
!.env.example
.aws/
credentials
credentials.json
```

Confirm the actual Chroma persistence directory with Person 1 and ignore it too. Never commit AWS keys, secrets or account numbers. Keep the safe root `sample_log.jsonl` tracked; update it with sanitized actual output during integration. This atomic JSONL rewrite is for a local single-process demo, not a concurrent production audit store.
