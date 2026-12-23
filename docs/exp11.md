# EXP-11 — Audit logging and privacy

## Usage and graph integration

From the project root, use Python 3.12. The logger uses the standard library and picks up the shared EXP-05 privacy helper when available.

`src.audit.write_log(state, *, log_path=None, mask=None)` returns `None` on success. Supply the internal graph state with `request_id`, `masked_message`, `route`, `documents` (a list of dictionaries containing `id`) and `outcome`. Each line in `runtime/audit.jsonl` contains exactly six fields: `timestamp`, `request_id`, `message`, `route`, `retrieved_ids` and `outcome`. The timestamp is UTC. Document IDs come from retrieved documents in first-seen order. Document contents, prompts and extra state fields stay out of the file.

EXP-29 binds `src.audit.write_log` to the configured path as `WorkflowAdapters.write_log`. The EXP-08 `WorkflowNodes.audit_pending` and `WorkflowNodes.audit` methods already send internal state and expect `None`. Keep the same request ID and route across resume. The graph remains responsible for masking before model calls and handling audit errors. An audit failure after submission requires checking the original action before any further submission. The log cannot authorize a payment or confirm an approval by itself.

## Concurrency and record updates

`AUDIT_WRITE_LOCK` is a module-level `threading.Lock` dedicated to the audit file. The logger validates and masks the incoming data before entering the lock. Inside the lock it reads the latest file, validates existing rows and transitions, updates the record by request ID, and saves the file. A return or exception releases the lock automatically.

All threads using this logger in one Python process share the lock, including Streamlit sessions. The lock also serializes calls targeting different test paths. Independent processes and external file editors do not share it. Use a single writer process for this demo.

- A new request gets one record. When a request moves from `awaiting_approval` to a terminal outcome, the logger keeps the original UTC timestamp and masked message, merges unique document IDs and updates the outcome in the same row.
- Once a request has a terminal outcome, a duplicate of that outcome or a stale pending update leaves the row intact. Conflicting terminal outcomes and changes of route raise `AuditDataError`.
- A classification failure may have `route=None` only with `outcome="escalated"`. The logger writes JSON `null` and accepts that same combination when reading the log. An explicit `out_of_scope` rejection remains a separate route. Unknown routes, wrong types and other null-route combinations raise `AuditDataError`.

The logger stages the entire JSONL file in the same directory, flushes and syncs it, then uses `os.replace`. If writing, syncing or replacing fails, the previous file remains available and the temporary file is cleaned up. Storage errors surface as `AuditIOError`. Atomic replacement protects file completeness. The lock prevents a concurrent caller from overwriting newer records with an older copy.

## Privacy and existing logs

An optional `mask=` callback can provide additional masking. Its output always goes through the logger's own checks before persistence. The logger uses `src.privacy.mask_pii` when installed and retains the EXP-10 defensive email and North American phone patterns for standalone use. They handle Unicode horizontal whitespace around separators. The audit-specific rules also redact common credential assignments (including quoted JSON keys and values), access key patterns and bearer tokens. This coverage is limited to recognized formats. Keep identifiers stable and free of sensitive data.

A masking exception or invalid return value raises a sanitized `AuditDataError` before saving. Every existing message must also pass the current masking rules. If an older message would now be redacted, the logger stops with an error and leaves the original file intact. The old file may still contain sensitive information. The logger performs no automatic migration.

To recover, pause writers and keep the original private. Review a separate restricted copy locally, apply the stronger masking to affected messages, and verify record counts, unique IDs, timestamps, routes, retrieved IDs and outcomes before replacing the working copy. Keep raw historical data out of Git and shared diagnostics. Resume logging only after the corrected copy passes validation.

## Regression tests

```bash
python -m unittest discover -s tests -p "test_audit.py" -v
python -m unittest discover -s tests -p "test_audit.py" -k test_concurrent_ -v
python -m py_compile src/audit.py
git check-ignore -v runtime/audit.jsonl
```

The tests use temporary directories and inspect saved JSONL. Concurrent callers synchronize at a barrier before entering the logger. Repeat the second command to exercise different thread schedules. Run the full suite with EXP-05 importable to check shared masking as well as the forced fallback. The suite also checks the original `tests/fixtures/audit_states.json`, `tests/fixtures/privacy_cases.json` and illustrative `sample_log.jsonl`. The root sample is separate from actual runtime output. The repository ignores `runtime/`, including temporary audit files.

All 33 audit tests passed in the combined offline checkout. EXP-12 also checks pending and terminal audit rows against real EXP-08 callbacks. Only the runtime receipt can confirm a lost response in the same session. An invalid or mismatched resume rejected before graph execution creates no new request record.
