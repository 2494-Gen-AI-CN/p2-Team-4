# EXP-09 — Business records and simulated submissions

Run from the project root with Python 3.12. The tools use the standard library and make no network calls or payments. Keep the shared `data/claims.csv` and test fixtures unchanged.

## Claim lookup and CAD amounts

`lookup_claim(claim_id, *, claims_path=None)` returns a new dictionary for an existing claim or `None` for a missing ID. It validates the whole CSV. Each record contains `claim_id`, `category`, `amount`, `receipt_present` and `days_since_expense`.

The CSV reader parses CAD amounts with `Decimal` first. Values must be finite, nonnegative and representable in whole cents. The returned `float` must preserve the exact input value both when converted back through its normal string representation and when displayed to two decimal places. For example, `35`, `35.50` and `0.01` work. `35.501` and `9007199254740993` raise `ToolDataError`. This keeps the numeric graph and UI contract. The float is for passing and displaying an amount, without any new monetary calculations.

## Submission contract

```python
submit_claim(
    claim_id, action_id, approved=False, *, approved_claim=None,
    claims_path=None, submissions_path=None,
)
```

The graph owns eligibility, identity, thread/action matching and one-use human authorization. Keep this writer private to trusted application code. A caller who can supply arbitrary Python arguments could fabricate both the flag and the facts.

- Every call requires `approved is True` and a nonblank string action ID. An unapproved decision returns `rejected`. An invalid action ID escalates.
- Every **new** submission also requires the full five-field snapshot from the approved checkpoint. A partial proposal, wrong types, extra fields, a missing record or a mismatch escalates without adding a row. The default `None` lets a legacy call receive a controlled result. It cannot authorize a new write.
- For an already completed action and claim, a call with explicit approval returns the same success without another write, even if the CSV has since changed. Reusing the action for another claim or a different action for an already submitted claim returns `rejected`.
- Results contain `status`, `action_id` and `message`. Malformed claim or ledger data raises `ToolDataError` and storage failures raise `OSError` subclasses for the graph to handle. A successful row retains `claim_id`, `action_id`, `status` and the UTC `timestamp`.

This isolated example simulates the graph's approval boundary using a temporary ledger.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from src.tools import lookup_claim, submit_claim

with TemporaryDirectory() as folder:
    ledger = Path(folder) / "submissions.jsonl"
    facts = lookup_claim("EXP001")  # Capture when preparing the proposal.
    denied = submit_claim("EXP001", "A1", approved=False,
                          approved_claim=facts, submissions_path=ledger)
    assert denied["status"] == "rejected" and not ledger.exists()
    missing = submit_claim("EXP001", "A2", approved=True, submissions_path=ledger)
    assert missing["status"] == "escalated" and not ledger.exists()

    # In the graph, only the matching explicit human approval reaches this call.
    saved = submit_claim("EXP001", "A3", approved=True,
                         approved_claim=facts, submissions_path=ledger)
    assert saved["status"] == "completed"
```

## Graph integration

EXP-08 on main now binds the one-use approval to the thread, request, action and all five validated facts. On approval, `WorkflowNodes.action` rechecks the authoritative claim and forwards a copy of the approved checkpoint facts as `approved_claim`. The public proposal alone is insufficient. A change during the pause stops the request before the writer. The writer checks the snapshot again under its lock to catch changes after graph validation.

If facts change, start a fresh review and obtain new approval. For uncertain storage outcomes, reconcile the original action before attempting any further submission. Never automatically retry an uncertain write.

## Concurrency and limits

`src.tools.CLAIM_WRITE_LOCK` is one module-level `threading.Lock` shared by Streamlit sessions in a **single Python process**. The small demo serializes submissions even across different test paths. Every caller reads the ledger, checks action and claim uniqueness, validates the snapshot, stages a temporary file, rechecks the CSV and calls `os.replace` under the same lock. Failure before replacement leaves the prior ledger intact and the temporary file is cleaned up. The default `runtime/submissions.jsonl` is Git-ignored.

Keep the CSV read-only during a run. Any in-process CSV writer must use `with CLAIM_WRITE_LOCK:` from the same `src.tools` module around its entire update. Release the lock before calling `submit_claim` because the lock is non-reentrant. The second lookup catches changes visible before the final read. External editors and other processes can still change the CSV between that read and replacement. The lock does not coordinate separate processes, and a snapshot cannot detect a change that was subsequently reverted.

EXP-11 uses a separate lock for audit updates. The two files do not form a single transaction.

## Regression tests

```bash
python -m unittest discover -s tests -p "test_tools.py" -v
```

Tests use temporary directories and inspect persisted JSONL rows. The original submission helper now captures typed facts before the calls to model checkpointed approval. Its original assertions still apply. The suite covers amount validation, missing and stale approvals, changes during staging, replay, replacement failure and synchronized two-thread submissions. The 28 tool tests passed, including rejection of malformed ages containing numeric separators. The separate EXP-12 integration suite verifies both changed-fact checks with the actual graph and temporary files.
