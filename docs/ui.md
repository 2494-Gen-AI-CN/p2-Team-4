# EXP-10 — Streamlit interface

## Run locally

Use Python 3.12 from the repository root. Activate the project environment with the pinned Streamlit dependency and keep `tests/fixtures/mock_graph_results.json` available.

```powershell
$env:EXPENSEGUARD_MODE = "mock"
python -m streamlit run app.py
```

Mock mode is the default. It uses fictional responses without model calls or submission writes. Try a meal-limit question, `Show EXP001`, `What about its receipt?`, `Submit EXP001`, `Submit EXP002`, `Simulate tool failure` and a stock-price question. For approval and rejection, start separate requests. A Streamlit rerun should preserve the same history, and **New conversation** gives the session a new thread ID.

## Real mode and runtime ownership

After installing the graph dependencies and configuring the team adapters, start a fresh process.

```powershell
$env:EXPENSEGUARD_MODE = "real"
python -m streamlit run app.py
```

`app.py` creates a single `RealWorkflow` in `st.session_state.expenseguard_backend`. Each browser session owns its runtime. Reruns and decisions use the same runtime. Avoid a process-global cached runtime because checkpoints and authorization are session-specific. The graph imports happen only when constructing a real backend. Missing dependencies or configuration show a fixed setup error and stop real mode.

`RealWorkflow(runtime)` accepts an already configured EXP-08 runtime. With no argument it expects Person 2's proposed `src.graph.build_adapters()` factory and creates `WorkflowRuntime(build_adapters())`. The published EXP-08 revision `3dd912e` has `WorkflowRuntime` and `WorkflowAdapters`. The configured factory, snapshot forwarding and status lookup are still pending.

### Person 2 integration

1. In `src/graph.py`, provide `build_adapters() -> WorkflowAdapters` using the team's configured classifier, retrieval, exact policy lookup, generation, claim lookup, submission, audit and reviewer callbacks. The constructor pattern below uses illustrative callback names. Check configuration before returning the adapters.

```python
def build_adapters() -> WorkflowAdapters:
    return WorkflowAdapters(
        classifier=classifier,
        retrieve_documents=retrieve_documents,
        get_policy_documents=get_policy_documents,
        generate_answer=generate_answer,
        lookup_claim=lookup_claim,
        submit_claim=submit_claim,
        write_log=write_log,
        reviewer=reviewer,
    )
```

2. In `src/approval.py`, keep the existing `WorkflowRuntime.run(message, thread_id)` and `resume(decision, thread_id, action_id)` lifecycle. The runtime's in-memory checkpointer retains the pending request until the matching human decision. Bind the one-use grant in `ApprovalSession._allow` and `consume` to the complete checkpoint facts, request ID and action ID under the original thread. Keep the proposal, eligibility and authorization checks. Use a copy of the verified claim ID, category, amount, receipt presence and expense age captured before the pause.

3. In `src/nodes.py`, extend `Submitter.__call__` and writer doubles with the keyword-only `approved_claim: ClaimFacts` parameter. In `WorkflowNodes.action`, after consuming the matching grant, send the verified checkpoint facts to the EXP-09 writer (commit `a488cc0`).

```python
raw = _call(
    self.adapters.submit_claim,
    "The simulated writer failed; manual reconciliation is required.",
    state["facts"]["claim_id"],
    state["action_id"],
    approved=True,
    approved_claim=state["facts"],
)
```

Keep the existing acknowledgment checks and propagate escalation. Changed facts require fresh review and approval. The UI never builds an approved snapshot from the visible proposal or a fresh lookup.

4. In `src/approval.py`, add `WorkflowRuntime.get_approval_status(thread_id, request_id, action_id)`. Keep a session-local dictionary initialized in `__init__`. In `resume`, save the key from the matching pending checkpoint before invoking the graph. Under the same thread lock, retain a copy of the confirmed terminal public result before returning it to the caller. Preserve the existing checkpoint cleanup in `_finish`. Only record an outcome when it is authoritative. An uncertain writer acknowledgment must remain unconfirmed until reconciled.

```python
# In __init__
self._receipts = {}

# In resume, after matching the pending action and before graph invocation
key = (thread_id, pending["request_id"], action_id)

# After graph completion, for a verified terminal decision
result = self._finish(final)
self._receipts[key] = deepcopy(result)
return result

# New read-only method on WorkflowRuntime
def get_approval_status(self, thread_id, request_id, action_id):
    with self._lock(thread_id):
        result = self._receipts.get((thread_id, request_id, action_id))
        if result is None:
            return None
        return {
            "thread_id": thread_id,
            "request_id": request_id,
            "action_id": action_id,
            "result": deepcopy(result),
        }
```

The lookup returns `None` for missing, pending or uncertain outcomes. It must never resume the graph or call the writer. The outer receipt carries the original action ID because the terminal workflow result clears its action ID. A missing checkpoint, generic audit line or caught exception cannot establish completion. This supports recovery after a lost UI response within one running session. A server restart or lost browser session can discard this state.

## UI behavior and shared contracts

- The public response keeps `request_id`, `route`, `outcome`, `answer`, `sources`, `trace`, `action_id` and `proposal`. The request ID stays constant on resume. An awaiting reimbursement has an action ID and a proposal containing claim ID, amount and description. Terminal responses have null action ID and proposal.
- A classification failure may return `route=None` only with `outcome="escalated"`. The UI displays **Unclassified** and the sanitized explanation. `out_of_scope` remains a separate routing decision. EXP-11 should preserve the null route in JSON and apply the same validation when writing and reading logs.
- The adapter uses EXP-05's `src.privacy.mask_pii` when available and keeps the local email and North American phone check for independent operation and existing demo formats. Unicode nonbreaking spaces around hyphens are supported. The same masked input goes to the backend and history. Answers, sources, traces and proposal text are masked before display. A masking error stops transmission. EXP-11 should use the shared masker at its own boundary and retain its secret redaction.
- When a decision response is lost or invalid, the UI disables new requests and replaces both decision buttons with **Check approval status**. This reads the receipt for the original thread, request and action. A matching terminal reimbursement result updates the existing turn, clears pending state and restores the composer. Missing or mismatched evidence leaves the decision pending. Contact the project team if status remains unavailable. Avoid resubmitting the claim.

## Verification

```bash
python -m unittest discover -s tests -p "test_ui_adapter.py" -v
python -m py_compile app.py src/ui_adapter.py
```

`tests/test_ui_adapter.py` runs independent adapter, mock, rendering and lost-response tests. `RecoveryTests` uses a backend double with a temporary ledger and read-only receipts. The three `OfflineGraphTests` require the EXP-08 graph, its pinned packages and EXP-09 tools importable alongside the UI. They report a dependency skip on the standalone branch. Run the same command in a combined checkout or with those modules on the Python import path.

The offline tests use the actual runtime, checkpoints and simulated writer, block network connections and isolate the CSV and ledger in temporary directories. They inject deterministic providers and a test-only factory. For the older graph call, a test adapter captures pre-pause facts from the graph's pending state and passes them to the writer. This bridge tests the snapshot contract and stays out of the application. Live Bedrock, the team's configured adapter factory and runtime-backed receipt recovery require separate integration verification.
