# EXP-10 — Streamlit interface

## Run locally

Use Python 3.12 from the repository root. Install the pinned dependencies with `python -m pip install -r requirements.txt` in an activated project environment and keep `tests/fixtures/mock_graph_results.json` available.

```powershell
$env:EXPENSEGUARD_MODE = "mock"
python -m streamlit run app.py
```

Mock mode is the default. It uses fictional responses without model calls or submission writes. Try a meal-limit question, `Show EXP001`, `What about its receipt?`, `Submit EXP001`, `Submit EXP002`, `Simulate tool failure` and a stock-price question. For approval and rejection, start separate requests. A Streamlit rerun should preserve the same history, and **New conversation** gives the session a new thread ID.

## Real mode and runtime ownership

Configure the named profile, region, telemetry settings and policy store in the [integration guide](integration.md). Start a fresh process.

```powershell
$env:EXPENSEGUARD_MODE = "real"
python -m streamlit run app.py
```

`app.py` creates a single `RealWorkflow` in `st.session_state.expenseguard_backend`. Each browser session owns its runtime. Reruns and decisions use the same runtime. Avoid a process-global cached runtime because checkpoints and authorization are session-specific. The graph imports happen only when constructing a real backend. Missing dependencies or configuration show a fixed setup error and stop real mode.

`RealWorkflow(runtime)` accepts a configured runtime. By default it calls `src.graph.build_adapters()`, which delegates to EXP-29's `src.runtime.build_adapters()`. Real launch requires that module alongside the tools and audit logger, AWS profile and region, authorized model access and an ingested policy store. Follow [the live setup](integration.md#3-prepare-a-separate-live-test-checkout) before launch. Live ingestion and model calls can incur charges.

EXP-08 retains pending approvals in memory and forwards verified facts to the writer after revalidation. The UI never constructs those facts. A lost response can be reconciled through `WorkflowRuntime.get_approval_status` using the original thread, request and action IDs. Only confirmed completed or rejected decisions have receipts. A missing receipt leaves the decision uncertain. Do not resubmit. A restart or lost browser session can discard this state.

## UI behavior and shared contracts

- The public response keeps `request_id`, `route`, `outcome`, `answer`, `sources`, `trace`, `action_id` and `proposal`. The request ID stays constant on resume. An awaiting reimbursement has an action ID and a proposal containing claim ID, amount and description. Terminal responses have null action ID and proposal.
- A classification failure may return `route=None` only with `outcome="escalated"`. The UI displays **Unclassified** and the sanitized explanation. `out_of_scope` remains a separate routing decision. EXP-11 preserves this null route in JSON.
- The adapter uses EXP-05's `src.privacy.mask_pii` when available and keeps the local email and North American phone check for independent operation and existing demo formats. Unicode nonbreaking spaces around hyphens are supported. The same masked input goes to the backend and history. Answers, sources, traces and proposal text are masked before display. A masking error stops transmission. The UI also masks common credential assignments, bearer tokens and recognized access key IDs before transmission and display. Keep credentials out of chat.
- When a decision response is lost or invalid, the UI disables new requests and replaces both decision buttons with **Check approval status**. This reads the receipt for the original thread, request and action. A matching terminal reimbursement result updates the existing turn, clears pending state and restores the composer. Missing or mismatched evidence leaves the decision pending. Contact the project team if status remains unavailable. Avoid resubmitting the claim.

## Verification

```bash
python -m unittest discover -s tests -p "test_ui_adapter.py" -v
python -m py_compile app.py src/ui_adapter.py
```

`tests/test_ui_adapter.py` runs independent adapter, mock, rendering and lost-response tests. `RecoveryTests` uses a backend double with a temporary ledger and read-only receipts. The three `OfflineGraphTests` require the EXP-08 graph, its pinned packages and EXP-09 tools importable alongside the UI. They report a dependency skip on the standalone branch. Run the same command in a combined checkout or with those modules on the Python import path.

The offline graph tests require native approved snapshots. The separate EXP-12 integration suite exercises the actual runtime receipt lookup through the UI adapter, including lost approval and rejection responses. All 32 UI tests passed in the combined offline checkout.

## Live UI results

On 2026-12-23 a real browser session on `cd6aee5` in `us-east-1` passed 17 checks. The meal answer cited POL-001 and gave CAD 40. EXP001 showed CAD 35 and a receipt. The receipt follow-up worked only in the original conversation. A new conversation asked for clarification. EXP002 escalated, a stock-price request was rejected, a pet-boarding question returned exactly `I do not know` without citations, and EXP999 produced a friendly missing-claim message.

The local files confirmed 12 unique requests across 15 audit states. Three paused requests each updated their original row. Rejection left the ledger empty. Approval created one simulated EXP001 record. A new action for the same claim could reach approval but was rejected at submission, leaving one record. Synthetic email and phone values were masked in the displayed history and audit. This check used one browser session and a single writer. The offline tests cover additional sessions and lost-response recovery.
