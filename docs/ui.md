# EXP-10 — Streamlit interface

## Run locally (Python 3.12)

From the repository root, activate the team's virtual environment. Ensure `streamlit` has an exact version in the shared `requirements.txt` (use the team's existing version if present; otherwise `streamlit==1.45.1` is the proposed pin). Install that version. Ensure `tests/fixtures/mock_graph_results.json` from the shared data pack is present.

```bash
python -m unittest discover -s tests -p "test_ui_adapter.py" -v
python -m streamlit run app.py
```

Default mode is mock. No AWS or EXP-09 code is needed. The adapter uses the shared fixture response shapes; mock results are not real model outputs or writes. Try meal limit, Show EXP001, Submit EXP001 (approve/reject separately), Submit EXP002, Simulate tool failure, stock price, a follow-up about the receipt, and New conversation. Confirm the input is disabled while paused, buttons disappear after a decision, and no duplicate turn is added by refreshing/rerunning the app. Check masking with `qa@example.invalid` and `(416) 555-0100`. Mock tests are not end-to-end evidence.

## Files
- `app.py`: Streamlit display and user controls.
- `src/ui_adapter.py`: mock adapter, lazy real adapter, validation, masking and session helpers.
- `tests/test_ui_adapter.py`: standard-library unit tests for the adapter and session helpers.

## Real integration (Person 2)

Confirm that `src.graph` exports `run_workflow(message, thread_id)` and `resume_workflow(decision, thread_id, action_id)`. If exported elsewhere, adjust the two lazy imports in `RealWorkflow` only. The public response requires request_id, route, outcome, answer, sources, trace, action_id, proposal. Paused results contain claim_id, amount, description; terminal results have null action_id/proposal. On resume the request ID remains the same. The UI sends `approve` or `reject` and does not execute a write itself. The graph owns durable checkpointing, approval authorization and write idempotency. Start in a fresh process:

```bash
EXPENSEGUARD_MODE=real python -m streamlit run app.py
```

Test with the actual integrated graph before claiming R-13 is fully complete. This local demo does not provide authentication, real payments, or durable UI session history across browser reloads. Graph checkpointing is Person 2's responsibility. The mock supports only selected sample requests. The defensive UI email/phone mask is not a replacement for the shared pre-model privacy gate.
