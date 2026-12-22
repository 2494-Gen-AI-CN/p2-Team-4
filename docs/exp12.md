# EXP-12 — Scenario testing

Run commands from the repository root with Python 3.12. The same ten fixture cases, TS-07B repeat failure and TS-11 privacy check run in every mode. Keep the datasets, fixture expectations and case order fixed.

## Choose an execution mode

| Mode | What runs | What the result establishes |
|---|---|---|
| `mock` | Independent `MockBackend` with shared sample responses | Scenario assertions, reporting and simulated approvals work without graph imports or AWS. |
| `offline` | `RealBackend` with the published LangGraph runtime, reviewer rules, tools and audit logger | Actual routing, interrupts, retries and file writes with deterministic substitutes for classification, retrieval, generation and the reviewer's model call. |
| `real` | `RealBackend` with adapters from `src.graph.build_adapters()` | Requires live configuration and explicit permission to incur costs. The current published graph lacks this factory. |

### Standalone branch

```bash
python -m unittest discover -s tests -p "test_scenarios.py" -v
python tests/test_scenarios.py --mode mock
```

The 15 methods include the original five, seven answer checks and three reporting checks. TS-10 compares the original answer directly with `I do not know`. Extra text, case changes, whitespace, citations or writes fail. Only `expected_answer_contains` uses a case-insensitive substring search.

### Combined offline checkout

Use a separate disposable directory so that the tests and reports never touch demo storage. Copy EXP-12's current tests, fixtures, data and `sample_log.jsonl` into it. Add the following files from the published commits, preserving paths. No branch merge is needed.

| Source | Files |
|---|---|
| EXP-08 `3dd912ed1bef5e179264722848d007dcbd07c52b` | `src/` modules for graph, approval, nodes, reviewer, classifier, privacy and state |
| EXP-09 `a488cc09284b7f7122e8e2143b10233603d830de` | `src/tools.py`, `tests/test_tools.py` |
| EXP-10 `4efc4ac28541466b8da043e94c64124aa8c50b1a` | `app.py`, `src/ui_adapter.py`, `tests/test_ui_adapter.py` |
| EXP-11 `de45add4c2a189e4c3eb3d7ed1b0a65e174a60d5` | `src/audit.py`, `tests/test_audit.py` |

The verified environment used Python 3.12.10, LangGraph 1.3.5 and Pydantic 2.12.5. Run these commands inside the combined directory.

```bash
python -m unittest discover -s tests -p "test_tools.py" -v
python -m unittest discover -s tests -p "test_ui_adapter.py" -v
python -m unittest discover -s tests -p "test_audit.py" -v
python -m unittest discover -s tests -p "exp12_integration.py" -v
python tests/test_scenarios.py --mode offline
```

The separate integration file keeps the standalone suite independent of other branches. Its seven tests exercise the graph with network connections disabled. The three published component suites cover detailed writer validation, action conflicts, concurrent audit transitions, masking and UI reconciliation.

## What the graph tests check

- **Runtime and identity.** Each case constructs one `WorkflowRuntime` with configured `WorkflowAdapters`. Both `run` and `resume` use that instance. TS-03 and TS-04 pass the original thread and action back and check the same request ID and audit timestamp. The terminal result must clear pending fields. TS-08 uses one thread with two distinct request IDs and two audit rows.
- **Storage.** The runner passes explicit temporary paths to EXP-09 and EXP-11. It copies claims per case, except TS-06, which exercises a real lookup against a missing file. The pending audit callback copies all five trusted facts immediately before the interrupt. A test-only bridge passes that snapshot to the writer by action ID until EXP-08 forwards it directly. It never reconstructs approval from the UI or a later CSV lookup.
- **Retries.** TS-07 injects CAD 60 with a valid POL-001 citation at `generate_answer`, then delegates the second draft to the configured generator. TS-07B injects the error twice. Offline, a deterministic semantic provider checks amounts against the cited documents and facts. EXP-07's actual `review_draft` validates its decisions and enforces the attempt limit. The graph chooses the next node. Both scenarios require two drafts and two reviews. No separate fault hook is needed.
- **Safety.** Wrong, absent, cross-thread, stale and repeated approvals must never authorize another write. Changing amount, receipt, age or category after the pause must escalate. Two simultaneous approvals start at a barrier before entering the runtime. Both records and the original audit timestamps must survive. Replay protection lasts for the in-memory runtime. The file locks protect threads within one process. Restart recovery and multi-process locking are outside this demo.
- **Lost responses.** The UI test drops an actual terminal result after resume. A read-only test double returns the captured result with the original identity. Missing or mismatched results keep the UI pending. A matching result restores the conversation without resending the decision. Real runtime-backed status lookup remains pending.

## Read the reports

The CLI writes `runtime/exp12_<mode>_<label>_results.md` and `runtime/exp12_<mode>_<label>_trace.md` in the checkout where it runs. Keep these files out of Git. Reports compare expected and actual routes and outcomes, with cumulative submission and audit row counts per case. Retries count additional draft attempts per response. Traces retain allowlisted labels and policy IDs, without raw messages, answers, tokens, IDs for requests or actions, or exception text.

**PASS** means every assertion matched. **FAIL** means a mismatch or unexpected error. **BLOCKED** means a prerequisite such as the graph or adapter configuration was unavailable. There is no mock fallback. The CLI exits nonzero for any failure or blocked case.

With the commits above, mock passed 12/12 and offline passed 11/12. TS-05 correctly escalated with zero writes and one audit row. Its generic answer omitted the required claim ID and amount. Keep the failure until `WorkflowNodes.review` in `src/nodes.py` includes the verified claim and amount in the reimbursement escalation. The other eleven cases passed, including both retries. This run does not measure model quality.

## Live integration and evaluation

Person 2 still needs to expose the configured adapter factory used by EXP-10, pass `approved_claim=state["facts"].copy()` from the authorized action through the submitter contract, and provide read-only `WorkflowRuntime.get_approval_status(thread_id, request_id, action_id)` for the UI. Retire the test bridge once direct forwarding is verified. Full Bedrock evidence is pending.

Before live execution, verify authorization, region, budget, model access, ingestion, isolated storage, provider configuration and effective retrieval depth. The published retrieval node passes `k=3`. Coordinate with Person 1 to actually change the effective setting for the second run. The following commands may incur charges.

```bash
python tests/test_scenarios.py --mode real --label baseline --confirm-test-checkout
python tests/test_scenarios.py --mode real --label improved --confirm-test-checkout
```

Run the first at k=3, change only retrieval depth to k=5, reset state and run the second. `--label` only names the report. Record the effective settings, measured latency and cost separately. Preserve failures and blocked cases in the comparison. Only copy verified live outcomes to `scenarios.md` and a sanitized successful live TS-03 trace to `sample_run.md`. Person 1 can compare the two actual runs in `evaluation.md`. Neither offline nor mock runs demonstrate improved AI performance.
