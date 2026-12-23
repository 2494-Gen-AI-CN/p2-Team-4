# EXP-12 — Scenario testing

Run commands from the repository root with Python 3.12. The same ten fixture cases, TS-07B repeat failure and TS-11 privacy check run in every mode. Keep the datasets, fixture expectations and case order fixed.

## Choose an execution mode

| Mode | What runs | What the result establishes |
|---|---|---|
| `mock` | Independent `MockBackend` with shared sample responses | Scenario assertions, reporting and simulated approvals work without graph imports or AWS. |
| `offline` | `RealBackend` with the published LangGraph runtime, reviewer rules, tools and audit logger | Actual routing, interrupts, retries and file writes with deterministic substitutes for classification, retrieval, generation and the reviewer's model call. |
| `real` | `RealBackend` with adapters from `src.graph.build_adapters()` | Uses the merged EXP-29 factory, provider packages, configured services and permission to incur costs. |

### Mock and runner checks

```bash
python -m unittest discover -s tests -p "test_scenarios.py" -v
python tests/test_scenarios.py --mode mock
```

The 16 methods include the original five, seven answer checks and four reporting checks. A missing EXP-29 provider configuration is reported as BLOCKED. TS-10 compares the original answer directly with `I do not know`. Extra text, case changes, whitespace, citations or writes fail. Only `expected_answer_contains` uses a case-insensitive substring search.

### Integrated offline checkout

Use an isolated checkout of the merged project. Install `requirements-dev.txt` in an isolated Python 3.12 environment. Follow the [offline safeguards](integration.md#2-reproduce-the-offline-checks) and keep live calls disabled.

The verified environment used Python 3.12.10, LangGraph 1.3.5, Pydantic 2.12.5, pytest 9.0.2 and Ruff 0.14.10. Run these commands inside the combined directory.

```bash
python -m pytest -q -p no:cacheprovider
python -m unittest discover -s tests -p "test_tools.py" -v
python -m unittest discover -s tests -p "test_ui_adapter.py" -v
python -m unittest discover -s tests -p "test_audit.py" -v
python -m unittest discover -s tests -p "exp12_integration.py" -v
python tests/test_scenarios.py --mode offline
```

Run `tests/exp12_integration.py` explicitly because its name falls outside default discovery. After both live corrections and before the PR #32 commit, the maintainer reran the full offline suite. The 1,192 default passes and eight explicit EXP-12 passes total **1,200 distinct tests**, with 106 additional subtests, three intentionally skipped live tests and zero failures. Ruff passed and all 36 Python files were formatted. The 430 focused passes and ten subtests overlap the full run. See the [verification history](integration.md#2-reproduce-the-offline-checks).

## What the graph tests check

- **Runtime and identity.** Each case constructs one `WorkflowRuntime` with configured `WorkflowAdapters`. Both `run` and `resume` use that instance. TS-03 and TS-04 pass the original thread and action back and check the same request ID and audit timestamp. The terminal result must clear pending fields. TS-08 uses one thread with two distinct request IDs and two audit rows.
- **Storage.** The runner passes explicit temporary paths to EXP-09 and EXP-11. It copies claims per case, except TS-06, which exercises a real lookup against a missing file. The submit adapter requires the graph's keyword-only `approved_claim`. It records the call and passes those facts unchanged to EXP-09. The audit callback only logs. The previous snapshot fallback has been removed.
- **Two checks for changed facts.** EXP-08 binds the thread, request, action and five facts to a one-use grant. If amount, receipt, age or category changes during the pause, a fresh lookup stops the request before any writer call. A separate test changes the CSV immediately after graph validation, at the writer boundary. EXP-09 receives the original snapshot once and detects the mismatch. Both paths must escalate with zero submissions, cleared action fields and one terminal audit row retaining the request ID and timestamp.
- **Retries.** TS-07 injects CAD 60 with a valid POL-001 citation at `generate_answer`, then delegates the second draft to the configured generator. TS-07B injects the error twice. Offline, a deterministic semantic provider checks amounts against the cited documents and facts. EXP-07's actual `review_draft` validates its decisions and enforces the attempt limit. The graph chooses the next node. Both scenarios require two drafts and two reviews. No separate fault hook is needed.
- **Safety.** Wrong, absent, cross-thread, stale and repeated approvals must never authorize another write. Changing amount, receipt, age or category after the pause must escalate. Two simultaneous approvals start at a barrier before entering the runtime. Both records and the original audit timestamps must survive. Replay protection lasts for the in-memory runtime. The file locks protect threads within one process. Restart recovery and multi-process locking are outside this demo.
- **Lost responses.** The UI test drops the reply after a real approval or rejection. EXP-10 calls `WorkflowRuntime.get_approval_status(thread_id, request_id, action_id)` through `RealWorkflow`. Missing or incorrect IDs cannot retrieve the receipt. A matching receipt updates the original turn without another graph execution, writer call or audit callback. These receipts last only for the runtime session.

## Read the reports

The CLI writes `runtime/exp12_<mode>_<label>_results.md` and `runtime/exp12_<mode>_<label>_trace.md` in the checkout where it runs. Keep these files out of Git. Reports compare expected and actual routes and outcomes, with cumulative submission and audit row counts per case. Retries count additional draft attempts per response. Traces retain allowlisted labels and policy IDs, without raw messages, answers, tokens, IDs for requests or actions, or exception text.

**PASS** means every assertion matched. **FAIL** means a mismatch or unexpected error. **BLOCKED** means a prerequisite such as the graph or adapter configuration was unavailable. There is no mock fallback. The CLI exits nonzero for any failure or blocked case.

In the combined checkout, mock and offline each passed 12/12 with zero blocked cases. TS-05 returned `reimbursement_request` and `escalated`, included EXP002 and CAD 65.0, and produced one audit row and zero submissions. The original expectations are unchanged.

## Live integration and evaluation

`src.graph.build_adapters(**options)` delegates to `src.runtime`. All 49 EXP-29 integration cases passed offline. The live suite passed 12/12 on the corrected source later merged unchanged in PR #32. [Run history](../scenarios.md) and [TS-03 trace](../sample_run.md) document the evidence. The live runner uses a new temporary ledger and log per case. It overwrites reports for the same mode and label, so archive the last results before repeating.

Before any live run, verify authorization, region, budget, model access, ingestion and temporary storage. The following acceptance command can incur charges.

```bash
python tests/test_scenarios.py --mode real --label baseline --confirm-test-checkout
```

The EXP-12 `--label` option only names the report. The graph requests k=3 by default. [EXP-04](../evaluation.md) overrides and records the depth of each real search. It scores ten base cases, counting the repeated failure inside TS-07. EXP-12 counts TS-07B separately and adds TS-11. Their fault drafts also differ. Keep the suites' denominators separate.
