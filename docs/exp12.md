# EXP-12 — Scenario testing

Run commands from the repository root with Python 3.12. The same ten fixture cases, TS-07B repeat failure and TS-11 privacy check run in every mode. Keep the datasets, fixture expectations and case order fixed.

## Choose an execution mode

| Mode | What runs | What the result establishes |
|---|---|---|
| `mock` | Independent `MockBackend` with shared sample responses | Scenario assertions, reporting and simulated approvals work without graph imports or AWS. |
| `offline` | `RealBackend` with the published LangGraph runtime, reviewer rules, tools and audit logger | Actual routing, interrupts, retries and file writes with deterministic substitutes for classification, retrieval, generation and the reviewer's model call. |
| `real` | `RealBackend` with adapters from `src.graph.build_adapters()` | Requires the separate EXP-29 factory, provider packages, configured services and permission to incur costs. |

### Standalone branch

```bash
python -m unittest discover -s tests -p "test_scenarios.py" -v
python tests/test_scenarios.py --mode mock
```

The 16 methods include the original five, seven answer checks and four reporting checks. A missing EXP-29 provider configuration is reported as BLOCKED. TS-10 compares the original answer directly with `I do not know`. Extra text, case changes, whitespace, citations or writes fail. Only `expected_answer_contains` uses a case-insensitive substring search.

### Combined offline checkout

Use a disposable checkout so tests and reports never touch demo storage. Start with main at `aaa7bbc` (EXP-01 through EXP-08), then include EXP-09 tools, EXP-10 UI, EXP-11 audit, these EXP-12 tests and EXP-29 at `a5d60b2` in that order. Keep the datasets, fixtures, configuration and tests from main. Install the combined pins with `python -m pip install -r requirements-dev.txt` in an isolated environment. Leave `RUN_LIVE_BEDROCK` unset or set to `0` for these tests.

The verified environment used Python 3.12.10, LangGraph 1.3.5, Pydantic 2.12.5, pytest 9.0.2 and Ruff 0.14.10. Run these commands inside the combined directory.

```bash
python -m pytest -q -p no:cacheprovider
python -m unittest discover -s tests -p "test_tools.py" -v
python -m unittest discover -s tests -p "test_ui_adapter.py" -v
python -m unittest discover -s tests -p "test_audit.py" -v
python -m unittest discover -s tests -p "exp12_integration.py" -v
python tests/test_scenarios.py --mode offline
```

The pre-merge combined checkout passed 1,182 tests and 96 subtests under default discovery. Three live provider tests were skipped. These counts include the component tests and EXP-29. Run `exp12_integration.py` explicitly because its name falls outside default discovery. Its eight tests exercise the graph with network connections disabled. They passed with ten subtests. Keeping them separate allows standalone testing without the other branches.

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

`src.graph.build_adapters(**options)` delegates to the separate EXP-29 module `src.runtime`. All 39 EXP-29 tests passed with local Chroma and offline model substitutes. The live provider setup, ingestion with live embeddings, model quality and costs remain unverified.

Before any live run, verify authorization, region, budget, model access, ingestion and temporary storage. The following acceptance command can incur charges.

```bash
python tests/test_scenarios.py --mode real --label baseline --confirm-test-checkout
```

The EXP-12 `--label` option only names the report. The graph requests k=3 by default. For a controlled comparison, use EXP-04's `python -m src.evaluate scenarios --k 3 --out runtime/baseline.json` and repeat with `--k 5 --out runtime/improved.json` under the same conditions. These commands also require live authorization. The evaluation runner overrides retrieval depth, checks the ten fixture cases and includes the repeated failure under TS-07. TS-11 is an additional EXP-12 privacy check. Offline tests verified both depths with injected model substitutes. No performance improvement is claimed.

Keep failures and blocked cases in the comparison. Record only genuine live outcomes in `scenarios.md` and a sanitized successful live TS-03 trace in `sample_run.md`. Keep raw logs private and outside Git.
