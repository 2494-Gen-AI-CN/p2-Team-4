# EXP-12 — Scenario testing

## Mock development (no AWS)

Run from repository root using Python 3.12:

```bash
python -m unittest discover -s tests -p "test_scenarios.py" -v
python tests/test_scenarios.py --mode mock
```

Requires the original `tests/fixtures/scenarios.json` and `tests/fixtures/mock_graph_results.json` unchanged. The first command runs 5 unittest methods, including 12 scenario subtests and 4 negative/safety checks. The second creates a per-scenario report and an illustrative TS-03 trace under `runtime/`. They are mock evidence only. Temporary audit/submission files are isolated per case and removed after the test. No EXP-09/10/11 imports in mock mode.

## Final integration (requires Person 1 + Person 2 + merged tools and audit)

Use a fresh dedicated test checkout, not a live demo session. Before running, confirm Python 3.12, pinned dependencies, AWS profile/region/budget, successful ingestion and that the graph exposes `src.graph.run_workflow(message, thread_id)` and `src.graph.resume_workflow(decision, thread_id, action_id)` with the page 2 contract. Confirm the graph invokes `src.tools` and `src.audit` using their default paths (or adapt the path overrides in `RealBackend` to the actual wiring). Review any other persistence paths and ensure isolation. Do not run concurrent requests; graph checkpointer must isolate fresh thread IDs. The adapter overrides `SUBMISSIONS_PATH` and `AUDIT_PATH` to a temp directory per case; TS-06 overrides `CLAIMS_PATH` to a missing file. This assumes the merged EXP-09/11 implementations; explicit path arguments in graph code require adapting the integration adapter. Do not run real mode until this is verified.

For TS-07/TS-07B, Person 2 must supply a test-only context manager `src.graph.exp12_fault_context(mode)` or adapt `RealBackend` to patch the actual draft generator at its call site. `retry_once` forces an incorrect first draft (e.g. CAD 60 instead of 40 with POL-001) and correct second draft; `retry_twice` forces two incorrect drafts. It must leave actual reviewer, routing, state, audit and retry logic intact and restore the original worker after the test. Do not mock the full graph or fabricate traces. If the hook is unavailable, these cases report BLOCKED, not PASS. The test assumes the real trace contains `draft` once per attempt and `review` or `retry`; adjust the trace mapping with Person 2 if real names differ, not the retry count requirement. TS-06 must actually reach the real lookup tool and handle its exception.

With these prerequisites checked:

```bash
python tests/test_scenarios.py --mode real --label baseline --confirm-test-checkout
```

This invokes real graph functions, observes actual output and isolated JSONL files, and may incur Bedrock cost. It does not silently fall back to mock mode. It reports PASS, FAIL or BLOCKED, and returns nonzero unless all cases pass. A result without audit evidence is not a pass. It checks cited IDs against actual audited retrieved IDs, not just the known policy catalog. Semantic support and before-model masking must also be verified by Person 1/2; these assertions alone cannot establish either. Tests expect claim IDs and amounts in responses where specified by the fixture. Coordinate with Person 2 if formatting differs. No raw messages/answers/tracebacks are copied into generated reports; structured trace labels are sanitized. Review all files before committing.

Copy real per-case results from `runtime/exp12_real_baseline_results.md` into the corresponding actual columns of `scenarios.md`, including failures and blocked cases, preserving expected values. Review `runtime/exp12_real_baseline_trace.md` (only generated if TS-03 passed), then copy its verified trace into `sample_run.md` and document run configuration. Keep runtime reports excluded from Git; commit the sanitized evidence only. If TS-03 fails, fix and rerun rather than fabricating the saved run.

Coordinate with Person 1 to change only retrieval k (baseline 3, improved 5, or agreed alternative). This script's `--label` only names the output, it does NOT change k. Set the real graph retrieval configuration before each run, reset test state, record effective k and measured cost/latency separately, and run the exact same suite with `--mode real --label improved --confirm-test-checkout`. Compare results honestly in `evaluation.md` (Person 1 owns that file). Keep results from both runs, do not overwrite the expected scenarios. A lack of improvement is acceptable.

## Definition of done

Independent development: mock scenario suite and negative checks pass, expectations registered, sample run placeholder clearly marked pending, reviewed PR. Final R-15: all mandated real scenarios executed, actual outcomes recorded, one sanitized actual run saved. R-16: same suite repeated with one measured change. End-to-end evidence is pending until actual runs.
