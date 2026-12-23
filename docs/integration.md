# EXP-29 integration and verification

EXP-01 through EXP-12 are on main. EXP-29 connects their adapters through
`src.runtime`. Streamlit owns a checkpointed runtime per session. EXP-12 uses
the same factory for its live path and isolates the files for each scenario.
EXP-04 controls retrieval depth separately.

**Live verification · 2026-12-23.** The final acceptance source matched merge `cd6aee5` ([PR #32](https://github.com/2494-Gen-AI-CN/p2-Team-4/pull/32)). The classifier now distinguishes unclear intent from an unknown answer. The independent reviewer sees the current draft without the previous correction, which still reaches the worker.

On the first live session, Titan ingested 24 policies into 24 vectors of 1,024 dimensions. A repeat added no vectors. Seven preflight checks and all three gated provider tests passed. Preflight validates connectivity and structure. It did not catch the behavioral failures found by [acceptance testing](../scenarios.md). After both corrections all 12 live cases passed. The controlled experiment ran separately on the clean merge. See [results, rates and limitations](../evaluation.md).

## 1. Install

Use Python 3.12, from the repository root.

PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
```

bash (Git Bash on Windows; on macOS or Linux use `python3.12` and `.venv/bin/activate`):

```bash
py -3.12 -m venv .venv
source .venv/Scripts/activate
pip install -r requirements-dev.txt
```

## 2. Reproduce the offline checks

In Git Bash, use an isolated checkout and environment with outbound access blocked.
Keep user credential files out of the test environment. The external verification
also blocked Python socket connections and DNS, disabled metadata and redirected
AWS configuration to empty paths for the test processes.

```bash
export PYTHONUTF8=1 RUN_LIVE_BEDROCK=0 EXPENSEGUARD_MODE=mock
export LANGSMITH_TRACING=false LANGSMITH_TRACING_V2=false LANGCHAIN_TRACING_V2=false LANGCHAIN_TRACING=false
export ANONYMIZED_TELEMETRY=false STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
export AWS_EC2_METADATA_DISABLED=true
(
  unset AWS_PROFILE AWS_DEFAULT_PROFILE AWS_REGION AWS_DEFAULT_REGION
  unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
  export AWS_CONFIG_FILE=/dev/null AWS_SHARED_CREDENTIALS_FILE=/dev/null
  python -m pytest -q -rs
  python -m pytest -q tests/exp12_integration.py
  python -m pytest -q tests/test_integration.py
  python -m pytest -q tests/test_rag.py
  python tests/test_scenarios.py --mode mock
  python tests/test_scenarios.py --mode offline
)
python -m ruff check .
python -m ruff format --check .
python -m compileall -q app.py src tests
python -m pip check
git diff --check
git diff --cached --check
```

**Final offline verification.** After both live corrections and before the PR #32 commit, the maintainer manually reran the full suite. The 1,192 default tests and eight explicit EXP-12 tests yielded **1,200 passes**, with 106 additional subtests, three intentionally skipped live tests and zero failures. Ruff passed and all 36 Python files were formatted. The earlier focused regression on the corrected source passed 430 tests and ten subtests. These overlap the full suite.

| Earlier EXP-29 checks before the live corrections | Observed result with Python 3.12.10 |
|---|---|
| Default pytest discovery | 1,192 passed, 96 subtests passed, 3 live tests skipped, 259 Chroma deprecation warnings |
| Explicit EXP-12 integration module outside default discovery | 8 passed, 10 subtests passed |
| EXP-29 subset | 49 passed, including 21 preflight and CLI cases |
| EXP-04 subset | 246 passed, including 10/10 graph scenarios at each k with fake models |
| EXP-12 mock and offline CLI | 12/12 in each mode, no blocked cases |
| Additional offline checks | Streamlit AppTest passed. The EXP-12 live adapter path passed all 12 cases with injected offline models. |
| Static and dependency checks | Ruff lint and formatting, compilation, Git whitespace and offline uv dependency checks passed. All 12 direct pins matched. |

The three gated checks (two live worker checks and one live Titan retrieval check) passed separately with Bedrock enabled.
The additional offline AppTest used the actual page, a temporary 24-chunk Chroma store
and the real runtime with substituted model calls. It exercised citations, lookup,
follow-up, reviewer escalation, rejection, independent sessions and recovery after
a lost approval response. The same request produced one audit record and one
simulated submission. These offline checks do not measure model quality.

## 3. Prepare a separate live test checkout

The following steps can incur charges. First confirm an authorized named profile,
the chosen region, budget, access and quota for both `amazon.nova-lite-v1:0`
and `amazon.titan-embed-text-v2:0`. Use only fictional data and a fresh test
checkout with no demo ledger, conflicting store or existing evaluation reports.
Activate its environment as in step 1. Never put credentials in Git or terminal output.

In a fresh Git Bash session, replace the profile placeholder and choose an authorized region. The measured runs used `us-east-1`.
Keep external tracing off even when enabling real providers.

```bash
export AWS_PROFILE="your-profile" AWS_REGION="us-east-1" PYTHONUTF8=1
export LANGSMITH_TRACING=false LANGSMITH_TRACING_V2=false LANGCHAIN_TRACING_V2=false LANGCHAIN_TRACING=false
export ANONYMIZED_TELEMETRY=false STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
export AWS_DEFAULT_REGION="$AWS_REGION" AWS_IGNORE_CONFIGURED_ENDPOINT_URLS=true
export AWS_EC2_METADATA_DISABLED=true OTEL_SDK_DISABLED=true RUN_LIVE_BEDROCK=0
```

In PowerShell use `$env:NAME = "value"` for each variable above. Keep
`AWS_IGNORE_CONFIGURED_ENDPOINT_URLS`, `AWS_EC2_METADATA_DISABLED` and
`OTEL_SDK_DISABLED` set to `"true"`. The tracing and usage collection
switches take `"false"`. The following command examples use Git Bash.

## 4. Ingest and check the runtime

Use this order. The first command checks that both setting names have nonblank
values without building AWS clients. Standalone ingestion uses the SDK configuration
directly, so keep the guard before it. The guard cannot verify permissions.

```bash
python -c 'from src.runtime import build_adapters; build_adapters()' &&
python -m src.ingest &&
python -m src.runtime --check
```

Ingestion syncs `data/policies.json` to the ignored `runtime/chroma` directory.
Expect 24 chunks for this revision. Rerun after corpus changes. Unchanged chunks
are reused. Never ingest test fixtures into the live store.

Preflight checks settings and opens the local store. It checks the collection
state, distance metric, embedding fingerprint when available and a stored vector.
It checks the query vector for finite numeric values and matching dimensions.
It also validates classifier, worker and reviewer responses. The store sample
does not establish that every policy is current.

- Missing or blank profile or region skips all four model probes and exits 1.
- With both settings present, all four probes run even if the store check fails.
  This may incur charges. Only exit 0 with every line marked `OK` passes.
- Errors report exception types and recognized service codes. An unknown service
  code appears as `ClientError`. Keep provider debug logging and external tracing
  disabled. An embedding failure can also indicate a mismatched vector size.

| Failure | Next step |
|---|---|
| `StoreNotFoundError` | Run ingestion in this checkout. |
| `StoreUnavailableError` | Check for an empty, incomplete or incompatible store. Rerun ingestion or rebuild in a fresh checkout, preserving the previous store. |
| `ProfileNotFound` | Check the local profile name privately. |
| `ThrottlingException` | Check quota and request rate before retrying. |
| `AccessDeniedException` | Confirm account, region and model permissions. |

### Optional live smoke tests

These are the three tests skipped by ordinary pytest discovery. The Titan test embeds all 24 policies in a temporary store and makes one lookup. Run only when authorized.

```bash
RUN_LIVE_BEDROCK=1 python -m pytest -q \
  tests/test_grounded.py::test_live_nova_lite_smoke \
  tests/test_grounded.py::test_live_nova_lite_unsupported_smoke \
  tests/test_retrieval.py::test_live_titan_smoke
```

## 5. Run live acceptance and compare retrieval depth

Only after preflight passes, confirm that this is an isolated checkout and review
the temporary storage paths in `tests/exp12_support.py`. Stop on unexpected
failures. The live harness still injects the prescribed lookup and retry faults.

```bash
python tests/test_scenarios.py --mode real --label baseline --confirm-test-checkout
```

Review the 12 outcomes and sanitized traces under `runtime/`. The label names
the report only. EXP-04 varies k for both category and fallback searches.
Hold the commit, corpus, region, model settings, prompts and dependencies fixed.
Run both pairs with unused output names. See [evaluation.md](../evaluation.md)
for the controls, optional pricing inputs and scoring limits.

Follow [the priced comparison commands](../evaluation.md#how-to-reproduce) to include costs in both component reports. Preserve the acceptance reports before reusing the same mode and label.

Review the controls, actual k values and model-call labels before drawing
conclusions. EXP-04 scores 12 component questions and 10 base scenarios with
the repeated failure included in TS-07. EXP-12 counts TS-07B and TS-11 separately.

## 6. Check the real Streamlit page

The [browser check](ui.md#live-ui-results) used real providers and a fresh local ledger. It left one completed simulated submission across rejection, approval and duplicate attempts.

```bash
EXPENSEGUARD_MODE=real python -m streamlit run app.py
```

Check a cited meal answer, an EXP001 lookup and receipt follow-up, and isolation
after **New conversation**. Reject one eligible request, then approve a fresh one.
Check that only the approval adds a row to `runtime/submissions.jsonl`.
The audit file is `runtime/audit.jsonl`. No real payment is made.
Missing settings show “Real workflow unavailable” with no fallback to mock mode.

## Using the factory

```python
from src.runtime import build_adapters, build_runtime

runtime = build_runtime()  # or WorkflowRuntime(build_adapters())
```

- Building makes no AWS call. It raises `RuntimeConfigError` if an AWS setting is missing.
- Both functions accept `classifier`, `embeddings`, `worker_model`, `reviewer`, `persist_dir`,
  `claims_path`, `submissions_path` and `log_path`. Tests use them to replace the model calls and
  file paths. If all four model pieces are supplied, no AWS settings are needed.
- `submit_claim` receives exactly what the graph sends. The factory never supplies
  `approved_claim`, because looking the claim up again would defeat the check that it hasn't
  changed since approval.

## Approval and audit boundaries

- Each request has one audit row. Resume updates the pending row and preserves
  the request ID and original timestamp. A wrong action ID, wrong thread or
  replay is refused before the graph executes. It cannot consume a pending
  approval or create a new request record. See [EXP-11](exp11.md).
- If the response is lost, use **Check approval status** in the same session.
  It reads the receipt for the thread, request and action without resubmitting.
  A missing receipt calls for reconciliation. Never infer success from a timeout.
- Pending approvals and receipts are in memory. Restarting loses them. The writer
  rechecks the approved facts and uses a process-local lock and atomic file
  replacement. Separate audit and submission files do not form one transaction.
  Keep demo writes in one process and avoid concurrent external CSV edits.
