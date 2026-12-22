# Integration: running the real workflow

`src/runtime.py` connects the real parts from EXP-01 to EXP-11 into one runtime (issue #29).
The UI, the graph and the tests all use the same factory.

**Status:** tested offline only. **Nothing here has run against live Bedrock yet.**

- Our own Bedrock account can't make live calls. Its quota is 0 and AWS denied the request to
  raise it. Live runs need a teammate's or trainer's account that can use
  `amazon.nova-lite-v1:0` and `amazon.titan-embed-text-v2:0`.
- Real mode also needs two graph changes that aren't pushed yet. See
  [Blocked on the graph](#blocked-on-the-graph).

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

## 2. AWS settings

Set these in every terminal that runs steps 3 to 5. Use the name of your own local AWS profile.
Never put credentials in the repository.

PowerShell:

```powershell
$env:AWS_PROFILE = "your-profile"
$env:AWS_REGION = "us-east-1"
$env:PYTHONUTF8 = "1"
$env:LANGSMITH_TRACING = "false"
```

bash:

```bash
export AWS_PROFILE=your-profile AWS_REGION=us-east-1 PYTHONUTF8=1 LANGSMITH_TRACING=false
```

With LangSmith tracing on, prompts would also be sent to LangSmith.

## 3. Ingest the policies

Same command in both shells. It calls Titan, so it may cost money.

```bash
python -m src.ingest
```

The store is `runtime/chroma`. It isn't committed, so each machine needs its own. Run this again
after `data/policies.json` changes. Unchanged policies are not embedded again.

## 4. Preflight

Run this before a demo. The graph turns every failure into the same escalation, so in the UI a
broken AWS setup looks like a normal refusal. The preflight shows the difference.

```bash
python -m src.runtime --check
```

It checks the settings and the policy store, then makes one small real call each to the
embeddings, classifier, worker and reviewer. It may cost money.

| Result | Meaning |
|---|---|
| `OK` | The check passed. For a model, the call returned valid output. It doesn't mean the answer was good. |
| `FAIL <error type>` | For example `FAIL WorkerError (ThrottlingException)`: our error, then the cause. |
| `SKIPPED` | An AWS setting is missing, so no call was made. |

The exit code is 0 only if every line is `OK`. It prints no error messages, setting values,
account details or credentials.

| Error type | Likely fix |
|---|---|
| `StoreNotFoundError` | Run step 3. |
| `StoreUnavailableError` | Run step 3 again. If it still fails, delete `runtime/chroma` first. |
| `ProfileNotFound` | `AWS_PROFILE` isn't a profile on this machine. |
| `ThrottlingException` | Too many requests, or the account's quota is 0. |
| `AccessDeniedException` | The account or its policy doesn't allow this model. |

## 5. Start real mode

PowerShell:

```powershell
$env:EXPENSEGUARD_MODE = "real"
python -m streamlit run app.py
```

bash:

```bash
EXPENSEGUARD_MODE=real python -m streamlit run app.py
```

If `AWS_PROFILE` or `AWS_REGION` is missing, the UI shows "Real workflow unavailable". Submissions
go to `runtime/submissions.jsonl` and the audit log to `runtime/audit.jsonl`. They are simulated:
no payment is made. Pending approvals are kept in memory, so restarting the app loses them.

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

## What has been tested

```bash
python -m pytest tests/test_integration.py -q
```

**Offline (2026-12-22): 37 passed, 2 failed.** The two failures are listed in the next section.

- Real: policy corpus, claims CSV, Chroma, retrieval, worker validation, reviewer rules, tools,
  audit log, graph, and the UI adapter's response check.
- Fake: only the four model calls. The classifier and reviewer fakes replace the Bedrock client,
  so the code that builds those requests runs too.
- Covered: cited answers, the exact "I do not know" refusal, out-of-scope questions, follow-ups
  and thread isolation, pause and rejection, wrong action IDs and threads, ineligible claims,
  invented citations, lookup and store failures, one audit row per request, and masking of
  contact details in the audit file and all four model inputs.

The fakes return fixed replies, so this is no evidence of answer or retrieval quality.

**Live:** nothing. Ingestion, the preflight and real mode have not been run against Bedrock. The
Streamlit page has not been opened in real mode.

## Blocked on the graph

| Missing | Effect |
|---|---|
| `src.graph.build_adapters()` returning `src.runtime.build_adapters()` | The UI can't start real mode. |
| `approved_claim=state["facts"]` in the graph's `submit_claim` call | Every approval escalates and writes nothing. |

These tests need the second change. They fail on purpose until it is pushed, and must not be
skipped or worked around:

- `test_approval_writes_one_row_and_repeating_it_adds_none`
- `test_claim_changed_after_the_pause_is_not_submitted`

## Known gaps

- `WorkflowRuntime.get_approval_status` doesn't exist, so the UI's **Check approval status** button
  can't confirm a decision after a lost response.
- `BedrockReviewer` sends schema fields that Nova's tool documentation doesn't list, and doesn't
  retry. The classifier already fixed both. The preflight's reviewer line will show whether it
  matters.
- A decision with a wrong action ID or thread is refused but leaves no audit row.
- EXP-12's real mode supplies `approved_claim` itself, so a pass there doesn't prove that the graph
  sends it.
