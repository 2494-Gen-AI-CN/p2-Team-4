# EXP-02: policy ingestion and retrieval

`src/ingest.py` validates `data/policies.json`, chunks it, embeds it with Bedrock
`amazon.titan-embed-text-v2:0`, and syncs it into a local Chroma collection.
`src/retrieval.py` serves the shared contract used by EXP-03 and EXP-06.

## Setup

```bash
py -3.12 -m venv .venv && source .venv/Scripts/activate   # Windows Git Bash
pip install -r requirements.txt pytest ruff mypy==1.19.1
export AWS_PROFILE=rag-course AWS_REGION=us-east-1 PYTHONUTF8=1
```

AWS settings are read only from `AWS_PROFILE` / `AWS_REGION`, through the boto3 default
chain. No credentials go in code. langchain-aws 1.10.0 requires `boto3>=1.43.64`, so
`requirements.txt` pins `boto3==1.44.18` to keep the shared dependency aligned across branches.

The Bedrock client uses adaptive retries with 5 total attempts, which back off on `ThrottlingException`. Retries can't get past a quota of 0.

## Ingestion CLI

```bash
python -m src.ingest                          # data/policies.json -> runtime/chroma
python -m src.ingest --data PATH --store PATH --collection NAME
```

- Prints a JSON summary such as `{"added": 24, "updated": 0, "unchanged": 0, "deleted": 0, "total": 24}`.
- A data path under `tests/fixtures/` is refused (exit code 2) unless `--allow-fixtures` is passed.
  Fixtures never belong in the real collection.
- Invalid corpus or Bedrock/Chroma failures print `error: ...` and exit with code 1.
- `runtime/` is never committed. `.gitignore` covers it, along with `.chroma/` and `chroma_db/`.
  The file is identical to EXP-05's, so the two branches merge cleanly.

### Idempotency rules

- A policy whose content is longer than 500 characters is split with
  `RecursiveCharacterTextSplitter(500, 80)`. Shorter policies stay as one chunk. All 24
  current policies are 241 characters or less, so each is one chunk.
- Chunk IDs are `POL-001-000`, `POL-001-001`, and so on. Every chunk stores `policy_id`,
  `category`, `chunk_index` and `content_hash` (the sha256 of the chunk text).
- On each run, a chunk whose stored metadata is identical is **unchanged** and is not
  embedded again. A new chunk is **added**. A chunk whose text or category changed is
  **updated**: it is re-embedded and upserted. Stored chunks no longer produced by the
  corpus are **deleted**.
- An empty corpus is rejected rather than wiping the store.

### Embedding fingerprint

- The collection stores the embedder's identity: class, `model_id`, `dimensions`, `normalize`
  and `model_kwargs`. The AWS profile and region are left out, so switching accounts does not
  force a rebuild.
- `ingest` and `retrieve_documents` compare it before any embedding call, write or query. A
  mismatch is rejected, even when both embedders produce vectors of the same size.
- A store that has chunks but no fingerprint (written before this check existed) is rejected
  too, because the origin of its vectors is unknown.
- `get_policy_documents` uses no embedder, so it does not check the fingerprint.
- An embedder other than `BedrockEmbeddings` must expose `model_id`. Otherwise two models of
  the same class look the same.
- **To rebuild:** delete the store directory (`runtime/chroma` by default) and run
  `python -m src.ingest`.

### Sync state

`ingest` works in this order:

1. Check the store, then compare it with the corpus.
2. Embed the new and changed chunks. If Bedrock throttles here, an existing store is untouched
   and still readable.
3. Mark the collection `syncing`, upsert, delete the stale chunks, then mark it `ready`.

- Both retrieval functions raise `RetrievalError` unless the state is `ready`. The state is
  saved with the collection, so this holds after a restart.
- After a failed sync or a failed first ingest, run `python -m src.ingest` again to repair it.
- Don't ingest while the app is serving. There is no lock, so a request that opened the store
  just before a sync began could read a partial update.

## Retrieval API

```python
from src.retrieval import retrieve_documents, get_policy_documents

retrieve_documents("What is the meal limit?")                 # k=3, any category
retrieve_documents("Can I expense wine?", category="prohibited")
get_policy_documents(["POL-003", "POL-006"])                  # exact IDs, no embedding call
```

- Both functions return dicts with exactly `{id, chunk_id, category, content}`, all `str`.
  They contain no scores or extra metadata, so they pass EXP-06's strict `_Document` model.
- `retrieve_documents` returns results in similarity order.
- `get_policy_documents` returns every chunk of each requested ID, ordered by the order of
  `ids` and then by `chunk_index`. Unknown IDs are absent, and it never returns an ID that
  wasn't requested.
- A blank query, an empty ID list, or a query, category filter or ID with no match returns
  `[]`. A blank query and an empty ID list return without opening the store.
- An invalid `k` (must be a positive int) or `category` (must be one of the six) raises
  `ValueError`.
- Embedding or store failures raise `RetrievalError` with the cause chained. They are never
  turned into `[]`.
- A store or collection that was never ingested, or is incomplete, also raises
  `RetrievalError` with instructions to run `python -m src.ingest`. The graph then escalates instead of answering "I do not
  know" to every question. Retrieval never creates the store on disk.
- Ingestion failures raise `IngestionError`. A corpus that breaks the schema raises
  `CorpusValidationError`, a `ValueError`.
- `IngestionError`, `RetrievalError` and the CLI never show backend text. The message is fixed
  and names only the exception class, such as `Policy ingestion failed (ClientError).`, or it
  is our own guidance (run ingest, rebuild the store). The original exception is available as
  `__cause__`.
- `langchain_aws` logs the raw provider error. `src/ingest.py` stops Python from printing that
  log to stderr by default. An application that configures logging still receives it, so treat
  those logs as sensitive.
- Every public function accepts keyword-only overrides (`persist_dir`, `collection_name`,
  `embeddings`; `data_path` for `ingest`). Tests use these to point at `tmp_path` and a fake
  embedder.

### Why k=3

- EXP-06 calls `retrieve_documents(..., k=3)`.
- Each policy is a single short chunk, so k=3 returns about three distinct policies. That's
  enough for the answer plus close neighbours, without diluting the prompt.
- For reimbursements, required IDs that similarity missed are fetched with
  `get_policy_documents`, so a small k does not cost mandatory evidence.
- EXP-04 compares k=3 and k=5 in `evaluation.md`.

### Why cosine

- The collection is created with the HNSW space set to `cosine`. Cosine compares only the direction of
  the embeddings, which is how Titan text embeddings are meant to be compared, and it ignores
  vector length. Results therefore don't depend on whether Titan normalizes its output.
- Chroma's default is L2. A store created with another distance space is rejected so it can
  be rebuilt. The check reads `collection.configuration`, because updating the sync state
  replaces the collection metadata.

### Category filter

- `category` becomes the Chroma metadata filter `{"category": category}`, so every returned
  chunk has that category.
- EXP-06 escalates if any returned document has a different category.
- EXP-06's `_category()` maps meal, hotel and transport words to the category of the same
  name, and alcohol to `"prohibited"`. `"alcohol"` is a claim category, not a policy
  category, and is rejected with `ValueError`.
- Reimbursement retrieval passes `category=None`.

## Tests

```bash
python -m pytest tests/test_retrieval.py -q
python -m mypy --strict src
```

mypy reports one remaining error: `botocore` ships no type stubs (`import-untyped`).

The offline tests use a deterministic keyword-hashing fake embedder and need no AWS
credentials. They cover:

- repeated ingestion
- edited, category-changed and removed policies
- long-policy chunking
- category filters
- exact-ID lookup
- empty and missing stores
- embedder mismatch with the same dimensions, and stores without a fingerprint
- upsert, delete and final-state failures, then reopening and repairing the store
- a failed first ingest, and a throttle that leaves the old store readable
- malformed stored fields
- argument validation
- invalid corpora
- surfaced provider/store errors, with a sensitive marker kept out of messages and stderr
- the CLI fixture guard

`test_meal_maximum_retrieves_pol_001_first` is a **plumbing test against the fake
embedder**: it shows the ingestion-to-query path and the output shape are correct. It is
**not** evidence of retrieval quality. The live Titan smoke test below is the real evidence.

### Live Bedrock smoke test

```bash
RUN_LIVE_BEDROCK=1 python -m pytest tests/test_retrieval.py -k live -s
```

It ingests the real 24-policy corpus into a temporary store with real Titan v2 embeddings
(24 short texts plus 1 query), runs "meal maximum", asserts POL-001 is returned, and prints
the returned chunk IDs.

### Observed smoke-test output

**Attempt 1 (2026-12-19), FAILED: Bedrock throttling (account quota is 0), no retrieval result.**

The first `InvokeModel` call to Titan v2 was rejected. This output predates the fixed error
messages; the same failure now prints only the exception class.

```
src.ingest.IngestionError: Policy ingestion failed: An error occurred
(ThrottlingException) when calling the InvokeModel operation (reached max retries: 2):
Too many requests, please wait before trying again.
FAILED tests/test_retrieval.py::test_live_titan_smoke
1 failed, 43 deselected in 3.69s
```

- Cause: this AWS account's applied Bedrock quota for Titan Text Embeddings V2 is 0. That
  is a new-account restriction and can't be raised through a quota adjustment. An AWS
  support case has been opened. Until the quota is lifted, every Titan call from this
  account is throttled. Retries won't help, and the code is not at fault.
- No embeddings were produced, so this run gives no evidence about retrieval quality.
- It does show the error contract on a real provider failure: the botocore
  `ThrottlingException` surfaced as `IngestionError`, with the cause chained.
- A successful live run has not been recorded yet. Rerun the smoke test once the quota is
  lifted, then record the output here.
