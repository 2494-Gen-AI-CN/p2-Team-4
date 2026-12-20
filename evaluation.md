# R-16 experiment: retrieval top-k 3 vs 5

**Status: not run.** The runner (`src/evaluate.py`) is built and tested offline with fakes only. The measured run needs EXP-02, EXP-03 and the integrated graph (EXP-06/08/12) on `main`, plus a non-zero Bedrock quota. Every result cell below stays "Not measured" until that run happens.

## Hypothesis

Raising retrieval top-k from 3 (baseline) to 5 (variant) increases evidence recall, because expected evidence ranked 4th or 5th by similarity reaches the answer generator. It should not reduce citation validity or the unsupported-question refusal. The expected costs are more chat input tokens per answer and somewhat higher generation latency.

## What changes

Only `k`, the number of chunks `retrieve_documents` returns.

- **Component run:** the runner calls `retrieve_documents(question, k=<variant>, category=None)`.
- **Scenario run:** the graph's retrieval node always asks for `k=3`. The runner wraps the injected `retrieve_documents` adapter so the variant `k` is used, and the graph's category filter is passed through unchanged. Each output records the requested and used k for every retrieval call, as evidence that the override took effect. The graph code itself is not modified.

## What is held constant

- Corpus: `data/policies.json`, ingested once into `runtime/chroma/`. Fixtures are never ingested.
- Models: chat `amazon.nova-lite-v1:0` (temperature 0), embeddings `amazon.titan-embed-text-v2:0`, one region.
- Prompt and answer chain: `src/prompts.py` and `src/rag.py`, unchanged between runs.
- Labelled inputs: `tests/fixtures/retrieval_questions.json` (12 questions; Q12 is unsupported) and `tests/fixtures/scenarios.json` (TS-01 to TS-10). Each output records the fixture's sha256, and `compare` warns if the two runs differ.
- Component inputs to the generator: `facts={}` and `feedback=""`, with no category filter.
- Scenarios: the same messages, human decisions, injected failures (TS-06, TS-07 and its repeat variant) and adapters for both k values. Each scenario gets a fresh thread with a deterministic ID (`eval-k<k>-<TS id>`). The only exceptions are TS-08's prior message and TS-03/TS-04's resume, which continue within their own thread.

## Metrics and denominators

Every rate is reported as `passed/denominator`. A question or scenario that raised an exception stays in the denominator and counts as not passed. Failures are recorded with their stage and error type only, never dropped. The exception message is not stored, because provider errors (and the ingestion and retrieval errors that wrap them) can carry request text or personal data.

| Metric | Definition | Denominator |
|---|---|---|
| Evidence recall | Σ \|expected ∩ retrieved\| / Σ \|expected\| | expected IDs over the 11 supported questions |
| Hit rate | Questions where every expected ID was retrieved | 11 supported questions |
| Citation validity | Answer `sources` ⊆ retrieved IDs. A `CitationError` raised by `generate_answer` counts as invalid. | questions whose generation returned an answer or raised `CitationError` |
| Answer correctness | **Keyword heuristic, not a semantic judge.** Each supported question has key-term groups in `KEY_TERMS` (`src/evaluate.py`), built from the question and its `expected_answer`. Every group needs at least one term, matched case-insensitively on word boundaries, after "cannot" and "n't" are spelled out as "not". Yes/no questions also fail when the answer opens with the opposite word ("yes" when No is expected, "no" when Yes is expected). The answer must also be `supported`. Q12 needs the exact refusal. A failed retrieval or generation counts as not correct. | 12 questions |
| Grounded answer pass rate | Citations valid, `supported` matches the label, the sources include the expected ID, and the answer is correct (row above). Q12 passes only on exactly `{"answer": "I do not know", "sources": [], "supported": false}`. | 12 questions, also split into supported (11) and unsupported (1) |
| Full scenario pass rate | Every checked assertion passes: route, outcome, sources, answer (exact or contains), writes, pause before decision, zero writes before decision, attempts. Expected sources pass when they are a subset of the actual sources; an empty expectation means exactly empty. TS-07 also needs its repeat-failure variant to pass. Assertions the workflow result cannot show (for example claim amount) are listed as unchecked and never counted as passed. | 10 scenarios |
| Writes | Rows the scenario's own submissions file gained: each scenario run, at each k, passes a fresh temporary `submissions.jsonl` to `submit_claim` through `submissions_path=`. A rejected, escalated or idempotent duplicate submit adds no row and counts 0. Writes before the decision are counted the same way at the pause. The number of submit calls is recorded separately as `submit_calls`. | per scenario |
| Latency | Wall-clock time per call with `perf_counter`, median and max, reported separately for retrieval and generation | calls that ran |
| Estimated Bedrock cost | See below | one full component run |

## Cost method

- **Chat tokens (observed):** captured with LangChain's `get_usage_metadata_callback()` around each `generate_answer` call, then summed per model. If no usage is captured, the value is `unavailable`, not zero.
- **Embedding tokens (estimate):** LangChain's Titan wrapper does not report usage. The runner records observed embedding tokens as `unavailable` and adds an estimate of ceil(characters / 4) per query, labelled as an estimate. `k` does not change embedding usage, because each query is embedded once whatever k is. The corpus ingest is a one-time cost outside the comparison.
- **Rates:** USD per 1K tokens for Nova Lite input, Nova Lite output and Titan V2, passed on the command line together with the date they were looked up (`--rate-date`). No rates are hard-coded. If any rate is missing, every cost field is `unavailable`. The total is labelled as including the embedding estimate.

## How to reproduce

```bash
export AWS_PROFILE=rag-course AWS_REGION=us-east-1 PYTHONUTF8=1
python -m src.ingest                       # once; same store for both runs

RATES="--rate-date YYYY-MM-DD --nova-input-per-1k <usd> --nova-output-per-1k <usd> --titan-per-1k <usd>"
python -m src.evaluate components --k 3 --out runtime/eval/components_k3.json $RATES
python -m src.evaluate components --k 5 --out runtime/eval/components_k5.json $RATES
python -m src.evaluate compare runtime/eval/components_k3.json runtime/eval/components_k5.json

# After graph integration (adapters wired on integration day; the submit_claim
# adapter must accept submissions_path=, as EXP-09's submit_claim does):
python -m src.evaluate scenarios --k 3 --out runtime/eval/scenarios_k3.json
python -m src.evaluate scenarios --k 5 --out runtime/eval/scenarios_k5.json
python -m src.evaluate compare runtime/eval/scenarios_k3.json runtime/eval/scenarios_k5.json
```

The runner refuses to overwrite an existing output without `--force`. Each output JSON records the mode (`live`, `integrated` or `mock`), the model IDs, the region, the git commit, package versions, the fixture hash, per-question and per-scenario details, and the k actually used. Results produced with fakes are labelled `mock`, and `compare` prints a banner for them.

## Results

| Metric | k=3 | k=5 |
|---|---|---|
| Evidence recall on supported questions | Not measured | Not measured |
| Hit rate on supported questions | Not measured | Not measured |
| Citation validity | Not measured | Not measured |
| Answer correctness (keyword heuristic) | Not measured | Not measured |
| Grounded answer pass rate | Not measured | Not measured |
| Full scenario pass rate | Not measured | Not measured |
| Latency (retrieval / generation, median) | Not measured | Not measured |
| Chat tokens (input / output, observed) | Not measured | Not measured |
| Estimated Bedrock cost | Not measured | Not measured |

Model IDs, region, rate date and commit: not recorded yet (no run).

## Limitations

- The sample is small: 12 labelled questions, only one of them unsupported, and 10 scenarios. One question changes a rate by several points.
- There is a single run per variant. Temperature 0 reduces variation in the model's output but does not guarantee identical output across runs.
- Latency includes network time and Bedrock's adaptive retries (up to 5 attempts). Token usage from failed attempts is not captured.
- Embedding cost is an estimate, not an observation.
- Answer correctness is a keyword heuristic. It catches a wrong limit, a missing qualifier or an answer that opens with the wrong yes/no, but it can pass a wrong answer that happens to contain the key terms, and fail a correct one worded without them.
- Scenario checks cover only what the workflow result exposes. Unchecked assertions are listed per scenario.

## Decision on final k

_Pending the measured run. Record which k is kept, citing the recall, grounded pass, scenario pass, latency and cost rows above._
