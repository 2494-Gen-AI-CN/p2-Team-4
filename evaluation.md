# R-16 experiment: retrieval top-k 3 vs 5

**Completed on 2026-12-23.** Both comparisons passed the runner's control checks on clean commit `cd6aee50ac76ee175d66bd0d9c061a61cdef1abf` with Python 3.12.10 in `us-east-1`. All provider calls used Bedrock. [Measured results](#results) support keeping k=3.

## Hypothesis

Raising retrieval top-k from 3 (baseline) to 5 (variant) increases evidence recall, because expected evidence ranked 4th or 5th by similarity reaches the answer generator. It should not reduce citation validity or the unsupported-question refusal. The expected costs are more chat input tokens per answer and somewhat higher generation latency.

## What changes

Only `k`, the number of chunks `retrieve_documents` returns.

- **Component run:** the runner calls `retrieve_documents(question, k=<variant>, category=None)`.
- **Scenario run:** the graph's retrieval node always asks for `k=3`. For a policy question that names one category it searches twice, once in that category and once in all policies. The runner wraps the `retrieve_documents` adapter so every search uses the variant `k`, and passes the category filter through unchanged. Each output records the requested and used k for every retrieval call, as evidence that the override took effect. The graph code itself is not modified.

## What is held constant

- Corpus: `data/policies.json`, ingested once into `runtime/chroma/`. Fixtures are never ingested.
- Models: chat `amazon.nova-lite-v1:0` (temperature 0), embeddings `amazon.titan-embed-text-v2:0`, one region.
- Prompts and answer chain: `src/prompts.py` and `src/rag.py`, plus the classifier and reviewer prompts for scenarios.
- Labelled inputs: `tests/fixtures/retrieval_questions.json` (12 questions; Q12 is unsupported) and `tests/fixtures/scenarios.json` (TS-01 to TS-10).
- Component inputs to the generator: `facts={}` and `feedback=""`, with no category filter.
- Scenarios: the same messages, human decisions and deliberate faults for both k values. Each scenario, and TS-07's repeat variant, gets its own `WorkflowRuntime`, a deterministic thread ID (`eval-k<k>-<TS id>`), and temporary submissions and audit files. TS-08's prior message and TS-03/TS-04's resume use the same runtime as their own scenario.

### How this is checked

Each output records these controls before any model call is made:

| Control | What is recorded |
|---|---|
| Corpus | sha256 of the chunks in the Chroma store that was searched, so a store that is out of date with `policies.json` is noticed |
| Prompts | sha256 of the worker prompt and output schema, filled with fixed sample values. Scenario runs add the classifier and reviewer prompts and schemas |
| Embedding fingerprint | `src.ingest.embedding_fingerprint` of the embedder used |
| Generation settings | temperature, token limit and similar settings, read from each real model's configuration (`mock` for a faked model) |
| Models | chat model, embedding model, region, and which of the four models were real or faked |
| Labelled fixture | sha256, ignoring CRLF/LF differences |

`compare` prints **NOT A CONTROLLED COMPARISON** above the table, names each difference and exits with code 1 if any of these, or the mode, does not match or was not recorded. A different git commit, package version or rate, or the same k in both files, is only a warning.

### Deliberate faults

TS-06 makes `lookup_claim` raise `OSError`. TS-07 replaces the first draft with a fixed wrong one ("CAD 400"), and its repeat variant replaces every draft. These are part of the test, so they do not make a report `mock`. Each output lists them under `injected_faults` with the number of times each one fired.

## Metrics and denominators

Every rate is reported as `passed/denominator`. A question or scenario that raised an exception stays in the denominator and counts as not passed. Failures are recorded with their stage and error type only, never dropped. The exception message is not stored, because provider errors (and the ingestion and retrieval errors that wrap them) can carry request text or personal data.

| Metric | Definition | Denominator |
|---|---|---|
| Evidence recall | Σ \|expected ∩ retrieved\| / Σ \|expected\| | expected IDs over the 11 supported questions |
| Hit rate | Questions where every expected ID was retrieved | 11 supported questions |
| Citation validity | Answer `sources` ⊆ retrieved IDs. A `CitationError` raised by `generate_answer` counts as invalid. | questions whose generation returned an answer or raised `CitationError` |
| Answer correctness | **Keyword heuristic, not a semantic judge.** Each supported question has key-term groups in `KEY_TERMS` (`src/evaluate.py`), built from the question and its `expected_answer`. Every group needs at least one term, matched case-insensitively on word boundaries, after "cannot" and "n't" are spelled out as "not". Yes/no questions also fail when the answer opens with the opposite word ("yes" when No is expected, "no" when Yes is expected). **Numbers are compared by value, not as keywords:** every CAD amount in the answer must equal the limit for Q01 (40) and Q02 (200), and every day count must be 30 for Q04. CAD 40, CAD 40.00, $40 and 40 CAD are the same amount. 40.01, 1,040, another currency, a number with no currency, or a second different amount fails. The answer must also be `supported`. Q12 needs the exact refusal. A failed retrieval or generation counts as not correct. | 12 questions |
| Grounded answer pass rate | Citations valid, `supported` matches the label, the sources include the expected ID, and the answer is correct (row above). Q12 passes only on exactly `{"answer": "I do not know", "sources": [], "supported": false}`. | 12 questions, also split into supported (11) and unsupported (1) |
| Full scenario pass rate | Every checked assertion passes: route, outcome, sources, answer (exact or contains; TS-01's limit is compared by value, as for Q01), writes, pause before decision, zero writes before decision, attempts. Expected sources pass when they are a subset of the actual sources; an empty expectation means exactly empty. TS-07 also needs its repeat-failure variant to pass. Assertions the workflow result cannot show (for example claim amount) are listed as unchecked and never counted as passed. | 10 scenarios |
| Writes | Rows the scenario's own submissions file gained: each scenario run, at each k, passes a fresh temporary `submissions.jsonl` to `submit_claim` through `submissions_path=`. A rejected, escalated or idempotent duplicate submit adds no row and counts 0. Writes before the decision are counted the same way at the pause. The number of submit calls is recorded separately as `submit_calls`. | per scenario |
| Latency | Wall-clock time per call with `perf_counter`, median and max, reported separately for retrieval and generation | calls that ran |
| Estimated Bedrock cost | See below | one full component run |

## Cost method

- **Chat tokens (observed):** a LangChain callback counts the model calls each `generate_answer` makes and the usage each call reports. Every question is then one of:
  - `reported`: every call reported its usage.
  - `known_zero`: the model was never called, because retrieval failed or there was no evidence.
  - `unknown`: a call reported no usage, for example because it failed. A faked worker whose calls cannot be seen is also unknown.
- **Partial usage:** if any question is `unknown`, the tokens, chat cost and total cost of the run are `unavailable`. The tokens that were reported, and their cost, are kept as an observed subtotal marked `(partial)`. Do not report the subtotal as the cost of the run.
- **Embedding tokens (estimate):** LangChain's Titan wrapper does not report usage. The runner records observed embedding tokens as `unavailable` and adds an estimate of ceil(characters / 4) per query, labelled as an estimate. `k` does not change embedding usage, because each query is embedded once whatever k is. The corpus ingest is a one-time cost outside the comparison.
- **Rates:** USD per 1K tokens for Nova Lite input, Nova Lite output and Titan V2, passed on the command line together with the date they were looked up (`--rate-date`). No rates are hard-coded. Each rate must be a finite number of zero or more. If the rates are left out, every cost field is `unavailable`. The total is labelled as including the embedding estimate.

## How to reproduce

Follow the [live setup](docs/integration.md#3-prepare-a-separate-live-test-checkout) and ingestion and preflight steps first. Use a clean checkout, the same activated environment and one verified store. These Git Bash commands incur charges. Choose unused filenames for each experiment. The recorded rates below are historical USD per 1,000 tokens. Check the [regional Bedrock price list](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrock/current/us-east-1/index.json) before any new run and use the same rates and date for both depths.

```bash
rates=(--rate-date 2026-12-23 --nova-input-per-1k 0.00006 --nova-output-per-1k 0.00024 --titan-per-1k 0.00002)
python -m src.evaluate components --k 3 --out runtime/eval/components_k3.json "${rates[@]}"
python -m src.evaluate components --k 5 --out runtime/eval/components_k5.json "${rates[@]}"
python -m src.evaluate compare runtime/eval/components_k3.json runtime/eval/components_k5.json
python -m src.evaluate scenarios --k 3 --out runtime/eval/scenarios_k3.json
python -m src.evaluate scenarios --k 5 --out runtime/eval/scenarios_k5.json
python -m src.evaluate compare runtime/eval/scenarios_k3.json runtime/eval/scenarios_k5.json
```

Both run commands also accept `--store PATH` for a store that is not in `runtime/chroma`, and refuse to overwrite an existing output without `--force`.

| Exit code | Meaning |
|---|---|
| 0 | The run was written, or the comparison is controlled |
| 1 | The run could not start (missing AWS setting, store or module; nothing is written), or the comparison is not controlled |
| 2 | Invalid arguments or rates, an output that already exists, or files that cannot be compared |

Each output JSON records the mode, the controls above, the git commit, package versions, per-question and per-scenario details, and the k actually used. The mode is `live` (components) or `integrated` (scenarios) when every model is real. Replacing any of the four models (classifier, embeddings, worker, reviewer) with a fake makes it `mock`, and `compare` prints a banner for it. Only the tests can do that; there is no command-line option.

The offline check runs the same commands with fake models:

```bash
python -m pytest tests/test_rag.py -q
```

## Results

The corpus fingerprint matched across all four outputs. Within each pair the fixture and prompt hashes, dependencies, revision, generation settings, region and provider configuration matched. Each pair ran k=3 first.

### Component evaluation

| Component metric | k=3 | k=5 |
|---|---:|---:|
| Evidence recall | 11/11 | 11/11 |
| Supported questions retrieving all expected IDs | 11/11 | 11/11 |
| Citation IDs contained in retrieved IDs | 12/12 | 12/12 |
| Answer correctness by keyword rules | 8/12 (66.7%) | 8/12 (66.7%) |
| Grounded pass, all | 8/12 (66.7%) | 8/12 (66.7%) |
| Grounded pass, supported only | 7/11 (63.6%) | 7/11 (63.6%) |
| Exact unsupported refusal | 1/1 | 1/1 |
| Execution failures | 0 | 0 |
| Retrieval median / max, ms | 1,631.8 / 1,930.8 | 1,590.9 / 1,672.7 |
| Generation median / max, ms | 2,704.1 / 3,151.1 | 2,637.2 / 2,969.8 |
| Observed Nova input / output tokens | 11,543 / 480 | 12,768 / 506 |
| Estimated Titan input tokens | 121 | 121 |
| Estimated inference cost, USD | 0.00081020 | 0.00088994 |

All 12 queries returned the requested number of chunks in each run. An empty citation list also passes the subset check. It cannot establish that the answer used the evidence correctly.

**Four questions missed the scoring threshold in each arm.** The original scores stand.

| Question | What happened |
|---|---|
| Q04, day 30 | k=3 answered “Yes, you can submit an expense on day 30.” and cited POL-004. The number passed, but the wording lacked one of the required terms (`included`, `inclusive`, `including` or `within`). k=5 retrieved POL-004 and returned `I do not know` without a citation. |
| Q05, alcohol | Both retrieved POL-005, which prohibits reimbursement, but returned `I do not know` without citations. |
| Q09, duplicate submission | Both retrieved POL-012, which prohibits duplicates, but returned `I do not know` without citations. The UI separately blocked a duplicate submission. |
| Q10, money transfer | Both cited POL-019 and correctly answered “No, submitting a claim does not transfer money.” The scorer also required `simulated`, `simulation` or `simulate`. |

### Integrated scenarios

| Integrated EXP-04 metric | k=3 | k=5 |
|---|---:|---:|
| TS-01 through TS-10 passing all checked assertions | 10/10 | 10/10 |
| TS-07 correction / repeated fault escalation | Pass / pass | Pass / pass |
| Assertions unavailable to this runner | 7 | 7 |
| Requested depth → actual adapter depth | 3 → 3 | 3 → 5 |
| Meal-filtered / unfiltered searches, including fallback | 3 / 7 | 3 / 7 |
| Writes before decision / after rejection | 0 / 0 | 0 / 0 |
| Total simulated writes, TS-03 only | 1 | 1 |
| Median per base case, ms | 6,481.7 | 6,431.3 |
| External meter, observed Nova input / output | 23,393 / 1,122 | 24,807 / 1,097 |
| External meter, estimated Titan tokens | 53 | 53 |
| External meter, estimated USD | 0.00167392 | 0.00175276 |

The scenario JSON has no native usage or cost figures. The last three rows use a separate SDK meter for the entire run. Per-case costs are unavailable. Timing uses the ten recorded case durations, including the repeat within TS-07. The seven unchecked assertions concern claim ID and amount in TS-02 and TS-05, friendly error text in TS-06, and claim ID and receipt in TS-08. They were excluded from the pass count. The separate EXP-12 acceptance suite checks more detail, counts the repeated fault separately and adds a privacy test.

## Limitations

- The sample is small: 12 labelled questions, only one of them unsupported, and 10 scenarios. One question changes a rate by several points.
- There is a single run per variant. Temperature 0 reduces variation in the model's output but does not guarantee identical output across runs.
- Latency includes network time and Bedrock's adaptive retries (up to 5 attempts). Token usage from failed attempts is not captured.
- Embedding cost is an estimate, not an observation.
- Answer correctness is a keyword heuristic. It catches a missing qualifier or an answer that opens with the wrong yes/no, but it can pass a wrong answer that happens to contain the key terms, and fail a correct one worded without them.
- The exact-number check is strict. A correct answer that also mentions another amount or day count ("day 31 is too late"), or writes the number in words, is marked wrong.
- The graph turns every provider failure into "escalated", so a scenario that expects an escalation (TS-05) could pass during a Bedrock outage. Run the preflight first, and check the other scenarios before trusting that row.
- Scenario runs do not record token usage or cost.
- Scenario checks cover only what the workflow result exposes. Unchecked assertions are listed per scenario.

## Decision on final k

**Keep k=3, the existing application default.** Both depths retrieved all labelled evidence and tied on grounded answers and integrated scenarios. k=5 added 1,225 Nova input tokens and 9.84% to the component cost. Its median retrieval and generation times were lower by 40.9 and 66.9 ms respectively, but a single ordered run per depth cannot establish a speed advantage. The extra chunks did not recover Q05 or Q09, and k=5 declined the day-30 question. This small sample gives no reason to change the default.
