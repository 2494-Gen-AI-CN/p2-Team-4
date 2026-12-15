# R-16 experiment template — not run

Change only retrieval top-k (3 → 5). Use the same corpus, prompts, models, inputs, injected failures, approval decisions and clean initial state for both variants. See `tests/fixtures/retrieval_questions.json` and `scenarios.md`.

| Metric | k=3 | k=5 |
|---|---|---|
| Evidence recall on supported questions | Not measured | Not measured |
| Citation validity | Not measured | Not measured |
| Grounded answer pass rate | Not measured | Not measured |
| Full scenario pass rate | Not measured | Not measured |
| Latency | Not measured | Not measured |
| Estimated Bedrock cost | Not measured | Not measured |

Record model IDs, region, token/embedding usage, rate date, metric denominators and observed outcomes. Explain whether the change helped; no fabricated results.
