# TS-03 · Human approval of a simulated reimbursement

On 2026-12-23, the final EXP-12 live run submitted the synthetic request `Submit EXP001` in an isolated test checkout. The application proposed the CAD 35 meal claim and paused. Only after the human decision did the writer add one simulated submission. The same audit record moved from pending to completed.

**Configuration.** Region `us-east-1`, Nova Lite `amazon.nova-lite-v1:0`, Titan V2 `amazon.titan-embed-text-v2:0`, local Chroma and default k=3. The source matched PR #32, merged as `cd6aee5`.

## Recorded trace

This is the sanitized TS-03 entry from the final real baseline report. Counts are cumulative across the two responses. Raw messages, action IDs and request IDs are omitted.

```json
{
  "status": "PASS",
  "steps": [
    {
      "route": "reimbursement_request",
      "outcome": "awaiting_approval",
      "sources": [
        "POL-001",
        "POL-003",
        "POL-004"
      ],
      "trace": [
        "intake",
        "lookup",
        "retrieval",
        "draft",
        "review",
        "approval",
        "audit_pending",
        "await_approval"
      ],
      "writes": 0,
      "audit_rows": 1,
      "retries": 0
    },
    {
      "route": "reimbursement_request",
      "outcome": "completed",
      "sources": [
        "POL-001",
        "POL-003",
        "POL-004"
      ],
      "trace": [
        "intake",
        "lookup",
        "retrieval",
        "draft",
        "review",
        "approval",
        "audit_pending",
        "await_approval",
        "action",
        "audit"
      ],
      "writes": 1,
      "audit_rows": 1,
      "retries": 0
    }
  ]
}
```

TS-04 exercised the rejection alternative and left zero submissions. The entire final 12-case run used an estimated USD 0.00172576 at the recorded rates. No separate per-case cost was measured. See [all cases](scenarios.md) and [reproduction steps](docs/exp12.md).
