# Policy corpus provenance

All 24 documents were authored as fictional internal policies for ExpenseGuard AI. No external dataset or real company policy is used. The baseline comes from page 2 of `ExpenseGuard_AI_Implementation_Tickets.pdf` and EXP-01. All amounts are CAD; hotels represent one night. POL-001 through POL-007 are the fixed policy IDs. Additional documents expand retrieval topics without introducing new monetary limits.

## Five example questions
- What is the meal expense limit? → POL-001. Expected: CAD 40 per meal.
- What is the maximum for one night in a hotel? → POL-002. Expected: CAD 200.
- Do all claims need a receipt? → POL-003. Expected: Yes; all claims.
- Can I submit an expense on day 30? → POL-004. Expected: Yes; day 30 is included.
- Can I reimburse alcohol? → POL-005. Expected: No.
