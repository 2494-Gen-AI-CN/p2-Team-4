import copy
import json
from pathlib import Path

import pytest

from src.reviewer import BedrockReviewer, review_draft
from src.state import new_request_state

ROOT = Path(__file__).resolve().parents[1]
POLICIES = [
    {**p, "chunk_id": p["id"] + "-test"}
    for p in json.loads((ROOT / "data/policies.json").read_text())
]
CASES = json.loads((ROOT / "tests/fixtures/reviewer_cases.json").read_text())


class Fake:
    def __init__(self, output=None, error=False):
        self.output = (
            output if output is not None else {"decision": "pass", "feedback": ""}
        )
        self.calls = []
        self.error = error

    def review(self, payload):
        self.calls.append(copy.deepcopy(payload))
        if self.error:
            raise RuntimeError("secret qa@example.invalid 416-555-0100")
        payload.clear()
        return self.output


def state(category="meal", amount=35, days=5, receipt=True):
    s = new_request_state("A", "Submit EXP001")
    s.update(
        route="reimbursement_request",
        claim_id="EXP001",
        attempts=1,
        facts={
            "claim_id": "EXP001",
            "category": category,
            "amount": amount,
            "receipt_present": receipt,
            "days_since_expense": days,
        },
        documents=copy.deepcopy(POLICIES[:7]),
        supported=True,
        draft=f"EXP001: CAD {amount}. Human approval required.",
        sources=[p["id"] for p in POLICIES[:7]],
    )
    return s


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_shared_review_fixtures(case):
    s = new_request_state("A", "Review this request")
    s.update(case["state"])
    s["claim_id"] = s["facts"].get("claim_id")
    result = review_draft(s, reviewer=Fake(case["mock_reviewer_output"]))
    assert result["decision"] == case.get("expected_final_review_decision", "escalate")


@pytest.mark.parametrize(
    "category,amount,days,receipt,decision",
    [
        ("meal", 40, 30, True, "pass"),
        ("meal", 40.01, 5, True, "escalate"),
        ("hotel", 200, 30, True, "pass"),
        ("hotel", 200.01, 5, True, "escalate"),
        ("transport", 999, 30, True, "pass"),
        ("transport", 25, 31, True, "escalate"),
        ("meal", 35, 5, False, "escalate"),
        ("alcohol", 30, 5, True, "reject"),
        ("meal", 0, 0, True, "pass"),
    ],
)
def test_hard_rules_cannot_be_overridden(category, amount, days, receipt, decision):
    fake = Fake()
    result = review_draft(state(category, amount, days, receipt), reviewer=fake)
    assert result["decision"] == decision
    assert len(fake.calls) == (1 if decision == "pass" else 0)


@pytest.mark.parametrize(
    "draft",
    [
        "EXP001 is recommended for approval. The CAD 40 limit applies.",
        "EXP001 for CAD 35. The CAD 40 limit applies.",
        "If a receipt is missing, claims are held.",
        "When a receipt is missing, claims require manual review.",
        "Claims must be submitted within 30 days since the expense.",
    ],
)
def test_policy_rules_are_not_mistaken_for_record_contradictions(draft):
    s = state()
    s["draft"] = draft
    fake = Fake()
    assert review_draft(s, reviewer=fake)["decision"] == "pass"
    assert len(fake.calls) == 1  # Semantic review still runs.


@pytest.mark.parametrize(
    "draft",
    [
        "EXP001: CAD 40.",
        "EXP001 for CAD 40.",
        "EXP001 for $40.",
        "EXP001 amount is CAD 40.",
        "The claim amount is CAD 40.",
        "EXP001 receipt missing.",
        "EXP001 is 30 days old.",
    ],
)
def test_explicit_wrong_claim_facts_still_retry_even_when_values_are_policy_limits(
    draft,
):
    s = state()
    s["draft"] = draft
    fake = Fake()
    assert review_draft(s, reviewer=fake)["decision"] == "retry"
    assert fake.calls == []


def test_reviewer_nova_schema_and_bounded_retries_on_lazy_client(monkeypatch):
    import boto3

    calls = []

    class Client:
        def converse(self, **kwargs):
            schema = kwargs["toolConfig"]["tools"][0]["toolSpec"]["inputSchema"]["json"]
            assert set(schema) == {"type", "properties", "required"}
            assert set(schema["required"]) == {"decision", "feedback"}
            return {
                "stopReason": "tool_use",
                "output": {
                    "message": {
                        "content": [
                            {
                                "toolUse": {
                                    "name": "review_draft",
                                    "input": {"decision": "pass", "feedback": ""},
                                }
                            }
                        ]
                    }
                },
            }

    class Session:
        def __init__(self, **kwargs):
            calls.append(kwargs)

        def client(self, service, **kwargs):
            assert service == "bedrock-runtime"
            assert kwargs["config"].retries == {
                "mode": "standard",
                "total_max_attempts": 3,
            }
            return Client()

    monkeypatch.setattr(boto3, "Session", Session)
    monkeypatch.setenv("AWS_PROFILE", "test-profile")
    monkeypatch.setenv("AWS_REGION", "ca-central-1")
    provider = BedrockReviewer()
    assert calls == []
    assert review_draft(state(), reviewer=provider)["decision"] == "pass"
    assert calls == [{"profile_name": "test-profile", "region_name": "ca-central-1"}]


@pytest.mark.parametrize(
    "field,value",
    [
        ("amount", True),
        ("amount", "35"),
        ("amount", -1),
        ("amount", float("inf")),
        ("amount", float("nan")),
        ("days_since_expense", True),
        ("days_since_expense", 1.5),
        ("days_since_expense", -1),
        ("days_since_expense", 10**5000),
        ("receipt_present", "true"),
        ("category", "other"),
        ("claim_id", "EXP01"),
        ("claim_id", "EXP002"),
        ("approved", True),
    ],
    ids=lambda x: "huge" if isinstance(x, int) and x.bit_length() > 100 else str(x),
)
def test_invalid_claim_data_escalates(field, value):
    s = state()
    s["facts"][field] = value
    fake = Fake()
    assert review_draft(s, reviewer=fake)["decision"] == "escalate"
    assert not fake.calls


@pytest.mark.parametrize("id_", ["POL-001", "POL-003", "POL-004", "POL-006", "POL-007"])
def test_missing_mandatory_policy_never_passes(id_):
    s = state()
    s["documents"] = [d for d in s["documents"] if d["id"] != id_]
    assert review_draft(s, reviewer=Fake())["decision"] == "escalate"


@pytest.mark.parametrize("attempt,decision", [(1, "retry"), (2, "escalate")])
@pytest.mark.parametrize("fault", ["citation", "amount", "claim", "inline"])
def test_faults_retry_once_then_escalate(attempt, decision, fault):
    s = state()
    s["attempts"] = attempt
    if fault == "citation":
        s["sources"] = ["POL-999"]
    if fault == "inline":
        s["draft"] += " See POL-999."
    if fault == "amount":
        s["draft"] = "EXP001: CAD 999."
    if fault == "claim":
        s["draft"] = "EXP002: CAD 35."
    fake = Fake()
    assert review_draft(s, reviewer=fake)["decision"] == decision
    assert not fake.calls


@pytest.mark.parametrize(
    "output",
    [
        {},
        "approve",
        {"decision": "approve", "feedback": ""},
        {"decision": "pass", "feedback": 1},
        {"decision": "pass", "feedback": "", "approved": True},
    ],
)
def test_bad_model_output_fails_closed(output):
    assert review_draft(state(), reviewer=Fake(output))["decision"] == "escalate"


def test_semantic_retry_is_bounded_and_feedback_is_masked():
    s = state()
    fake = Fake({"decision": "retry", "feedback": "qa@example.invalid 416-555-0100"})
    r = review_draft(s, reviewer=fake)
    assert r == {"decision": "retry", "feedback": "[EMAIL] [PHONE]"}
    s["attempts"] = 2
    assert review_draft(s, reviewer=fake)["decision"] == "escalate"


def test_fixed_unsupported_refusal_and_invalid_support():
    s = state()
    s.update(
        route="policy_question",
        facts={},
        draft="I do not know",
        sources=[],
        supported=False,
    )
    fake = Fake()
    assert review_draft(s, reviewer=fake)["decision"] == "pass" and not fake.calls
    s["sources"] = ["POL-001"]
    assert review_draft(s, reviewer=fake)["decision"] == "retry"


def test_privacy_no_mutation_and_no_authorization():
    s = state()
    s["masked_message"] = "qa@example.invalid 416-555-0100"
    s["documents"][0]["content"] += " qa@example.invalid"
    s["approval"] = "approve"
    s["action_id"] = "old"
    before = copy.deepcopy(s)
    fake = Fake()
    assert review_draft(s, reviewer=fake)["decision"] == "pass"
    assert s == before
    payload = json.dumps(fake.calls)
    assert "example.invalid" not in payload and "555-0100" not in payload
    assert "approval" not in fake.calls[0] and "action_id" not in fake.calls[0]


def test_provider_exception_and_missing_configuration_are_safe(monkeypatch):
    s = state()
    r = review_draft(s, reviewer=Fake(error=True))
    assert r["decision"] == "escalate" and "secret" not in json.dumps(r)
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    assert review_draft(s)["decision"] == "escalate"


def test_bedrock_schema_and_prompt_offline():
    class Client:
        def converse(self, **kwargs):
            self.kwargs = kwargs
            return {
                "stopReason": "tool_use",
                "output": {
                    "message": {
                        "content": [
                            {
                                "toolUse": {
                                    "name": "review_draft",
                                    "input": {"decision": "pass", "feedback": ""},
                                }
                            }
                        ]
                    }
                },
            }

    client = Client()
    assert review_draft(state(), reviewer=BedrockReviewer(client))["decision"] == "pass"
    assert "independent ExpenseGuard reviewer" in client.kwargs["system"][0]["text"]
    assert client.kwargs["toolConfig"]["toolChoice"] == {
        "tool": {"name": "review_draft"}
    }
    revised = state()
    revised["attempts"] = 2
    revised["review_feedback"] = "Replace the old amount of CAD 999."
    assert review_draft(revised, reviewer=BedrockReviewer(client))["decision"] == "pass"
    sent = json.loads(client.kwargs["messages"][0]["content"][0]["text"])
    assert sent["draft"] == revised["draft"]
    assert sent["feedback"] == ""
    assert "CAD 999" in revised["review_feedback"]


@pytest.mark.parametrize(
    "text",
    ["EXP001 receipt missing.", "EXP001 receipt false.", "EXP001 is 99 days old."],
)
def test_explicit_fact_contradiction_retries_without_model(text):
    s = state()
    s["draft"] = text
    fake = Fake()
    assert review_draft(s, reviewer=fake)["decision"] == "retry"
    assert not fake.calls


def test_real_reviewer_in_graph_enforces_rules_before_fake_pass():
    from dataclasses import replace
    from functools import partial
    from src.graph import run_workflow
    from tests.test_routing import Harness

    h = Harness("reimbursement_request", "EXP002")
    h.answers[0]["answer"] = "EXP002: CAD 65."
    fake = Fake()
    result = run_workflow(
        "Submit EXP002",
        "A",
        adapters=replace(h.adapters(), reviewer=partial(review_draft, reviewer=fake)),
    )
    assert result["outcome"] == "escalated" and not fake.calls
    assert h.count("approval") == h.count("submit") == 0


def test_real_reviewer_graph_retry_then_correction():
    from dataclasses import replace
    from functools import partial
    from src.graph import run_workflow
    from tests.test_routing import Harness

    h = Harness()
    h.answers = [
        {"answer": "Meal maximum CAD 999.", "sources": ["POL-001"], "supported": True},
        {"answer": "Meal maximum CAD 40.", "sources": ["POL-001"], "supported": True},
    ]

    class Semantic:
        def review(self, payload):
            return {
                "decision": "retry" if "999" in payload["draft"] else "pass",
                "feedback": "The meal maximum is CAD 40.",
            }

    r = run_workflow(
        "Meal limit?",
        "A",
        adapters=replace(
            h.adapters(), reviewer=partial(review_draft, reviewer=Semantic())
        ),
    )
    assert r["outcome"] == "answered" and h.count("generate") == 2
    assert r["trace"].count("review") == 2 and h.count("submit") == 0


@pytest.mark.parametrize("amount", ["-999", "35e3", "1e999999999999999999999999"])
def test_untrusted_draft_number_forms_cannot_bypass_fact_check(amount):
    s = state()
    s["draft"] = f"EXP001 CAD {amount}."
    assert review_draft(s, reviewer=Fake())["decision"] == "retry"


@pytest.mark.parametrize("bad", [{}, None])
def test_incomplete_state_fails_safely(bad):
    assert review_draft(bad, reviewer=Fake())["decision"] == "escalate"


@pytest.mark.parametrize("field", ["amount", "days_since_expense"])
def test_reviewer_rejects_checkpoint_unsafe_integer_before_model(field):
    s = state()
    s["facts"][field] = 10**30
    fake = Fake()
    assert review_draft(s, reviewer=fake)["decision"] == "escalate"
    assert not fake.calls


@pytest.mark.parametrize(
    "index,wrong_category", [(0, "hotel"), (1, "meal"), (2, "approval"), (4, "general")]
)
def test_known_policy_category_cannot_be_mislabeled(index, wrong_category):
    s = state()
    s["documents"][index]["category"] = wrong_category
    fake = Fake()
    assert review_draft(s, reviewer=fake)["decision"] == "escalate"
    assert not fake.calls


def test_frozen_category_mapping_matches_shared_corpus():
    from src.validation import POLICY_CATEGORIES

    canonical = json.loads((ROOT / "data/policies.json").read_text())
    assert dict(POLICY_CATEGORIES) == {doc["id"]: doc["category"] for doc in canonical}
