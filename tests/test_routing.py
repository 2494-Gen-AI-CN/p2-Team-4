"""EXP-06 offline orchestration tests. All adapter outputs are test doubles."""

import copy
import json
import socket
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pytest
from langgraph.graph.state import CompiledStateGraph

from src.graph import ThreadMemory, WorkflowAdapters, build_workflow, run_workflow
from src.nodes import APPROVAL_UNAVAILABLE, OUT_OF_SCOPE, WorkflowNodes
from src.state import new_request_state

ROOT = Path(__file__).resolve().parents[1]
POLICIES = {
    item["id"]: {**item, "chunk_id": f"{item['id']}-test"}
    for item in json.loads((ROOT / "data/policies.json").read_text(encoding="utf-8"))
}
CLAIMS = {
    item["claim_id"]: item
    for item in json.loads(
        (ROOT / "tests/fixtures/sample_claims.json").read_text(encoding="utf-8")
    )
}
PUBLIC_KEYS = {
    "request_id",
    "route",
    "outcome",
    "answer",
    "sources",
    "trace",
    "action_id",
    "proposal",
}


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("Network access is forbidden in offline routing tests")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")


class Harness:
    def __init__(self, route="policy_question", claim_id="EXP001"):
        self.route = route
        self.claim_id = claim_id
        self.classification = None
        self.claim = copy.deepcopy(CLAIMS[claim_id])
        self.documents = [copy.deepcopy(POLICIES["POL-001"])]
        self.exact_missing = set()
        self.answers = [
            {"answer": "CAD 40 per meal.", "sources": ["POL-001"], "supported": True}
        ]
        self.reviews = [{"decision": "pass", "feedback": ""}]
        self.failures = set()
        self.calls = []
        self.logs = []
        self.approval_result = None
        self.audit_result = None

    def record(self, name, *args):
        self.calls.append((name, copy.deepcopy(args)))
        if name in self.failures:
            raise RuntimeError("ADAPTER_SECRET qa@example.invalid +1 (416) 555-0100")

    def classify(self, messages):
        self.record("classifier", messages)
        if self.classification is not None:
            return self.classification
        return {
            "route": self.route,
            "claim_id": self.claim_id
            if self.route in ("claim_lookup", "reimbursement_request")
            else None,
        }

    def retrieve(self, query, k=3, category=None):
        self.record("retrieve", query, k, category)
        return self.documents

    def exact(self, ids):
        self.record("exact", ids)
        return [
            copy.deepcopy(POLICIES[id_]) for id_ in ids if id_ not in self.exact_missing
        ]

    def generate(self, request, documents, facts, feedback):
        self.record("generate", request, documents, facts, feedback)
        return self.answers[min(self.count("generate") - 1, len(self.answers) - 1)]

    def lookup(self, claim_id):
        self.record("lookup", claim_id)
        return self.claim

    def reviewer(self, state):
        self.record("reviewer", state)
        return self.reviews[min(self.count("reviewer") - 1, len(self.reviews) - 1)]

    def submit(self, claim_id, action_id, approved=False, *, approved_claim):
        self.record("submit", claim_id, action_id, approved)
        raise AssertionError("EXP-06 must never invoke the writer")

    def approval(self, state):
        self.record("approval", state)
        return self.approval_result

    def audit(self, state):
        self.record("audit", state)
        self.logs.append(copy.deepcopy(state))
        return self.audit_result

    def count(self, name):
        return sum(call[0] == name for call in self.calls)

    def args(self, name, index=0):
        return [call[1] for call in self.calls if call[0] == name][index]

    def adapters(self):
        return WorkflowAdapters(
            classifier=self,
            retrieve_documents=self.retrieve,
            get_policy_documents=self.exact,
            generate_answer=self.generate,
            lookup_claim=self.lookup,
            submit_claim=self.submit,
            write_log=self.audit,
            reviewer=self.reviewer,
            approval=self.approval,
        )

    def run(self, message="Meal expense limit?", **kwargs):
        result = run_workflow(message, "A", adapters=self.adapters(), **kwargs)
        assert self.count("submit") == 0
        return result


def assert_public(result, route, outcome):
    assert set(result) == PUBLIC_KEYS
    assert result["route"] == route and result["outcome"] == outcome
    assert isinstance(result["request_id"], str) and result["request_id"]
    assert isinstance(result["answer"], str) and result["answer"]
    assert isinstance(result["sources"], list) and all(
        isinstance(x, str) for x in result["sources"]
    )
    assert isinstance(result["trace"], list) and all(
        isinstance(x, str) for x in result["trace"]
    )
    assert result["action_id"] is None and result["proposal"] is None


def test_real_compiled_graph_and_actual_stream_trace():
    h = Harness()
    compiled = build_workflow(h.adapters())
    assert isinstance(compiled, CompiledStateGraph)
    topology = compiled.get_graph()
    assert {
        "intake",
        "retrieval",
        "lookup",
        "draft",
        "review",
        "approval",
        "action",
        "audit",
        "refusal",
    } <= set(topology.nodes)
    assert not any(edge.target == "action" for edge in topology.edges)
    initial = new_request_state("A", "Meal limit?")
    events = list(compiled.stream(initial, stream_mode="updates"))
    actual = [name for event in events for name in event]
    assert actual == ["intake", "retrieval", "draft", "review", "audit"]
    assert events[-1]["audit"]["trace"] == actual
    assert all(
        update["request_id"] == initial["request_id"]
        for event in events
        for update in event.values()
    )


def test_policy_supported_and_category_filter():
    h = Harness()
    result = h.run()
    assert_public(result, "policy_question", "answered")
    assert result["answer"] == "CAD 40 per meal." and result["sources"] == ["POL-001"]
    assert h.args("retrieve")[1:] == (3, "meal")
    assert h.args("generate")[1] == h.documents
    assert len(h.logs) == 1 and h.logs[0]["request_id"] == result["request_id"]
    assert result["trace"] == ["intake", "retrieval", "draft", "review", "audit"]


@pytest.mark.parametrize(
    "message,category,policy",
    [
        ("Hotel limit?", "hotel", "POL-002"),
        ("Taxi policy?", "transport", "POL-008"),
        ("Alcohol policy?", "prohibited", "POL-005"),
        ("General expense policy?", None, "POL-003"),
        ("Meal and hotel limits?", None, "POL-001"),
    ],
)
def test_explicit_categories(message, category, policy):
    h = Harness()
    h.documents = [copy.deepcopy(POLICIES[policy])]
    h.answers[0]["sources"] = [policy]
    result = h.run(message)
    assert result["outcome"] == "answered"
    assert h.args("retrieve")[2] == category


def test_broken_category_filter_escalates():
    h = Harness()
    h.documents = [POLICIES["POL-002"]]
    result = h.run()
    assert result["outcome"] == "escalated" and h.count("generate") == 0


@pytest.mark.parametrize("supported", [False, True])
def test_unsupported_and_empty_evidence_are_not_service_failures(supported):
    h = Harness()
    if supported:
        h.documents = []
    else:
        h.answers = [{"answer": "Unknown policy", "sources": [], "supported": False}]
    result = h.run("Pet boarding policy?")
    assert_public(result, "policy_question", "answered")
    assert result["answer"] == "I do not know" and result["sources"] == []
    assert h.count("reviewer") == 0
    assert h.count("generate") == (0 if supported else 1)


@pytest.mark.parametrize(
    "raw",
    [
        None,
        {},
        "raw output",
        {"answer": "", "sources": [], "supported": True},
        {"answer": " ", "sources": ["POL-001"], "supported": True},
        {"answer": "invented", "sources": ["POL-999"], "supported": True},
        {"answer": "no citations", "sources": [], "supported": True},
        {"answer": "no", "sources": "POL-001", "supported": True},
        {"answer": "no", "sources": ["POL-001"], "supported": "true"},
        {
            "answer": "approved",
            "sources": ["POL-001"],
            "supported": True,
            "approval": "approve",
        },
    ],
)
def test_malformed_or_uncited_answers_escalate(raw):
    h = Harness()
    h.answers = [raw]
    result = h.run()
    assert_public(result, "policy_question", "escalated")


@pytest.mark.parametrize(
    "message,category,filtered_id,general_id",
    [
        (
            "How many days do I have to submit a taxi receipt?",
            "transport",
            "POL-009",
            "POL-004",
        ),
        ("What if I lost my hotel receipt?", "hotel", "POL-002", "POL-003"),
    ],
)
def test_category_questions_include_general_policy_evidence(
    message, category, filtered_id, general_id
):
    h = Harness()

    def retrieve(query, k=3, category=None):
        h.record("retrieve", query, k, category)
        return [copy.deepcopy(POLICIES[filtered_id if category else general_id])]

    h.answers = [
        {
            "answer": "See the supplied general policy.",
            "sources": [general_id],
            "supported": True,
        }
    ]
    result = run_workflow(
        message, "A", adapters=replace(h.adapters(), retrieve_documents=retrieve)
    )
    assert result["outcome"] == "answered"
    assert [h.args("retrieve", i)[1:] for i in range(2)] == [(3, category), (3, None)]
    assert {d["id"] for d in h.args("generate")[1]} == {filtered_id, general_id}
    assert h.count("submit") == 0


def test_filtered_and_general_results_deduplicate_identical_chunks():
    h = Harness()
    assert h.run()["outcome"] == "answered"
    assert h.count("retrieve") == 2
    assert len(h.args("generate")[1]) == 1


def test_failed_general_search_cannot_produce_a_partial_supported_answer():
    h = Harness()

    def retrieve(query, k=3, category=None):
        if category is None:
            raise OSError("SECRET qa@example.invalid")
        return [copy.deepcopy(POLICIES["POL-001"])]

    result = run_workflow(
        "Meal limit?", "A", adapters=replace(h.adapters(), retrieve_documents=retrieve)
    )
    assert result["outcome"] == "escalated"
    assert h.count("generate") == h.count("submit") == 0
    assert "SECRET" not in json.dumps(result)
    assert h.count("reviewer") == 0


@pytest.mark.parametrize("raw", [None, {}, [None], [{"id": "POL-001"}]])
def test_malformed_documents_escalate(raw):
    h = Harness()
    h.documents = raw
    assert h.run()["outcome"] == "escalated"


def test_claim_lookup_returns_only_verified_facts():
    h = Harness("claim_lookup")
    result = h.run("Show EXP001")
    assert_public(result, "claim_lookup", "completed")
    assert (
        result["answer"]
        == "EXP001: CAD 35; category meal; receipt present; 5 days since expense."
    )
    assert result["trace"] == ["intake", "lookup", "audit"]
    assert h.count("retrieve") == h.count("generate") == h.count("reviewer") == 0
    assert result["sources"] == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("claim_id", "EXP003"),
        ("claim_id", "EXP01"),
        ("category", "secret"),
        ("amount", True),
        ("amount", -1),
        ("amount", float("nan")),
        ("amount", float("inf")),
        ("amount", "35"),
        ("amount", Decimal("35")),
        ("receipt_present", "false"),
        ("receipt_present", 1),
        ("days_since_expense", -1),
        ("days_since_expense", True),
        ("days_since_expense", 1.5),
        ("approved", True),
    ],
)
def test_invalid_claim_facts_escalate(field, value):
    h = Harness("claim_lookup")
    h.claim[field] = value
    result = h.run("Show EXP001")
    assert_public(result, "claim_lookup", "escalated")
    assert result["trace"] == ["intake", "lookup", "audit"]


@pytest.mark.parametrize("claim", [None, {}, [], "missing"])
def test_missing_or_malformed_claim(claim):
    h = Harness("claim_lookup")
    h.claim = claim
    assert h.run("Show EXP001")["outcome"] == "escalated"


@pytest.mark.parametrize("amount,days", [(0, 0), (40, 30), (35.5, 1)])
def test_structurally_valid_claim_boundaries(amount, days):
    h = Harness("claim_lookup")
    h.claim.update(amount=amount, days_since_expense=days)
    assert h.run("Show EXP001")["outcome"] == "completed"


def test_reimbursement_fetches_missing_evidence_and_stops_at_approval():
    h = Harness("reimbursement_request")
    result = h.run("Submit EXP001")
    assert_public(result, "reimbursement_request", "escalated")
    assert result["answer"] == APPROVAL_UNAVAILABLE
    assert h.args("exact")[0] == ["POL-003", "POL-004", "POL-006", "POL-007"]
    assert set(doc["id"] for doc in h.args("generate")[1]) == {
        "POL-001",
        "POL-003",
        "POL-004",
        "POL-006",
        "POL-007",
    }
    assert result["trace"] == [
        "intake",
        "lookup",
        "retrieval",
        "draft",
        "review",
        "approval",
        "audit",
    ]
    proposal = h.args("approval")[0]["proposal"]
    assert proposal["claim_id"] == "EXP001" and proposal["amount"] == 35
    assert h.args("approval")[0]["action_id"] is None


@pytest.mark.parametrize(
    "claim_id,required",
    [
        ("EXP003", {"POL-002", "POL-003", "POL-004", "POL-006", "POL-007"}),
        ("EXP004", {"POL-003", "POL-004", "POL-006"}),
        ("EXP005", {"POL-005"}),
    ],
)
def test_mandatory_policies_by_category(claim_id, required):
    h = Harness("reimbursement_request", claim_id)
    h.documents = []
    h.answers[0]["sources"] = [sorted(required)[0]]
    h.run(f"Submit {claim_id}")
    assert set(h.args("exact")[0]) == required


def test_complete_evidence_does_not_require_exact_lookup():
    h = Harness("reimbursement_request")
    h.documents = [
        POLICIES[id_] for id_ in ("POL-001", "POL-003", "POL-004", "POL-006", "POL-007")
    ]
    h.run("Submit EXP001")
    assert h.count("exact") == 0


def test_missing_mandatory_evidence_stops_before_generation():
    h = Harness("reimbursement_request")
    h.exact_missing = {"POL-006"}
    result = h.run("Submit EXP001")
    assert result["outcome"] == "escalated" and "missing" in result["answer"]
    assert h.count("generate") == h.count("reviewer") == h.count("approval") == 0


@pytest.mark.parametrize(
    "decision,outcome", [("reject", "rejected"), ("escalate", "escalated")]
)
def test_reviewer_decisions_stop_reimbursement(decision, outcome):
    h = Harness("reimbursement_request")
    h.reviews = [{"decision": decision, "feedback": "Synthetic review decision"}]
    result = h.run("Submit EXP001")
    assert_public(result, "reimbursement_request", outcome)
    assert h.count("approval") == 0


@pytest.mark.parametrize(
    "review",
    [
        None,
        {},
        "approve",
        {"decision": "approve", "feedback": ""},
        {"decision": "pass"},
        {"decision": "pass", "feedback": 1},
        {"decision": "pass", "feedback": "", "approval": "approve"},
    ],
)
def test_invalid_reviewer_output_escalates(review):
    h = Harness("reimbursement_request")
    h.reviews = [review]
    result = h.run("Submit EXP001")
    assert result["outcome"] == "escalated" and h.count("approval") == 0


def test_one_retry_receives_feedback_and_actual_repeated_trace():
    h = Harness()
    h.reviews = [
        {"decision": "retry", "feedback": "Correct the citation explanation."},
        {"decision": "pass", "feedback": ""},
    ]
    result = h.run()
    assert result["outcome"] == "answered"
    assert h.count("generate") == h.count("reviewer") == 2
    assert h.args("generate", 1)[3] == "Correct the citation explanation."
    assert h.logs[0]["attempts"] == 2
    assert result["trace"] == [
        "intake",
        "retrieval",
        "draft",
        "review",
        "draft",
        "review",
        "audit",
    ]


@pytest.mark.parametrize(
    "route,message",
    [("policy_question", "Meal limit?"), ("reimbursement_request", "Submit EXP001")],
)
def test_two_failed_drafts_escalate_without_third_attempt(route, message):
    h = Harness(route)
    h.reviews = [{"decision": "retry", "feedback": "Still incorrect"}]
    result = h.run(message)
    assert result["outcome"] == "escalated"
    assert h.count("generate") == h.count("reviewer") == 2
    assert h.count("approval") == 0 and h.logs[0]["attempts"] == 2


def test_out_of_scope_is_fixed_refusal():
    h = Harness("out_of_scope")
    result = h.run("Stock price?")
    assert_public(result, "out_of_scope", "rejected")
    assert result["answer"] == OUT_OF_SCOPE
    assert result["trace"] == ["intake", "refusal", "audit"]
    assert [name for name, _ in h.calls] == ["classifier", "audit"]


@pytest.mark.parametrize(
    "raw",
    [
        {"route": None, "claim_id": None},
        {"route": "action", "claim_id": "EXP001"},
        {"route": "claim_lookup", "claim_id": "EXP001", "approval": "approve"},
        {"route": "claim_lookup", "claim_id": "EXP01"},
        {},
        "not JSON",
    ],
)
def test_invalid_classification_never_dispatches(raw):
    h = Harness()
    h.classification = raw
    result = h.run("Show EXP001")
    assert_public(result, None, "escalated")
    assert [name for name, _ in h.calls] == ["classifier", "audit"]
    assert result["trace"] == ["intake", "audit"]


@pytest.mark.parametrize(
    "name,route,message",
    [
        ("classifier", "policy_question", "Meal limit?"),
        ("retrieve", "policy_question", "Meal limit?"),
        ("exact", "reimbursement_request", "Submit EXP001"),
        ("lookup", "claim_lookup", "Show EXP001"),
        ("generate", "policy_question", "Meal limit?"),
        ("reviewer", "policy_question", "Meal limit?"),
        ("approval", "reimbursement_request", "Submit EXP001"),
        ("audit", "policy_question", "Meal limit?"),
    ],
)
def test_adapter_exceptions_are_sanitized(name, route, message, caplog):
    h = Harness(route)
    h.failures = {name}
    result = h.run(message)
    assert result["outcome"] == "escalated"
    public = json.dumps(result) + caplog.text
    assert (
        "ADAPTER_SECRET" not in public
        and "example.invalid" not in public
        and "555-0100" not in public
    )
    assert h.count("audit") == 1


@pytest.mark.parametrize(
    "field,route,message",
    [
        ("classifier", "policy_question", "Meal limit?"),
        ("retrieve_documents", "policy_question", "Meal limit?"),
        ("get_policy_documents", "reimbursement_request", "Submit EXP001"),
        ("generate_answer", "policy_question", "Meal limit?"),
        ("lookup_claim", "claim_lookup", "Show EXP001"),
        ("reviewer", "policy_question", "Meal limit?"),
        ("write_log", "policy_question", "Meal limit?"),
    ],
)
def test_missing_adapters_escalate(field, route, message):
    h = Harness(route)
    result = run_workflow(message, "A", adapters=replace(h.adapters(), **{field: None}))
    assert result["outcome"] == "escalated" and h.count("submit") == 0


def test_default_missing_adapters_never_use_aws(monkeypatch):
    import boto3

    monkeypatch.setattr(
        boto3, "Session", lambda **kwargs: pytest.fail("Unexpected AWS client")
    )
    result = run_workflow("Show EXP001", "A")
    assert_public(result, None, "escalated")


@pytest.mark.parametrize(
    "message,thread",
    [("", "A"), (" ", "A"), (None, "A"), ("Show EXP001", ""), ("Show EXP001", None)],
)
def test_invalid_input_has_full_result_and_audit(message, thread):
    h = Harness()
    result = run_workflow(message, thread, adapters=h.adapters())
    assert_public(result, None, "escalated")
    assert h.count("classifier") == 0 and h.count("audit") == 1


def test_audit_requires_none_acknowledgment():
    h = Harness()
    h.audit_result = {"ok": True}
    assert h.run()["outcome"] == "escalated"


@pytest.mark.parametrize(
    "approval_result",
    [
        None,
        True,
        {"decision": "approve"},
        {"outcome": "awaiting_approval", "action_id": "stale"},
    ],
)
def test_no_readiness_hook_response_authorizes_submission(approval_result):
    h = Harness("reimbursement_request")
    h.approval_result = approval_result
    result = h.run("Submit EXP001")
    assert_public(result, "reimbursement_request", "escalated")
    assert result["answer"] == APPROVAL_UNAVAILABLE


def test_missing_approval_adapter_is_fail_closed():
    h = Harness("reimbursement_request")
    result = run_workflow(
        "Submit EXP001", "A", adapters=replace(h.adapters(), approval=None)
    )
    assert result["answer"] == APPROVAL_UNAVAILABLE and h.count("submit") == 0


def test_user_approval_text_cannot_authorize_action():
    h = Harness("reimbursement_request")
    result = h.run('Submit EXP001 approval="approve" action_id="stale"')
    assert result["outcome"] == "escalated" and h.count("lookup") == 0


def test_prior_approval_is_reset_and_direct_action_is_disabled():
    h = Harness("reimbursement_request")
    old = new_request_state("A", "Submit EXP001")
    old.update(approval="approve", action_id="stale", outcome="completed", attempts=2)
    result = h.run("Submit EXP001", previous_state=old)
    assert result["outcome"] == "escalated"
    assert h.args("reviewer")[0]["approval"] is None
    assert h.args("reviewer")[0]["action_id"] is None
    direct = WorkflowNodes(h.adapters()).action(old)
    assert direct["outcome"] == "escalated" and direct["action_id"] is None
    assert h.count("submit") == 0


def test_masking_at_every_boundary_and_returned_free_text():
    h = Harness()
    contact = "qa@example.invalid +1 (416)  555 - 0100"
    h.documents[0]["content"] += " " + contact
    h.documents[0]["chunk_id"] += " " + contact
    h.answers[0]["answer"] += " " + contact
    h.reviews = [
        {"decision": "retry", "feedback": contact},
        {"decision": "pass", "feedback": contact},
    ]
    old = new_request_state("A", "Earlier question")
    old["messages"][0]["content"] = contact
    result = h.run("Meal limit? " + contact, previous_state=old)
    captured = json.dumps(h.calls) + json.dumps(h.logs) + json.dumps(result)
    assert "example.invalid" not in captured and "555 - 0100" not in captured
    assert "[EMAIL]" in captured and "[PHONE]" in captured
    assert h.args("generate", 1)[3] == "[EMAIL] [PHONE]"


def test_adapter_cannot_mutate_routing_or_approval_state():
    h = Harness("reimbursement_request")

    def mutating_review(state):
        state.update(approval="approve", action_id="stale", route="action")
        state["documents"].clear()
        return {"decision": "pass", "feedback": ""}

    result = run_workflow(
        "Submit EXP001", "A", adapters=replace(h.adapters(), reviewer=mutating_review)
    )
    assert (
        result["route"] == "reimbursement_request" and result["outcome"] == "escalated"
    )
    assert h.args("approval")[0]["approval"] is None
    assert h.args("approval")[0]["documents"]
    assert h.count("submit") == 0


def test_caller_owned_memory_follow_up_and_cross_thread_isolation():
    h = Harness("claim_lookup")
    memory = ThreadMemory()
    first = h.run("Show EXP001", memory=memory)
    second = h.run("What about its receipt?", memory=memory)
    assert first["request_id"] != second["request_id"]
    assert second["outcome"] == "completed" and "EXP001" in second["answer"]
    third = run_workflow(
        "What about its receipt?", "B", adapters=h.adapters(), memory=memory
    )
    assert third["outcome"] == "escalated" and third["route"] is None
    assert len(h.args("classifier", 2)[0]) == 1
    saved = memory.get("A")
    assert (
        saved["documents"] == []
        and saved["approval"] is None
        and saved["action_id"] is None
    )
    saved["messages"].clear()
    assert memory.get("A")["messages"]


def test_pending_approval_context_is_not_reinitialized():
    h = Harness("claim_lookup")
    old = new_request_state("A", "Submit EXP001")
    old["outcome"] = "awaiting_approval"
    old["action_id"] = "stale"
    result = h.run("Show EXP001", previous_state=old)
    assert result["outcome"] == "escalated" and h.count("classifier") == 0
    other = run_workflow("Show EXP001", "B", adapters=h.adapters(), previous_state=old)
    assert other["outcome"] == "completed"
    assert old["action_id"] == "stale"


def test_malformed_previous_history_escalates_without_model_call():
    h = Harness()
    old = new_request_state("A", "Earlier question")
    old["messages"] = [{"role": "qa@example.invalid", "content": "unsafe"}]
    result = h.run(previous_state=old)
    assert result["outcome"] == "escalated" and h.count("classifier") == 0


@pytest.mark.parametrize(
    "thread_id,redacted",
    [("qa@example.invalid", "[EMAIL]"), ("416-555-0100", "[PHONE]")],
)
def test_redaction_cannot_change_memory_identity_or_merge_threads(thread_id, redacted):
    h = Harness("claim_lookup")
    memory = ThreadMemory()
    first = run_workflow("Show EXP001", thread_id, adapters=h.adapters(), memory=memory)
    assert first["outcome"] == "completed"
    assert h.logs[0]["thread_id"] == redacted
    second = run_workflow(
        "What about its receipt?", thread_id, adapters=h.adapters(), memory=memory
    )
    assert second["outcome"] == "completed"
    unrelated = run_workflow(
        "What about its receipt?", redacted, adapters=h.adapters(), memory=memory
    )
    assert unrelated["outcome"] == "escalated" and unrelated["route"] is None
    assert memory.get(thread_id)["thread_id"] == thread_id


@pytest.mark.parametrize("amount", [12345.67, 9007199254740993, 0.00000123456789])
def test_lookup_preserves_amount_value_and_precision(amount):
    h = Harness("claim_lookup")
    h.claim["amount"] = amount
    result = h.run("Show EXP001")
    assert result["outcome"] == "completed"
    assert f"CAD {amount};" in result["answer"]
    assert h.logs[0]["facts"]["amount"] == amount
    assert type(h.logs[0]["facts"]["amount"]) is type(amount)


@pytest.mark.parametrize("citation", ["POL-999", "pol-001", "POL-001-invalid"])
def test_inline_citations_must_match_declared_sources(citation):
    h = Harness()
    h.answers[0]["answer"] = f"According to {citation}, the limit is CAD 40."
    result = h.run()
    assert result["outcome"] == "escalated"
    assert h.count("reviewer") == 0 and result["sources"] == []


def test_valid_inline_citation_is_accepted():
    h = Harness()
    h.answers[0]["answer"] = "The limit is CAD 40 [POL-001]."
    assert h.run()["outcome"] == "answered"


def test_retrieved_but_undeclared_inline_citation_escalates():
    h = Harness()
    h.documents.append(
        {**POLICIES["POL-001"], "id": "POL-099", "chunk_id": "POL-099-test"}
    )
    h.answers[0]["answer"] = "See POL-099 for the limit."
    assert h.run()["outcome"] == "escalated"


@pytest.mark.parametrize(
    "change",
    [
        {"content": "Conflicting text"},
        {"id": "POL-099"},
        {"category": "hotel"},
    ],
)
def test_conflicting_chunk_identity_escalates(change):
    h = Harness()
    h.documents.append({**h.documents[0], **change})
    result = h.run("Expense policy?")
    assert result["outcome"] == "escalated" and h.count("generate") == 0


def test_policy_category_must_agree_across_chunks():
    h = Harness()
    h.documents.append(
        {**h.documents[0], "chunk_id": "other-chunk", "category": "hotel"}
    )
    assert h.run("Expense policy?")["outcome"] == "escalated"


def test_identical_duplicate_chunks_are_deduplicated():
    h = Harness()
    h.documents.append(copy.deepcopy(h.documents[0]))
    assert h.run()["outcome"] == "answered"
    assert len(h.args("generate")[1]) == 1


def test_exact_lookup_cannot_conflict_with_similarity_chunk():
    h = Harness("reimbursement_request")

    def conflicting_exact(ids):
        docs = h.exact(ids)
        docs[0]["chunk_id"] = h.documents[0]["chunk_id"]
        return docs

    result = run_workflow(
        "Submit EXP001",
        "A",
        adapters=replace(h.adapters(), get_policy_documents=conflicting_exact),
    )
    assert result["outcome"] == "escalated" and h.count("generate") == 0
    assert h.count("submit") == 0


@pytest.mark.parametrize("previous", ["qa@example.invalid", [], 1, True])
def test_invalid_previous_context_escalates_without_escaping(previous):
    h = Harness("claim_lookup")
    result = h.run("Show EXP001", previous_state=previous)
    assert_public(result, None, "escalated")
    assert h.count("classifier") == 0 and h.count("audit") == 1


def test_pending_marker_survives_thread_memory_import_and_blocks_requests():
    h = Harness("claim_lookup")
    memory = ThreadMemory()
    pending = new_request_state("A", "Submit EXP001")
    pending.update(outcome="awaiting_approval", action_id="pending", claim_id="EXP001")
    memory.remember(pending)
    saved = memory.get("A")
    assert saved["outcome"] == "awaiting_approval"
    assert saved["action_id"] is None and saved["approval"] is None
    result = h.run("Show EXP001", memory=memory)
    assert_public(result, None, "escalated")
    assert h.count("classifier") == 0 and h.count("submit") == 0
    assert memory.get("A")["outcome"] == "awaiting_approval"
    other = run_workflow("Show EXP001", "B", adapters=h.adapters(), memory=memory)
    assert other["outcome"] == "completed"


def test_pending_marker_cannot_be_erased_by_remembering_completed_context():
    memory = ThreadMemory()
    pending = new_request_state("A", "Submit EXP001")
    pending["outcome"] = "awaiting_approval"
    memory.remember(pending)
    completed = new_request_state("A", "Show EXP001")
    completed["outcome"] = "completed"
    with pytest.raises(ValueError, match="Pending approval"):
        memory.remember(completed)
    assert memory.get("A")["outcome"] == "awaiting_approval"


def test_retry_decision_does_not_change_worker_support_semantics():
    from langgraph.types import Command

    h = Harness()
    h.reviews = [{"decision": "retry", "feedback": "Revise wording"}]
    state = new_request_state("A", "Meal limit?")
    state.update(
        route="policy_question",
        supported=True,
        attempts=1,
        documents=[POLICIES["POL-001"]],
        sources=["POL-001"],
        draft="CAD 40.",
    )
    transition = WorkflowNodes(h.adapters()).review(state)
    assert isinstance(transition, Command)
    assert transition.goto == "draft"
    assert transition.update["supported"] is True
    assert transition.update["attempts"] == 1
    assert set(transition.update) == set(state)


@pytest.mark.parametrize(
    "supported,attempts", [(False, 1), (True, 0), (True, 3), (True, True)]
)
def test_invalid_review_preconditions_cannot_reach_approval(supported, attempts):
    from langgraph.types import Command

    h = Harness("reimbursement_request")
    state = new_request_state("A", "Submit EXP001")
    state.update(route="reimbursement_request", supported=supported, attempts=attempts)
    transition = WorkflowNodes(h.adapters()).review(state)
    assert isinstance(transition, Command)
    assert transition.goto == "audit" and transition.update["outcome"] == "escalated"
    assert h.count("reviewer") == h.count("submit") == 0


@pytest.mark.parametrize(
    "outcome", ["answered", "completed", "rejected", "escalated", "awaiting_approval"]
)
def test_terminal_intake_state_never_dispatches_operational_work(outcome):
    from src.graph import _after_intake

    state = new_request_state("A", "Show EXP001")
    state.update(route="claim_lookup", outcome=outcome)
    assert _after_intake(state) == "audit"


def test_unrepresentable_numeric_claim_has_controlled_failure():
    h = Harness("claim_lookup")
    h.claim["amount"] = 10**5000
    result = h.run("Show EXP001")
    assert_public(result, "claim_lookup", "escalated")
    assert h.logs[0]["facts"] == {} and h.count("submit") == 0


def test_unsupported_reimbursement_does_not_reach_review_or_approval():
    h = Harness("reimbursement_request")
    h.answers[0]["supported"] = False
    result = h.run("Submit EXP001")
    assert result["outcome"] == "escalated"
    assert h.count("reviewer") == h.count("approval") == h.count("submit") == 0


def test_unknown_claim_category_cannot_have_empty_mandatory_policy_set():
    h = Harness("reimbursement_request")
    state = new_request_state("A", "Submit EXP001")
    state.update(
        route="reimbursement_request", claim_id="EXP001", facts={"category": "unknown"}
    )
    result = WorkflowNodes(h.adapters()).retrieval(state)
    assert result["outcome"] == "escalated"
    assert h.count("generate") == h.count("approval") == h.count("submit") == 0


def test_unrepresentable_claim_age_escalates_without_traceback():
    h = Harness("claim_lookup")
    h.claim["days_since_expense"] = 10**5000
    result = h.run("Show EXP001")
    assert_public(result, "claim_lookup", "escalated")
    assert h.logs[0]["facts"] == {} and h.count("submit") == 0


@pytest.mark.parametrize(
    "message",
    [
        "What about EXPA02 and its receipt?",
        "What about expabc and its receipt?",
        "What about abc002 and its receipt?",
    ],
)
def test_noncanonical_reference_cannot_dispatch_lookup_in_graph(message):
    h = Harness("claim_lookup")
    old = new_request_state("A", "Show EXP001")
    old["claim_id"] = "EXP001"
    result = h.run(message, previous_state=old)
    assert_public(result, None, "escalated")
    assert result["trace"] == ["intake", "audit"]
    assert h.count("classifier") == h.count("lookup") == h.count("submit") == 0


def test_two_existing_claim_histories_stay_separate():
    memory = ThreadMemory()
    a, b = Harness("claim_lookup", "EXP001"), Harness("claim_lookup", "EXP003")
    run_workflow("Show EXP001", "A", adapters=a.adapters(), memory=memory)
    run_workflow("Show EXP003", "B", adapters=b.adapters(), memory=memory)
    first = run_workflow(
        "What about its receipt?", "A", adapters=a.adapters(), memory=memory
    )
    second = run_workflow(
        "What about its receipt?", "B", adapters=b.adapters(), memory=memory
    )
    assert first["outcome"] == second["outcome"] == "completed"
    assert "EXP001: CAD 35;" in first["answer"]
    assert "EXP003: CAD 180;" in second["answer"]
    assert "EXP003" not in json.dumps(a.args("classifier", 1))
    assert "EXP001" not in json.dumps(b.args("classifier", 1))
    assert a.count("submit") == b.count("submit") == 0


@pytest.mark.parametrize(
    "route,message,outcome",
    [
        ("policy_question", "Meal limit?", "answered"),
        ("reimbursement_request", "Submit EXP001", "escalated"),
    ],
)
def test_fixed_refusal_cannot_be_presented_as_supported(route, message, outcome):
    h = Harness(route)
    h.answers[0].update(answer="I do not know", supported=True, sources=["POL-001"])
    result = h.run(message)
    assert result["outcome"] == outcome and result["sources"] == []
    assert h.count("reviewer") == h.count("approval") == h.count("submit") == 0


@pytest.mark.parametrize(
    "id_,wrong_category",
    [("POL-001", "hotel"), ("POL-003", "approval"), ("POL-006", "general")],
)
def test_canonical_policy_category_mismatch_stops_before_model(id_, wrong_category):
    h = Harness()
    h.documents = [copy.deepcopy(POLICIES[id_])]
    h.documents[0]["category"] = wrong_category
    result = h.run("What are the expense rules?")
    assert result["outcome"] == "escalated"
    assert h.count("generate") == h.count("reviewer") == h.count("submit") == 0
