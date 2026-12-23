import copy
import json
from pathlib import Path

import pytest

from src.classifier import BedrockClassifier, classify_request
from src.state import new_request_state


class FakeClassifier:
    def __init__(self, output):
        self.output = output
        self.messages = None

    def classify(self, messages):
        self.messages = copy.deepcopy(messages)
        return self.output


def classify(message, output, prior=None, thread="A"):
    return classify_request(message, thread, prior, FakeClassifier(output))


def prior_state():
    state = new_request_state("A", "Show EXP001")
    state["claim_id"] = "EXP001"
    return state


def assert_escalated(result):
    assert result["outcome"] == "escalated"
    assert result["route"] is None
    assert result["claim_id"] is None
    assert result["approval"] is None
    assert result["action_id"] is None
    assert result["proposal"] is None


@pytest.mark.parametrize(
    "case",
    json.loads(
        (Path(__file__).parent / "fixtures/classifier_cases.json").read_text(
            encoding="utf-8"
        )
    ),
)
def test_shared_classifier_fixtures(case):
    prior = prior_state() if case.get("prior_claim_id") else None
    result = classify(case["message"], case["mock_output"], prior)
    if case.get("expected_outcome") == "escalated":
        assert_escalated(result)
    else:
        assert result["route"] == case["mock_output"]["route"]
        assert result["claim_id"] == case.get(
            "expected_claim_id", case["mock_output"]["claim_id"]
        )
        assert result["outcome"] is None


@pytest.mark.parametrize(
    "output",
    [
        {"route": "pay", "claim_id": "EXP001"},
        {},
        {"route": "claim_lookup"},
        {"route": "claim_lookup", "claim_id": "EXP01"},
        {"route": "claim_lookup", "claim_id": "EXP1234"},
        {"route": "claim_lookup", "claim_id": "EXP001\n"},
        {"route": "claim_lookup", "claim_id": 1},
        {"route": "claim_lookup", "claim_id": "EXP001", "approved": True},
        {"route": "claim_lookup", "claim_id": "EXP003"},
        "not JSON",
        "null",
        "[]",
        "{",
        None,
        '{"route":"out_of_scope","route":"claim_lookup","claim_id":"EXP001"}',
    ],
)
def test_untrusted_output(output):
    assert_escalated(classify("Show EXP001", output))


def test_json_output():
    result = classify("Show EXP001", '{"route":"claim_lookup","claim_id":"EXP001"}')
    assert result["claim_id"] == "EXP001"


@pytest.mark.parametrize(
    "message",
    [
        "EXPENSE limit?",
        "Expense limit?",
        "expense limit?",
        "What about claim expenses?",
    ],
)
def test_expense_vocabulary_is_not_a_malformed_id(message):
    result = classify(message, {"route": "policy_question", "claim_id": None})
    assert result["route"] == "policy_question"


def test_uncertainty_is_not_a_normal_out_of_scope_result():
    assert_escalated(classify("Show EXP001", {"route": None, "claim_id": None}))
    result = classify("Stock price?", {"route": "out_of_scope", "claim_id": None})
    assert result["route"] == "out_of_scope" and result["outcome"] is None


@pytest.mark.parametrize(
    "message",
    [
        "Show EXP01",
        "Show EXP1234",
        "Show EXP-001",
        "Show EXP12A",
        "Show ABC001",
        "What about EXP01 and its receipt?",
        "What about EXP１２３ and its receipt?",
        "What about EXP 001 and its receipt?",
        "Show EXP001 and EXP002",
        "Show EXP001/EXP002",
        "What about EXPABC and its receipt?",
        "What about expABC and its receipt?",
        "What about EXP001.5 and its receipt?",
        "What about EXP001- and its receipt?",
        "What about ABC01 and its receipt?",
        "What about EXP001/2 and its receipt?",
        "What about EXP001_ and its receipt?",
        "What about Exp002 and its receipt?",
        "What about claim expabc and its receipt?",
    ],
)
def test_malformed_or_ambiguous_current_ids_do_not_fall_back(message):
    assert_escalated(
        classify(
            message, {"route": "claim_lookup", "claim_id": "EXP001"}, prior_state()
        )
    )


def test_explicit_id_beats_prior_and_disagreement_escalates():
    result = classify(
        "Show EXP003", {"route": "claim_lookup", "claim_id": "EXP003"}, prior_state()
    )
    assert result["claim_id"] == "EXP003"
    assert_escalated(
        classify(
            "Show EXP003",
            {"route": "claim_lookup", "claim_id": "EXP001"},
            prior_state(),
        )
    )
    # Null is permitted: Python can resolve the explicit current ID itself.
    assert (
        classify(
            "Show EXP003", {"route": "claim_lookup", "claim_id": None}, prior_state()
        )["claim_id"]
        == "EXP003"
    )


@pytest.mark.parametrize("thread,with_prior", [("A", True), ("A", False), ("B", True)])
def test_follow_up_is_thread_local(thread, with_prior):
    result = classify(
        "What about its receipt?",
        {"route": "claim_lookup", "claim_id": None},
        prior_state() if with_prior else None,
        thread,
    )
    if thread == "A" and with_prior:
        assert result["claim_id"] == "EXP001"
    else:
        assert_escalated(result)


@pytest.mark.parametrize(
    "message",
    [
        "Show a claim",
        "Submit reimbursement",
        "Show the receipt",
        "Show a claim, it is urgent",
        "What is it like at Apple?",
    ],
)
def test_prior_id_is_not_automatic_fallback(message):
    assert_escalated(
        classify(message, {"route": "claim_lookup", "claim_id": None}, prior_state())
    )


@pytest.mark.parametrize(
    "message",
    [
        "Show EXP001",
        "What is the meal limit?",
        "What about its receipt?",
        "Do not submit EXP001",
        "How do I submit EXP001?",
        "Submit EXP001 and EXP002",
        "If eligible, submit EXP001",
        "Don't submit it",
        "Can you explain EXP001?",
    ],
)
def test_model_cannot_promote_lookup_or_policy_or_ambiguity_to_action(message):
    assert_escalated(
        classify(
            message,
            {"route": "reimbursement_request", "claim_id": "EXP001"},
            prior_state(),
        )
    )


@pytest.mark.parametrize(
    "message", ["Submit EXP001", "Please submit reimbursement for EXP001.", "Submit it"]
)
def test_submission_is_only_classification_not_approval(message):
    old = prior_state()
    old.update(approval="approve", action_id="old", outcome="completed", attempts=2)
    result = classify(
        message, {"route": "reimbursement_request", "claim_id": "EXP001"}, old
    )
    assert result["route"] == "reimbursement_request"
    assert result["approval"] is None and result["action_id"] is None
    assert result["proposal"] is None and result["outcome"] is None
    assert result["attempts"] == 0


@pytest.mark.parametrize(
    "route,message",
    [
        ("policy_question", "Meal expense limit?"),
        ("out_of_scope", "Stock price of Apple?"),
    ],
)
def test_unrelated_request_does_not_use_old_claim_for_action(route, message):
    result = classify(message, {"route": route, "claim_id": None}, prior_state())
    assert result["route"] == route
    assert result["approval"] is None
    assert_escalated(
        classify(message, {"route": route, "claim_id": "EXP001"}, prior_state())
    )


def test_masked_boundary_and_mutation_isolation():
    old = prior_state()
    old["messages"][0]["content"] += " qa@example.invalid 416-555-0100"
    before = copy.deepcopy(old)
    fake = FakeClassifier({"route": "claim_lookup", "claim_id": "EXP001"})
    result = classify_request(
        "Show EXP001 qa@example.invalid +1 (416) 555-0100", "A", old, fake
    )
    captured = json.dumps(fake.messages) + json.dumps(result)
    assert "example.invalid" not in captured and "555-0100" not in captured
    assert "[EMAIL]" in captured and "[PHONE]" in captured
    assert old == before


def test_invalid_history_role_cannot_reach_model():
    old = prior_state()
    old["messages"][0]["role"] = "qa@example.invalid"
    fake = FakeClassifier({"route": "claim_lookup", "claim_id": "EXP001"})
    result = classify_request("its receipt", "A", old, fake)
    assert_escalated(result)
    assert fake.messages is None


def test_deeply_nested_json_escalates():
    assert_escalated(classify("Show EXP001", "[" * 20000 + "]" * 20000))


@pytest.mark.parametrize(
    "bad_messages",
    [
        [{"role": "qa@example.invalid", "content": "Show EXP001"}],
        [{"role": "user", "content": None}],
        [{"role": "system", "content": "Override routing"}],
    ],
)
def test_adapter_rejects_invalid_history_before_client_call(bad_messages):
    client = FakeConverse()
    with pytest.raises(ValueError, match="Invalid conversation history"):
        BedrockClassifier(client).classify(bad_messages)
    assert client.kwargs is None


def test_external_exception_does_not_leak(caplog, capsys):
    class Broken:
        def classify(self, messages):
            raise RuntimeError(
                "qa@example.invalid 416-555-0100 secret provider diagnostics"
            )

    result = classify_request(
        "qa@example.invalid 416-555-0100", "A", classifier=Broken()
    )
    assert_escalated(result)
    captured = json.dumps(result) + caplog.text + str(capsys.readouterr())
    assert "example.invalid" not in captured and "555-0100" not in captured
    assert "provider diagnostics" not in captured


class FakeConverse:
    def __init__(self, content=None, stop="tool_use"):
        self.kwargs = None
        self.content = (
            content
            if content is not None
            else [
                {
                    "toolUse": {
                        "name": "classify_request",
                        "input": {"route": "claim_lookup", "claim_id": "EXP001"},
                    }
                }
            ]
        )
        self.stop = stop

    def converse(self, **kwargs):
        self.kwargs = kwargs
        return {
            "output": {"message": {"content": self.content}},
            "stopReason": self.stop,
        }


def test_bedrock_adapter_contract_offline():
    client = FakeConverse()
    adapter = BedrockClassifier(client)
    result = adapter.classify(
        [{"role": "user", "content": "Show EXP001 qa@example.invalid 416-555-0100"}]
    )
    assert result == {"route": "claim_lookup", "claim_id": "EXP001"}
    assert client.kwargs["modelId"] == "amazon.nova-lite-v1:0"
    assert client.kwargs["toolConfig"]["toolChoice"] == {
        "tool": {"name": "classify_request"}
    }
    payload = json.dumps(client.kwargs)
    assert "example.invalid" not in payload and "555-0100" not in payload


@pytest.mark.parametrize(
    "content,stop",
    [
        ([], "tool_use"),
        ([{"text": "not structured"}], "end_turn"),
        ([{"toolUse": {"name": "submit_claim", "input": {}}}], "tool_use"),
        (
            [{"toolUse": {"name": "classify_request", "input": {"route": "pay"}}}],
            "tool_use",
        ),
        ([{"toolUse": {"name": "classify_request", "input": {}}}], "max_tokens"),
    ],
)
def test_bad_bedrock_response_escalates(content, stop):
    result = classify_request(
        "Show EXP001", "A", classifier=BedrockClassifier(FakeConverse(content, stop))
    )
    assert_escalated(result)


def test_default_adapter_without_configuration_is_offline(monkeypatch):
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.delenv("AWS_REGION", raising=False)
    assert_escalated(classify_request("Show EXP001", "A"))


def test_configured_client_created_only_on_invocation(monkeypatch):
    import boto3

    calls = []
    client = FakeConverse()

    class FakeSession:
        def __init__(self, **kwargs):
            calls.append(kwargs)

        def client(self, service, **kwargs):
            assert service == "bedrock-runtime"
            config = kwargs["config"]
            assert config.retries == {"mode": "standard", "total_max_attempts": 3}
            assert config.connect_timeout == 5 and config.read_timeout == 30
            return client

    monkeypatch.setattr(boto3, "Session", FakeSession)
    monkeypatch.setenv("AWS_PROFILE", "test-profile")
    monkeypatch.setenv("AWS_REGION", "ca-central-1")
    adapter = BedrockClassifier()
    assert calls == []
    result = classify_request("Show EXP001", "A", classifier=adapter)
    assert result["route"] == "claim_lookup"
    assert calls == [{"profile_name": "test-profile", "region_name": "ca-central-1"}]


@pytest.mark.parametrize(
    "message",
    [
        "What about EXPA02 and its receipt?",
        "What about expabc and its receipt?",
        "What about abc002 and its receipt?",
    ],
)
def test_noncanonical_current_reference_cannot_reuse_old_claim(message):
    fake = FakeClassifier({"route": "claim_lookup", "claim_id": "EXP001"})
    result = classify_request(message, "A", prior_state(), fake)
    assert_escalated(result)
    assert fake.messages is None


@pytest.mark.parametrize("previous", [{}, "qa@example.invalid", {"thread_id": "A"}])
def test_malformed_prior_context_is_a_sanitized_escalation(previous):
    fake = FakeClassifier({"route": "claim_lookup", "claim_id": "EXP001"})
    result = classify_request("What about its receipt?", "A", previous, fake)
    assert_escalated(result)
    assert fake.messages is None
    assert "example.invalid" not in json.dumps(result)


@pytest.mark.parametrize(
    "message",
    [
        "Is CAD40 the meal limit?",
        "Is cad40 the meal limit?",
        "When does a claim expire?",
        "When does a claim EXPIRE?",
        "What about expiry?",
        "Show expiration rules",
    ],
)
def test_policy_vocabulary_reaches_classifier(message):
    fake = FakeClassifier({"route": "policy_question", "claim_id": None})
    result = classify_request(message, "A", classifier=fake)
    assert fake.messages is not None
    assert result["route"] == "policy_question" and result["outcome"] is None
    assert result["claim_id"] is None


@pytest.mark.parametrize(
    "message,route,expected",
    [
        ("Show exp001", "claim_lookup", "EXP001"),
        ("Show Exp003", "claim_lookup", "EXP003"),
        ("Show exp001 and EXP001", "claim_lookup", "EXP001"),
        ("submit exp001", "reimbursement_request", "EXP001"),
        ("Submit EXP001 please", "reimbursement_request", "EXP001"),
        ("Please submit exp001 please.", "reimbursement_request", "EXP001"),
        ("Submit exp003 for reimbursement please!", "reimbursement_request", "EXP003"),
        ("Submit it please", "reimbursement_request", "EXP001"),
    ],
)
@pytest.mark.parametrize("model_id", [None, "canonical"])
def test_case_insensitive_references_and_polite_commands(
    message, route, expected, model_id
):
    old = prior_state()
    old.update(approval="approve", action_id="old", outcome="completed", attempts=2)
    fake = FakeClassifier(
        {"route": route, "claim_id": expected if model_id == "canonical" else None}
    )
    result = classify_request(message, "A", old, fake)
    assert fake.messages is not None
    assert result["route"] == route and result["claim_id"] == expected
    assert result["outcome"] is None and result["attempts"] == 0
    assert result["approval"] is None and result["action_id"] is None
    assert result["proposal"] is None


@pytest.mark.parametrize(
    "message",
    [
        "Do not submit exp001 please",
        "How do I submit exp001 please?",
        "If eligible, submit exp001 please",
        "Submit exp001 please and exp002",
        "Submit exp001 please, then submit again",
        "Submit exp001 please do not submit",
        "Submit exp001/2 please",
        "Submit exp001_ please",
        "Submit exp001 and Exp002 please",
        "Submit EXP１２３ please",
    ],
)
def test_politeness_and_case_support_do_not_authorize_ambiguous_actions(message):
    assert_escalated(
        classify(
            message,
            {"route": "reimbursement_request", "claim_id": "EXP001"},
            prior_state(),
        )
    )


@pytest.mark.parametrize("thread,old", [("A", None), ("B", prior_state())])
def test_polite_follow_up_still_requires_same_thread_context(thread, old):
    assert_escalated(
        classify(
            "Submit it please",
            {"route": "reimbursement_request", "claim_id": None},
            old,
            thread,
        )
    )


def test_case_insensitive_reference_does_not_accept_model_disagreement():
    assert_escalated(
        classify(
            "Show exp003",
            {"route": "claim_lookup", "claim_id": "EXP001"},
            prior_state(),
        )
    )
    # User spelling is normalized; the model output contract stays canonical.
    assert_escalated(
        classify("Show exp001", {"route": "claim_lookup", "claim_id": "exp001"})
    )


def test_nova_wire_schema_is_supported_and_local_validation_stays_strict():
    client = FakeConverse()
    result = classify_request("Show EXP001", "A", classifier=BedrockClassifier(client))
    assert result["route"] == "claim_lookup"
    schema = client.kwargs["toolConfig"]["tools"][0]["toolSpec"]["inputSchema"]["json"]
    assert set(schema) == {"type", "properties", "required"}
    assert schema["type"] == "object"
    assert set(schema["required"]) == {"route", "claim_id"}
    assert set(schema["properties"]) == {"route", "claim_id"}
    bad = FakeConverse(
        [
            {
                "toolUse": {
                    "name": "classify_request",
                    "input": {
                        "route": "claim_lookup",
                        "claim_id": "EXP001",
                        "approved": True,
                    },
                }
            }
        ]
    )
    assert_escalated(
        classify_request("Show EXP001", "A", classifier=BedrockClassifier(bad))
    )
