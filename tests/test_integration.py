"""Issue #29: the real parts running together, offline; fictional data only.

Real: corpus, claims.csv, Chroma, retrieval, worker validation, reviewer rules,
tools, audit, graph and the UI's response check. Fake: only the four model calls
(embeddings, classifier, worker, reviewer). The classifier and reviewer fakes sit
behind the real Bedrock adapters, so their request building runs too. This shows
that the parts connect. It says nothing about model quality.

Tests that approve a claim rely on the graph to pass ``approved_claim``. Do not
supply it here, or they would no longer show that the graph sends it.
"""

import hashlib
import json
import math
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import boto3
import pytest
from botocore.exceptions import ClientError
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableLambda

from src import runtime
from src.classifier import BedrockClassifier
from src.ingest import ingest, open_store
from src.reviewer import BedrockReviewer
from src.runtime import RuntimeConfigError, build_adapters, build_runtime, run_checks
from src.tools import CLAIMS_PATH, lookup_claim
from src.ui_adapter import RealWorkflow, validate_result

ROOT = Path(__file__).resolve().parents[1]
MEAL_QUESTION = "What is the meal expense limit?"
REFUSAL = {"answer": "I do not know", "sources": [], "supported": False}


class FakeEmbeddings(Embeddings):
    """Hashed bag of words, so shared words make texts similar."""

    model_id = "integration-fake"

    def __init__(self, error=None):
        self.error = error
        self.inputs = []

    @staticmethod
    def _vector(text):
        vector = [0.0] * 256 + [0.01]
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            vector[int(hashlib.sha256(word.encode()).hexdigest(), 16) % 256] += 1
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector]

    def embed_documents(self, texts):
        return [self._vector(text) for text in texts]

    def embed_query(self, text):
        self.inputs.append(text)
        if self.error:
            raise self.error
        return self._vector(text)


class FakeConverse:
    """Stands in for the boto3 client inside BedrockClassifier/BedrockReviewer."""

    def __init__(self, reply, error=None):
        self.reply = reply
        self.error = error
        self.inputs = []

    def converse(self, **kwargs):
        self.inputs.append(json.dumps(kwargs))
        if self.error:
            raise self.error
        payload = json.loads(kwargs["messages"][0]["content"][0]["text"])
        tool = {
            "name": kwargs["toolConfig"]["toolChoice"]["tool"]["name"],
            "input": self.reply(payload),
        }
        return {
            "stopReason": "tool_use",
            "output": {"message": {"content": [{"toolUse": tool}]}},
        }


class FakeWorker:
    """Records each prompt. ``output`` replaces the default reply."""

    def __init__(self, output=None, error=None):
        self.output = output
        self.error = error
        self.inputs = []
        self.model = RunnableLambda(self._reply)

    def _reply(self, prompt):
        text = prompt.to_string()
        self.inputs.append(text)
        if self.error:
            raise self.error
        if self.output is not None:
            return self.output
        if "pet boarding" in text:
            return REFUSAL
        if "claim_id: EXP" in text:
            answer = "The claim meets the policy. Human approval is still required."
            return {"answer": answer, "sources": ["POL-006"], "supported": True}
        answer = "The limit is CAD 40 per meal."
        return {"answer": answer, "sources": ["POL-001"], "supported": True}


def classify(payload):
    text = payload["conversation"][-1]["content"].lower()
    if text.startswith("submit"):
        route = "reimbursement_request"
    elif "status of" in text or "its receipt" in text:
        route = "claim_lookup"
    elif "stock price" in text:
        route = "out_of_scope"
    else:
        route = "policy_question"
    return {"route": route, "claim_id": None}


def rows(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class App:
    """One shared runtime behind the UI's RealWorkflow, with private files."""

    def __init__(self, directory, store):
        self.claims = directory / "claims.csv"
        self.ledger = directory / "submissions.jsonl"
        self.audit = directory / "audit.jsonl"
        shutil.copyfile(CLAIMS_PATH, self.claims)
        self.embeddings = FakeEmbeddings()
        self.classifier = FakeConverse(classify)
        self.reviewer = FakeConverse(lambda _: {"decision": "pass", "feedback": ""})
        self.worker = FakeWorker()
        self.options = {
            **self.models(),
            "persist_dir": store,
            "claims_path": self.claims,
            "submissions_path": self.ledger,
            "log_path": self.audit,
        }
        self.workflow = RealWorkflow(build_runtime(**self.options))

    def models(self):
        return {
            "classifier": BedrockClassifier(self.classifier),
            "embeddings": self.embeddings,
            "worker_model": self.worker.model,
            "reviewer": BedrockReviewer(self.reviewer),
        }

    def run(self, message, thread="thread-a"):
        return validate_result(self.workflow.run_workflow(message, thread))

    def resume(self, decision, action_id, thread="thread-a"):
        return validate_result(
            self.workflow.resume_workflow(decision, thread, action_id)
        )

    def pause(self, claim_id, thread="thread-a"):
        result = self.run(f"Submit {claim_id}", thread)
        assert result["outcome"] == "awaiting_approval"
        assert result["proposal"]["claim_id"] == claim_id
        assert rows(self.ledger) == []
        return result

    def submitted(self):
        return [(row["claim_id"], row["action_id"]) for row in rows(self.ledger)]


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("Network access in an offline test")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    for name in runtime.AWS_SETTINGS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    """The real corpus, ingested once. Requests only read it."""
    path = tmp_path_factory.mktemp("policies") / "chroma"
    assert ingest(persist_dir=path, embeddings=FakeEmbeddings())["total"] == 24
    return path


@pytest.fixture
def app(tmp_path, store):
    return App(tmp_path, store)


# Questions and lookups


def test_meal_limit_is_answered_with_its_policy(app):
    result = app.run(MEAL_QUESTION)
    assert (result["route"], result["outcome"]) == ("policy_question", "answered")
    assert "CAD 40" in result["answer"]
    assert result["sources"] == ["POL-001"]
    assert len(app.reviewer.inputs) == 1


def test_unsupported_question_is_exactly_i_do_not_know(app):
    result = app.run("What is the pet boarding reimbursement rate?")
    assert result["outcome"] == "answered"
    assert (result["answer"], result["sources"]) == ("I do not know", [])
    assert len(app.worker.inputs) == 1


def test_stock_price_is_out_of_scope(app):
    result = app.run("What is the company stock price?")
    assert (result["route"], result["outcome"]) == ("out_of_scope", "rejected")
    assert app.embeddings.inputs == app.worker.inputs == []


def test_follow_up_works_only_on_the_same_thread(app):
    first = app.run("What is the status of EXP001?")
    assert (first["route"], first["outcome"]) == ("claim_lookup", "completed")
    assert "EXP001" in first["answer"]

    second = app.run("What about its receipt?")
    assert second["outcome"] == "completed"
    assert "EXP001" in second["answer"] and "receipt present" in second["answer"]

    other = app.run("What about its receipt?", "thread-b")
    assert other["outcome"] == "escalated"
    assert "EXP001" not in json.dumps(other)
    assert "EXP001" not in app.classifier.inputs[-1]


# Approval


def test_approval_writes_one_row_and_repeating_it_adds_none(app):
    """The writer accepts only the approved_claim that the graph sends (EXP-08)."""
    action_id = app.pause("EXP001")["action_id"]

    assert app.resume("approve", action_id)["outcome"] == "completed"
    assert app.submitted() == [("EXP001", action_id)]

    assert app.resume("approve", action_id)["outcome"] == "escalated"
    assert app.submitted() == [("EXP001", action_id)]


def test_rejection_writes_nothing(app):
    action_id = app.pause("EXP001")["action_id"]
    assert app.resume("reject", action_id)["outcome"] == "rejected"
    assert rows(app.ledger) == []


def test_wrong_action_id_or_thread_writes_nothing(app):
    pending = app.pause("EXP001")
    action_id = pending["action_id"]
    request_id = pending["request_id"]
    (original,) = rows(app.audit)
    assert original["request_id"] == request_id
    assert original["outcome"] == "awaiting_approval"
    assert app.resume("approve", "wrong-action")["outcome"] == "escalated"
    assert app.resume("approve", action_id, "thread-b")["outcome"] == "escalated"
    assert rows(app.ledger) == []
    assert rows(app.audit) == [original]
    assert app.workflow.get_approval_status("thread-a", request_id, action_id) is None
    # The real request is still pending, so neither attempt used it up.
    assert app.resume("reject", action_id)["outcome"] == "rejected"
    assert rows(app.audit) == [{**original, "outcome": "rejected"}]
    assert rows(app.ledger) == []


def test_writer_failure_cannot_issue_receipt_or_authorize_replay(app, monkeypatch):
    pending = app.pause("EXP001")
    action_id = pending["action_id"]

    def fail_save(*args, **kwargs):
        raise OSError("private storage detail")

    with monkeypatch.context() as patch:
        patch.setattr("src.tools._save_submissions", fail_save)
        result = app.resume("approve", action_id)
    assert result["outcome"] == "escalated"
    assert "private" not in json.dumps(result)
    assert (
        app.workflow.get_approval_status("thread-a", pending["request_id"], action_id)
        is None
    )
    assert app.resume("approve", action_id)["outcome"] == "escalated"
    assert rows(app.ledger) == []
    assert [row["outcome"] for row in rows(app.audit)] == ["escalated"]


@pytest.mark.parametrize("claim_id", ["EXP002", "EXP004"], ids=["over", "no-receipt"])
def test_ineligible_claim_escalates(app, claim_id):
    result = app.run(f"Submit {claim_id}")
    assert result["outcome"] == "escalated"
    assert result["trace"][-2:] == ["review", "audit"]
    assert app.reviewer.inputs == []  # Python rules decided, not the fake model.
    assert rows(app.ledger) == []


def test_claim_changed_after_the_pause_is_not_submitted(app):
    """A claim edited during the pause escalates; an unchanged one is submitted.

    EXP003 is the control. Without it this would also pass if the graph sent no
    approved_claim, because then the writer refuses every claim.
    """
    changed = app.pause("EXP001", "thread-a")["action_id"]
    control = app.pause("EXP003", "thread-b")["action_id"]
    text = app.claims.read_text(encoding="utf-8")
    app.claims.write_text(
        text.replace("EXP001,meal,35,", "EXP001,meal,36,"), encoding="utf-8"
    )
    assert lookup_claim("EXP001", claims_path=app.claims)["amount"] == 36

    assert app.resume("approve", changed, "thread-a")["outcome"] == "escalated"
    assert rows(app.ledger) == []
    assert app.resume("approve", control, "thread-b")["outcome"] == "completed"
    assert app.submitted() == [("EXP003", control)]


# Failures


def test_invented_citation_escalates(app):
    app.worker.output = {
        "answer": "Approved under POL-999.",
        "sources": ["POL-999"],
        "supported": True,
    }
    result = app.run("Submit EXP001")
    assert result["outcome"] == "escalated"
    assert "draft" in result["trace"] and "review" not in result["trace"]
    assert "POL-999" not in json.dumps(result)
    assert rows(app.ledger) == []


def test_lookup_failure_escalates(app):
    app.claims.unlink()
    result = app.run("What is the status of EXP001?")
    assert (result["route"], result["outcome"]) == ("claim_lookup", "escalated")
    assert [row["outcome"] for row in rows(app.audit)] == ["escalated"]


@pytest.mark.parametrize("message", [MEAL_QUESTION, "Submit EXP001"])
def test_policy_store_that_is_not_ready_escalates(tmp_path, message):
    missing = tmp_path / "never-ingested"
    app = App(tmp_path, missing)
    result = app.run(message)
    assert result["outcome"] == "escalated"
    assert result["trace"][-2:] == ["retrieval", "audit"]
    assert not missing.exists()
    assert rows(app.ledger) == []


# Audit and privacy


def test_each_request_leaves_one_audit_row(app):
    messages = [
        MEAL_QUESTION,
        "What is the company stock price?",
        "What is the status of EXP001?",
        "Submit EXP002",
    ]
    results = [app.run(message) for message in messages]
    pending = app.pause("EXP001")
    results.append(app.resume("reject", pending["action_id"]))
    assert results[-1]["request_id"] == pending["request_id"]

    assert [(row["request_id"], row["outcome"]) for row in rows(app.audit)] == [
        (result["request_id"], result["outcome"]) for result in results
    ]


def test_contact_details_reach_neither_the_audit_file_nor_a_model(app):
    app.run(f"{MEAL_QUESTION} Contact qa@example.invalid or (416) 555-0100.")
    app.run(MEAL_QUESTION)  # The first message is now in the history.

    inputs = {
        "embeddings": app.embeddings.inputs,
        "classifier": app.classifier.inputs,
        "worker": app.worker.inputs,
        "reviewer": app.reviewer.inputs,
        "audit": [app.audit.read_text(encoding="utf-8")],
    }
    for name, texts in inputs.items():
        text = "\n".join(texts)
        assert "[EMAIL]" in text and "[PHONE]" in text, name
        assert "qa@example" not in text and "555-0100" not in text, name


# Factory


@pytest.fixture
def aws_settings(monkeypatch):
    monkeypatch.setenv("AWS_PROFILE", "private-profile")
    monkeypatch.setenv("AWS_REGION", "private-region")


def test_building_with_no_arguments_makes_no_client(aws_settings, monkeypatch):
    def no_session(*args, **kwargs):
        raise AssertionError("boto3 session created")

    monkeypatch.setattr(boto3, "Session", no_session)
    monkeypatch.setattr(boto3.session, "Session", no_session)
    adapters = build_adapters()
    assert isinstance(adapters.classifier, BedrockClassifier)
    build_runtime()


def test_import_does_not_load_the_graph():
    """src.graph imports this module, so the reverse would be a cycle."""
    code = "import sys, src.runtime; sys.exit('src.graph' in sys.modules)"
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True, timeout=60)


@pytest.mark.parametrize("missing", runtime.AWS_SETTINGS)
@pytest.mark.parametrize(
    "piece", ["classifier", "embeddings", "worker_model", "reviewer"]
)
def test_missing_aws_setting_is_reported(
    app, aws_settings, monkeypatch, missing, piece
):
    monkeypatch.delenv(missing)
    with pytest.raises(RuntimeConfigError) as error:
        build_adapters(**{**app.options, piece: None})
    assert missing in str(error.value)
    assert "private" not in str(error.value)


def test_submit_adapter_forwards_approved_claim_and_never_supplies_it(app):
    submit = build_adapters(**app.options).submit_claim
    assert submit("EXP001", "action-1", approved=True)["status"] == "escalated"
    assert rows(app.ledger) == []

    claim = lookup_claim("EXP001", claims_path=app.claims)
    result = submit("EXP001", "action-1", approved=True, approved_claim=claim)
    assert result["status"] == "completed"
    assert app.submitted() == [("EXP001", "action-1")]


# Preflight


def check_lines(capsys):
    captured = capsys.readouterr()
    assert captured.err == ""
    assert "private" not in captured.out
    names = ("AWS_PROFILE", "AWS_REGION", "policy store", "embeddings")
    names += ("classifier", "worker", "reviewer")
    lines = captured.out.splitlines()
    assert len(lines) == len(names)
    result = {}
    for name, line in zip(names, lines):
        assert line.startswith(name)
        result[name] = line.removeprefix(name).strip()
    return result


def test_preflight_passes_with_one_call_each(app, store, aws_settings, capsys):
    assert run_checks(**app.models(), persist_dir=store) is True
    assert set(check_lines(capsys).values()) == {"OK"}
    for fake in (app.embeddings, app.classifier, app.worker, app.reviewer):
        assert len(fake.inputs) == 1


@pytest.mark.parametrize("name", ["embeddings", "classifier", "worker", "reviewer"])
def test_preflight_names_a_provider_error_only(app, store, aws_settings, capsys, name):
    details = {"Code": "AccessDeniedException", "Message": "private account detail"}
    getattr(app, name).error = ClientError({"Error": details}, "Converse")
    assert run_checks(**app.models(), persist_dir=store) is False
    lines = check_lines(capsys)
    wrapped = "WorkerError (AccessDeniedException)"
    expected = wrapped if name == "worker" else "AccessDeniedException"
    assert lines.pop(name) == f"FAIL {expected}"
    assert set(lines.values()) == {"OK"}


def test_preflight_names_an_unknown_aws_profile(
    store, aws_settings, monkeypatch, tmp_path, capsys
):
    """No fakes: the default clients fail while loading the local AWS profile."""
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "none"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "none"))
    assert run_checks(persist_dir=store) is False
    lines = check_lines(capsys)
    for name in ("embeddings", "classifier", "worker", "reviewer"):
        assert "ProfileNotFound" in lines[name], name


@pytest.mark.parametrize("code", ["private 1234", "private"])
def test_preflight_does_not_print_an_unusual_error_code(
    app, store, aws_settings, capsys, code
):
    details = {"Code": code, "Message": ""}
    app.classifier.error = ClientError({"Error": details}, "Converse")
    assert run_checks(**app.models(), persist_dir=store) is False
    assert check_lines(capsys)["classifier"] == "FAIL ClientError"


def test_preflight_handles_a_cyclic_cause(app, store, aws_settings, capsys):
    error = RuntimeError("private")
    error.__cause__ = error
    app.classifier.error = error
    assert run_checks(**app.models(), persist_dir=store) is False
    assert check_lines(capsys)["classifier"] == "FAIL RuntimeError"


@pytest.mark.parametrize(
    "vector",
    [[], [float("nan")] * 257, [float("inf")] * 257, [True] * 257, "private", [1.0]],
)
def test_preflight_rejects_unusable_embeddings(
    app, store, aws_settings, capsys, monkeypatch, vector
):
    monkeypatch.setattr(app.embeddings, "embed_query", lambda _: vector)
    assert run_checks(**app.models(), persist_dir=store) is False
    assert check_lines(capsys)["embeddings"] == "FAIL ValueError"


def test_preflight_rejects_an_empty_ready_store(app, tmp_path, aws_settings, capsys):
    path = tmp_path / "empty"
    ingest(persist_dir=path, embeddings=app.embeddings)
    with open_store(path, None, app.embeddings, create=False) as db:
        db.delete(ids=db.get()["ids"])
    assert run_checks(**app.models(), persist_dir=path) is False
    assert check_lines(capsys)["policy store"] == "FAIL StoreUnavailableError"


def test_preflight_rejects_invalid_model_output(app, store, aws_settings, capsys):
    app.worker.output = {"answer": "x", "sources": ["POL-999"], "supported": True}
    app.reviewer.reply = lambda _: {"decision": "private"}
    assert run_checks(**app.models(), persist_dir=store) is False
    lines = check_lines(capsys)
    assert lines["worker"] == "FAIL CitationError"
    assert lines["reviewer"] == "FAIL ValidationError"


def test_preflight_reports_a_missing_store(app, tmp_path, aws_settings, capsys):
    missing = tmp_path / "never-ingested"
    assert run_checks(**app.models(), persist_dir=missing) is False
    lines = check_lines(capsys)
    assert lines.pop("policy store") == "FAIL StoreNotFoundError"
    assert set(lines.values()) == {"OK"}
    assert not missing.exists()


def test_preflight_makes_no_model_call_without_aws_settings(app, store, capsys):
    assert run_checks(**app.models(), persist_dir=store) is False
    lines = check_lines(capsys)
    assert lines["AWS_PROFILE"] == lines["AWS_REGION"] == "FAIL not set"
    assert lines["policy store"] == "OK"
    for name in ("embeddings", "classifier", "worker", "reviewer"):
        assert lines[name] == "SKIPPED"
        assert getattr(app, name).inputs == []


@pytest.mark.parametrize("passed, code", [(True, 0), (False, 1)])
def test_check_command_exit_code(monkeypatch, passed, code):
    monkeypatch.setattr(runtime, "run_checks", lambda: passed)
    assert runtime.main(["--check"]) == code
