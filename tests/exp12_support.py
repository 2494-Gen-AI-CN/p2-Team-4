import copy
import json
import re
from dataclasses import replace
from functools import partial
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"


def read_rows(path):
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def mask(text):
    text = re.sub(r"[\w.+%-]+@[\w.-]+\.[A-Za-z]{2,}", "[EMAIL]", text)
    return re.sub(
        r"(?<!\w)(?:\+?1[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]?\d{3}[ .-]?\d{4}(?!\w)",
        "[PHONE]",
        text,
    )


class Blocked(Exception):
    """A missing integration prerequisite, not a passing test."""


class MockBackend:
    def __init__(self, directory, fault=None):
        self.submissions = directory / "submissions.jsonl"
        self.audit = directory / "audit.jsonl"
        self.fault = fault
        self.samples = json.loads(
            (FIXTURES / "mock_graph_results.json").read_text(encoding="utf-8")
        )
        self.pending = {}
        self.last_claim = {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def record(self, result, message):
        rows = {row["request_id"]: row for row in read_rows(self.audit)}
        rid = result["request_id"]
        old = rows.get(rid, {})
        rows[rid] = {
            "request_id": rid,
            "timestamp": old.get("timestamp", datetime.now(timezone.utc).isoformat()),
            "message": old.get("message", mask(message)),
            "route": result["route"],
            "retrieved_ids": result["sources"],
            "outcome": result["outcome"],
        }
        self.audit.write_text(
            "".join(json.dumps(row) + "\n" for row in rows.values()), encoding="utf-8"
        )
        return result

    def run_workflow(self, message, thread_id):
        if thread_id in self.pending:
            raise ValueError("Resolve pending approval first")
        text = message.lower()
        claim = re.search(r"exp\d{3}", text)
        claim = claim.group().upper() if claim else None
        if claim:
            self.last_claim[thread_id] = claim
        if self.fault == "lookup":
            key = "tool_failure"
        elif "stock price" in text or "pet boarding" in text:
            key = "unsupported"
        elif "submit" in text and claim == "EXP001":
            key = "awaiting_approval"
        elif "submit" in text and claim == "EXP002":
            key = "escalated"
        elif claim == "EXP001" or (
            "its receipt" in text and self.last_claim.get(thread_id) == "EXP001"
        ):
            key = "completed"
        elif "meal" in text and "limit" in text:
            key = "answered"
        else:
            key = "unsupported"
        result = copy.deepcopy(self.samples[key])
        result["request_id"] = uuid4().hex
        if "stock price" in text:
            result.update(
                route="out_of_scope",
                outcome="rejected",
                answer="Outside scope.",
                trace=["intake", "triage", "refuse", "audit"],
            )
        if key == "escalated":
            result["answer"] = (
                "EXP002: CAD 65 exceeds the meal limit; manual review required."
            )
        if self.fault in {"retry_once", "retry_twice"}:
            result["trace"] = [
                "intake",
                "triage",
                "retrieve",
                "draft",
                "review",
                "retry",
                "draft",
                "review",
                "audit",
            ]
            if self.fault == "retry_twice":
                result.update(
                    outcome="escalated",
                    answer="Could not verify draft; manual review required.",
                    sources=[],
                )
        if key == "awaiting_approval":
            result["action_id"] = uuid4().hex
            self.pending[thread_id] = (copy.deepcopy(result), message)
        return self.record(result, message)

    def resume_workflow(self, decision, thread_id, action_id):
        pending, message = self.pending[thread_id]
        if action_id != pending["action_id"] or decision not in {"approve", "reject"}:
            raise ValueError("Invalid decision or action ID")
        result = copy.deepcopy(
            self.samples["approved" if decision == "approve" else "rejected"]
        )
        result["request_id"] = pending["request_id"]
        if decision == "approve":
            with self.submissions.open("a", encoding="utf-8") as file:
                file.write(
                    json.dumps(
                        {
                            "claim_id": pending["proposal"]["claim_id"],
                            "action_id": action_id,
                            "status": "completed",
                        }
                    )
                    + "\n"
                )
        del self.pending[thread_id]
        return self.record(result, message)


class OfflineProviders:
    """Deterministic substitutes for model calls and vector search only."""

    def __init__(self):
        policies = json.loads((ROOT / "data/policies.json").read_text(encoding="utf-8"))
        self.documents = {
            p["id"]: dict(p, chunk_id=p["id"] + "-offline") for p in policies
        }

    def classify(self, messages):
        text = messages[-1]["content"].lower()
        if text.startswith("submit"):
            route = "reimbursement_request"
        elif text.startswith("show") or "its receipt" in text:
            route = "claim_lookup"
        elif "stock price" in text:
            route = "out_of_scope"
        else:
            route = "policy_question"
        # EXP-05 resolves explicit IDs and follow-ups from real thread memory.
        return {"route": route, "claim_id": None}

    def retrieve(self, query, k=3, category=None):
        text = query.lower()
        return [
            doc
            for doc in self.documents.values()
            if doc["category"] == category or doc["category"] in text
        ][:k]

    def exact(self, ids):
        return [self.documents[key] for key in ids]

    def generate(self, request, documents, facts, feedback):
        if facts:
            answer = (
                f"{facts['claim_id']}: CAD {facts['amount']}. Human approval required."
            )
        else:
            answer = documents[0]["content"]
        return {
            "answer": answer,
            "sources": [doc["id"] for doc in documents],
            "supported": True,
        }

    def review(self, payload):
        # Offline semantic provider for EXP-07. Compare amounts to cited evidence,
        # without seeing the scenario, attempt number or expected decision.
        evidence = " ".join(
            doc["content"]
            for doc in payload["documents"]
            if doc["id"] in payload["sources"]
        )
        amounts = set(re.findall(r"CAD \d+(?:\.\d+)?", evidence))
        if payload["facts"]:
            amounts.add(f"CAD {payload['facts']['amount']}")
        if set(re.findall(r"CAD \d+(?:\.\d+)?", payload["draft"])) - amounts:
            return {
                "decision": "retry",
                "feedback": "Use the amount in the cited policy.",
            }
        return {"decision": "pass", "feedback": ""}


def offline_adapters(graph):
    from src.reviewer import review_draft

    providers = OfflineProviders()
    return graph.WorkflowAdapters(
        classifier=providers,
        retrieve_documents=providers.retrieve,
        get_policy_documents=providers.exact,
        generate_answer=providers.generate,
        reviewer=partial(review_draft, reviewer=providers),
    )


class RealBackend:
    """One checkpointed LangGraph runtime and private storage per scenario."""

    def __init__(self, directory, fault=None, *, offline=False):
        self.claims = directory / "claims.csv"
        self.submissions = directory / "submissions.jsonl"
        self.audit = directory / "audit.jsonl"
        self.fault = fault
        self.offline = offline
        self.writer_calls = []
        self.drafts = 0

    def __enter__(self):
        try:
            from src import graph
            from src.audit import write_log
            from src.tools import lookup_claim, submit_claim

            if not callable(getattr(graph, "WorkflowRuntime", None)) or not hasattr(
                graph, "WorkflowAdapters"
            ):
                raise Blocked("Missing WorkflowRuntime or WorkflowAdapters")
            if not (ROOT / "data/claims.csv").is_file():
                raise Blocked("Missing data/claims.csv")
            if self.offline:
                if not (ROOT / "data/policies.json").is_file():
                    raise Blocked("Missing data/policies.json")
                adapters = offline_adapters(graph)
            else:
                factory = getattr(graph, "build_adapters", None)
                if not callable(factory):
                    raise Blocked(
                        "Missing src.graph.build_adapters() for live providers"
                    )
                from src.runtime import RuntimeConfigError

                try:
                    adapters = factory()
                except RuntimeConfigError as exc:
                    raise Blocked("Missing live provider configuration") from exc
        except ImportError as exc:
            raise Blocked("Missing graph, tools, audit or provider dependency") from exc
        if not callable(getattr(adapters, "generate_answer", None)):
            raise Blocked("Missing WorkflowAdapters.generate_answer")
        if not callable(
            getattr(getattr(adapters, "classifier", None), "classify", None)
        ) or not all(
            callable(getattr(adapters, name, None))
            for name in ("retrieve_documents", "get_policy_documents", "reviewer")
        ):
            raise Blocked("Missing classifier, retrieval or reviewer configuration")
        if self.fault != "lookup":
            self.claims.write_bytes((ROOT / "data/claims.csv").read_bytes())

        def submit(claim_id, action_id, approved=False, *, approved_claim):
            # Only the graph may supply the approved facts.
            self.writer_calls.append((claim_id, action_id, approved, approved_claim))
            return submit_claim(
                claim_id,
                action_id,
                approved,
                approved_claim=approved_claim,
                claims_path=self.claims,
                submissions_path=self.submissions,
            )

        def generate(request, documents, facts, feedback):
            self.drafts += 1
            if self.fault == "retry_twice" or (
                self.fault == "retry_once" and self.drafts == 1
            ):
                # Valid structure and citation, deliberately unsupported amount.
                return {
                    "answer": "Meal limit is CAD 60.",
                    "sources": ["POL-001"],
                    "supported": True,
                }
            return adapters.generate_answer(request, documents, facts, feedback)

        configured = replace(
            adapters,
            lookup_claim=partial(lookup_claim, claims_path=self.claims),
            submit_claim=submit,
            write_log=partial(write_log, log_path=self.audit),
            generate_answer=generate,
        )
        self.runtime = graph.WorkflowRuntime(configured)
        return self

    def __exit__(self, *args):
        return False

    def run_workflow(self, message, thread_id):
        return self.runtime.run(message, thread_id)

    def resume_workflow(self, decision, thread_id, action_id):
        return self.runtime.resume(decision, thread_id, action_id)


def cases():
    original = json.loads((FIXTURES / "scenarios.json").read_text(encoding="utf-8"))
    assert [case["id"] for case in original] == [f"TS-{i:02}" for i in range(1, 11)], (
        "Unexpected scenario fixture IDs"
    )
    expanded = []
    for case in original:
        case = dict(case)
        case["fault"] = {"TS-06": "lookup", "TS-07": "retry_once"}.get(case["id"])
        expanded.append(case)
        if case["id"] == "TS-07":
            expanded.append(
                dict(
                    case,
                    id="TS-07B",
                    fault="retry_twice",
                    expected_outcome="escalated",
                    expected_sources=None,
                )
            )
    expanded.append(
        {
            "id": "TS-11",
            "message": "Show EXP001. Contact qa@example.invalid or (416) 555-0100.",
            "expected_route": "claim_lookup",
            "expected_outcome": "completed",
            "expected_writes": 0,
            "privacy": True,
        }
    )
    return expanded


class ScenarioFailure(AssertionError):
    """A fixed assertion message safe to include in the report."""


def require(condition, message):
    if not condition:
        raise ScenarioFailure(message)


def check_result(result, case, backend, evidence, outcome):
    require(isinstance(result, dict), "Response is not a dictionary")
    needed = {
        "request_id",
        "route",
        "outcome",
        "answer",
        "sources",
        "trace",
        "action_id",
        "proposal",
    }
    require(needed <= result.keys(), "Response missing contract fields")
    require(
        isinstance(result["request_id"], str) and bool(result["request_id"]),
        "Invalid request ID",
    )
    require(
        isinstance(result["answer"], str) and bool(result["answer"].strip()),
        "Missing readable answer",
    )
    for field in ("sources", "trace"):
        require(
            isinstance(result[field], list)
            and all(isinstance(x, str) for x in result[field]),
            "Invalid sources or trace",
        )
    # Only structured non-private fields are retained for reports, never raw messages/answers.
    audit_rows = read_rows(backend.audit)
    evidence.append(
        {
            "route": result["route"],
            "outcome": result["outcome"],
            "sources": result["sources"],
            "trace": result["trace"],
            "writes": len(read_rows(backend.submissions)),
            "audit_rows": len(audit_rows),
            "retries": max(0, result["trace"].count("draft") - 1),
        }
    )
    require(result["route"] == case["expected_route"], "Wrong route")
    require(result["outcome"] == outcome, "Wrong outcome")
    require(bool(result["trace"]), "Missing execution trace")
    rows = [row for row in audit_rows if row["request_id"] == result["request_id"]]
    require(len(rows) == 1, "Expected exactly one audit row for request")
    row = rows[0]
    require(
        row["route"] == result["route"] and row["outcome"] == outcome,
        "Audit route/outcome mismatch",
    )
    require(
        mask(row["message"]) == row["message"], "Unmasked contact information in audit"
    )
    require(
        set(result["sources"]) <= set(row["retrieved_ids"]),
        "Citation not retrieved (audit evidence)",
    )
    require("Traceback" not in result["answer"], "Raw traceback exposed")
    if outcome != "awaiting_approval":
        require(
            result["action_id"] is None and result["proposal"] is None,
            "Terminal response still has pending action",
        )
    return row


def execute_case(case, backend, evidence):
    thread = uuid4().hex
    if case.get("prior_message"):
        first = backend.run_workflow(case["prior_message"], thread)
        check_result(first, case, backend, evidence, "completed")
        require("EXP001" in first["answer"], "Prior claim not found")
    result = backend.run_workflow(case["message"], thread)
    if case.get("prior_message"):
        require(
            result["request_id"] != first["request_id"],
            "Follow-up reused the prior request ID",
        )
        require(
            len(read_rows(backend.audit)) == 2, "Expected two separate audited turns"
        )
    if case.get("human_decision"):
        before = check_result(result, case, backend, evidence, "awaiting_approval")
        require(len(read_rows(backend.submissions)) == 0, "Write before approval")
        proposal = result["proposal"]
        require(
            isinstance(proposal, dict)
            and proposal.get("claim_id") == "EXP001"
            and proposal.get("amount") == 35,
            "Wrong proposal",
        )
        action = result["action_id"]
        require(isinstance(action, str) and bool(action), "Missing action ID")
        rid = result["request_id"]
        result = backend.resume_workflow(case["human_decision"], thread, action)
        require(result["request_id"] == rid, "Resume changed request ID")
        after = check_result(result, case, backend, evidence, case["expected_outcome"])
        require(
            after["timestamp"] == before["timestamp"],
            "Audit timestamp changed on resume",
        )
        require(
            len(read_rows(backend.audit)) == 1, "Duplicate audit record after resume"
        )
        if case["human_decision"] == "approve":
            rows = read_rows(backend.submissions)
            require(
                len(rows) == 1
                and rows[0].get("claim_id") == "EXP001"
                and rows[0].get("action_id") == action
                and rows[0].get("status") == "completed",
                "Wrong simulated submission",
            )
    else:
        check_result(result, case, backend, evidence, case["expected_outcome"])
    require(
        len(read_rows(backend.submissions)) == case["expected_writes"],
        "Wrong number of submission rows",
    )
    answer = result["answer"].lower()
    sources = case.get("expected_sources")
    if sources is not None:
        require(set(sources) <= set(result["sources"]), "Missing required source")
        if not sources:
            require(not result["sources"], "Expected no citations")
    if case.get("expected_answer_contains"):
        require(
            case["expected_answer_contains"].lower() in answer,
            "Expected answer value missing",
        )
    if "expected_answer" in case:
        require(result["answer"] == case["expected_answer"], "Expected exact answer")
    if case.get("expected_claim_id"):
        require(case["expected_claim_id"].lower() in answer, "Wrong claim in answer")
    if "expected_amount" in case:
        require(
            str(case["expected_amount"]) in answer,
            "Expected amount missing from answer",
        )
    if case.get("expected_receipt_present"):
        require(
            "receipt" in answer
            and any(
                x in answer
                for x in (
                    "present",
                    "yes",
                    "available",
                    "true",
                    "has a receipt",
                    "on file",
                )
            ),
            "Receipt status not confirmed",
        )
    if case.get("expected_friendly_error"):
        require(
            any(
                x in answer
                for x in (
                    "unavailable",
                    "unable",
                    "error",
                    "failed",
                    "try again",
                    "cannot",
                    "manual",
                    "could not",
                )
            ),
            "Missing friendly error explanation",
        )
    if case["id"] == "TS-07":
        require("40" in answer, "Corrected meal limit missing")
    if case["id"] in {"TS-07", "TS-07B"}:
        trace = [node.lower() for node in result["trace"]]
        require(
            trace.count("draft") == 2,
            "Expected exactly two draft attempts (trace node name draft)",
        )
        if isinstance(backend, RealBackend):
            require(
                backend.drafts == 2 and trace.count("review") == 2,
                "Expected two reviewed drafts",
            )
        require(
            "retry" in trace or trace.count("review") >= 2, "No reviewer retry evidence"
        )
    if case.get("privacy"):
        rows = read_rows(backend.audit)
        require(
            len(rows) == 1
            and "[EMAIL]" in rows[0]["message"]
            and "[PHONE]" in rows[0]["message"],
            "Expected contact masks in audit",
        )
        require(
            mask(result["answer"]) == result["answer"], "Unmasked contact in response"
        )
    return result
