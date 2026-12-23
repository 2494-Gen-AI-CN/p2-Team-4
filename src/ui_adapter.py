import copy
import json
import math
import re
from pathlib import Path
from uuid import uuid4

try:
    from src.privacy import mask_pii as shared_mask
except ModuleNotFoundError as exc:
    if exc.name != "src.privacy":
        raise
    shared_mask = None

FIXTURES = (
    Path(__file__).resolve().parents[1]
    / "tests"
    / "fixtures"
    / "mock_graph_results.json"
)
OUTCOMES = {"answered", "completed", "rejected", "escalated", "awaiting_approval"}
ROUTES = {"policy_question", "claim_lookup", "reimbursement_request", "out_of_scope"}


def mask_pii(text):
    """Use EXP-05 when integrated and retain the demo's defensive coverage."""
    if shared_mask is not None:
        text = shared_mask(text)
    text = re.sub(r"[\w.+%-]+@[\w.-]+\.[A-Za-z]{2,}", "[EMAIL]", text)
    separator = r"[^\S\r\n]*(?:[.-][^\S\r\n]*)?"
    phone = (
        rf"(?<!\w)(?:\+?1{separator})?(?:\(\d{{3}}\)|\d{{3}}){separator}"
        rf"\d{{3}}{separator}\d{{4}}(?!\w)"
    )
    text = re.sub(phone, "[PHONE]", text)
    text = re.sub(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b", "[SECRET]", text)
    # Accept both ordinary assignments and quoted JSON keys and values.
    text = re.sub(
        r"""(?i)["']?\b(?:aws_secret_access_key|aws_session_token|api[_ -]?key|password|secret|access[_ -]?token)["']?\s*[:=]\s*"""
        r"""(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\s,;]+)""",
        "[SECRET]",
        text,
    )
    text = re.sub(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+", "[SECRET]", text)
    return text


class MockWorkflow:
    """Uses the shared sample responses. No AI, tool writes or AWS calls."""

    def __init__(self, fixture_path=FIXTURES):
        with open(fixture_path, encoding="utf-8") as file:
            self.fixtures = json.load(file)
        self.pending = {}
        self.last_claim = {}

    def run_workflow(self, message, thread_id):
        if thread_id in self.pending:
            raise ValueError("Resolve pending action first")
        text = message.lower()
        claim_match = re.search(r"\bexp\d{3}\b", text)
        claim = claim_match.group().upper() if claim_match else None
        if not claim and ("its receipt" in text or "its amount" in text):
            claim = self.last_claim.get(thread_id)
        if claim:
            self.last_claim[thread_id] = claim
        if "tool failure" in text or "database unavailable" in text:
            key = "tool_failure"
        elif "stock price" in text:
            result = copy.deepcopy(self.fixtures["unsupported"])
            result.update(
                route="out_of_scope",
                outcome="rejected",
                answer="This request is outside the scope of ExpenseGuard.",
                trace=["intake", "triage", "refuse", "audit"],
            )
            result["request_id"] = uuid4().hex
            return result
        elif claim == "EXP001" and ("submit" in text or "reimburse" in text):
            key = "awaiting_approval"
        elif claim == "EXP002" and ("submit" in text or "reimburse" in text):
            key = "escalated"
        elif claim == "EXP001":
            key = "completed"
        elif not claim and "meal" in text and ("limit" in text or "maximum" in text):
            key = "answered"
        else:
            key = "unsupported"
        result = copy.deepcopy(self.fixtures[key])
        result["request_id"] = uuid4().hex
        if key == "awaiting_approval":
            result["action_id"] = uuid4().hex
            self.pending[thread_id] = copy.deepcopy(result)
        return result

    def resume_workflow(self, decision, thread_id, action_id):
        if decision not in {"approve", "reject"}:
            raise ValueError("Invalid decision")
        pending = self.pending.get(thread_id)
        if not pending or pending["action_id"] != action_id:
            raise ValueError("No matching pending action")
        result = copy.deepcopy(
            self.fixtures["approved" if decision == "approve" else "rejected"]
        )
        result["request_id"] = pending["request_id"]
        if decision == "approve":
            result["answer"] = (
                "Mock approval completed. No submission file was written and no money was transferred."
            )
        del self.pending[thread_id]
        return result


class RealWorkflow:
    """Own one checkpointed runtime for the lifetime of this UI session."""

    def __init__(self, runtime=None):
        if runtime is None:
            # The integration factory must return fresh, configured adapters.
            from src.graph import WorkflowRuntime, build_adapters

            adapters = build_adapters()
            if adapters is None:
                raise ValueError("Missing workflow adapters")
            runtime = WorkflowRuntime(adapters)
        self.runtime = runtime

    def run_workflow(self, message, thread_id):
        return self.runtime.run(message, thread_id)

    def resume_workflow(self, decision, thread_id, action_id):
        return self.runtime.resume(decision, thread_id, action_id)

    def get_approval_status(self, thread_id, request_id, action_id):
        lookup = getattr(self.runtime, "get_approval_status", None)
        if lookup is None:
            return None
        return lookup(thread_id, request_id, action_id)


def new_session():
    return {
        "thread_id": uuid4().hex,
        "history": [],
        "latest_result": None,
        "pending_action_id": None,
        "uncertain_decision": None,
        "error": None,
    }


def validate_result(result):
    """Check the agreed public graph response; never trust missing fields."""
    required = {
        "request_id",
        "route",
        "outcome",
        "answer",
        "sources",
        "trace",
        "action_id",
        "proposal",
    }
    if not isinstance(result, dict) or not required.issubset(result):
        raise ValueError("Incomplete workflow response")
    if not isinstance(result["request_id"], str) or not result["request_id"]:
        raise ValueError("Invalid request ID")
    route, outcome = result["route"], result["outcome"]
    known_route = isinstance(route, str) and route in ROUTES
    unclassified = route is None and outcome == "escalated"
    if (
        not isinstance(outcome, str)
        or outcome not in OUTCOMES
        or not (known_route or unclassified)
    ):
        raise ValueError("Invalid workflow route or outcome")
    if not isinstance(result["answer"], str):
        raise ValueError("Invalid answer")
    for field in ("sources", "trace"):
        if not isinstance(result[field], list) or not all(
            isinstance(item, str) for item in result[field]
        ):
            raise ValueError("Invalid evidence or trace")
    if result["outcome"] == "awaiting_approval":
        if route != "reimbursement_request":
            raise ValueError("Invalid approval route")
        proposal = result["proposal"]
        if not isinstance(result["action_id"], str) or not result["action_id"]:
            raise ValueError("Missing action ID")
        if not isinstance(proposal, dict) or not {
            "claim_id",
            "amount",
            "description",
        }.issubset(proposal):
            raise ValueError("Missing proposal")
        amount = proposal["amount"]
        if (
            not isinstance(proposal["claim_id"], str)
            or not proposal["claim_id"]
            or not isinstance(proposal["description"], str)
            or not proposal["description"]
            or isinstance(amount, bool)
            or not isinstance(amount, (int, float))
            or not math.isfinite(amount)
            or amount < 0
        ):
            raise ValueError("Invalid proposal")
    elif result["action_id"] is not None or result["proposal"] is not None:
        raise ValueError("Terminal response contains pending action")
    # Keep IDs intact for integration, but never store unmasked display text.
    clean = {key: copy.deepcopy(result[key]) for key in required}
    clean["answer"] = mask_pii(clean["answer"])
    clean["sources"] = [mask_pii(s) for s in clean["sources"]]
    clean["trace"] = [mask_pii(s) for s in clean["trace"]]
    if clean["proposal"] is not None:
        proposal = clean["proposal"]
        clean["proposal"] = {
            "claim_id": mask_pii(proposal["claim_id"]),
            "amount": proposal["amount"],
            "description": mask_pii(proposal["description"]),
        }
    return clean


def submit_message(state, message, backend):
    """Called only on user submission, never during a plain page rerun."""
    if state["pending_action_id"] or not message.strip():
        return False
    state["error"] = None
    try:
        masked = mask_pii(message.strip())
        result = validate_result(backend.run_workflow(masked, state["thread_id"]))
    except Exception:
        state["error"] = (
            "The workflow could not return a valid response. Please contact the project team."
        )
        return False
    state["history"].append({"message": masked, "result": result})
    state["latest_result"] = result
    state["pending_action_id"] = result["action_id"]
    return True


def _finish_decision(state, response):
    """Only replace the pending turn with its own validated terminal result."""
    result = validate_result(response)
    if (
        response.get("thread_id", state["thread_id"]) != state["thread_id"]
        or result["request_id"] != state["latest_result"]["request_id"]
        or result["route"] != "reimbursement_request"
        or result["outcome"] not in {"completed", "rejected", "escalated"}
        or (
            state["uncertain_decision"] == "reject" and result["outcome"] == "completed"
        )
    ):
        raise ValueError("Unexpected approval result")
    state["history"][-1]["result"] = result
    state["latest_result"] = result
    state["pending_action_id"] = None
    state["uncertain_decision"] = None
    state["error"] = None
    return True


def decide_pending(state, decision, backend):
    """Send a decision once. An interrupted call may already have taken effect."""
    action_id = state["pending_action_id"]
    if (
        not action_id
        or state.get("uncertain_decision")
        or decision not in {"approve", "reject"}
    ):
        return False
    state["uncertain_decision"] = decision
    try:
        response = backend.resume_workflow(decision, state["thread_id"], action_id)
        return _finish_decision(state, response)
    except Exception:
        state["error"] = (
            "Decision unconfirmed. Check approval status before continuing."
        )
        return False


def check_approval_status(state, backend):
    """Read an authoritative receipt without ever resending a decision."""
    if not state.get("uncertain_decision") or not state["pending_action_id"]:
        return False
    thread_id = state["thread_id"]
    request_id = state["latest_result"]["request_id"]
    action_id = state["pending_action_id"]
    try:
        receipt = backend.get_approval_status(thread_id, request_id, action_id)
        if (
            not isinstance(receipt, dict)
            or receipt.get("thread_id") != thread_id
            or receipt.get("request_id") != request_id
            or receipt.get("action_id") != action_id
        ):
            raise ValueError("No matching receipt")
        return _finish_decision(state, receipt["result"])
    except Exception:
        state["error"] = (
            "Status unavailable. The decision remains unconfirmed. Contact the project team."
        )
        return False
