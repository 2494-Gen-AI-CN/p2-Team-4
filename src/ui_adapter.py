import copy
import json
import math
import re
from pathlib import Path
from uuid import uuid4

FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "mock_graph_results.json"
OUTCOMES = {"answered", "completed", "rejected", "escalated", "awaiting_approval"}
ROUTES = {"policy_question", "claim_lookup", "reimbursement_request", "out_of_scope"}


def mask_pii(text):
    """Local defensive mask for demo input and display, not a full PII detector."""
    text = re.sub(r"[\w.+%-]+@[\w.-]+\.[A-Za-z]{2,}", "[EMAIL]", text)
    return re.sub(r"(?<!\w)(?:\+?1[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]?\d{3}[ .-]?\d{4}(?!\w)", "[PHONE]", text)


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
            result.update(route="out_of_scope", outcome="rejected", answer="This request is outside the scope of ExpenseGuard.", trace=["intake", "triage", "refuse", "audit"])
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
        elif key == "unsupported":
            result["answer"] = "I do not know. Mock mode supports the sample requests only."
        return result

    def resume_workflow(self, decision, thread_id, action_id):
        if decision not in {"approve", "reject"}:
            raise ValueError("Invalid decision")
        pending = self.pending.get(thread_id)
        if not pending or pending["action_id"] != action_id:
            raise ValueError("No matching pending action")
        result = copy.deepcopy(self.fixtures["approved" if decision == "approve" else "rejected"])
        result["request_id"] = pending["request_id"]
        if decision == "approve":
            result["answer"] = "Mock approval completed. No submission file was written and no money was transferred."
        del self.pending[thread_id]
        return result


class RealWorkflow:
    """Lazy imports: real mode is only for integration with Person 2."""
    def run_workflow(self, message, thread_id):
        from src.graph import run_workflow
        return run_workflow(message, thread_id)

    def resume_workflow(self, decision, thread_id, action_id):
        from src.graph import resume_workflow
        return resume_workflow(decision, thread_id, action_id)


def new_session():
    return {"thread_id": uuid4().hex, "history": [], "latest_result": None, "pending_action_id": None, "error": None}


def validate_result(result):
    """Check the agreed public graph response; never trust missing fields."""
    required = {"request_id", "route", "outcome", "answer", "sources", "trace", "action_id", "proposal"}
    if not isinstance(result, dict) or not required.issubset(result):
        raise ValueError("Incomplete workflow response")
    if not isinstance(result["request_id"], str) or not result["request_id"]:
        raise ValueError("Invalid request ID")
    if result["route"] not in ROUTES or result["outcome"] not in OUTCOMES:
        raise ValueError("Invalid workflow route or outcome")
    if not isinstance(result["answer"], str):
        raise ValueError("Invalid answer")
    for field in ("sources", "trace"):
        if not isinstance(result[field], list) or not all(isinstance(item, str) for item in result[field]):
            raise ValueError("Invalid evidence or trace")
    if result["outcome"] == "awaiting_approval":
        proposal = result["proposal"]
        if not isinstance(result["action_id"], str) or not result["action_id"]:
            raise ValueError("Missing action ID")
        if not isinstance(proposal, dict) or not {"claim_id", "amount", "description"}.issubset(proposal):
            raise ValueError("Missing proposal")
        amount = proposal["amount"]
        if (not isinstance(proposal["claim_id"], str) or not proposal["claim_id"]
                or not isinstance(proposal["description"], str) or not proposal["description"]
                or isinstance(amount, bool) or not isinstance(amount, (int, float))
                or not math.isfinite(amount) or amount < 0):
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
        clean["proposal"] = {"claim_id": mask_pii(proposal["claim_id"]), "amount": proposal["amount"], "description": mask_pii(proposal["description"])}
    return clean


def submit_message(state, message, backend):
    """Called only on user submission, never during a plain page rerun."""
    if state["pending_action_id"] or not message.strip():
        return False
    state["error"] = None
    masked = mask_pii(message.strip())
    try:
        result = validate_result(backend.run_workflow(masked, state["thread_id"]))
    except Exception:
        state["error"] = "The workflow could not return a valid response. Please contact the project team."
        return False
    state["history"].append({"message": masked, "result": result})
    state["latest_result"] = result
    state["pending_action_id"] = result["action_id"]
    return True


def decide_pending(state, decision, backend):
    """Pass the exact thread and action ID once per explicit decision."""
    action_id = state["pending_action_id"]
    if not action_id or decision not in {"approve", "reject"}:
        return False
    state["error"] = None
    try:
        result = validate_result(backend.resume_workflow(decision, state["thread_id"], action_id))
        if result["request_id"] != state["latest_result"]["request_id"] or result["outcome"] == "awaiting_approval":
            raise ValueError("Unexpected resume response")
    except Exception:
        state["error"] = "The decision could not be confirmed. No automatic retry was made. Check the workflow before trying again."
        return False
    state["history"][-1]["result"] = result
    state["latest_result"] = result
    state["pending_action_id"] = None
    return True
