"""Serializable state contract for EXP-06 graph, EXP-07 review, EXP-08 memory.

Persist only masked messages and a validated claim ID between requests. A claim
ID is conversational context, never authorization. Every action field resets.
"""

import re
from typing import Literal, TypedDict
from uuid import uuid4

from src.privacy import mask_pii

Route = Literal[
    "policy_question", "claim_lookup", "reimbursement_request", "out_of_scope"
]
Outcome = Literal["answered", "completed", "rejected", "escalated", "awaiting_approval"]
Approval = Literal["approve", "reject"]
ALLOWED_ROUTES: tuple[Route, ...] = (
    "policy_question",
    "claim_lookup",
    "reimbursement_request",
    "out_of_scope",
)
CLAIM_ID_PATTERN = r"^EXP[0-9]{3}$"


class PolicyDocument(TypedDict):
    id: str
    chunk_id: str
    category: str
    content: str


class ClaimFacts(TypedDict, total=False):
    claim_id: str
    category: str
    amount: float
    receipt_present: bool
    days_since_expense: int


class Proposal(TypedDict):
    claim_id: str
    amount: float
    description: str


class Message(TypedDict):
    role: Literal["user", "assistant"]
    content: str


class InvalidHistoryError(ValueError):
    """A checkpoint/model message has an invalid shape; contains no input text."""


def masked_history(messages: object) -> list[Message]:
    """Validate roles and content before copying history into any model input."""
    if not isinstance(messages, list):
        raise InvalidHistoryError("Invalid conversation history")
    result: list[Message] = []
    for item in messages:
        if not isinstance(item, dict):
            raise InvalidHistoryError("Invalid conversation history")
        role, content = item.get("role"), item.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str):
            raise InvalidHistoryError("Invalid conversation history")
        result.append({"role": role, "content": mask_pii(content)})
    return result


class CaseState(TypedDict):
    thread_id: str
    request_id: str
    masked_message: str
    route: Route | None
    claim_id: str | None
    documents: list[PolicyDocument]
    facts: ClaimFacts
    draft: str
    sources: list[str]
    supported: bool
    review_feedback: str
    attempts: int
    approval: Approval | None
    action_id: str | None
    proposal: Proposal | None
    outcome: Outcome | None
    trace: list[str]
    messages: list[Message]


def valid_claim_id(value: object) -> bool:
    """Require an exact uppercase EXP identifier, with three ASCII digits."""
    return isinstance(value, str) and re.fullmatch(CLAIM_ID_PATTERN, value) is not None


def new_request_state(
    thread_id: str, message: str, previous_state: CaseState | None = None
) -> CaseState:
    """Create fresh request state, copying only same-thread masked context.

    EXP-06 must check pending approval before calling this initializer; EXP-08
    owns that gate. A route of None is unrouted and must never dispatch a node.
    """
    if not isinstance(thread_id, str) or not thread_id.strip():
        raise ValueError("A nonempty thread identifier is required")
    history: list[Message] = []
    claim_id = None
    if previous_state is not None:
        if (
            not isinstance(previous_state, dict)
            or not isinstance(previous_state.get("thread_id"), str)
            or not previous_state["thread_id"].strip()
        ):
            raise InvalidHistoryError("Invalid conversation history")
        if previous_state["thread_id"] == thread_id:
            history = masked_history(previous_state.get("messages"))
            old_id = previous_state.get("claim_id")
            if valid_claim_id(old_id):
                claim_id = old_id
    masked = mask_pii(message)
    history.append({"role": "user", "content": masked})
    return CaseState(
        thread_id=thread_id,
        request_id=str(uuid4()),
        masked_message=masked,
        route=None,
        claim_id=claim_id,
        documents=[],
        facts={},
        draft="",
        sources=[],
        supported=False,
        review_feedback="",
        attempts=0,
        approval=None,
        action_id=None,
        proposal=None,
        outcome=None,
        trace=[],
        messages=history,
    )
