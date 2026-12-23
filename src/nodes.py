"""EXP-06 nodes and validated adapter boundaries; no teammate implementations.

Without an EXP-08 application session the action boundary fails closed.
Only its one-use human authorization allows the simulated writer call.
"""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
import re
from typing import Annotated, Literal, Protocol, TypeVar, cast

from langgraph.types import Command
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from src.classifier import ClassifierProtocol, classify_request
from src.privacy import mask_pii
from src.state import CaseState, ClaimFacts, PolicyDocument, valid_claim_id
from src.approval import ApprovalSession
from src.validation import POLICY_CATEGORIES, valid_claim_number

OUT_OF_SCOPE = "I can only help with expense policies, claim lookups, and simulated reimbursements."
UNSUPPORTED = "I do not know"
APPROVAL_UNAVAILABLE = (
    "Human approval is unavailable in this implementation; no submission was made."
)
_REQUIRED: dict[str, tuple[str, ...]] = {
    "meal": ("POL-001", "POL-003", "POL-004", "POL-006", "POL-007"),
    "hotel": ("POL-002", "POL-003", "POL-004", "POL-006", "POL-007"),
    "transport": ("POL-003", "POL-004", "POL-006"),
    "alcohol": ("POL-005",),
}
_INLINE_POLICY_ID = re.compile(r"\bPOL-[A-Za-z0-9_-]+", re.I)
ReviewTarget = Literal["audit", "draft", "approval"]


class Retriever(Protocol):
    def __call__(
        self, query: str, k: int = 3, category: str | None = None
    ) -> object: ...


class AnswerGenerator(Protocol):
    def __call__(
        self,
        request: str,
        documents: list[PolicyDocument],
        facts: ClaimFacts,
        feedback: str,
    ) -> object: ...


class Submitter(Protocol):
    def __call__(
        self,
        claim_id: str,
        action_id: str,
        approved: bool = False,
        *,
        approved_claim: ClaimFacts,
    ) -> object: ...


@dataclass(frozen=True)
class WorkflowAdapters:
    """Injected team interfaces. Missing dependencies escalate when needed.

    approval is a readiness hook only: no return value can authorize EXP-06.
    submit_claim is called only with the EXP-08 one-use application grant.
    Adapters are trusted application code; returned values remain untrusted.
    """

    classifier: ClassifierProtocol | None = None
    retrieve_documents: Retriever | None = None
    get_policy_documents: Callable[[list[str]], object] | None = None
    generate_answer: AnswerGenerator | None = None
    lookup_claim: Callable[[str], object] | None = None
    submit_claim: Submitter | None = None
    write_log: Callable[[CaseState], object] | None = None
    reviewer: Callable[[CaseState], object] | None = None
    approval: Callable[[CaseState], object] | None = None


class _StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, revalidate_instances="always"
    )


class _Document(_StrictModel):
    id: Annotated[str, Field(pattern=r"^POL-[0-9]{3}$")]
    chunk_id: Annotated[str, Field(min_length=1)]
    category: Literal["meal", "hotel", "transport", "general", "approval", "prohibited"]
    content: Annotated[str, Field(min_length=1)]


class _Claim(_StrictModel):
    claim_id: Annotated[str, Field(pattern=r"^EXP[0-9]{3}$")]
    category: Literal["meal", "hotel", "transport", "alcohol"]
    amount: (
        Annotated[int, Field(ge=0)] | Annotated[float, Field(ge=0, allow_inf_nan=False)]
    )
    receipt_present: bool
    days_since_expense: Annotated[int, Field(ge=0)]

    @field_validator("amount", "days_since_expense", mode="before")
    @classmethod
    def representable_number(cls, value: object) -> object:
        if not valid_claim_number(value):
            raise ValueError("Claim number is invalid or cannot be checkpointed")
        return value


class _Answer(_StrictModel):
    answer: Annotated[str, Field(min_length=1)]
    sources: list[str]
    supported: bool


class _Review(_StrictModel):
    decision: Literal["pass", "retry", "escalate", "reject"]
    feedback: str


class _Submission(_StrictModel):
    status: Literal["completed", "rejected", "escalated"]
    action_id: str
    message: str


class BoundaryError(ValueError):
    """Expected adapter or validation failure, with a fixed public explanation."""


T = TypeVar("T", bound=BaseModel)


def _validated(schema: type[T], raw: object, message: str) -> T:
    try:
        return schema.model_validate(raw)
    except ValidationError:
        raise BoundaryError(message) from None


def _call(
    adapter: Callable[..., object] | None, message: str, *args: object, **kwargs: object
) -> object:
    if adapter is None:
        raise BoundaryError(message)
    # Copies prevent an adapter from mutating routing, approval, or evidence in
    # the caller's state. Catch arbitrary provider errors only at this boundary.
    copied_args, copied_kwargs = deepcopy(args), deepcopy(kwargs)
    try:
        return adapter(*copied_args, **copied_kwargs)
    except Exception:
        raise BoundaryError(message) from None


def _masked(value: object) -> object:
    if isinstance(value, str):
        return mask_pii(value)
    if isinstance(value, list):
        return [_masked(item) for item in value]
    if isinstance(value, dict):
        return {key: _masked(item) for key, item in value.items()}
    return value


def sanitized_state(state: CaseState) -> CaseState:
    """Fresh, recursively masked snapshot for reviewer/audit/readiness hooks."""
    return cast(CaseState, _masked(state))


def _documents(raw: object) -> list[PolicyDocument]:
    if not isinstance(raw, list):
        raise BoundaryError("Policy retrieval returned invalid evidence.")
    documents: list[PolicyDocument] = []
    chunks: dict[str, PolicyDocument] = {}
    categories: dict[str, str] = {}
    for item in raw:
        doc = _validated(_Document, item, "Policy retrieval returned invalid evidence.")
        if not doc.content.strip() or not doc.chunk_id.strip():
            raise BoundaryError("Policy retrieval returned blank evidence.")
        expected_category = POLICY_CATEGORIES.get(doc.id)
        if expected_category is not None and doc.category != expected_category:
            raise BoundaryError("Policy retrieval returned invalid policy metadata.")
        document = PolicyDocument(
            id=doc.id,
            chunk_id=mask_pii(doc.chunk_id),
            category=doc.category,
            content=mask_pii(doc.content),
        )
        prior_chunk = chunks.get(document["chunk_id"])
        if prior_chunk is not None and prior_chunk != document:
            raise BoundaryError(
                "Policy retrieval returned conflicting chunk identities."
            )
        if doc.id in categories and categories[doc.id] != doc.category:
            raise BoundaryError(
                "Policy retrieval returned conflicting policy categories."
            )
        categories[doc.id] = doc.category
        if prior_chunk is None:
            chunks[document["chunk_id"]] = document
            documents.append(document)
    return documents


def required_policy_ids(state: CaseState) -> tuple[str, ...]:
    """Include escalation evidence for all capped categories; rules stay in EXP-07."""
    category = state["facts"].get("category", "")
    if category not in _REQUIRED:
        raise BoundaryError(
            "A verified claim category is required for policy retrieval."
        )
    return _REQUIRED[category]


def _category(message: str) -> str | None:
    matches = {
        category
        for category, pattern in (
            ("meal", r"\bmeals?\b"),
            ("hotel", r"\bhotels?\b"),
            ("transport", r"\b(?:transport|taxi|parking|mileage)\b"),
            ("prohibited", r"\balcohol\b"),
        )
        if re.search(pattern, message, re.I)
    }
    return next(iter(matches)) if len(matches) == 1 else None


def escalate(state: CaseState, message: str) -> CaseState:
    state["outcome"] = "escalated"
    state["draft"] = mask_pii(message)
    state["sources"] = []
    state["supported"] = False
    state["approval"] = None
    state["action_id"] = None
    state["proposal"] = None
    return state


def _enter(state: CaseState, name: str) -> CaseState:
    result = deepcopy(state)
    result["trace"].append(name)
    return result


class WorkflowNodes:
    def __init__(
        self,
        adapters: WorkflowAdapters,
        *,
        invalid_input: bool = False,
        approval_session: ApprovalSession | None = None,
    ) -> None:
        self.adapters = adapters
        self.invalid_input = invalid_input
        self.approval_session = approval_session

    def intake(self, state: CaseState) -> CaseState:
        if self.invalid_input:
            return escalate(
                _enter(state, "intake"),
                "A nonempty message and valid thread context are required.",
            )
        if self.adapters.classifier is None:
            return escalate(
                _enter(state, "intake"), "Request classification is unavailable."
            )
        previous = deepcopy(state)
        previous["messages"] = previous["messages"][:-1]
        result = classify_request(
            state["masked_message"],
            state["thread_id"],
            previous,
            self.adapters.classifier,
        )
        # Preserve the Python-generated initial request ID. EXP-05 traces its
        # helper steps; only this actual combined graph node belongs in our trace.
        result["request_id"] = state["request_id"]
        result["trace"] = [*state["trace"], "intake"]
        if result["outcome"] == "escalated":
            return escalate(
                result, "Unable to classify this request safely; please clarify it."
            )
        return result

    def refusal(self, state: CaseState) -> CaseState:
        state = _enter(state, "refusal")
        state.update({"outcome": "rejected", "draft": OUT_OF_SCOPE, "sources": []})
        return state

    def lookup(self, state: CaseState) -> CaseState:
        state = _enter(state, "lookup")
        if not valid_claim_id(state["claim_id"]):
            return escalate(state, "A valid claim ID is required.")
        try:
            raw = _call(
                self.adapters.lookup_claim,
                "Claim lookup is unavailable or failed.",
                state["claim_id"],
            )
            if raw is None:
                return escalate(state, "The requested claim was not found.")
            claim = _validated(_Claim, raw, "Claim lookup returned invalid facts.")
            if claim.claim_id != state["claim_id"]:
                raise BoundaryError("Claim lookup returned a different claim ID.")
            state["facts"] = ClaimFacts(
                claim_id=claim.claim_id,
                category=claim.category,
                amount=claim.amount,
                receipt_present=claim.receipt_present,
                days_since_expense=claim.days_since_expense,
            )
            if state["route"] == "claim_lookup":
                receipt = "present" if claim.receipt_present else "missing"
                state["draft"] = (
                    f"{claim.claim_id}: CAD {claim.amount}; category {claim.category}; "
                    f"receipt {receipt}; {claim.days_since_expense} days since expense."
                )
                state["outcome"] = "completed"
        except BoundaryError as error:
            return escalate(state, str(error))
        return state

    def retrieval(self, state: CaseState) -> CaseState:
        state = _enter(state, "retrieval")
        category = (
            _category(state["masked_message"])
            if state["route"] == "policy_question"
            else None
        )
        try:
            docs = _documents(
                _call(
                    self.adapters.retrieve_documents,
                    "Policy retrieval is unavailable or failed.",
                    state["masked_message"],
                    k=3,
                    category=category,
                )
            )
            if category is not None and any(
                doc["category"] != category for doc in docs
            ):
                raise BoundaryError(
                    "Policy retrieval did not respect the category filter."
                )
            if category is not None:
                # General receipt/deadline/approval policies may answer a
                # category-specific question. Preserve both searches, validating
                # and deduplicating evidence through the same boundary.
                general = _documents(
                    _call(
                        self.adapters.retrieve_documents,
                        "General policy retrieval is unavailable or failed.",
                        state["masked_message"],
                        k=3,
                        category=None,
                    )
                )
                docs = _documents([*docs, *general])
            if state["route"] == "reimbursement_request":
                missing = sorted(
                    set(required_policy_ids(state)) - {doc["id"] for doc in docs}
                )
                if missing:
                    exact = _documents(
                        _call(
                            self.adapters.get_policy_documents,
                            "Mandatory policy lookup is unavailable or failed.",
                            missing,
                        )
                    )
                    if any(doc["id"] not in missing for doc in exact):
                        raise BoundaryError(
                            "Mandatory policy lookup returned unexpected evidence."
                        )
                    docs = _documents([*docs, *exact])
                if not set(required_policy_ids(state)) <= {doc["id"] for doc in docs}:
                    raise BoundaryError(
                        "Mandatory policy evidence is missing; manual review is required."
                    )
            state["documents"] = docs
            if not docs and state["route"] == "policy_question":
                state.update(
                    {
                        "draft": UNSUPPORTED,
                        "sources": [],
                        "supported": False,
                        "outcome": "answered",
                    }
                )
        except BoundaryError as error:
            return escalate(state, str(error))
        return state

    def draft(self, state: CaseState) -> CaseState:
        state = _enter(state, "draft")
        if state["attempts"] >= 2:
            return escalate(state, "The draft attempt limit was reached.")
        state["attempts"] += 1
        try:
            raw = _call(
                self.adapters.generate_answer,
                "Answer generation is unavailable or failed.",
                mask_pii(state["masked_message"]),
                state["documents"],
                state["facts"],
                mask_pii(state["review_feedback"]),
            )
            answer = _validated(
                _Answer, raw, "Answer generation returned invalid structured output."
            )
            if not answer.answer.strip():
                raise BoundaryError("Answer generation returned an empty answer.")
            # The fixed refusal is a protocol sentinel, never a supported
            # recommendation, even if the worker supplies contradictory flags.
            if not answer.supported or answer.answer.strip() == UNSUPPORTED:
                if state["route"] != "policy_question":
                    raise BoundaryError(
                        "The reimbursement recommendation is unsupported."
                    )
                state.update(
                    {
                        "draft": UNSUPPORTED,
                        "sources": [],
                        "supported": False,
                        "outcome": "answered",
                    }
                )
                return state
            if not answer.sources or not set(answer.sources) <= {
                doc["id"] for doc in state["documents"]
            }:
                raise BoundaryError(
                    "The draft contains missing or invalid policy citations."
                )
            if not set(_INLINE_POLICY_ID.findall(answer.answer)) <= set(answer.sources):
                raise BoundaryError(
                    "The draft contains undeclared or invalid inline policy citations."
                )
            state.update(
                {
                    "draft": mask_pii(answer.answer),
                    "sources": list(dict.fromkeys(answer.sources)),
                    "supported": True,
                }
            )
        except BoundaryError as error:
            return escalate(state, str(error))
        return state

    def review(self, state: CaseState) -> Command[ReviewTarget]:
        state = _enter(state, "review")
        if (
            state["outcome"] is not None
            or state["supported"] is not True
            or type(state["attempts"]) is not int
            or state["attempts"] not in (1, 2)
            or state["route"] not in ("policy_question", "reimbursement_request")
        ):
            return Command(
                update=escalate(
                    state, "A supported current draft is required for review."
                ),
                goto="audit",
            )
        try:
            raw = _call(
                self.adapters.reviewer,
                "Draft review is unavailable or failed.",
                sanitized_state(state),
            )
            review = _validated(
                _Review, raw, "The reviewer returned an invalid decision."
            )
            state["review_feedback"] = mask_pii(review.feedback)
            if review.decision == "retry":
                if state["attempts"] >= 2:
                    return Command(
                        update=escalate(
                            state, "The draft failed review after two attempts."
                        ),
                        goto="audit",
                    )
                # Route on this validated decision; never repurpose the worker's
                # evidence support flag as a control-flow signal.
                return Command(update=state, goto="draft")
            elif review.decision == "escalate":
                details = ""
                if state["route"] == "reimbursement_request":
                    details = f"{state['facts']['claim_id']}: CAD {state['facts']['amount']}. "
                return Command(
                    update=escalate(
                        state, details + "The request requires manual review."
                    ),
                    goto="audit",
                )
            elif review.decision == "reject":
                state.update(
                    {
                        "outcome": "rejected",
                        "draft": "The request was rejected during review.",
                        "sources": [],
                        "supported": False,
                    }
                )
            elif state["route"] == "policy_question":
                state["outcome"] = "answered"
            else:  # validated pass for a reimbursement, not human approval
                return Command(update=state, goto="approval")
        except BoundaryError as error:
            return Command(update=escalate(state, str(error)), goto="audit")
        return Command(update=state, goto="audit")

    def approval(self, state: CaseState) -> CaseState:
        state = _enter(state, "approval")
        if (
            state["route"] != "reimbursement_request"
            or not state["supported"]
            or not valid_claim_id(state["facts"].get("claim_id"))
        ):
            return escalate(state, "A reviewed, verified reimbursement is required.")
        if self.approval_session is not None:
            from src.reviewer import check_reimbursement

            violation = check_reimbursement(state)
            if violation is not None:
                if violation["decision"] == "reject":
                    state.update(
                        {"outcome": "rejected", "draft": violation["feedback"]}
                    )
                    return state
                return escalate(state, violation["feedback"])
            return self.approval_session.prepare(state)
        # Proposal is advisory in this node only. It is removed at escalation;
        # no action ID, authorization token, interrupt, or resumable pause exists.
        state["proposal"] = {
            "claim_id": state["facts"]["claim_id"],
            "amount": state["facts"]["amount"],
            "description": f"Simulated reimbursement request for {state['facts']['claim_id']}; human approval required.",
        }
        if self.adapters.approval is not None:
            try:
                _call(
                    self.adapters.approval,
                    "Human approval readiness could not be checked; no submission was made.",
                    sanitized_state(state),
                )
            except BoundaryError as error:
                return escalate(state, str(error))
        # Even an injected approve/awaiting response is not a genuine EXP-08
        # interrupt. No readiness hook can grant approval to this implementation.
        return escalate(state, APPROVAL_UNAVAILABLE)

    def action(self, state: CaseState) -> CaseState:
        state = _enter(state, "action")
        if self.approval_session is None or not self.approval_session.consume(state):
            return escalate(
                state,
                "A matching one-use human authorization is required; no submission was requested.",
            )
        try:
            # Only the authoritative lookup adapter may refresh these facts.
            # The writer also compares the approved snapshot at its persistence
            # boundary; never reconstruct it from this fresh lookup or the UI.
            raw_claim = _call(
                self.adapters.lookup_claim,
                "The approved claim could not be revalidated; no submission was requested.",
                state["facts"]["claim_id"],
            )
            current_claim = _validated(
                _Claim,
                raw_claim,
                "The approved claim is missing or invalid; no submission was requested.",
            )
            if current_claim.model_dump() != state["facts"]:
                raise BoundaryError(
                    "The claim changed after review; start a new request and approval. No submission was requested."
                )
            raw = _call(
                self.adapters.submit_claim,
                "The simulated writer failed; manual reconciliation is required.",
                state["facts"]["claim_id"],
                state["action_id"],
                approved=True,
                approved_claim=deepcopy(state["facts"]),
            )
            result = _validated(
                _Submission,
                raw,
                "The simulated writer returned an invalid acknowledgment; manual reconciliation is required.",
            )
            if result.action_id != state["action_id"]:
                raise BoundaryError(
                    "The writer acknowledgment did not match the approved action."
                )
            if result.status == "completed":
                state.update(
                    {
                        "outcome": "completed",
                        "draft": "Simulated reimbursement submission recorded. No payment was made.",
                    }
                )
            elif result.status == "rejected":
                state.update(
                    {
                        "outcome": "rejected",
                        "draft": "The simulated submission was rejected; no additional submission will be requested.",
                    }
                )
            else:
                return escalate(
                    state, "The simulated submission needs manual reconciliation."
                )
        except BoundaryError as error:
            return escalate(state, str(error))
        return state

    def audit_pending(self, state: CaseState) -> CaseState:
        state = _enter(state, "audit_pending")
        state["messages"].append({"role": "assistant", "content": state["draft"]})
        try:
            result = _call(
                self.adapters.write_log,
                "Pending approval could not be audited; no submission was requested.",
                sanitized_state(state),
            )
            if result is not None:
                raise BoundaryError(
                    "Pending audit acknowledgment was invalid; no submission was requested."
                )
        except BoundaryError as error:
            return escalate(state, str(error))
        return state

    def audit(self, state: CaseState) -> CaseState:
        thread_id = state["thread_id"]
        submitted = (
            state["route"] == "reimbursement_request"
            and state["outcome"] == "completed"
        )
        state = sanitized_state(_enter(state, "audit"))
        if state["outcome"] not in ("answered", "completed", "rejected", "escalated"):
            state = escalate(
                state, "The workflow did not reach a valid terminal state."
            )
        state["messages"].append({"role": "assistant", "content": state["draft"]})
        state["action_id"] = None
        state["proposal"] = None
        try:
            result = _call(
                self.adapters.write_log,
                "Audit logging is unavailable or failed; manual review is required.",
                state,
            )
            if result is not None:
                raise BoundaryError(
                    "Audit logging returned an invalid acknowledgment; manual review is required."
                )
        except BoundaryError as error:
            state = escalate(
                state,
                str(error)
                + (
                    " A simulated submission may already exist; do not retry automatically."
                    if submitted
                    else ""
                ),
            )
            state["messages"][-1] = {"role": "assistant", "content": state["draft"]}
        # Mask only the boundary snapshot's ID. Internal identity must stay
        # exact, or two threads could collapse to the same redaction token.
        state["thread_id"] = thread_id
        return state
