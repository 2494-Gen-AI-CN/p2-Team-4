"""EXP-06 real LangGraph orchestration. No live adapters are silently enabled."""

from copy import deepcopy
from dataclasses import dataclass, field
from importlib import import_module
from typing import Any, Literal, TypedDict, cast
from uuid import uuid4

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.checkpoint.memory import InMemorySaver

from src.approval import ApprovalSession, WorkflowRuntime
from src.nodes import WorkflowAdapters as WorkflowAdapters, WorkflowNodes
from src.state import (
    ALLOWED_ROUTES,
    CaseState,
    Outcome,
    Proposal,
    Route,
    new_request_state,
)


class WorkflowResult(TypedDict):
    request_id: str
    route: Route | None
    outcome: Outcome
    answer: str
    sources: list[str]
    trace: list[str]
    action_id: str | None
    proposal: Proposal | None


def build_adapters(**options: Any) -> WorkflowAdapters:
    """Lazy handoff to EXP-29's configured team factory; no silent mock fallback."""
    module = import_module("src.runtime")
    factory = getattr(module, "build_adapters", None)
    if not callable(factory):
        raise RuntimeError("The runtime adapter factory is unavailable.")
    adapters: object = factory(**options)
    if not isinstance(adapters, WorkflowAdapters):
        raise TypeError("The runtime adapter factory returned invalid configuration.")
    return adapters


@dataclass
class ThreadMemory:
    """Optional caller-owned masked conversation context, not approval storage.

    Sequential local-demo use only. No global memory, action persistence,
    resumability, or cross-process/concurrent guarantees are provided.
    """

    _states: dict[str, CaseState] = field(default_factory=dict, init=False, repr=False)

    def get(self, thread_id: str) -> CaseState | None:
        return deepcopy(self._states.get(thread_id))

    def remember(self, state: CaseState) -> None:
        existing = self._states.get(state["thread_id"])
        if existing is not None and existing["outcome"] == "awaiting_approval":
            raise ValueError(
                "Pending approval cannot be replaced by conversation memory"
            )
        context = new_request_state(state["thread_id"], "", state)
        context["messages"] = context["messages"][:-1]
        if state["outcome"] == "awaiting_approval":
            # Retain only a blocking marker, never tokens/proposals/approval.
            # Clearing a real pending action belongs to EXP-08 checkpoints.
            context["outcome"] = "awaiting_approval"
        self._states[state["thread_id"]] = context


def _after_intake(
    state: CaseState,
) -> Literal["audit", "retrieval", "lookup", "refusal"]:
    if state["outcome"] is not None or state["route"] not in ALLOWED_ROUTES:
        return "audit"
    if state["route"] == "out_of_scope":
        return "refusal"
    return "retrieval" if state["route"] == "policy_question" else "lookup"


def _after_lookup(state: CaseState) -> Literal["audit", "retrieval"]:
    return (
        "retrieval"
        if state["outcome"] is None and state["route"] == "reimbursement_request"
        else "audit"
    )


def _after_evidence(state: CaseState) -> Literal["audit", "draft"]:
    return "draft" if state["outcome"] is None else "audit"


def _after_draft(state: CaseState) -> Literal["audit", "review"]:
    return "review" if state["outcome"] is None else "audit"


def build_workflow(
    adapters: WorkflowAdapters | None = None,
    *,
    invalid_input: bool = False,
    approval_session: ApprovalSession | None = None,
    checkpointer: InMemorySaver | None = None,
) -> CompiledStateGraph[CaseState, None, CaseState, CaseState]:
    """Compile actual nodes and explicit conditional destinations.

    Session mode installs genuine checkpointed human approval. Without a
    session the legacy workflow fails closed before any submission.
    """
    if (approval_session is None) != (checkpointer is None):
        raise ValueError(
            "Approval requires both an application session and checkpointer"
        )
    nodes = WorkflowNodes(
        adapters or WorkflowAdapters(),
        invalid_input=invalid_input,
        approval_session=approval_session,
    )
    builder: StateGraph[CaseState, None, CaseState, CaseState] = StateGraph(
        CaseState, input_schema=CaseState, output_schema=CaseState
    )
    for name in (
        "intake",
        "refusal",
        "lookup",
        "retrieval",
        "draft",
        "approval",
        "action",
        "audit",
    ):
        builder.add_node(name, getattr(nodes, name))
    # Command transitions choose exactly one destination from a validated
    # reviewer decision. Do not also install static/conditional review edges.
    builder.add_node(
        "review", nodes.review, destinations=("audit", "draft", "approval")
    )
    builder.add_edge(START, "intake")
    builder.add_conditional_edges(
        "intake", _after_intake, ["audit", "retrieval", "lookup", "refusal"]
    )
    builder.add_conditional_edges("lookup", _after_lookup, ["audit", "retrieval"])
    builder.add_conditional_edges("retrieval", _after_evidence, ["audit", "draft"])
    builder.add_conditional_edges("draft", _after_draft, ["audit", "review"])
    builder.add_edge("refusal", "audit")
    if approval_session is None:
        builder.add_edge("approval", "audit")
    else:
        builder.add_node("audit_pending", nodes.audit_pending)
        builder.add_node(
            "await_approval", approval_session.wait, destinations=("action", "audit")
        )
        builder.add_conditional_edges(
            "approval",
            lambda state: "audit_pending"
            if state["outcome"] == "awaiting_approval"
            else "audit",
            ["audit_pending", "audit"],
        )
        builder.add_conditional_edges(
            "audit_pending",
            lambda state: "await_approval"
            if state["outcome"] == "awaiting_approval"
            else END,
            ["await_approval", END],
        )
    builder.add_edge("action", "audit")
    builder.add_edge("audit", END)
    return builder.compile(name="expenseguard", checkpointer=checkpointer)


def run_workflow(
    message: str,
    thread_id: str,
    *,
    adapters: WorkflowAdapters | None = None,
    memory: ThreadMemory | None = None,
    previous_state: CaseState | None = None,
    runtime: WorkflowRuntime | None = None,
) -> WorkflowResult:
    """Execute one request with optional caller-owned sequential thread context.

    Missing adapters fail safely when required; no implicit AWS calls are made.
    Invalid caller input still produces a full result and attempts sanitized audit.
    previous_state supports checkpoint handoff, but all action fields reset.
    """
    if runtime is not None:
        if adapters is not None or memory is not None or previous_state is not None:
            raise ValueError(
                "The runtime owns adapters and context; do not supply both"
            )
        return runtime.run(message, thread_id)
    invalid = (
        not isinstance(message, str)
        or not message.strip()
        or not isinstance(thread_id, str)
        or not thread_id.strip()
    )
    valid_thread = (
        thread_id
        if isinstance(thread_id, str) and thread_id.strip()
        else f"invalid-{uuid4()}"
    )
    safe_message = message if isinstance(message, str) else ""
    if previous_state is not None and memory is not None:
        invalid = True  # ambiguous sources of context are not silently combined
    previous = memory.get(valid_thread) if memory is not None else previous_state
    if previous is not None and not isinstance(previous, dict):
        previous = None
        invalid = True
    if (
        previous is not None
        and previous.get("thread_id") == valid_thread
        and previous.get("outcome") == "awaiting_approval"
    ):
        invalid = True  # EXP-08 must resolve pending actions before a fresh request
    try:
        initial = new_request_state(valid_thread, safe_message, previous)
    except (ValueError, TypeError, KeyError):
        initial = new_request_state(valid_thread, safe_message)
        invalid = True
    final = cast(
        CaseState,
        build_workflow(adapters, invalid_input=invalid).invoke(
            initial, {"recursion_limit": 24}
        ),
    )
    if memory is not None and not invalid:
        memory.remember(final)
    return _public_result(final)


def _public_result(final: CaseState) -> WorkflowResult:
    outcome = final["outcome"]
    if outcome is None:
        raise RuntimeError("Workflow ended without a terminal outcome")
    return WorkflowResult(
        request_id=final["request_id"],
        route=final["route"],
        outcome=outcome,
        answer=final["draft"],
        sources=final["sources"],
        trace=final["trace"],
        action_id=final["action_id"],
        proposal=deepcopy(final["proposal"]),
    )


def resume_workflow(
    decision: str,
    thread_id: str,
    action_id: str,
    *,
    runtime: WorkflowRuntime | None = None,
) -> WorkflowResult:
    """Resume only an application-owned runtime; missing runtime fails closed."""
    if runtime is None:
        return WorkflowRuntime._failure(
            "A checkpointed workflow runtime is required to resume approval."
        )
    return runtime.resume(decision, thread_id, action_id)
