"""EXP-08 checkpointed human decisions and one-use application authorization.

No model/readiness callback can populate these grants. In-memory only: a process
restart loses pending requests. Production durability/authentication is separate.
"""

from copy import deepcopy
from threading import RLock
from typing import TYPE_CHECKING, Literal, TypedDict, cast
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command, interrupt

from src.state import CaseState, ClaimFacts, new_request_state

if TYPE_CHECKING:
    from src.graph import WorkflowResult
    from src.nodes import WorkflowAdapters


class ApprovalReceipt(TypedDict):
    thread_id: str
    request_id: str
    action_id: str
    result: "WorkflowResult"


class ApprovalSession:
    """Private runtime capability gate, not part of user/model-controlled state."""

    def __init__(self) -> None:
        self._grants: dict[str, tuple[str, str, ClaimFacts]] = {}
        self._grant_lock = RLock()

    @staticmethod
    def prepare(state: CaseState) -> CaseState:
        state["action_id"] = str(uuid4())
        state["proposal"] = {
            "claim_id": state["facts"]["claim_id"],
            "amount": state["facts"]["amount"],
            "description": "Simulated reimbursement only; no payment will be made.",
        }
        state["approval"] = None
        state["outcome"] = "awaiting_approval"
        state["draft"] = "Human approval is required. No submission has been made."
        return state

    def _allow(self, state: CaseState) -> None:
        with self._grant_lock:
            self._grants[state["thread_id"]] = (
                state["request_id"],
                str(state["action_id"]),
                deepcopy(state["facts"]),
            )

    def revoke(self, thread_id: str) -> None:
        with self._grant_lock:
            self._grants.pop(thread_id, None)

    def consume(self, state: CaseState) -> bool:
        proposal = state["proposal"]
        if (
            state["approval"] != "approve"
            or state["supported"] is not True
            or state["outcome"] is not None
            or state["route"] != "reimbursement_request"
            or proposal is None
            or proposal["claim_id"] != state["facts"].get("claim_id")
            or proposal["amount"] != state["facts"].get("amount")
        ):
            return False
        expected = (
            state["request_id"],
            str(state["action_id"]),
            state["facts"],
        )
        with self._grant_lock:
            if self._grants.get(state["thread_id"]) != expected:
                return False
            self.revoke(state["thread_id"])
            return True

    @staticmethod
    def wait(state: CaseState) -> Command[Literal["action", "audit"]]:
        # This node is re-executed on resume. ID/proposal/pending audit were
        # committed by earlier nodes, so no token generation or side effect here.
        decision = interrupt(
            {"action_id": state["action_id"], "proposal": deepcopy(state["proposal"])}
        )
        result = deepcopy(state)
        result["trace"].append("await_approval")
        if (
            not isinstance(decision, dict)
            or set(decision) != {"decision", "thread_id", "action_id"}
            or decision["thread_id"] != state["thread_id"]
            or decision["action_id"] != state["action_id"]
            or decision["decision"] not in ("approve", "reject")
        ):
            from src.nodes import escalate

            return Command(
                update=escalate(result, "The approval response is invalid."),
                goto="audit",
            )
        if decision["decision"] == "reject":
            result.update(
                {
                    "approval": "reject",
                    "outcome": "rejected",
                    "draft": "The simulated reimbursement was rejected. No submission was made.",
                }
            )
            return Command(update=result, goto="audit")
        result.update({"approval": "approve", "outcome": None})
        return Command(update=result, goto="action")


class WorkflowRuntime:
    """Application-owned session: fixed adapters, checkpointing, and per-thread locks.

    Share one instance across a UI's run/resume calls. No global cross-user
    registry is created. Use opaque, application-authorized thread IDs.
    """

    def __init__(self, adapters: "WorkflowAdapters") -> None:
        from src.graph import build_workflow

        self._adapters = adapters
        self._session = ApprovalSession()
        self._checkpointer = InMemorySaver()
        self._graph = build_workflow(
            adapters, approval_session=self._session, checkpointer=self._checkpointer
        )
        self._locks: dict[str, RLock] = {}
        self._registry_lock = RLock()
        # Fallback audit identity only; these snapshots never authorize resume.
        self._pending_cache: dict[str, CaseState] = {}
        self._blocked: set[str] = set()
        # Session-local public results only, separate from checkpoint memory.
        # Never use a receipt to authorize a replay or infer an uncertain write.
        self._receipts: dict[tuple[str, str, str], WorkflowResult] = {}

    def _lock(self, thread_id: str) -> RLock:
        with self._registry_lock:
            return self._locks.setdefault(thread_id, RLock())

    def _is_blocked(self, thread_id: str) -> bool:
        with self._registry_lock:
            return thread_id in self._blocked

    def _block(self, thread_id: str) -> None:
        with self._registry_lock:
            self._blocked.add(thread_id)

    def _get_pending_cache(self, thread_id: str) -> CaseState | None:
        with self._registry_lock:
            cached = self._pending_cache.get(thread_id)
            return deepcopy(cached) if cached is not None else None

    def _set_pending_cache(self, thread_id: str, state: CaseState) -> None:
        with self._registry_lock:
            self._pending_cache[thread_id] = deepcopy(state)

    def _pop_pending_cache(self, thread_id: str) -> None:
        with self._registry_lock:
            self._pending_cache.pop(thread_id, None)

    def get_approval_status(
        self, thread_id: str, request_id: str, action_id: str
    ) -> ApprovalReceipt | None:
        """Read a confirmed result without invoking the graph, writer or audit."""
        if not all(
            isinstance(value, str) and value.strip()
            for value in (thread_id, request_id, action_id)
        ):
            return None
        with self._lock(thread_id):
            with self._registry_lock:
                result = self._receipts.get((thread_id, request_id, action_id))
                if result is None:
                    return None
                return ApprovalReceipt(
                    thread_id=thread_id,
                    request_id=request_id,
                    action_id=action_id,
                    result=deepcopy(result),
                )

    @staticmethod
    def _config(thread_id: str) -> RunnableConfig:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": 32}

    @staticmethod
    def _failure(message: str) -> "WorkflowResult":
        from src.graph import _public_result

        state = new_request_state("invalid-resume", "")
        state.update({"outcome": "escalated", "draft": message})
        return _public_result(state)

    def _pending(self, thread_id: str) -> CaseState | None:
        snapshot = self._graph.get_state(self._config(thread_id))
        if snapshot.next != ("await_approval",) or not any(
            t.interrupts for t in snapshot.tasks
        ):
            return None
        state = cast(CaseState, snapshot.values)
        if (
            state.get("outcome") != "awaiting_approval"
            or not state.get("action_id")
            or not state.get("proposal")
        ):
            return None
        return deepcopy(state)

    def _finish(self, state: CaseState) -> "WorkflowResult":
        from src.graph import _public_result

        public = _public_result(state)
        self._retain_context(state)
        self._pop_pending_cache(state["thread_id"])
        return public

    def _retain_context(self, state: CaseState) -> None:
        """Replace execution history with one idle, non-authorizing checkpoint.

        update_state persists context without executing a node. Marking the update
        as the terminal audit node schedules END, not a new action or audit call.
        Every real request still enters through new_request_state and intake.
        """
        context = new_request_state(state["thread_id"], "", state)
        context["messages"] = context["messages"][:-1]
        context["request_id"] = ""  # idle context is not an audited request
        self._checkpointer.delete_thread(state["thread_id"])
        self._graph.update_state(
            self._config(state["thread_id"]), context, as_node="audit"
        )

    def _checkpoint_failure(
        self, state: CaseState, *, uncertain_submission: bool = False
    ) -> "WorkflowResult":
        """Revoke authorization and audit a fixed error outside failed persistence.

        Failed cleanup or an uncertain approved write quarantines this thread for
        application reconciliation. No automatic resume/retry is attempted.
        """
        from src.graph import _public_result
        from src.nodes import WorkflowNodes, escalate

        thread_id = state["thread_id"]
        self._session.revoke(thread_id)
        warning = (
            " A simulated submission may already exist; manual reconciliation is required. Do not retry automatically."
            if uncertain_submission
            else ""
        )
        failed = escalate(
            deepcopy(state),
            "Workflow checkpoint processing failed; manual review is required."
            + warning,
        )
        failed = WorkflowNodes(self._adapters).audit(failed)
        if uncertain_submission:
            self._block(thread_id)
            if warning.strip() not in failed["draft"]:
                failed["draft"] += warning
                failed["messages"][-1]["content"] = failed["draft"]
        try:
            self._retain_context(failed)
        except Exception:
            self._block(thread_id)
        self._pop_pending_cache(thread_id)
        return _public_result(failed)

    def run(self, message: str, thread_id: str) -> "WorkflowResult":
        from src.graph import _public_result, run_workflow

        if not isinstance(thread_id, str) or not thread_id.strip():
            return run_workflow(message, thread_id, adapters=self._adapters)
        with self._lock(thread_id):
            if self._is_blocked(thread_id):
                return self._failure(
                    "This thread requires application reconciliation before further requests."
                )
            safe_message = message if isinstance(message, str) else ""
            state = new_request_state(thread_id, safe_message)
            try:
                snapshot = self._graph.get_state(self._config(thread_id))
                if snapshot.next:
                    return self._failure(
                        "This thread has an unresolved request; resolve its pending approval first."
                    )
                if not isinstance(message, str) or not message.strip():
                    return run_workflow(message, thread_id, adapters=self._adapters)
                state = new_request_state(
                    thread_id,
                    message,
                    cast(CaseState, snapshot.values) if snapshot.values else None,
                )
                self._graph.invoke(state, self._config(thread_id))
                pending = self._pending(thread_id)
                if pending is not None:
                    self._set_pending_cache(thread_id, pending)
                    public = _public_result(pending)
                    # The interrupt proves execution; the update commits on resume.
                    public["trace"].append("await_approval")
                    return public
                state = cast(
                    CaseState, self._graph.get_state(self._config(thread_id)).values
                )
                return self._finish(state)
            except Exception:
                cached = self._get_pending_cache(thread_id)
                return self._checkpoint_failure(cached if cached is not None else state)

    def resume(self, decision: str, thread_id: str, action_id: str) -> "WorkflowResult":
        if (
            type(decision) is not str
            or decision not in ("approve", "reject")
            or not isinstance(thread_id, str)
            or not thread_id.strip()
            or not isinstance(action_id, str)
            or not action_id
        ):
            return self._failure(
                "Invalid approval decision, thread, or action ID; no submission was requested."
            )
        with self._lock(thread_id):
            if self._is_blocked(thread_id):
                return self._failure(
                    "This thread requires application reconciliation before further requests."
                )
            try:
                pending = self._pending(thread_id)
            except Exception:
                fallback = self._get_pending_cache(thread_id)
                return self._checkpoint_failure(
                    fallback
                    if fallback is not None
                    else new_request_state(thread_id, "")
                )
            if pending is None or pending["action_id"] != action_id:
                return self._failure(
                    "The approval is stale, repeated, or does not match this thread/action."
                )
            state = pending
            receipt_key = (thread_id, pending["request_id"], action_id)
            try:
                if decision == "approve":
                    self._session._allow(pending)
                self._graph.invoke(
                    Command(
                        resume={
                            "decision": decision,
                            "thread_id": thread_id,
                            "action_id": action_id,
                        }
                    ),
                    self._config(thread_id),
                )
                state = cast(
                    CaseState, self._graph.get_state(self._config(thread_id)).values
                )
                public = self._finish(state)
                # Failed/uncertain acknowledgments and checkpoint/audit errors
                # cannot establish an authoritative completion receipt.
                if public["outcome"] in ("completed", "rejected"):
                    with self._registry_lock:
                        self._receipts[receipt_key] = deepcopy(public)
                return public
            except Exception:
                return self._checkpoint_failure(
                    state, uncertain_submission=decision == "approve"
                )
            finally:
                self._session.revoke(thread_id)
