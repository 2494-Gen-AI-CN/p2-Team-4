"""EXP-08 checkpointed human decisions and one-use application authorization.

No model/readiness callback can populate these grants. In-memory only: a process
restart loses pending requests. Production durability/authentication is separate.
"""

from copy import deepcopy
from threading import RLock
from typing import TYPE_CHECKING, Literal, cast
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command, interrupt

from src.state import CaseState, new_request_state

if TYPE_CHECKING:
    from src.graph import WorkflowResult
    from src.nodes import WorkflowAdapters


class ApprovalSession:
    """Private runtime capability gate, not part of user/model-controlled state."""

    def __init__(self) -> None:
        self._grants: dict[str, tuple[str, str, str, float]] = {}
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
                state["facts"]["claim_id"],
                state["facts"]["amount"],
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
            state["facts"]["claim_id"],
            state["facts"]["amount"],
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
        from src.graph import ThreadMemory, build_workflow

        self._adapters = adapters
        self._session = ApprovalSession()
        self._checkpointer = InMemorySaver()
        self._graph = build_workflow(
            adapters, approval_session=self._session, checkpointer=self._checkpointer
        )
        self._memory = ThreadMemory()
        self._locks: dict[str, RLock] = {}
        self._registry_lock = RLock()

    def _lock(self, thread_id: str) -> RLock:
        with self._registry_lock:
            return self._locks.setdefault(thread_id, RLock())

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
        self._memory.remember(state)
        # Across completed requests retain masked conversation/claim context,
        # not complete records, proposals, tokens, or historical checkpoints.
        self._checkpointer.delete_thread(state["thread_id"])
        return public

    def run(self, message: str, thread_id: str) -> "WorkflowResult":
        from src.graph import _public_result, run_workflow

        if not isinstance(thread_id, str) or not thread_id.strip():
            return run_workflow(message, thread_id, adapters=self._adapters)
        with self._lock(thread_id):
            if self._graph.get_state(self._config(thread_id)).next:
                return self._failure(
                    "This thread has an unresolved request; resolve its pending approval first."
                )
            if not isinstance(message, str) or not message.strip():
                return run_workflow(message, thread_id, adapters=self._adapters)
            initial = new_request_state(thread_id, message, self._memory.get(thread_id))
            self._graph.invoke(initial, self._config(thread_id))
            pending = self._pending(thread_id)
            if pending is not None:
                public = _public_result(pending)
                # The returned interrupt proves this node actually ran. Its
                # normal update commits only after resume, so project it here.
                public["trace"].append("await_approval")
                return public
            final = cast(
                CaseState, self._graph.get_state(self._config(thread_id)).values
            )
            return self._finish(final)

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
            pending = self._pending(thread_id)
            if pending is None or pending["action_id"] != action_id:
                return self._failure(
                    "The approval is stale, repeated, or does not match this thread/action."
                )
            if decision == "approve":
                self._session._allow(pending)
            try:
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
            finally:
                self._session.revoke(thread_id)
            final = cast(
                CaseState, self._graph.get_state(self._config(thread_id)).values
            )
            return self._finish(final)
