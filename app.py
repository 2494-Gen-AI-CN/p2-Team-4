import os
import streamlit as st
from src.ui_adapter import (
    MockWorkflow,
    RealWorkflow,
    check_approval_status,
    decide_pending,
    new_session,
    submit_message,
)

st.set_page_config(page_title="ExpenseGuard AI", page_icon="🧾", layout="centered")


def show_result(result):
    st.write(result["answer"])
    route = result["route"] if result["route"] is not None else "Unclassified"
    st.caption("Route: " + route)
    labels = {
        "answered": "Answered",
        "completed": "Completed",
        "rejected": "Rejected",
        "escalated": "Escalated",
        "awaiting_approval": "Awaiting approval",
    }
    outcome = result["outcome"]
    if outcome in {"answered", "completed"}:
        st.success(labels[outcome])
    elif outcome == "rejected":
        st.error(labels[outcome])
    else:
        st.warning(labels[outcome])
    st.markdown("**Sources**")
    st.write(
        ", ".join(result["sources"])
        if result["sources"]
        else "No policy sources returned."
    )
    st.markdown("**Workflow path**")
    st.write(
        " → ".join(result["trace"])
        if result["trace"]
        else "No execution path returned."
    )


st.title("ExpenseGuard AI")
st.caption(
    "Company expense questions, claim lookup and simulated reimbursement requests."
)
mode = os.getenv("EXPENSEGUARD_MODE", "mock").lower()
if mode not in {"mock", "real"}:
    st.error("Invalid workflow mode. Set EXPENSEGUARD_MODE to mock or real.")
    st.stop()
if mode == "mock":
    st.info("MOCK MODE — sample responses only. No AI calls, submissions or payments.")
else:
    st.info("INTEGRATION MODE — simulated reimbursements only. No real payments.")

if "expenseguard_ui" not in st.session_state:
    st.session_state.expenseguard_ui = new_session()
if "expenseguard_backend" not in st.session_state:
    try:
        st.session_state.expenseguard_backend = (
            MockWorkflow() if mode == "mock" else RealWorkflow()
        )
    except Exception:
        if mode == "real":
            st.error(
                "Real workflow unavailable. Check the graph dependencies and adapter configuration."
            )
        else:
            st.error(
                "Cannot load mock responses. Check tests/fixtures/mock_graph_results.json."
            )
        st.stop()

state = st.session_state.expenseguard_ui
backend = st.session_state.expenseguard_backend
pending = state["pending_action_id"] is not None

with st.sidebar:
    st.header("Conversation")
    st.caption("Each new conversation has its own thread ID.")
    if st.button("New conversation", disabled=pending):
        st.session_state.expenseguard_ui = new_session()
        if mode == "mock":
            st.session_state.expenseguard_backend = MockWorkflow()
        st.rerun()
    if mode == "mock":
        st.markdown("**Try these sample requests**")
        st.code("What is the meal expense limit?", language=None)
        st.code("Show EXP001", language=None)
        st.code("Submit EXP001", language=None)
        st.code("Submit EXP002", language=None)
        st.code("Simulate tool failure", language=None)

if not state["history"]:
    st.write("Ask a question about an expense or enter a claim ID.")

for turn in state["history"]:
    with st.chat_message("user"):
        st.write(turn["message"])
    with st.chat_message("assistant"):
        show_result(turn["result"])

if pending:
    proposal = state["latest_result"]["proposal"]
    uncertain = state.get("uncertain_decision")
    st.subheader("Decision unconfirmed" if uncertain else "Human approval required")
    st.write(proposal["description"])
    st.write("Claim:", proposal["claim_id"])
    st.write(f"Amount: CAD ${proposal['amount']:,.2f}")
    st.caption("This is a simulated action. No real payment will occur.")
    if uncertain:
        st.caption("Checking status will not send your decision again.")
        if st.button("Check approval status") and check_approval_status(state, backend):
            st.rerun()
    else:
        left, right = st.columns(2)
        if left.button(
            "Approve", key="approve_" + state["pending_action_id"], type="primary"
        ):
            decide_pending(state, "approve", backend)
            st.rerun()
        if right.button("Reject", key="reject_" + state["pending_action_id"]):
            decide_pending(state, "reject", backend)
            st.rerun()
    st.caption("Resolve this request before sending another message.")

if state["error"]:
    st.error(state["error"])

message = st.chat_input("Ask ExpenseGuard AI...", disabled=pending)
if message:
    submit_message(state, message, backend)
    st.rerun()
