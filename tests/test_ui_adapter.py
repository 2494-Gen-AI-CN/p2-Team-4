import json
import os
import runpy
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

from src.ui_adapter import (
    MockWorkflow,
    RealWorkflow,
    check_approval_status,
    decide_pending,
    mask_pii,
    new_session,
    submit_message,
    validate_result,
)

ROOT = Path(__file__).resolve().parents[1]
PHONE = "416\u00a0-\u00a0555\u00a0-\u00a00100"


class CountingBackend(MockWorkflow):
    def __init__(self):
        super().__init__()
        self.run_calls = 0
        self.resume_calls = []

    def run_workflow(self, message, thread_id):
        self.run_calls += 1
        self.last_input = message
        return super().run_workflow(message, thread_id)

    def resume_workflow(self, decision, thread_id, action_id):
        self.resume_calls.append((decision, thread_id, action_id))
        return super().resume_workflow(decision, thread_id, action_id)


class UITests(unittest.TestCase):
    def setUp(self):
        self.backend = CountingBackend()
        self.state = new_session()

    def send(self, message):
        self.assertTrue(submit_message(self.state, message, self.backend))
        return self.state["latest_result"]

    def test_policy_sources_trace(self):
        result = self.send("Meal expense limit?")
        self.assertEqual(result["outcome"], "answered")
        self.assertIn("POL-001", result["sources"])
        self.assertIn("retrieve", result["trace"])

    def test_lookup(self):
        self.assertIn("CAD 35", self.send("Show EXP001")["answer"])

    def test_approve_once(self):
        result = self.send("Submit EXP001")
        self.assertEqual(result["outcome"], "awaiting_approval")
        action = result["action_id"]
        self.assertTrue(decide_pending(self.state, "approve", self.backend))
        self.assertEqual(
            self.backend.resume_calls, [("approve", self.state["thread_id"], action)]
        )
        self.assertEqual(self.state["latest_result"]["outcome"], "completed")
        self.assertFalse(decide_pending(self.state, "approve", self.backend))
        self.assertEqual(len(self.backend.resume_calls), 1)
        self.assertEqual(len(self.state["history"]), 1)

    def test_reject(self):
        self.send("Submit EXP001")
        self.assertTrue(decide_pending(self.state, "reject", self.backend))
        self.assertEqual(self.state["latest_result"]["outcome"], "rejected")
        self.assertIsNone(self.state["pending_action_id"])

    def test_pending_blocks_submission(self):
        self.send("Submit EXP001")
        self.assertFalse(submit_message(self.state, "Show EXP001", self.backend))
        self.assertEqual(self.backend.run_calls, 1)

    def test_wrong_action_blocked(self):
        self.send("Submit EXP001")
        with self.assertRaises(ValueError):
            self.backend.resume_workflow("approve", self.state["thread_id"], "wrong")

    def test_escalated(self):
        self.assertEqual(self.send("Submit EXP002")["outcome"], "escalated")

    def test_tool_failure(self):
        self.assertEqual(self.send("Simulate tool failure")["outcome"], "escalated")

    def test_out_of_scope(self):
        self.assertEqual(self.send("What is the stock price?")["outcome"], "rejected")

    def test_new_thread_isolated(self):
        self.send("Show EXP001")
        self.assertEqual(self.send("What about its receipt?")["outcome"], "completed")
        other = new_session()
        self.assertNotEqual(other["thread_id"], self.state["thread_id"])
        self.assertEqual(other["history"], [])
        self.assertTrue(submit_message(other, "What about its receipt?", self.backend))
        self.assertIn("I do not know", other["latest_result"]["answer"])

    def test_mask_before_backend_and_history(self):
        self.send("Show EXP001: qa@example.invalid or (416) 555-0100")
        self.assertIn("[EMAIL]", self.backend.last_input)
        self.assertIn("[PHONE]", self.backend.last_input)
        self.assertEqual(self.state["history"][0]["message"], self.backend.last_input)
        self.assertEqual(mask_pii("Show EXP001 for CAD 35."), "Show EXP001 for CAD 35.")

    def test_invalid_response(self):
        with self.assertRaises(ValueError):
            validate_result({"answer": "incomplete"})

    def test_friendly_error_no_traceback(self):
        class Broken:
            def run_workflow(self, message, thread_id):
                raise RuntimeError("private secret details")

        self.assertFalse(submit_message(self.state, "Hello", Broken()))
        self.assertNotIn("private secret", self.state["error"])
        self.assertEqual(self.state["history"], [])

    def test_empty_input(self):
        self.assertFalse(submit_message(self.state, "  ", self.backend))
        self.assertEqual(self.backend.run_calls, 0)

    def test_unclassified_escalation_renders_original_answer(self):
        answer = "Unable to classify this request safely. Please clarify it."
        response = dict(self.backend.fixtures["escalated"], route=None, answer=answer)
        self.backend.run_workflow = Mock(return_value=response)
        self.assertIsNone(self.send("Ambiguous request")["route"])
        st = MagicMock()
        st.session_state.__contains__.return_value = True
        st.session_state.expenseguard_ui = self.state
        st.session_state.expenseguard_backend = self.backend
        st.button.return_value = False
        st.chat_input.return_value = None
        with (
            patch.dict(sys.modules, {"streamlit": st}),
            patch.dict(os.environ, {"EXPENSEGUARD_MODE": "mock"}),
        ):
            runpy.run_path(str(ROOT / "app.py"))
        st.caption.assert_any_call("Route: Unclassified")
        st.write.assert_any_call(answer)
        st.warning.assert_called_once_with("Escalated")

    def test_invalid_routes_and_outcomes(self):
        for route, outcome in (
            (None, "completed"),
            (None, "answered"),
            (None, "rejected"),
            (None, "awaiting_approval"),
            ("unknown", "escalated"),
            ([], "escalated"),
            ("claim_lookup", "unknown"),
        ):
            with (
                self.subTest(route=route, outcome=outcome),
                self.assertRaises(ValueError),
            ):
                validate_result(
                    dict(
                        self.backend.fixtures["completed"], route=route, outcome=outcome
                    )
                )
        self.assertEqual(self.send("Company stock price?")["route"], "out_of_scope")

    def test_unicode_phone_masked_in_history_and_backend(self):
        self.send(f"Show EXP001 {PHONE}")
        self.assertEqual(self.backend.last_input, "Show EXP001 [PHONE]")
        self.assertEqual(self.state["history"][0]["message"], self.backend.last_input)

    def test_mock_unsupported_answer_is_exact(self):
        result = self.send("What is the pet boarding reimbursement rate?")
        self.assertEqual(result["answer"], "I do not know")
        self.assertEqual(result["sources"], [])

    def test_credentials_masked_before_backend_and_history(self):
        self.send(
            'Show EXP001 password=example {"api_key": "example value"} Bearer sample'
        )
        self.assertEqual(
            self.backend.last_input, "Show EXP001 [SECRET] {[SECRET]} [SECRET]"
        )
        self.assertEqual(self.state["history"][0]["message"], self.backend.last_input)
        raw = dict(self.backend.fixtures["completed"], answer="secret=example")
        self.assertEqual(validate_result(raw)["answer"], "[SECRET]")

    def test_masking_failure_never_forwards_raw_input(self):
        with patch("src.ui_adapter.shared_mask", side_effect=RuntimeError(PHONE)):
            self.assertFalse(submit_message(self.state, PHONE, self.backend))
        self.assertEqual(self.backend.run_calls, 0)
        self.assertEqual(self.state["history"], [])
        self.assertNotIn(PHONE, self.state["error"])

    def test_fallback_masking_without_shared_module(self):
        with patch("src.ui_adapter.shared_mask", None):
            for number in (PHONE, "(416) 555-0100", "416.555.0100", "+1 416-555-0100"):
                self.assertEqual(mask_pii(number), "[PHONE]")
            self.send(f"Show EXP001: qa@example.invalid or {PHONE}")
            self.assertEqual(self.backend.last_input, "Show EXP001: [EMAIL] or [PHONE]")
            self.assertEqual(
                self.state["history"][0]["message"], self.backend.last_input
            )
            self.assertEqual(mask_pii("EXP001 for CAD 35.50"), "EXP001 for CAD 35.50")

    def test_shared_masker_and_display_fields(self):
        cases = json.loads(
            (ROOT / "tests/fixtures/privacy_cases.json").read_text(encoding="utf-8")
        )
        for case in cases:
            self.assertEqual(mask_pii(case["input"]), case["expected"])
        with patch("src.ui_adapter.shared_mask", return_value="[PHONE]") as shared:
            self.assertEqual(mask_pii(PHONE), "[PHONE]")
            shared.assert_called_once_with(PHONE)
        raw = dict(self.backend.fixtures["awaiting_approval"])
        raw.update(answer=PHONE, sources=["qa@example.invalid"], trace=[PHONE])
        raw["proposal"] = dict(raw["proposal"], description=PHONE)
        clean = validate_result(raw)
        self.assertEqual(clean["answer"], "[PHONE]")
        self.assertEqual(clean["sources"], ["[EMAIL]"])
        self.assertEqual(clean["trace"], ["[PHONE]"])
        self.assertEqual(clean["proposal"]["description"], "[PHONE]")

    def test_mock_without_graph(self):
        with patch.dict(sys.modules, {"src.graph": None}):
            self.assertEqual(self.send("Submit EXP001")["outcome"], "awaiting_approval")
            self.assertTrue(decide_pending(self.state, "reject", self.backend))

    def test_runtime_factory_is_session_local(self):
        graph = Mock()
        graph.WorkflowRuntime.side_effect = [Mock(), Mock()]
        with patch.dict(sys.modules, {"src.graph": graph}):
            first, second = RealWorkflow(), RealWorkflow()
        self.assertIsNot(first.runtime, second.runtime)
        self.assertEqual(graph.build_adapters.call_count, 2)
        first.run_workflow("Submit EXP001", "T")
        first.resume_workflow("approve", "T", "A")
        first.runtime.run.assert_called_once_with("Submit EXP001", "T")
        first.runtime.resume.assert_called_once_with("approve", "T", "A")
        second.runtime.resume.assert_not_called()


class LostReplyRuntime:
    """Test double that records a decision, then loses the response."""

    def __init__(self, ledger):
        self.ledger = ledger
        self.workflow = MockWorkflow()
        self.resume_calls = 0
        self.receipt = None

    def run(self, message, thread_id):
        return self.workflow.run_workflow(message, thread_id)

    def resume(self, decision, thread_id, action_id):
        self.resume_calls += 1
        result = self.workflow.resume_workflow(decision, thread_id, action_id)
        if decision == "approve":
            with self.ledger.open("a", encoding="utf-8") as file:
                file.write(json.dumps({"action_id": action_id}) + "\n")
        self.receipt = {
            "thread_id": thread_id,
            "request_id": result["request_id"],
            "action_id": action_id,
            "result": result,
        }
        raise TimeoutError("private diagnostic")

    def get_approval_status(self, thread_id, request_id, action_id):
        self.lookup_key = (thread_id, request_id, action_id)
        return self.receipt


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.ledger = Path(directory.name) / "submissions.jsonl"
        self.runtime = LostReplyRuntime(self.ledger)
        self.backend = RealWorkflow(self.runtime)
        self.state = new_session()
        self.assertTrue(submit_message(self.state, "Submit EXP001", self.backend))
        self.pending = self.state["latest_result"]

    def lose_reply(self, decision):
        self.assertFalse(decide_pending(self.state, decision, self.backend))
        self.assertNotIn("private diagnostic", self.state["error"])
        self.assertEqual(self.state["pending_action_id"], self.pending["action_id"])
        self.assertFalse(submit_message(self.state, "Show EXP001", self.backend))
        for retry in ("approve", "reject"):
            self.assertFalse(decide_pending(self.state, retry, self.backend))
        self.assertEqual(self.runtime.resume_calls, 1)

    def test_lost_approval_recovers_once(self):
        self.assertFalse(self.ledger.exists())
        self.lose_reply("approve")
        self.assertTrue(check_approval_status(self.state, self.backend))
        self.assertEqual(
            self.runtime.lookup_key,
            (
                self.state["thread_id"],
                self.pending["request_id"],
                self.pending["action_id"],
            ),
        )
        self.assertIsNone(self.state["pending_action_id"])
        self.assertIsNone(self.state["error"])
        self.assertEqual(len(self.state["history"]), 1)
        self.assertEqual(self.state["history"][0]["result"]["outcome"], "completed")
        self.assertFalse(check_approval_status(self.state, self.backend))
        self.assertTrue(submit_message(self.state, "Show EXP001", self.backend))
        self.assertEqual(self.runtime.resume_calls, 1)
        rows = [json.loads(line) for line in self.ledger.read_text().splitlines()]
        self.assertEqual(rows, [{"action_id": self.pending["action_id"]}])

    def test_lost_rejection_recovers_without_write(self):
        self.lose_reply("reject")
        self.assertTrue(check_approval_status(self.state, self.backend))
        self.assertEqual(self.state["latest_result"]["outcome"], "rejected")
        self.assertIsNone(self.state["pending_action_id"])
        self.assertEqual(self.runtime.resume_calls, 1)
        self.assertFalse(self.ledger.exists())

    def test_mismatched_or_incomplete_receipts_stay_pending(self):
        self.lose_reply("approve")
        receipt = self.runtime.receipt
        for invalid in (
            None,
            {},
            dict(receipt, thread_id="wrong"),
            dict(receipt, request_id="wrong"),
            dict(receipt, action_id="wrong"),
            dict(receipt, result=self.pending),
            dict(receipt, result=dict(receipt["result"], thread_id="wrong")),
            dict(receipt, result=dict(receipt["result"], request_id="wrong")),
            dict(receipt, result=dict(receipt["result"], route="claim_lookup")),
        ):
            with self.subTest(invalid=invalid):
                self.runtime.receipt = invalid
                self.assertFalse(check_approval_status(self.state, self.backend))
                self.assertEqual(
                    self.state["pending_action_id"], self.pending["action_id"]
                )
                self.assertEqual(self.state["latest_result"], self.pending)
        self.assertEqual(self.runtime.resume_calls, 1)

    def test_unavailable_status_stays_pending(self):
        self.lose_reply("reject")
        for lookup in (None, Mock(side_effect=RuntimeError("private diagnostic"))):
            self.runtime.get_approval_status = lookup
            self.assertFalse(check_approval_status(self.state, self.backend))
            self.assertNotIn("private diagnostic", self.state["error"])
            self.assertEqual(self.state["pending_action_id"], self.pending["action_id"])
        self.assertFalse(self.ledger.exists())
        self.assertEqual(self.runtime.resume_calls, 1)

    def test_rejection_cannot_be_reconciled_as_completed(self):
        self.lose_reply("reject")
        self.runtime.receipt["result"]["outcome"] = "completed"
        self.assertFalse(check_approval_status(self.state, self.backend))
        self.assertEqual(self.state["pending_action_id"], self.pending["action_id"])
        self.assertFalse(self.ledger.exists())


@unittest.skipUnless(
    find_spec("src.graph") and find_spec("src.tools"),
    "Offline integration requires the EXP-08 graph and EXP-09 tools",
)
class OfflineGraphTests(unittest.TestCase):
    """Run real checkpoints and the simulated writer with offline providers."""

    def setUp(self):
        self.enterContext(
            patch.dict(
                os.environ,
                {"LANGSMITH_TRACING": "false", "LANGCHAIN_TRACING_V2": "false"},
            )
        )
        self.enterContext(
            patch("socket.socket.connect", side_effect=AssertionError("Offline test"))
        )
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.ledger = Path(directory) / "submissions.jsonl"
        self.claims = Path(directory) / "claims.csv"
        self.claims.write_bytes((ROOT / "data/claims.csv").read_bytes())
        self.writer_calls = []

    def adapters(self):
        from src.graph import WorkflowAdapters
        from src.tools import lookup_claim, submit_claim

        policies = json.loads((ROOT / "data/policies.json").read_text(encoding="utf-8"))
        documents = {p["id"]: dict(p, chunk_id=p["id"] + "-test") for p in policies}
        classifier = Mock()
        classifier.classify.return_value = {
            "route": "reimbursement_request",
            "claim_id": "EXP001",
        }

        def write(claim_id, action_id, approved=False, *, approved_claim):
            self.writer_calls.append((claim_id, action_id, approved))
            return submit_claim(
                claim_id,
                action_id,
                approved,
                approved_claim=approved_claim,
                claims_path=self.claims,
                submissions_path=self.ledger,
            )

        return WorkflowAdapters(
            classifier=classifier,
            retrieve_documents=lambda query, **kwargs: [documents["POL-001"]],
            get_policy_documents=lambda ids: [documents[key] for key in ids],
            generate_answer=lambda *args: {
                "answer": "CAD 35 meal.",
                "sources": ["POL-001"],
                "supported": True,
            },
            reviewer=lambda state: {"decision": "pass", "feedback": ""},
            lookup_claim=lambda key: lookup_claim(key, claims_path=self.claims),
            submit_claim=write,
            write_log=lambda state: None,
        )

    def backend(self):
        from src.graph import WorkflowRuntime

        return RealWorkflow(WorkflowRuntime(self.adapters()))

    def pause(self, backend):
        state = new_session()
        self.assertTrue(submit_message(state, "Submit EXP001", backend))
        self.assertEqual(state["latest_result"]["outcome"], "awaiting_approval")
        self.assertFalse(self.ledger.exists())
        self.assertEqual(self.writer_calls, [])
        return state

    def test_offline_approval_and_session_isolation(self):
        with patch("src.graph.build_adapters", side_effect=self.adapters, create=True):
            first, second = RealWorkflow(), RealWorkflow()
        state = self.pause(first)
        pending = state["latest_result"]
        other = second.resume_workflow(
            "approve", state["thread_id"], pending["action_id"]
        )
        self.assertEqual(other["outcome"], "escalated")
        self.assertFalse(self.ledger.exists())
        self.assertTrue(decide_pending(state, "approve", first))
        self.assertEqual(state["latest_result"]["outcome"], "completed")
        self.assertEqual(state["latest_result"]["request_id"], pending["request_id"])
        self.assertFalse(decide_pending(state, "approve", first))
        self.assertEqual(self.writer_calls, [("EXP001", pending["action_id"], True)])
        rows = [json.loads(line) for line in self.ledger.read_text().splitlines()]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["action_id"], pending["action_id"])
        self.assertEqual(rows[0]["claim_id"], "EXP001")

    def test_offline_rejection(self):
        backend = self.backend()
        state = self.pause(backend)
        request_id = state["latest_result"]["request_id"]
        self.assertTrue(decide_pending(state, "reject", backend))
        self.assertEqual(state["latest_result"]["request_id"], request_id)
        self.assertEqual(state["latest_result"]["outcome"], "rejected")
        self.assertEqual(self.writer_calls, [])
        self.assertFalse(self.ledger.exists())

    def test_offline_changed_claim_escalates(self):
        backend = self.backend()
        state = self.pause(backend)
        csv = self.claims.read_text(encoding="utf-8")
        self.claims.write_text(
            csv.replace("EXP001,meal,35,true", "EXP001,meal,65,false"), encoding="utf-8"
        )
        self.assertTrue(decide_pending(state, "approve", backend))
        self.assertEqual(state["latest_result"]["outcome"], "escalated")
        self.assertFalse(self.ledger.exists())


if __name__ == "__main__":
    unittest.main()
