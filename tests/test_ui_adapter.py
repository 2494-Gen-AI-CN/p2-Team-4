import unittest
from src.ui_adapter import MockWorkflow, new_session, submit_message, decide_pending, mask_pii, validate_result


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
        self.assertEqual(self.backend.resume_calls, [("approve", self.state["thread_id"], action)])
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


if __name__ == "__main__":
    unittest.main()
