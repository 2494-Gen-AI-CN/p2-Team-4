import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.audit import AuditDataError, AuditIOError, mask_pii, write_log

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"


def state(request_id="REQ-001", outcome="answered", **changes):
    result = {
        "request_id": request_id, "masked_message": "Meal limit?",
        "route": "policy_question", "documents": [{"id": "POL-001"}],
        "outcome": outcome,
    }
    result.update(changes)
    return result


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "runtime" / "audit.jsonl"

    def save(self, data, **options):
        return write_log(data, log_path=self.path, **options)

    def rows(self):
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()]

    def test_three_requests(self):
        for i in range(3):
            self.save(state(f"REQ-{i:03}"))
        self.assertEqual(len(self.rows()), 3)

    def test_pending_then_approved(self):
        self.save(state(outcome="awaiting_approval", route="reimbursement_request"))
        original = self.rows()[0]
        self.save(state(outcome="completed", route="reimbursement_request", documents=[{"id": "POL-002"}]))
        row, = self.rows()
        self.assertEqual(row["outcome"], "completed")
        self.assertEqual(row["timestamp"], original["timestamp"])
        self.assertEqual(row["message"], original["message"])
        self.assertEqual(row["retrieved_ids"], ["POL-001", "POL-002"])

    def test_pending_then_rejected(self):
        self.save(state(outcome="awaiting_approval", route="reimbursement_request"))
        self.save(state(outcome="rejected", route="reimbursement_request"))
        self.assertEqual([r["outcome"] for r in self.rows()], ["rejected"])

    def test_replay_no_duplicate_or_regression(self):
        self.save(state(outcome="completed", route="reimbursement_request"))
        original = self.path.read_bytes()
        self.save(state(outcome="completed", route="reimbursement_request"))
        self.save(state(outcome="awaiting_approval", route="reimbursement_request"))
        self.assertEqual(self.path.read_bytes(), original)

    def test_conflicting_terminal_rejected(self):
        self.save(state(outcome="completed"))
        with self.assertRaises(AuditDataError):
            self.save(state(outcome="rejected"))
        self.assertEqual(self.rows()[0]["outcome"], "completed")

    def test_shared_privacy_cases(self):
        cases = json.loads((FIXTURES / "privacy_cases.json").read_text(encoding="utf-8"))
        for i, case in enumerate(cases):
            with self.subTest(case=case["id"]):
                self.save(state(f"REQ-{i}", masked_message=case["input"]))
                self.assertEqual(self.rows()[-1]["message"], case["expected"])

    def test_common_secret_and_extra_fields(self):
        secret = "not-a-real-secret"
        self.save(state(masked_message=f"password={secret}; email qa@example.invalid", raw_prompt="untracked raw text", credentials="untracked credential"))
        row, = self.rows()
        self.assertEqual(row["message"], "[SECRET]; email [EMAIL]")
        self.assertEqual(set(row), {"timestamp", "request_id", "message", "route", "retrieved_ids", "outcome"})
        self.assertNotIn(secret, self.path.read_text())
        self.assertNotIn("untracked", self.path.read_text())

    def test_unique_retrieved_ids_not_citations(self):
        self.save(state(documents=[{"id": "POL-001", "content": "do not log"}, {"id": "POL-001"}, {"id": "POL-002"}], sources=["POL-001"]))
        self.assertEqual(self.rows()[0]["retrieved_ids"], ["POL-001", "POL-002"])
        self.assertNotIn("do not log", self.path.read_text())

    def test_missing_required_field(self):
        data = state()
        del data["documents"]
        with self.assertRaises(AuditDataError):
            self.save(data)
        self.assertFalse(self.path.exists())

    def test_invalid_route_and_sensitive_id(self):
        for data in [state(route="unknown"), state(request_id="qa@example.invalid")]:
            with self.assertRaises(AuditDataError):
                self.save(data)
        self.assertFalse(self.path.exists())

    def test_io_error(self):
        self.path.parent.write_text("not a directory", encoding="utf-8")
        with self.assertRaises(AuditIOError):
            self.save(state())

    def test_atomic_replace_failure_preserves_log(self):
        self.save(state())
        original = self.path.read_bytes()
        with patch("src.audit.os.replace", side_effect=PermissionError("test failure")):
            with self.assertRaises(AuditIOError):
                self.save(state("REQ-002"))
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_corrupted_log_not_overwritten(self):
        self.path.parent.mkdir()
        self.path.write_text("not JSON\n", encoding="utf-8")
        with self.assertRaises(AuditDataError):
            self.save(state())
        self.assertEqual(self.path.read_text(), "not JSON\n")

    def test_shared_audit_states(self):
        cases = json.loads((FIXTURES / "audit_states.json").read_text(encoding="utf-8"))
        for case in cases["separate_requests"]:
            self.save(case)
        self.assertEqual(len(self.rows()), 3)
        self.path.unlink()
        for case in cases["pending_then_terminal"]:
            self.save(case)
        self.assertEqual(len(self.rows()), 1)
        self.assertEqual(self.rows()[0]["outcome"], "completed")

    def test_sample_log(self):
        rows = [json.loads(line) for line in (ROOT / "sample_log.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertTrue(rows)
        for row in rows:
            self.assertEqual(set(row), {"timestamp", "request_id", "message", "route", "retrieved_ids", "outcome"})
            self.assertEqual(mask_pii(row["message"]), row["message"])
        self.assertEqual(len({r["request_id"] for r in rows}), len(rows))

    def test_optional_masker(self):
        self.save(state(masked_message="qa@example.invalid"), mask=lambda text: "Contact " + text)
        self.assertEqual(self.rows()[0]["message"], "Contact [EMAIL]")


if __name__ == "__main__":
    unittest.main()
