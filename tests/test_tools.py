import json
import tempfile
import unittest
from pathlib import Path

from src.tools import ToolDataError, lookup_claim, submit_claim


class TestExpenseTools(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.claims = self.folder / "claims.csv"
        self.submissions = self.folder / "runtime" / "submissions.jsonl"
        self.claims.write_text(
            "claim_id,category,amount,receipt_present,days_since_expense\n"
            "EXP001,meal,35,true,5\nEXP002,meal,65,true,5\n"
            "EXP004,transport,25,false,5\n", encoding="utf-8"
        )

    def lookup(self, claim_id):
        return lookup_claim(claim_id, claims_path=self.claims)

    def submit(self, claim_id="EXP001", action_id="A-001", approved=False):
        return submit_claim(claim_id, action_id, approved,
                            claims_path=self.claims, submissions_path=self.submissions)

    def rows(self):
        if not self.submissions.exists():
            return []
        return [json.loads(line) for line in self.submissions.read_text().splitlines()]

    def test_lookup_typed(self):
        before = self.claims.read_bytes()
        self.assertEqual(self.lookup("EXP001"), {
            "claim_id": "EXP001", "category": "meal", "amount": 35.0,
            "receipt_present": True, "days_since_expense": 5,
        })
        self.assertIsInstance(self.lookup("EXP001")["amount"], float)
        self.assertIsInstance(self.lookup("EXP001")["days_since_expense"], int)
        self.assertIs(self.lookup("EXP004")["receipt_present"], False)
        self.assertEqual(self.claims.read_bytes(), before)

    def test_unknown_claim(self):
        self.assertIsNone(self.lookup("EXP999"))
        self.assertEqual(self.submit("EXP999", approved=True)["status"], "escalated")
        self.assertEqual(self.rows(), [])

    def test_missing_csv(self):
        self.claims.unlink()
        with self.assertRaises(FileNotFoundError):
            self.lookup("EXP001")

    def test_invalid_claim_data(self):
        for row in ["EXP001,meal,-1,true,5", "EXP001,meal,nan,true,5",
                    "EXP001,meal,35,maybe,5", "EXP001,other,35,true,5",
                    "BAD,meal,35,true,5", "EXP001,meal,35,true,-5",
                    "EXP001,meal,35,true", "EXP001,meal,35,true,5,extra"]:
            with self.subTest(row=row):
                self.claims.write_text("claim_id,category,amount,receipt_present,days_since_expense\n" + row + "\n")
                with self.assertRaises(ToolDataError):
                    self.lookup("EXP001")

    def test_duplicate_claim_records(self):
        with self.claims.open("a") as file:
            file.write("EXP001,meal,35,true,5\n")
        with self.assertRaises(ToolDataError):
            self.lookup("EXP001")

    def test_unapproved(self):
        for approval in (False, None, 1, "true"):
            with self.subTest(approval=approval):
                self.assertEqual(self.submit(approved=approval)["status"], "rejected")
                self.assertEqual(self.rows(), [])

    def test_approved(self):
        result = self.submit(approved=True)
        self.assertEqual(result["status"], "completed")
        self.assertIn("Simulated", result["message"])
        self.assertEqual(len(self.rows()), 1)
        self.assertEqual(self.rows()[0]["claim_id"], "EXP001")
        self.assertEqual(self.rows()[0]["action_id"], "A-001")

    def test_repeat_action(self):
        first = self.submit(approved=True)
        self.assertEqual(self.submit(approved=True), first)
        self.assertEqual(len(self.rows()), 1)

    def test_duplicate_claim_new_action(self):
        self.submit(approved=True)
        self.assertEqual(self.submit(action_id="A-002", approved=True)["status"], "rejected")
        self.assertEqual(len(self.rows()), 1)

    def test_action_id_conflict(self):
        self.submit(approved=True)
        self.assertEqual(self.submit("EXP002", approved=True)["status"], "rejected")
        self.assertEqual(len(self.rows()), 1)

    def test_invalid_action_id(self):
        self.assertEqual(self.submit(action_id="", approved=True)["status"], "escalated")
        self.assertEqual(self.rows(), [])

    def test_two_distinct_claims(self):
        self.submit(approved=True)
        # The graph, not this tool, decides expense eligibility; use test approval.
        self.assertEqual(self.submit("EXP004", "A-002", True)["status"], "completed")
        self.assertEqual(len(self.rows()), 2)

    def test_corrupt_submission_file(self):
        self.submissions.parent.mkdir()
        self.submissions.write_text("not json\n")
        with self.assertRaises(ToolDataError):
            self.submit(approved=True)
        self.assertEqual(self.submissions.read_text(), "not json\n")

    def test_submission_io_error(self):
        self.submissions.parent.write_text("not a directory")
        with self.assertRaises(OSError):
            self.submit(approved=True)


if __name__ == "__main__":
    unittest.main()
