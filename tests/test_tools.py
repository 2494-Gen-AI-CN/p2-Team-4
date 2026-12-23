import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

from src import tools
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
            "EXP004,transport,25,false,5\n",
            encoding="utf-8",
        )
        # Stand in for the graph's stored facts at the time of the proposal.
        self.snapshots = {
            claim_id: self.lookup(claim_id)
            for claim_id in ("EXP001", "EXP002", "EXP004")
        }

    def lookup(self, claim_id):
        return lookup_claim(claim_id, claims_path=self.claims)

    def submit(self, claim_id="EXP001", action_id="A-001", approved=False):
        return submit_claim(
            claim_id,
            action_id,
            approved,
            approved_claim=self.snapshots.get(claim_id),
            claims_path=self.claims,
            submissions_path=self.submissions,
        )

    def rows(self):
        if not self.submissions.exists():
            return []
        return [json.loads(line) for line in self.submissions.read_text().splitlines()]

    def test_lookup_typed(self):
        before = self.claims.read_bytes()
        self.assertEqual(
            self.lookup("EXP001"),
            {
                "claim_id": "EXP001",
                "category": "meal",
                "amount": 35.0,
                "receipt_present": True,
                "days_since_expense": 5,
            },
        )
        self.assertIsInstance(self.lookup("EXP001")["amount"], float)
        self.assertIsInstance(self.lookup("EXP001")["days_since_expense"], int)
        self.assertIs(self.lookup("EXP004")["receipt_present"], False)
        self.assertEqual(self.claims.read_bytes(), before)

    def test_unknown_claim(self):
        self.assertIsNone(self.lookup("EXP999"))
        self.assertEqual(self.submit("EXP999", approved=True)["status"], "escalated")
        self.assertEqual(self.rows(), [])

    def test_malformed_age_cannot_change_approved_facts(self):
        data = self.claims.read_text(encoding="utf-8")
        self.claims.write_text(
            data.replace("35,true,5", "35,true,1_0"), encoding="utf-8"
        )
        with self.assertRaises(ToolDataError):
            self.lookup("EXP001")
        with self.assertRaises(ToolDataError):
            self.submit(approved=True)
        self.assertEqual(self.rows(), [])

    def test_missing_csv(self):
        self.claims.unlink()
        with self.assertRaises(FileNotFoundError):
            self.lookup("EXP001")

    def test_invalid_claim_data(self):
        for row in [
            "EXP001,meal,-1,true,5",
            "EXP001,meal,nan,true,5",
            "EXP001,meal,35,maybe,5",
            "EXP001,other,35,true,5",
            "BAD,meal,35,true,5",
            "EXP001,meal,35,true,-5",
            "EXP001,meal,35,true",
            "EXP001,meal,35,true,5,extra",
        ]:
            with self.subTest(row=row):
                self.claims.write_text(
                    "claim_id,category,amount,receipt_present,days_since_expense\n"
                    + row
                    + "\n"
                )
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
        self.assertEqual(
            self.submit(action_id="A-002", approved=True)["status"], "rejected"
        )
        self.assertEqual(len(self.rows()), 1)

    def test_action_id_conflict(self):
        self.submit(approved=True)
        self.assertEqual(self.submit("EXP002", approved=True)["status"], "rejected")
        self.assertEqual(len(self.rows()), 1)

    def test_invalid_action_id(self):
        self.assertEqual(
            self.submit(action_id="", approved=True)["status"], "escalated"
        )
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

    def replace_first_claim(self, row):
        lines = self.claims.read_text(encoding="utf-8").splitlines()
        lines[1] = row
        self.claims.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def test_supported_cad_amounts(self):
        for raw, expected in (
            ("35.50", 35.5),
            ("35", 35.0),
            ("0.01", 0.01),
            ("0.000", 0.0),
        ):
            with self.subTest(raw=raw):
                self.replace_first_claim(f"EXP001,meal,{raw},true,5")
                amount = self.lookup("EXP001")["amount"]
                self.assertIsInstance(amount, float)
                self.assertEqual(amount, expected)

    def test_invalid_or_lossy_amounts(self):
        for raw in (
            "9007199254740993",
            "-1",
            "invalid",
            "3__5",
            "NaN",
            "Infinity",
            "-Infinity",
            "0.001",
            "35.501",
            "35.00000000000000001",
            "1e500",
        ):
            with self.subTest(raw=raw):
                self.replace_first_claim(f"EXP001,meal,{raw},true,5")
                with self.assertRaises(ToolDataError):
                    self.lookup("EXP001")
                with self.assertRaises(ToolDataError):
                    self.submit(approved=True)
                self.assertEqual(self.rows(), [])

    def test_missing_or_invalid_snapshot(self):
        valid = self.snapshots["EXP001"]
        for kwargs in (
            {},
            {"approved_claim": None},
            {"approved_claim": "EXP001"},
            {"approved_claim": {"claim_id": "EXP001", "amount": 35}},
            {"approved_claim": dict(valid, extra=True)},
            {"approved_claim": dict(valid, receipt_present=1)},
            {"approved_claim": dict(valid, days_since_expense=5.0)},
            {"approved_claim": dict(valid, amount="35")},
            {"approved_claim": dict(valid, claim_id="EXP002")},
        ):
            with self.subTest(kwargs=kwargs):
                result = submit_claim(
                    "EXP001",
                    "A-001",
                    True,
                    claims_path=self.claims,
                    submissions_path=self.submissions,
                    **kwargs,
                )
                self.assertEqual(result["status"], "escalated")
                self.assertFalse(self.submissions.exists())

    def test_changed_or_missing_claim_requires_new_approval(self):
        for row in (
            "EXP001,meal,65,true,5",
            "EXP001,meal,35,false,5",
            "EXP001,hotel,35,true,5",
            "EXP001,meal,35,true,31",
            "EXP003,meal,35,true,5",
        ):
            with self.subTest(row=row):
                self.replace_first_claim(row)
                self.assertEqual(self.submit(approved=True)["status"], "escalated")
                self.assertEqual(self.rows(), [])

        self.replace_first_claim("EXP001,meal,36,true,5")
        self.snapshots["EXP001"] = self.lookup("EXP001")
        self.assertEqual(
            self.submit(action_id="NEW", approved=True)["status"], "completed"
        )
        self.assertEqual([row["action_id"] for row in self.rows()], ["NEW"])

    def test_boolean_cannot_stand_in_for_one_dollar(self):
        self.replace_first_claim("EXP001,meal,1,true,5")
        self.snapshots["EXP001"]["amount"] = True
        self.assertEqual(self.submit(approved=True)["status"], "escalated")
        self.assertEqual(self.rows(), [])

    def test_change_while_staging_discards_new_row(self):
        original_save = tools._save_submissions

        def change_then_save(*args, **kwargs):
            # Simulate an outside CSV edit after the first comparison.
            self.replace_first_claim("EXP001,meal,65,false,5")
            return original_save(*args, **kwargs)

        with patch("src.tools._save_submissions", side_effect=change_then_save) as save:
            result = self.submit(approved=True)
        save.assert_called_once()
        self.assertEqual(result["status"], "escalated")
        self.assertEqual(self.rows(), [])
        self.assertEqual(list(self.submissions.parent.iterdir()), [])

    def test_completed_replay_after_claim_change(self):
        first = self.submit(approved=True)
        before = self.submissions.read_bytes()
        self.replace_first_claim("EXP001,meal,65,false,5")
        self.assertEqual(self.submit(approved=True), first)
        self.assertEqual(self.submit(approved=False)["status"], "rejected")
        self.assertEqual(self.submissions.read_bytes(), before)

    def test_replace_failure_preserves_records_and_releases_lock(self):
        self.submit(approved=True)
        before = self.submissions.read_bytes()
        with patch("src.tools.os.replace", side_effect=OSError("Replace failed")):
            with self.assertRaises(OSError):
                self.submit("EXP002", "A-002", True)
        self.assertEqual(self.submissions.read_bytes(), before)
        self.assertEqual(list(self.submissions.parent.iterdir()), [self.submissions])
        self.assertFalse(tools.CLAIM_WRITE_LOCK.locked())
        self.assertEqual(self.submit("EXP002", "A-002", True)["status"], "completed")
        self.assertEqual(len(self.rows()), 2)

    def test_lock_covers_read_validation_and_replacement(self):
        # Check lock coverage even when the scheduler runs two callers sequentially.
        def check_lock(*args, **kwargs):
            self.assertTrue(tools.CLAIM_WRITE_LOCK.locked())
            return unittest.mock.DEFAULT

        with (
            patch.object(
                tools,
                "_read_submissions",
                wraps=tools._read_submissions,
                side_effect=check_lock,
            ) as read,
            patch.object(
                tools, "lookup_claim", wraps=lookup_claim, side_effect=check_lock
            ) as lookup,
            patch.object(
                tools.os, "replace", wraps=tools.os.replace, side_effect=check_lock
            ) as replace,
        ):
            self.assertEqual(self.submit(approved=True)["status"], "completed")
        read.assert_called_once()
        lookup.assert_called()
        replace.assert_called_once()
        self.assertFalse(tools.CLAIM_WRITE_LOCK.locked())

    def concurrent_submissions(self, first, second):
        # Synchronize before entering the critical section. Waiting inside it
        # would prevent the second caller from reaching the barrier.
        start = Barrier(2, timeout=5)

        def worker(claim_id, action_id):
            start.wait()
            return self.submit(claim_id, action_id, True)["status"]

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(worker, *pair) for pair in (first, second)]
            statuses = [future.result(timeout=10) for future in futures]
        self.assertFalse(tools.CLAIM_WRITE_LOCK.locked())
        return statuses

    def test_concurrent_distinct_claims(self):
        pairs = [("EXP001", "A"), ("EXP002", "B")]
        self.assertEqual(
            self.concurrent_submissions(*pairs), ["completed", "completed"]
        )
        self.assertCountEqual(
            [(r["claim_id"], r["action_id"]) for r in self.rows()], pairs
        )

    def test_concurrent_same_action_different_claims(self):
        pairs = [("EXP001", "A"), ("EXP002", "A")]
        results = self.concurrent_submissions(*pairs)
        self.assertCountEqual(results, ["completed", "rejected"])
        winner = pairs[results.index("completed")]
        self.assertEqual(
            [(r["claim_id"], r["action_id"]) for r in self.rows()], [winner]
        )

    def test_concurrent_same_claim_different_actions(self):
        results = self.concurrent_submissions(("EXP001", "A"), ("EXP001", "B"))
        self.assertCountEqual(results, ["completed", "rejected"])
        winner = ("A", "B")[results.index("completed")]
        self.assertEqual([r["action_id"] for r in self.rows()], [winner])

    def test_concurrent_identical_replays(self):
        pair = ("EXP001", "A")
        self.assertEqual(
            self.concurrent_submissions(pair, pair), ["completed", "completed"]
        )
        self.assertEqual([(r["claim_id"], r["action_id"]) for r in self.rows()], [pair])


if __name__ == "__main__":
    unittest.main()
