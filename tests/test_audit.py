import json
import tempfile
import traceback
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from threading import Barrier
from unittest.mock import DEFAULT, patch

from src import audit
from src.audit import AuditDataError, AuditIOError, mask_pii, write_log

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
PHONE = "416\u00a0-\u00a0555\u00a0-\u00a00100"


def state(request_id="REQ-001", outcome="answered", **changes):
    result = {
        "request_id": request_id,
        "masked_message": "Meal limit?",
        "route": "policy_question",
        "documents": [{"id": "POL-001"}],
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
        return [
            json.loads(line)
            for line in self.path.read_text(encoding="utf-8").splitlines()
        ]

    def test_three_requests(self):
        for i in range(3):
            self.save(state(f"REQ-{i:03}"))
        self.assertEqual(len(self.rows()), 3)

    def test_pending_then_approved(self):
        self.save(state(outcome="awaiting_approval", route="reimbursement_request"))
        original = self.rows()[0]
        self.save(
            state(
                outcome="completed",
                route="reimbursement_request",
                documents=[{"id": "POL-002"}],
            )
        )
        (row,) = self.rows()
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
        cases = json.loads(
            (FIXTURES / "privacy_cases.json").read_text(encoding="utf-8")
        )
        for i, case in enumerate(cases):
            with self.subTest(case=case["id"]):
                self.save(state(f"REQ-{i}", masked_message=case["input"]))
                self.assertEqual(self.rows()[-1]["message"], case["expected"])

    def test_quoted_credential_fields_are_redacted(self):
        message = json.dumps(
            {"password": 'demo "quoted" value', "aws_session_token": "sample"}
        )
        self.save(state(masked_message=message))
        self.assertEqual(self.rows()[0]["message"], "{[SECRET], [SECRET]}")

    def test_common_secret_and_extra_fields(self):
        secret = "not-a-real-secret"
        self.save(
            state(
                masked_message=f"password={secret}; email qa@example.invalid",
                raw_prompt="untracked raw text",
                credentials="untracked credential",
            )
        )
        (row,) = self.rows()
        self.assertEqual(row["message"], "[SECRET]; email [EMAIL]")
        self.assertEqual(
            set(row),
            {"timestamp", "request_id", "message", "route", "retrieved_ids", "outcome"},
        )
        self.assertNotIn(secret, self.path.read_text())
        self.assertNotIn("untracked", self.path.read_text())

    def test_unique_retrieved_ids_not_citations(self):
        self.save(
            state(
                documents=[
                    {"id": "POL-001", "content": "do not log"},
                    {"id": "POL-001"},
                    {"id": "POL-002"},
                ],
                sources=["POL-001"],
            )
        )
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
        rows = [
            json.loads(line)
            for line in (ROOT / "sample_log.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        self.assertTrue(rows)
        for row in rows:
            self.assertEqual(
                set(row),
                {
                    "timestamp",
                    "request_id",
                    "message",
                    "route",
                    "retrieved_ids",
                    "outcome",
                },
            )
            self.assertEqual(mask_pii(row["message"]), row["message"])
        self.assertEqual(len({r["request_id"] for r in rows}), len(rows))

    def test_optional_masker(self):
        self.save(
            state(masked_message="qa@example.invalid"),
            mask=lambda text: "Contact " + text,
        )
        self.assertEqual(self.rows()[0]["message"], "Contact [EMAIL]")

    def save_together(self, requests):
        # Wait before calling the logger so no thread holds the lock at the barrier.
        start = Barrier(len(requests), timeout=5)

        def worker(data):
            start.wait()
            self.save(data)

        with ThreadPoolExecutor(max_workers=len(requests)) as pool:
            futures = [pool.submit(worker, data) for data in requests]
            for future in futures:
                future.result(timeout=10)

    def test_concurrent_distinct_requests(self):
        self.save_together([state("REQ-A"), state("REQ-B")])
        self.assertCountEqual(
            [row["request_id"] for row in self.rows()], ["REQ-A", "REQ-B"]
        )

    def test_concurrent_many_requests(self):
        ids = [f"REQ-{number}" for number in range(8)]
        self.save_together([state(key, masked_message=key) for key in ids])
        self.assertCountEqual(
            [(r["request_id"], r["message"]) for r in self.rows()],
            [(key, key) for key in ids],
        )

    def test_concurrent_pending_to_terminal(self):
        outcomes = {"REQ-A": "completed", "REQ-B": "rejected"}
        for key in outcomes:
            self.save(
                state(
                    key,
                    "awaiting_approval",
                    route="reimbursement_request",
                    masked_message=key,
                )
            )
        original = {row["request_id"]: row for row in self.rows()}
        self.save_together(
            [
                state(
                    key,
                    outcome,
                    route="reimbursement_request",
                    documents=[{"id": "POL-001"}, {"id": "POL-002"}],
                )
                for key, outcome in outcomes.items()
            ]
        )
        rows = self.rows()
        self.assertCountEqual([row["request_id"] for row in rows], list(outcomes))
        for row in rows:
            key = row["request_id"]
            self.assertEqual(row["outcome"], outcomes[key])
            self.assertEqual(row["timestamp"], original[key]["timestamp"])
            self.assertEqual(row["message"], key)
            self.assertEqual(row["retrieved_ids"], ["POL-001", "POL-002"])

    def test_concurrent_duplicate_replay(self):
        self.save_together([state() for _ in range(6)])
        (row,) = self.rows()
        self.assertEqual(row["request_id"], "REQ-001")
        self.assertEqual(row["outcome"], "answered")

    def test_concurrent_stale_pending_cannot_restore_terminal(self):
        for outcome in ("completed", "rejected"):
            pending = state(outcome, "awaiting_approval", route="reimbursement_request")
            self.save(pending)
            self.save_together([pending, dict(pending, outcome=outcome), pending])
            self.save(pending)
        self.assertCountEqual(
            [(r["request_id"], r["outcome"]) for r in self.rows()],
            [("completed", "completed"), ("rejected", "rejected")],
        )

    def test_concurrent_conflicting_terminal_outcomes(self):
        pending = state(outcome="awaiting_approval", route="reimbursement_request")
        self.save(pending)
        with self.assertRaisesRegex(AuditDataError, "different final outcome"):
            self.save_together(
                [dict(pending, outcome="completed"), dict(pending, outcome="rejected")]
            )
        (row,) = self.rows()
        self.assertIn(row["outcome"], ("completed", "rejected"))
        self.assertFalse(audit.AUDIT_WRITE_LOCK.locked())
        self.save(state("REQ-002"))
        self.assertEqual(self.rows()[0], row)

    def test_lock_covers_read_and_replacement(self):
        # Verify protection even if the scheduler happens to serialize workers.
        def check_lock(*args, **kwargs):
            self.assertTrue(audit.AUDIT_WRITE_LOCK.locked())
            return DEFAULT

        with (
            patch.object(
                audit,
                "_read_records",
                wraps=audit._read_records,
                side_effect=check_lock,
            ) as read,
            patch.object(
                audit.os, "replace", wraps=audit.os.replace, side_effect=check_lock
            ) as replace,
        ):
            self.save(state())
        read.assert_called_once()
        replace.assert_called_once()
        self.assertFalse(audit.AUDIT_WRITE_LOCK.locked())

    def test_storage_failure_releases_lock_and_preserves_pending(self):
        pending = state(outcome="awaiting_approval", route="reimbursement_request")
        self.save(pending)
        before = self.path.read_bytes()
        for operation in ("fsync", "replace"):
            with (
                self.subTest(operation=operation),
                patch.object(audit.os, operation, side_effect=OSError),
            ):
                with self.assertRaises(AuditIOError):
                    self.save(dict(pending, outcome="completed"))
                self.assertFalse(audit.AUDIT_WRITE_LOCK.locked())
                self.assertEqual(self.path.read_bytes(), before)
                self.assertEqual(list(self.path.parent.iterdir()), [self.path])
        self.save(dict(pending, outcome="completed"))
        self.assertEqual(self.rows()[0]["outcome"], "completed")

    def test_unclassified_escalation_survives_replay_and_later_write(self):
        failed = state(
            outcome="escalated",
            route=None,
            masked_message="Contact qa@example.invalid",
            documents=[{"id": "POL-001"}, {"id": "POL-001"}],
        )
        self.save(failed)
        self.assertIn('"route": null', self.path.read_text(encoding="utf-8"))
        (original,) = self.rows()
        self.assertIsNone(original["route"])
        self.assertEqual(original["request_id"], failed["request_id"])
        self.assertEqual(original["outcome"], "escalated")
        self.assertEqual(original["message"], "Contact [EMAIL]")
        self.assertEqual(original["retrieved_ids"], ["POL-001"])
        self.assertEqual(
            datetime.fromisoformat(original["timestamp"]).tzinfo, timezone.utc
        )
        self.save(failed)
        self.save(state("REQ-002", "rejected", route="out_of_scope"))
        first, second = self.rows()
        self.assertEqual(first, original)
        self.assertEqual(
            (second["route"], second["outcome"]), ("out_of_scope", "rejected")
        )

    def test_invalid_route_outcome_combinations(self):
        for route, outcome in (
            (None, "answered"),
            (None, "completed"),
            (None, "rejected"),
            (None, "awaiting_approval"),
            ("None", "escalated"),
            ("unknown", "escalated"),
            ([], "escalated"),
            (1, "completed"),
            ("claim_lookup", None),
            ("claim_lookup", {}),
            ("claim_lookup", "unknown"),
        ):
            with self.subTest(route=route, outcome=outcome):
                with self.assertRaises(AuditDataError):
                    self.save(state(route=route, outcome=outcome))
                self.assertFalse(self.path.exists())

    def test_invalid_existing_route_outcome_is_preserved(self):
        self.save(state())
        (row,) = self.rows()
        for route, outcome in (
            (None, "completed"),
            ("None", "escalated"),
            ([], "answered"),
        ):
            with self.subTest(route=route, outcome=outcome):
                self.path.write_text(
                    json.dumps(dict(row, route=route, outcome=outcome)) + "\n"
                )
                before = self.path.read_bytes()
                with self.assertRaises(AuditDataError):
                    self.save(state("REQ-002"))
                self.assertEqual(self.path.read_bytes(), before)

    def test_unicode_phone_masked_by_default(self):
        self.save(state(masked_message=f"EXP001 {PHONE} POL-001"))
        (row,) = self.rows()
        self.assertEqual(row["message"], "EXP001 [PHONE] POL-001")
        self.assertNotIn(PHONE, self.path.read_text(encoding="utf-8"))

    def test_fallback_masks_contacts_and_credentials(self):
        with patch.object(audit, "shared_mask", None):
            message = f"EXP001 {PHONE} (416) 555-0100 qa@example.invalid api_key=example Bearer demo"
            self.save(state(masked_message=message))
        (row,) = self.rows()
        self.assertEqual(
            row["message"], "EXP001 [PHONE] [PHONE] [EMAIL] [SECRET] [SECRET]"
        )
        self.assertEqual(row["retrieved_ids"], ["POL-001"])

    def test_custom_masker_cannot_bypass_defensive_mask(self):
        self.save(
            state(), mask=lambda text: f"{PHONE} qa@example.invalid password=example"
        )
        self.assertEqual(self.rows()[0]["message"], "[PHONE] [EMAIL] [SECRET]")

    def test_masking_errors_are_sanitized_and_preserve_records(self):
        def broken(text):
            if text != PHONE:
                return text
            raise RuntimeError(f"private diagnostic {text}")

        with self.assertRaises(AuditDataError):
            self.save(state(masked_message=PHONE), mask=broken)
        self.assertFalse(self.path.exists())
        self.save(state())
        before = self.path.read_bytes()
        for custom, shared in (
            (broken, None),
            (None, broken),
            (lambda text: None, None),
        ):
            with (
                self.subTest(custom=custom, shared=shared),
                patch.object(audit, "shared_mask", shared),
            ):
                try:
                    self.save(state("REQ-002", masked_message=PHONE), mask=custom)
                except AuditDataError:
                    error = traceback.format_exc()
                    self.assertNotIn(PHONE, error)
                    self.assertNotIn("private diagnostic", error)
                else:
                    self.fail("Expected a controlled masking failure")
                self.assertEqual(self.path.read_bytes(), before)

    def test_unsafe_historical_message_blocks_rewrite(self):
        self.save(state())
        (row,) = self.rows()
        row["message"] = PHONE
        self.path.write_text(
            json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        before = self.path.read_bytes()
        with self.assertRaises(AuditDataError) as error:
            self.save(state("REQ-002"))
        self.assertNotIn(PHONE, str(error.exception))
        self.assertEqual(self.path.read_bytes(), before)
        self.assertFalse(audit.AUDIT_WRITE_LOCK.locked())


if __name__ == "__main__":
    unittest.main()
