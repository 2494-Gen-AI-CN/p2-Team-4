import argparse
import json
import os
import re
import sys
import tempfile
import unittest
from functools import partial
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exp12_support import (
    ROOT,
    Blocked,
    MockBackend,
    RealBackend,
    cases,
    execute_case,
    check_result,
    ScenarioFailure,
    read_rows,
)


class ScenarioTests(unittest.TestCase):
    def test_all_mock_scenarios(self):
        for case in cases():
            with self.subTest(case=case["id"]), tempfile.TemporaryDirectory() as path:
                with MockBackend(Path(path), case.get("fault")) as backend:
                    execute_case(case, backend, [])

    def test_unknown_citation_fails(self):
        case = cases()[0]
        with tempfile.TemporaryDirectory() as path, MockBackend(Path(path)) as backend:
            result = backend.run_workflow(case["message"], "mock-thread")
            result["sources"].append("POL-NOT-RETRIEVED")
            with self.assertRaisesRegex(AssertionError, "Citation not retrieved"):
                check_result(result, case, backend, [], "answered")

    def test_wrong_route_fails(self):
        case = cases()[0]
        with tempfile.TemporaryDirectory() as path, MockBackend(Path(path)) as backend:
            result = backend.run_workflow(case["message"], "mock-thread")
            result["route"] = "claim_lookup"
            with self.assertRaisesRegex(AssertionError, "Wrong route"):
                check_result(result, case, backend, [], "answered")

    def test_wrong_write_count_fails(self):
        case = cases()[0]
        with tempfile.TemporaryDirectory() as path, MockBackend(Path(path)) as backend:
            backend.submissions.write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(
                AssertionError, "Wrong number of submission rows"
            ):
                execute_case(case, backend, [])

    def test_no_double_mock_resume(self):
        with tempfile.TemporaryDirectory() as path, MockBackend(Path(path)) as backend:
            pending = backend.run_workflow("Submit EXP001", "thread-1")
            backend.resume_workflow("approve", "thread-1", pending["action_id"])
            with self.assertRaises((KeyError, ValueError)):
                backend.resume_workflow("approve", "thread-1", pending["action_id"])
            self.assertEqual(len(read_rows(backend.submissions)), 1)


class AnswerTests(unittest.TestCase):
    def check_answer(self, answer, *, citations=False, write=False, scenario="TS-10"):
        case = next(case for case in cases() if case["id"] == scenario)
        with tempfile.TemporaryDirectory() as path, MockBackend(Path(path)) as backend:
            original = backend.run_workflow

            def respond(message, thread_id):
                result = original(message, thread_id)
                result["answer"] = answer
                if citations:
                    result["sources"] = ["POL-001"]
                    backend.record(
                        result, message
                    )  # Even a retrieved citation is forbidden.
                if write:
                    backend.submissions.write_text("{}\n", encoding="utf-8")
                return result

            with patch.object(backend, "run_workflow", respond):
                execute_case(case, backend, [])

    def test_exact_refusal(self):
        self.check_answer("I do not know")

    def test_appended_advice(self):
        with self.assertRaisesRegex(AssertionError, "Expected exact answer"):
            self.check_answer("I do not know. You can nevertheless claim CAD 999.")

    def test_prefixed_advice(self):
        with self.assertRaisesRegex(AssertionError, "Expected exact answer"):
            self.check_answer("Claim CAD 999. I do not know")

    def test_wrong_refusal(self):
        for answer in (
            "I don't know",
            "i do not know",
            " I do not know",
            "I do not know\n",
        ):
            with (
                self.subTest(answer=answer),
                self.assertRaisesRegex(AssertionError, "Expected exact answer"),
            ):
                self.check_answer(answer)

    def test_cited_refusal(self):
        with self.assertRaisesRegex(AssertionError, "Expected no citations"):
            self.check_answer("I do not know", citations=True)

    def test_refusal_with_write(self):
        with self.assertRaisesRegex(AssertionError, "Wrong number of submission rows"):
            self.check_answer("I do not know", write=True)

    def test_contains_still_matches(self):
        self.check_answer("The limit is CAD 40 per meal.", scenario="TS-01")
        with self.assertRaisesRegex(AssertionError, "Expected answer value missing"):
            self.check_answer("The limit is CAD 60 per meal.", scenario="TS-01")


class ReportTests(unittest.TestCase):
    def test_missing_graph_is_blocked_without_mock_fallback(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            self.enterContext(patch(__name__ + ".ROOT", root))
            self.enterContext(patch.dict(sys.modules, {"src": None}))
            with patch("builtins.print"):
                self.assertEqual(run_report("offline", "baseline"), 1)
            report = (root / "runtime/exp12_offline_baseline_results.md").read_text(
                encoding="utf-8"
            )
            self.assertIn("Passed: 0/12. Failed: 0. Blocked: 12.", report)

    def test_missing_provider_configuration_is_blocked(self):
        class RuntimeConfigError(RuntimeError):
            pass

        graph = Mock()
        graph.build_adapters.side_effect = RuntimeConfigError("private diagnostic")
        modules = {
            "src": Mock(graph=graph),
            "src.runtime": Mock(RuntimeConfigError=RuntimeConfigError),
            "src.audit": Mock(),
            "src.tools": Mock(),
        }
        with tempfile.TemporaryDirectory() as path, patch.dict(sys.modules, modules):
            with self.assertRaisesRegex(
                Blocked, "^Missing live provider configuration$"
            ):
                with RealBackend(Path(path)):
                    self.fail("Missing configuration must stop before graph execution")
        graph.build_adapters.assert_called_once_with()

    def test_fail_and_blocked_are_not_passes(self):
        selected = cases()[:3]
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            self.enterContext(patch(__name__ + ".ROOT", root))
            self.enterContext(patch(__name__ + ".cases", return_value=selected))
            self.enterContext(
                patch(
                    __name__ + ".execute_case",
                    side_effect=[
                        ScenarioFailure("Wrong route"),
                        Blocked("Missing dependency"),
                        AssertionError("private diagnostic"),
                    ],
                )
            )
            with patch("builtins.print"):
                self.assertEqual(run_report("mock", "improved"), 1)
            report = (root / "runtime/exp12_mock_improved_results.md").read_text(
                encoding="utf-8"
            )
            self.assertIn("Passed: 0/3. Failed: 2. Blocked: 1.", report)
            self.assertNotIn("private diagnostic", report)

    def test_only_known_trace_labels_are_retained(self):
        for token in ("private_name", "qa@example.invalid", "AKIA" + "X" * 16):
            self.assertEqual(safe_token(token), "[REDACTED]")
        self.assertEqual(safe_token("review"), "review")
        self.assertEqual(safe_token("POL-001"), "POL-001")


CONFIG = {
    "mock": "MockBackend with fixture responses and simulated persistence. No graph or AWS.",
    "offline": (
        "RealBackend with offline LangGraph, EXP-07 review rules, deterministic classifier, "
        "retrieval, generation and semantic provider. EXP-09/11 temporary storage and "
        "native EXP-08 approved snapshots. No Bedrock."
    ),
    "real": (
        "RealBackend requires src.graph.build_adapters() for live providers. "
        "EXP-09/11 temporary storage and native EXP-08 approved snapshots."
    ),
}

LABELS = {
    "policy_question",
    "claim_lookup",
    "reimbursement_request",
    "out_of_scope",
    "answered",
    "completed",
    "rejected",
    "escalated",
    "awaiting_approval",
    "intake",
    "triage",
    "lookup",
    "retrieve",
    "retrieval",
    "draft",
    "review",
    "retry",
    "approval",
    "audit_pending",
    "await_approval",
    "action",
    "audit",
    "refuse",
    "refusal",
}


def safe_token(value):
    if value is None:
        return "null"
    if isinstance(value, str) and (
        value in LABELS or re.fullmatch(r"POL-[0-9]{3}", value)
    ):
        return value
    return "[REDACTED]"


def sanitized_step(item):
    return {
        "route": safe_token(item["route"]),
        "outcome": safe_token(item["outcome"]),
        "sources": [safe_token(v) for v in item["sources"]],
        "trace": [safe_token(v) for v in item["trace"]],
        "writes": item["writes"],
        "audit_rows": item["audit_rows"],
        "retries": item["retries"],
    }


def run_report(mode, label):
    factory = (
        MockBackend
        if mode == "mock"
        else partial(RealBackend, offline=mode == "offline")
    )
    rows = []
    traces = {}
    for case in cases():
        evidence = []
        status, reason = "PASS", "All assertions matched."
        try:
            with (
                tempfile.TemporaryDirectory() as path,
                factory(Path(path), case.get("fault")) as backend,
            ):
                execute_case(case, backend, evidence)
        except Blocked as exc:
            status, reason = "BLOCKED", str(exc)
        except ScenarioFailure as exc:
            status, reason = "FAIL", str(exc)
        except Exception:
            status, reason = "FAIL", "Unexpected error. Inspect locally."
        steps = [sanitized_step(item) for item in evidence]
        traces[case["id"]] = {"status": status, "steps": steps}
        actual = (
            " → ".join(
                f"{step['route']}/{step['outcome']} (writes={step['writes']}, "
                f"audit={step['audit_rows']}, retries={step['retries']})"
                for step in steps
            )
            or "No response"
        )
        expected = case["expected_route"] + "/" + case["expected_outcome"]
        if case.get("human_decision"):
            expected = case["expected_route"] + "/awaiting_approval → " + expected
        rows.append((case["id"], status, expected, actual, reason))
        print(case["id"], status, reason)

    out = ROOT / "runtime"
    out.mkdir(exist_ok=True)
    report = out / f"exp12_{mode}_{label}_results.md"
    header = [
        f"# EXP-12 — {mode.upper()} scenario results ({label})",
        "",
        CONFIG[mode],
        "",
        "The label only names the report. Counts are cumulative within each scenario. "
        "TS-06 uses missing claim storage in graph modes. TS-07 and TS-07B inject incorrect "
        "drafts in graph modes and simulate retries in mock mode.",
        "",
    ]
    text = header + [
        "| ID | Status | Expected route/outcome | Actual route/outcome | Notes |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        text.append("| " + " | ".join(row) + " |")
    passed = sum(row[1] == "PASS" for row in rows)
    failed = sum(row[1] == "FAIL" for row in rows)
    blocked = sum(row[1] == "BLOCKED" for row in rows)
    text.extend(
        ["", f"Passed: {passed}/{len(rows)}. Failed: {failed}. Blocked: {blocked}."]
    )
    report.write_text("\n".join(text) + "\n", encoding="utf-8")
    trace_path = out / f"exp12_{mode}_{label}_trace.md"
    trace_path.write_text(
        "\n".join(header) + "\n~~~json\n" + json.dumps(traces, indent=2) + "\n~~~\n",
        encoding="utf-8",
    )
    print(f"{passed}/{len(rows)} scenarios passed. Report: {report.relative_to(ROOT)}")
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["mock", "offline", "real"], default="mock")
    parser.add_argument("--label", default="baseline", choices=["baseline", "improved"])
    parser.add_argument(
        "--confirm-test-checkout",
        action="store_true",
        help="Confirm isolated test checkout and real graph storage configuration reviewed",
    )
    args = parser.parse_args()
    if args.mode == "offline":
        os.environ["LANGSMITH_TRACING"] = os.environ["LANGCHAIN_TRACING_V2"] = "false"
    if args.mode == "real" and not args.confirm_test_checkout:
        parser.error(
            "Real mode requires a dedicated test checkout and reviewed storage paths; see docs/exp12.md"
        )
    sys.exit(run_report(args.mode, args.label))
