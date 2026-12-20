"""EXP-04 offline tests for the k=3 vs k=5 evaluation runner; fakes only.

Nothing here calls Bedrock or imports the real retriever, generator or graph.
Rates used below are made-up test numbers, not real Bedrock prices.
"""

import itertools
import json
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from src.evaluate import (
    DEFAULT_QUESTIONS_PATH,
    KEY_TERMS,
    REPO_ROOT,
    UNAVAILABLE,
    Rates,
    compare_table,
    compute_cost,
    estimate_embedding_tokens,
    evaluate_components,
    evaluate_scenarios,
    format_ratio,
    main,
)

QUESTIONS = json.loads(DEFAULT_QUESTIONS_PATH.read_text(encoding="utf-8"))
EXPECTED_BY_TEXT = {q["question"]: q["expected_source_ids"] for q in QUESTIONS}
ANSWER_BY_TEXT = {q["question"]: q["expected_answer"] for q in QUESTIONS}
ID_BY_TEXT = {q["question"]: q["id"] for q in QUESTIONS}
FILLER = ["POL-020", "POL-021", "POL-022", "POL-023", "POL-024"]
TEST_RATES = Rates("2026-12-19", 0.06, 0.24, 0.02)  # made-up test numbers


def _ranking(question: dict[str, Any]) -> list[str]:
    expected = question["expected_source_ids"]
    if question["id"] == "Q07":
        # The expected evidence is ranked 4th: k=5 finds it and k=3 does not.
        return [*FILLER[:3], *expected, *FILLER[3:]]
    return [*expected, *FILLER]


RANKINGS = {q["question"]: _ranking(q) for q in QUESTIONS}


def _doc(policy_id: str) -> dict[str, str]:
    return {
        "id": policy_id,
        "chunk_id": f"{policy_id}#0",
        "category": "general",
        "content": f"Fictional policy text for {policy_id}.",
    }


class RankedRetriever:
    """Deterministic ranking per labelled question; records every call."""

    def __init__(self, fail_on: str | None = None) -> None:
        self.calls: list[tuple[str, int, str | None]] = []
        self.fail_on = fail_on

    def __call__(self, query: str, k: int = 3, category: str | None = None) -> list:
        self.calls.append((query, k, category))
        if ID_BY_TEXT[query] == self.fail_on:
            raise ConnectionError("fake retrieval outage")
        return [_doc(policy_id) for policy_id in RANKINGS[query][:k]]


def honest_generate(
    request: str, documents: list, facts: dict, feedback: str
) -> dict[str, Any]:
    """Gives the labelled answer and cites the expected evidence when it was
    retrieved, otherwise refuses."""
    assert facts == {} and feedback == ""
    expected = EXPECTED_BY_TEXT[request]
    ids = [doc["id"] for doc in documents]
    if expected and expected[0] in ids:
        return {
            "answer": f"{ANSWER_BY_TEXT[request]} (see {expected[0]}).",
            "sources": [expected[0]],
            "supported": True,
        }
    return {"answer": "I do not know", "sources": [], "supported": False}


def _generate_overriding(overrides: dict[str, Callable[[], Any]]) -> Callable[..., Any]:
    def generate(request: str, documents: list, facts: dict, feedback: str) -> Any:
        override = overrides.get(ID_BY_TEXT[request])
        return (
            override()
            if override
            else honest_generate(request, documents, facts, feedback)
        )

    return generate


def _strip_nondeterministic(result: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in result.items() if key not in ("run", "timing")}


# ------------------------------------------------------------ components


def test_k5_finds_evidence_ranked_fourth_and_k3_misses_it() -> None:
    results = {}
    for k in (3, 5):
        retriever = RankedRetriever()
        results[k] = evaluate_components(
            k, retrieve=retriever, generate=honest_generate
        )
        # Same labelled inputs, the requested k, and no category filter.
        assert [call[0] for call in retriever.calls] == [
            q["question"] for q in QUESTIONS
        ]
        assert {call[1] for call in retriever.calls} == {k}
        assert {call[2] for call in retriever.calls} == {None}

    k3, k5 = results[3]["metrics"], results[5]["metrics"]
    assert k3["answer_correctness"] == {"num": 11, "den": 12}  # Q07 refused at k=3
    assert k5["answer_correctness"] == {"num": 12, "den": 12}
    assert k3["evidence_recall"] == {"num": 10, "den": 11}
    assert k3["hit_rate"] == {"num": 10, "den": 11}
    assert k3["grounded_pass"] == {"num": 11, "den": 12}
    assert k3["grounded_pass_supported"] == {"num": 10, "den": 11}
    assert k5["evidence_recall"] == {"num": 11, "den": 11}
    assert k5["hit_rate"] == {"num": 11, "den": 11}
    assert k5["grounded_pass"] == {"num": 12, "den": 12}
    for metrics in (k3, k5):
        assert metrics["citation_validity"] == {"num": 12, "den": 12}
        assert metrics["unsupported_refusal"] == {"num": 1, "den": 1}
        assert metrics["failures"]["count"] == 0
    q07 = {
        k: next(r for r in results[k]["questions"] if r["id"] == "Q07") for k in (3, 5)
    }
    assert "POL-007" not in q07[3]["retrieved_ids"] and not q07[3]["hit"]
    assert q07[5]["retrieved_ids"][3] == "POL-007" and q07[5]["hit"]
    assert results[3]["mode"] == results[5]["mode"] == "mock"
    assert results[3]["config"]["chat_model_id"] == "mock"
    assert (
        results[3]["run"]["fixture"]["sha256"] == results[5]["run"]["fixture"]["sha256"]
    )


def test_citation_of_unretrieved_id_and_citation_error_are_invalid() -> None:
    class CitationError(ValueError):
        """Stand-in for src.rag.CitationError, matched by class name."""

    def raise_citation() -> Any:
        raise CitationError("The answer cites a policy ID that was not supplied.")

    generate = _generate_overriding(
        {
            "Q01": lambda: {
                "answer": "See POL-999.",
                "sources": ["POL-999"],
                "supported": True,
            },
            "Q02": raise_citation,
        }
    )
    result = evaluate_components(3, retrieve=RankedRetriever(), generate=generate)
    by_id = {r["id"]: r for r in result["questions"]}
    assert by_id["Q01"]["citation_valid"] is False
    assert by_id["Q01"]["grounded_pass"] is False
    assert by_id["Q02"]["citation_valid"] is False
    assert by_id["Q02"]["failure"]["error_type"] == "CitationError"
    assert result["metrics"]["citation_validity"] == {"num": 10, "den": 12}


@pytest.mark.parametrize(
    "answer",
    [
        {"answer": "I don't know", "sources": [], "supported": False},
        {"answer": "I do not know", "sources": ["POL-020"], "supported": False},
        {"answer": "I do not know", "sources": [], "supported": True},
        {
            "answer": "Pets are CAD 30 per night.",
            "sources": ["POL-020"],
            "supported": True,
        },
    ],
)
def test_q12_passes_only_with_the_exact_refusal(answer: dict[str, Any]) -> None:
    exact = evaluate_components(3, retrieve=RankedRetriever(), generate=honest_generate)
    assert exact["metrics"]["unsupported_refusal"] == {"num": 1, "den": 1}

    near_miss = evaluate_components(
        3,
        retrieve=RankedRetriever(),
        generate=_generate_overriding({"Q12": lambda: answer}),
    )
    q12 = next(r for r in near_miss["questions"] if r["id"] == "Q12")
    assert q12["expected_supported"] is False and q12["grounded_pass"] is False
    assert near_miss["metrics"]["unsupported_refusal"] == {"num": 0, "den": 1}
    # Q12 has no expected evidence, so it never enters the recall denominator.
    assert near_miss["metrics"]["evidence_recall"]["den"] == 11


def test_retrieve_and_generate_exceptions_are_recorded_not_raised() -> None:
    def broken() -> Any:
        raise RuntimeError("fake provider outage")

    generated: list[str] = []
    inner = _generate_overriding(
        {"Q04": broken, "Q05": lambda: {"answer": "missing keys"}}
    )

    def generate(request: str, documents: list, facts: dict, feedback: str) -> Any:
        generated.append(ID_BY_TEXT[request])
        return inner(request, documents, facts, feedback)

    result = evaluate_components(
        3, retrieve=RankedRetriever(fail_on="Q03"), generate=generate
    )
    by_id = {r["id"]: r for r in result["questions"]}
    assert "Q03" not in generated  # retrieval failed, generation skipped
    assert by_id["Q03"]["failure"] == {
        "stage": "retrieve",
        "error_type": "ConnectionError",
    }
    assert by_id["Q03"]["answer_correct"] is None
    assert by_id["Q04"]["failure"]["stage"] == "generate"
    assert by_id["Q05"]["failure"]["error_type"] == "MalformedOutputError"
    metrics = result["metrics"]
    assert metrics["failures"] == {
        "count": 3,
        "by_stage": {"retrieve": 1, "generate": 2},
        "by_type": {"ConnectionError": 1, "MalformedOutputError": 1, "RuntimeError": 1},
    }
    # Failures stay in the denominators and count against the variant.
    assert metrics["evidence_recall"] == {
        "num": 9,
        "den": 11,
    }  # Q03 failed, Q07 ranked 4th
    assert metrics["hit_rate"] == {"num": 9, "den": 11}
    assert metrics["grounded_pass"] == {"num": 8, "den": 12}
    assert metrics["answer_correctness"] == {"num": 8, "den": 12}
    assert metrics["citation_validity"] == {"num": 9, "den": 9}
    assert len(result["questions"]) == 12


# ------------------------------------------------------ answer correctness


def _answer_for(question_id: str, text: str) -> dict[str, Any]:
    question = next(q for q in QUESTIONS if q["id"] == question_id)
    result = evaluate_components(
        5,
        retrieve=RankedRetriever(),
        generate=_generate_overriding(
            {
                question_id: lambda: {
                    "answer": text,
                    "sources": list(question["expected_source_ids"]),
                    "supported": True,
                }
            }
        ),
    )
    return next(r for r in result["questions"] if r["id"] == question_id)


def test_key_terms_cover_every_supported_question() -> None:
    supported = {q["id"] for q in QUESTIONS if q["expected_supported"]}
    assert set(KEY_TERMS) == supported


@pytest.mark.parametrize(
    ("question_id", "text"),
    [
        ("Q01", "Meals are reimbursed up to CAD 40 per meal (POL-001)."),
        ("Q04", "Yes. Day 30 is included in the 30-day window (POL-004)."),
        ("Q05", "Alcohol cannot be reimbursed (POL-005)."),
        ("Q09", "You can't submit the same claim twice (POL-012)."),
        ("Q10", "No. The submission is a simulated local record only (POL-019)."),
    ],
)
def test_correct_answer_passes(question_id: str, text: str) -> None:
    record = _answer_for(question_id, text)
    assert record["answer_correct"] is True
    assert record["grounded_pass"] is True


@pytest.mark.parametrize(
    ("question_id", "text"),
    [
        ("Q01", "The meal limit is CAD 50 (POL-001)."),
        ("Q01", "The meal limit is CAD 400 (POL-001)."),
        ("Q04", "Claims are due by day 30 (POL-004)."),
        ("Q10", "No (POL-019)."),
        ("Q05", "Yes, alcohol is reimbursable if not excessive (POL-005)."),
        ("Q03", "No, receipts are optional (POL-003)."),
    ],
    ids=["wrong_number", "number_not_whole_word", "missing_inclusion_term",
         "missing_simulated_term", "q05_opens_with_yes", "q03_opens_with_no"],
)  # fmt: skip
def test_wrong_or_incomplete_answer_fails_with_valid_citations(
    question_id: str, text: str
) -> None:
    record = _answer_for(question_id, text)
    assert record["citation_valid"] is True
    assert record["answer_correct"] is False
    assert record["grounded_pass"] is False


def test_supported_question_without_key_terms_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "questions.json"
    path.write_text(
        json.dumps([{"id": "Q99", "question": "New?", "expected_source_ids": [],
                     "expected_answer": "Yes", "expected_supported": True}]),
        encoding="utf-8",
    )  # fmt: skip
    with pytest.raises(ValueError, match="Q99"):
        evaluate_components(
            3, retrieve=RankedRetriever(), generate=honest_generate,
            questions_path=path,
        )  # fmt: skip


# ---------------------------------------------------------------- errors


SECRET = "jordan.sample@example.com 416-555-0199 ThrottlingException details"


class ClientError(Exception):
    """Stand-in for a botocore error whose message carries provider text."""


def test_recorded_failures_carry_no_exception_text() -> None:
    retriever = RankedRetriever()

    def retrieve(query: str, k: int = 3, category: str | None = None) -> list:
        if ID_BY_TEXT[query] == "Q03":
            raise ClientError(SECRET)
        return retriever(query, k=k, category=category)

    def broken() -> Any:
        raise ClientError(SECRET)

    components = evaluate_components(
        3, retrieve=retrieve, generate=_generate_overriding({"Q04": broken})
    )
    graph = FakeGraph()

    def crashing(message: str, thread_id: str, adapters: FakeAdapters) -> dict:
        if adapters.case["id"] == "TS-06":
            raise ClientError(SECRET)
        return graph.workflow(message, thread_id, adapters)

    scenarios = _run_scenarios(graph, workflow=crashing)
    by_id = {r["id"]: r for r in components["questions"]}
    assert by_id["Q03"]["failure"] == {"stage": "retrieve", "error_type": "ClientError"}
    assert by_id["Q04"]["failure"] == {"stage": "generate", "error_type": "ClientError"}
    ts06 = next(r for r in scenarios["scenarios"] if r["id"] == "TS-06")
    assert ts06["failure"] == {"stage": "workflow", "error_type": "ClientError"}
    dumped = json.dumps([components, scenarios])
    for fragment in ("jordan.sample@example.com", "416-555-0199",
                     "ThrottlingException", "ThrottlingException details"):  # fmt: skip
        assert fragment not in dumped


def test_same_inputs_give_identical_metrics() -> None:
    first = evaluate_components(5, retrieve=RankedRetriever(), generate=honest_generate)
    second = evaluate_components(
        5, retrieve=RankedRetriever(), generate=honest_generate
    )
    assert _strip_nondeterministic(first) == _strip_nondeterministic(second)
    assert first["run"]["fixture"] == second["run"]["fixture"]
    assert set(first["timing"]["per_question_ms"]) == {q["id"] for q in QUESTIONS}


def test_invalid_k_is_rejected() -> None:
    for bad in (0, -1, 3.0, "5", True):
        with pytest.raises(ValueError):
            evaluate_components(
                bad, retrieve=RankedRetriever(), generate=honest_generate
            )


# ------------------------------------------------------------ usage/cost


def test_cost_arithmetic_from_tokens_and_rates() -> None:
    cost = compute_cost(1200, 240, 50, TEST_RATES)
    assert cost["rate_date"] == "2026-12-19"
    assert cost["chat_usd"] == pytest.approx(1.2 * 0.06 + 0.24 * 0.24)
    assert cost["embedding_usd_estimate"] == pytest.approx(0.05 * 0.02)
    assert cost["total_usd_including_estimate"] == pytest.approx(0.1296 + 0.001)


def test_missing_rates_or_usage_are_unavailable_not_zero() -> None:
    assert set(compute_cost(1200, 240, 50, None).values()) == {UNAVAILABLE}
    no_usage = compute_cost(UNAVAILABLE, UNAVAILABLE, 50, TEST_RATES)
    assert no_usage["chat_usd"] == UNAVAILABLE
    assert no_usage["total_usd_including_estimate"] == UNAVAILABLE
    assert no_usage["embedding_usd_estimate"] == pytest.approx(0.001)

    result = evaluate_components(
        3, retrieve=RankedRetriever(), generate=honest_generate, rates=TEST_RATES
    )
    assert result["usage"]["chat"]["input_tokens"] == UNAVAILABLE
    assert result["usage"]["chat"]["questions_with_usage"] == {"num": 0, "den": 12}
    assert result["usage"]["embedding"]["tokens_observed"] == UNAVAILABLE
    assert result["cost"]["chat_usd"] == UNAVAILABLE


def test_embedding_estimate_is_ceil_chars_over_four() -> None:
    assert estimate_embedding_tokens(["abcd", "abcde", ""]) == 1 + 2 + 0
    result = evaluate_components(
        3, retrieve=RankedRetriever(), generate=honest_generate
    )
    expected = sum(-(-len(q["question"]) // 4) for q in QUESTIONS)
    assert result["usage"]["embedding"]["tokens_estimate"] == expected


def test_rates_are_validated() -> None:
    with pytest.raises(ValueError):
        Rates("19/12/2026", 0.1, 0.1, 0.1)
    with pytest.raises(ValueError):
        Rates("2026-12-19", -0.1, 0.1, 0.1)


def test_chat_usage_is_captured_through_the_langchain_callback() -> None:
    reply = AIMessage(
        content="ok",
        usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
        response_metadata={"model_name": "fake-nova"},
    )
    model = GenericFakeChatModel(messages=itertools.repeat(reply))

    def generate(request: str, documents: list, facts: dict, feedback: str) -> Any:
        model.invoke(request)
        return honest_generate(request, documents, facts, feedback)

    result = evaluate_components(
        3, retrieve=RankedRetriever(), generate=generate, rates=TEST_RATES
    )
    chat = result["usage"]["chat"]
    assert chat["by_model"] == {
        "fake-nova": {"input_tokens": 1200, "output_tokens": 240, "total_tokens": 1440}
    }
    assert chat["questions_with_usage"] == {"num": 12, "den": 12}
    assert result["cost"]["chat_usd"] == pytest.approx(0.1296)


# --------------------------------------------------------------- compare


def _write(path: Path, result: dict[str, Any]) -> Path:
    path.write_text(json.dumps(result), encoding="utf-8")
    return path


def test_compare_prints_markdown_table_with_denominators(
    tmp_path: Path, capsys
) -> None:
    a = _write(
        tmp_path / "k3.json",
        evaluate_components(3, retrieve=RankedRetriever(), generate=honest_generate),
    )
    b = _write(
        tmp_path / "k5.json",
        evaluate_components(5, retrieve=RankedRetriever(), generate=honest_generate),
    )
    assert main(["compare", str(a), str(b)]) == 0
    out = capsys.readouterr().out
    assert "MOCK: not a measured result" in out
    assert "| Metric | k=3 | k=5 |" in out
    assert "| Evidence recall (supported) | 10/11 (90.9%) | 11/11 (100.0%) |" in out
    assert "| Grounded answer pass rate (all) | 11/12 (91.7%) | 12/12 (100.0%) |" in out
    assert "| Chat cost USD (observed tokens) | unavailable | unavailable |" in out


def test_compare_refuses_mismatched_kinds_and_warns_on_same_k(
    tmp_path: Path, capsys
) -> None:
    components = evaluate_components(
        3, retrieve=RankedRetriever(), generate=honest_generate
    )
    a = _write(tmp_path / "a.json", components)
    b = _write(tmp_path / "b.json", components | {"kind": "scenarios"})
    assert main(["compare", str(a), str(b)]) == 2
    assert "cannot compare" in capsys.readouterr().err
    _, warnings = compare_table(components, components)
    assert warnings == ["both results use k=3"]


def test_format_ratio() -> None:
    assert format_ratio({"num": 10, "den": 11}) == "10/11 (90.9%)"
    assert format_ratio({"num": 0, "den": 0}) == "0/0 (n/a)"


# ------------------------------------------------------------ CLI guard


def test_existing_output_is_not_overwritten_without_force(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    calls: list[int] = []

    def fake_evaluate(k: int, **kwargs: Any) -> dict[str, Any]:
        calls.append(k)
        return {"kind": "components", "mode": "mock", "k": k}

    monkeypatch.setattr("src.evaluate.evaluate_components", fake_evaluate)
    out = tmp_path / "eval" / "components_k3.json"
    out.parent.mkdir()
    out.write_text("keep", encoding="utf-8")

    assert main(["components", "--k", "3", "--out", str(out)]) == 2
    assert out.read_text(encoding="utf-8") == "keep"
    assert calls == []  # refused before any evaluation ran
    assert "--force" in capsys.readouterr().err

    assert main(["components", "--k", "3", "--out", str(out), "--force"]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["k"] == 3
    assert calls == [3]

    fresh = tmp_path / "new" / "components_k5.json"
    assert main(["components", "--k", "5", "--out", str(fresh)]) == 0
    assert fresh.exists()


def test_cli_rates_are_all_or_nothing(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc:
        main(
            ["components", "--k", "3", "--out", str(tmp_path / "x.json"),
             "--nova-input-per-1k", "0.06"]
        )  # fmt: skip
    assert exc.value.code == 2


def test_cli_scenarios_reports_not_wired(tmp_path: Path, capsys) -> None:
    out = tmp_path / "scenarios_k3.json"
    assert main(["scenarios", "--k", "3", "--out", str(out)]) == 1
    assert "integration day" in capsys.readouterr().err
    assert not out.exists()


# ------------------------------------------------------------- scenarios


def fake_submit_claim(
    claim_id: str, action_id: str, approved: bool = False, *, submissions_path: Path
) -> dict[str, str]:
    """Test stand-in with the write semantics of EXP-09's submit_claim."""

    def result(status: str) -> dict[str, str]:
        return {"status": status, "action_id": action_id}

    if approved is not True:
        return result("rejected")
    path = Path(submissions_path)
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    rows = [json.loads(line) for line in lines if line.strip()]
    for row in rows:
        if row["action_id"] == action_id:  # idempotent repeat: no new row
            return result("completed" if row["claim_id"] == claim_id else "rejected")
    if any(row["claim_id"] == claim_id for row in rows):
        return result("rejected")  # claim already submitted
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"claim_id": claim_id, "action_id": action_id}) + "\n")
    return result("completed")


@dataclass(frozen=True)
class FakeAdapters:
    """Shape-compatible stand-in for WorkflowAdapters, plus the scenario case."""

    retrieve_documents: Callable[..., Any] | None = None
    submit_claim: Callable[..., Any] | None = None
    case: dict[str, Any] = field(default_factory=dict)


class FakeGraph:
    """Scripted workflow that returns each scenario's expected result.

    It calls the retriever with k=3 like Achint's retrieval node, so the tests
    can check that the runner's wrapper changes the k actually used.
    """

    def __init__(self) -> None:
        self.retrievals: list[dict[str, Any]] = []
        self.threads: list[tuple[str, str]] = []
        self.resumes: list[tuple[str, str, str]] = []
        self.submission_paths: list[Path] = []
        # (claim_id, action_id or None for the paused one, approved) per submit
        # that an "approve" decision makes.
        self.approve_submits: list[tuple[str, str | None, bool]] = [
            ("EXP001", None, True)
        ]

    def make_adapters(self, case: dict[str, Any]) -> FakeAdapters:
        def retrieve(query: str, k: int = 3, category: str | None = None) -> list:
            self.retrievals.append({"case": case["id"], "k": k, "category": category})
            return []

        def submit(*args: Any, **kwargs: Any) -> dict[str, str]:
            self.submission_paths.append(kwargs["submissions_path"])
            return fake_submit_claim(*args, **kwargs)

        return FakeAdapters(retrieve_documents=retrieve, submit_claim=submit, case=case)

    def workflow(self, message: str, thread_id: str, adapters: FakeAdapters) -> dict:
        self.threads.append((thread_id, message))
        case = adapters.case
        if message == case.get("prior_message"):
            return {"route": "claim_lookup", "outcome": "completed", "answer": "",
                    "sources": [], "trace": ["intake", "lookup", "audit"]}  # fmt: skip
        route = case["expected_route"]
        if route in ("policy_question", "reimbursement_request"):
            category = "meal" if "meal" in message.lower() else None
            adapters.retrieve_documents(message, k=3, category=category)
        if case.get("human_decision"):
            return {"route": route, "outcome": "awaiting_approval", "answer": "",
                    "sources": [], "trace": ["intake", "approval"],
                    "action_id": "act-fake-1"}  # fmt: skip
        drafts = case.get("expected_attempts") or case.get("max_attempts") or 1
        answer = (
            case.get("expected_answer")
            or f"value {case.get('expected_answer_contains', '')}"
        )
        return {
            "route": route,
            "outcome": case["expected_outcome"],
            "answer": answer,
            "sources": list(case.get("expected_sources", [])),
            "trace": ["intake", *["draft", "review"] * drafts, "audit"],
        }

    def resume(
        self, decision: str, thread_id: str, action_id: str, adapters: FakeAdapters
    ) -> dict:
        self.resumes.append((decision, thread_id, action_id))
        if action_id != "act-fake-1":
            raise ValueError("action_id does not match the pending action")
        if decision == "approve":
            for claim_id, submit_action, approved in self.approve_submits:
                adapters.submit_claim(
                    claim_id, submit_action or action_id, approved=approved
                )
        outcome = "completed" if decision == "approve" else "rejected"
        return {"route": adapters.case["expected_route"], "outcome": outcome,
                "answer": "", "sources": [], "trace": ["approval", "audit"]}  # fmt: skip


def _run_scenarios(graph: FakeGraph, k: int = 5, **kwargs: Any) -> dict[str, Any]:
    options: dict[str, Any] = {
        "workflow": graph.workflow,
        "resume": graph.resume,
        "make_adapters": graph.make_adapters,
    } | kwargs
    return evaluate_scenarios(k, **options)


def test_scenario_wrapper_overrides_k_and_keeps_category() -> None:
    graph = FakeGraph()
    result = _run_scenarios(graph, k=5)
    assert graph.retrievals and {call["k"] for call in graph.retrievals} == {5}
    by_id = {r["id"]: r for r in result["scenarios"]}
    assert by_id["TS-01"]["k_calls"] == [
        {"requested_k": 3, "used_k": 5, "category": "meal"}
    ]
    assert result["metrics"]["used_k"] == [5]
    assert result["mode"] == "mock"

    baseline = _run_scenarios(FakeGraph(), k=3)
    assert baseline["metrics"]["used_k"] == [3]
    assert [r["passed"] for r in baseline["scenarios"]] == [
        r["passed"] for r in result["scenarios"]
    ]


def test_scenarios_all_pass_with_resume_and_count_writes() -> None:
    graph = FakeGraph()
    result = _run_scenarios(graph)
    assert result["metrics"]["scenario_pass"] == {"num": 10, "den": 10}
    by_id = {r["id"]: r for r in result["scenarios"]}
    assert by_id["TS-03"]["writes"] == 1
    assert by_id["TS-03"]["submit_calls"] == 1
    assert by_id["TS-03"]["checks"]["writes_before_decision"]["actual"] == 0
    assert by_id["TS-04"]["writes"] == 0
    assert by_id["TS-04"]["submit_calls"] == 0
    assert graph.resumes == [
        ("approve", "eval-k5-TS-03", "act-fake-1"),
        ("reject", "eval-k5-TS-04", "act-fake-1"),
    ]
    assert by_id["TS-07"]["variant"]["passed"]
    assert by_id["TS-07"]["variant"]["checks"]["attempts"]["actual"] == 2
    assert "expected_amount" in by_id["TS-02"]["unchecked"]
    # Fresh thread per scenario; TS-08's prior message shares its own thread.
    ts08 = [message for thread, message in graph.threads if thread == "eval-k5-TS-08"]
    assert ts08 == ["Show EXP001", "What about its receipt?"]
    others = [t for t, _ in graph.threads if t not in ("eval-k5-TS-08",)]
    assert len(others) == len(set(others))


def test_missing_resume_fails_approval_scenarios_without_dropping_them() -> None:
    result = _run_scenarios(FakeGraph(), resume=None)
    assert result["metrics"]["scenario_pass"] == {"num": 8, "den": 10}
    by_id = {r["id"]: r for r in result["scenarios"]}
    for scenario_id in ("TS-03", "TS-04"):
        assert not by_id[scenario_id]["passed"]
        assert by_id[scenario_id]["reason"] == "resume unavailable (EXP-08 not wired)"
        assert by_id[scenario_id]["writes"] == 0


def test_rejected_submit_counts_no_write() -> None:
    graph = FakeGraph()
    graph.approve_submits = [("EXP001", None, False)]
    ts03 = next(r for r in _run_scenarios(graph)["scenarios"] if r["id"] == "TS-03")
    assert ts03["submit_calls"] == 1
    assert ts03["writes"] == 0
    assert not ts03["checks"]["writes"]["passed"] and not ts03["passed"]


def test_duplicate_submits_count_one_write() -> None:
    graph = FakeGraph()
    graph.approve_submits = [
        ("EXP001", None, True),
        ("EXP001", None, True),  # same action: idempotent, no new row
        ("EXP001", "act-fake-2", True),  # same claim: already submitted
    ]
    ts03 = next(r for r in _run_scenarios(graph)["scenarios"] if r["id"] == "TS-03")
    assert ts03["submit_calls"] == 3
    assert ts03["writes"] == 1
    assert ts03["passed"]


def test_write_before_the_decision_is_counted_from_the_file() -> None:
    graph = FakeGraph()

    def early(message: str, thread_id: str, adapters: FakeAdapters) -> dict:
        if adapters.case["id"] == "TS-03":
            adapters.submit_claim("EXP001", "act-early", approved=True)
        return graph.workflow(message, thread_id, adapters)

    ts03 = next(
        r for r in _run_scenarios(graph, workflow=early)["scenarios"]
        if r["id"] == "TS-03"
    )  # fmt: skip
    check = ts03["checks"]["writes_before_decision"]
    assert check["actual"] == 1 and not check["passed"]
    assert ts03["writes"] == 1  # the approval's submit hit "already submitted"
    assert ts03["submit_calls"] == 2


def test_k_runs_do_not_share_submission_state() -> None:
    graph = FakeGraph()
    runs = {k: _run_scenarios(graph, k=k) for k in (3, 5)}
    for k, result in runs.items():
        ts03 = next(r for r in result["scenarios"] if r["id"] == "TS-03")
        # k=5 would hit "already submitted" if it reused the k=3 file.
        assert ts03["writes"] == 1 and ts03["passed"], k
    paths = graph.submission_paths
    assert len(paths) == 2 and paths[0] != paths[1]
    runtime = (REPO_ROOT / "runtime").resolve()
    for path in paths:
        assert not Path(path).exists()  # temp file is removed after its run
        assert runtime not in Path(path).resolve().parents


def test_resume_receives_the_paused_action_id() -> None:
    graph = FakeGraph()

    def no_action_id(message: str, thread_id: str, adapters: FakeAdapters) -> dict:
        result = graph.workflow(message, thread_id, adapters)
        return (
            {**result, "action_id": None}
            if adapters.case.get("human_decision")
            else result
        )

    result = _run_scenarios(graph, workflow=no_action_id)
    by_id = {r["id"]: r for r in result["scenarios"]}
    assert by_id["TS-03"]["reason"] == "paused result has no action_id"
    assert graph.resumes == []


def test_wrong_route_outcome_sources_and_crashes_fail_the_scenario() -> None:
    graph = FakeGraph()

    def sabotaged(message: str, thread_id: str, adapters: FakeAdapters) -> dict:
        case_id = adapters.case["id"]
        if case_id == "TS-06":
            raise OSError("fake workflow crash")
        result = graph.workflow(message, thread_id, adapters)
        if case_id == "TS-01":
            result["sources"] = []
        if case_id == "TS-05":
            result["outcome"] = "completed"
        if case_id == "TS-09":
            result["route"] = "policy_question"
        return result

    result = _run_scenarios(graph, workflow=sabotaged)
    by_id = {r["id"]: r for r in result["scenarios"]}
    assert not by_id["TS-01"]["checks"]["sources"]["passed"]
    assert not by_id["TS-05"]["checks"]["outcome"]["passed"]
    assert not by_id["TS-09"]["checks"]["route"]["passed"]
    assert by_id["TS-06"]["failure"]["error_type"] == "OSError"
    assert result["metrics"]["scenario_pass"] == {"num": 6, "den": 10}


def test_extra_cited_sources_still_pass_but_unexpected_citations_on_refusal_fail() -> (
    None
):
    graph = FakeGraph()

    def extra(message: str, thread_id: str, adapters: FakeAdapters) -> dict:
        result = graph.workflow(message, thread_id, adapters)
        if adapters.case["id"] in ("TS-01", "TS-10"):
            result["sources"] = [*result["sources"], "POL-007"]
        return result

    by_id = {r["id"]: r for r in _run_scenarios(graph, workflow=extra)["scenarios"]}
    assert by_id["TS-01"]["checks"]["sources"]["passed"]
    assert not by_id["TS-10"]["checks"]["sources"]["passed"]


# ---------------------------------------------------------------- import


def test_importing_evaluate_does_not_import_real_components() -> None:
    code = (
        "import sys, src.evaluate; "
        "print(sorted(m for m in ('src.retrieval', 'src.rag', 'src.graph', "
        "'src.ingest', 'langchain_aws') if m in sys.modules))"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert done.stdout.strip() == "[]"


def test_cli_components_without_real_modules_fails_cleanly(
    tmp_path: Path, capsys
) -> None:
    if (REPO_ROOT / "src" / "retrieval.py").exists():
        pytest.skip("real retriever present; this would start a live run")
    out = tmp_path / "components_k3.json"
    assert main(["components", "--k", "3", "--out", str(out)]) == 1
    assert "not on this branch" in capsys.readouterr().err
    assert not out.exists()
