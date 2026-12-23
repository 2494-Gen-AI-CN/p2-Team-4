"""EXP-04 offline tests for the k=3 vs k=5 evaluation runner; fakes only.

Nothing here calls Bedrock. Most tests use no real retriever, generator or graph.
The last section runs the real graph with fake models. It needs ``src.runtime``, so
it is skipped on feature/exp-04 alone and runs once the branches are integrated.
Rates and token counts below are made-up test numbers, not real Bedrock usage.
"""

import copy
import importlib
import itertools
import json
import re
import socket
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
    AWS_SETTINGS,
    DEFAULT_QUESTIONS_PATH,
    DEFAULT_SCENARIOS_PATH,
    KEY_TERMS,
    MODEL_PIECES,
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


@pytest.fixture(autouse=True)
def no_aws_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without these no test can start a live run, even with the real modules."""
    for name in AWS_SETTINGS:
        monkeypatch.delenv(name, raising=False)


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


EXACT_LIMITS = [("Q01", "40", "POL-001"), ("Q02", "200", "POL-002")]


@pytest.mark.parametrize(("question_id", "limit", "source"), EXACT_LIMITS)
@pytest.mark.parametrize(
    "amount",
    ["CAD {}", "CAD {}.00", "${}", "{} CAD", "CAD ${}", "CA${}", "**CAD {}**", "CAD{}",
     "{} dollars", "CAD {}, or ${}.00,"],
)  # fmt: skip
def test_the_exact_limit_is_accepted(
    question_id: str, limit: str, source: str, amount: str
) -> None:
    text = f"The limit is {amount.replace('{}', limit)} for 1 night or meal ({source})."
    assert _answer_for(question_id, text)["grounded_pass"] is True


@pytest.mark.parametrize(("question_id", "limit", "source"), EXACT_LIMITS)
@pytest.mark.parametrize(
    "amount",
    ["CAD {}.01", "${}.01", "{}.01 CAD", "CAD 1,0{}", "1,0{} CAD", "CAD 1{}", "CAD {}0",
     "CAD -{}", "CAD {}k", "US${}", "USD {}", "{} USD", "\u20ac{}", "{}", "forty",
     "CAD {} or CAD 50", "CAD {}, but $65 with approval", "CAD {} to 250", "CAD {}-250",
     "30-{} CAD", "CAD {} $50"],
)  # fmt: skip
def test_any_other_amount_is_rejected(
    question_id: str, limit: str, source: str, amount: str
) -> None:
    text = f"The limit is {amount.replace('{}', limit)} ({source})."
    record = _answer_for(question_id, text)
    assert record["citation_valid"] is True
    assert record["answer_correct"] is False
    assert record["grounded_pass"] is False


def test_a_day_count_next_to_an_amount_is_not_a_second_amount() -> None:
    text = "The limit is CAD 40 and 30 days is the deadline (POL-001)."
    assert _answer_for("Q01", text)["answer_correct"] is True


@pytest.mark.parametrize(
    ("text", "correct"),
    [
        ("Yes, day 30 is included.", True),
        ("Yes. Claims within 30 days are accepted, and the 30th day is included.", True),
        ("Yes, within 30 calendar days, for claims up to CAD 40.", True),
        ("Yes, within 30.5 days.", False),
        ("Yes, within 130 days.", False),
        ("Yes, within 1,030 days.", False),
        ("Yes, within 31 days.", False),
        ("Yes, within 30 days, or within 60 days with approval.", False),
        ("Yes, within 30 to 45 days.", False),
        ("Yes, it is included up to CAD 30.", False),
        ("Yes, within thirty days.", False),
    ],
)  # fmt: skip
def test_q04_needs_exactly_30_days(text: str, correct: bool) -> None:
    assert _answer_for("Q04", text)["answer_correct"] is correct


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
    # Plain functions: whether they called a model cannot be seen, so not zero.
    chat = result["usage"]["chat"]
    assert chat["input_tokens"] == UNAVAILABLE and not chat["complete"]
    assert chat["observed_subtotal"]["input_tokens"] == UNAVAILABLE
    assert chat["questions"] == {"reported": 0, "known_zero": 0, "unknown": 12}
    assert result["usage"]["embedding"]["tokens_observed"] == UNAVAILABLE
    assert result["cost"]["chat_usd"] == UNAVAILABLE


def test_embedding_estimate_is_ceil_chars_over_four() -> None:
    assert estimate_embedding_tokens(["abcd", "abcde", ""]) == 1 + 2 + 0
    result = evaluate_components(
        3, retrieve=RankedRetriever(), generate=honest_generate
    )
    expected = sum(-(-len(q["question"]) // 4) for q in QUESTIONS)
    assert result["usage"]["embedding"]["tokens_estimate"] == expected


def test_rate_date_is_validated() -> None:
    with pytest.raises(ValueError):
        Rates("19/12/2026", 0.1, 0.1, 0.1)


@pytest.mark.parametrize("position", [0, 1, 2])
@pytest.mark.parametrize(
    "bad", [float("inf"), float("-inf"), float("nan"), -0.1, -1, True, False, "0.1", None]
)  # fmt: skip
def test_invalid_rates_are_rejected(position: int, bad: Any) -> None:
    values: list[Any] = [0.1, 0.1, 0.1]
    values[position] = bad
    with pytest.raises(ValueError, match="per_1k"):
        Rates("2026-12-19", *values)


@pytest.mark.parametrize("good", [0, 0.0, 0.00006, 3])
def test_zero_and_positive_rates_are_accepted(good: float) -> None:
    cost = compute_cost(1000, 1000, 1000, Rates("2026-12-19", good, good, good))
    assert cost["total_usd_including_estimate"] == pytest.approx(3 * good)


@pytest.mark.parametrize("bad", ["inf", "-inf", "nan", "-0.1", "True"])
def test_cli_rejects_invalid_rates(tmp_path: Path, bad: str) -> None:
    out = tmp_path / "x.json"
    with pytest.raises(SystemExit) as exc:
        main(
            ["components", "--k", "3", "--out", str(out), "--rate-date", "2026-12-19",
             f"--nova-input-per-1k={bad}", "--nova-output-per-1k=0.1",
             "--titan-per-1k=0.1"]
        )  # fmt: skip
    assert exc.value.code == 2
    assert not out.exists()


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
    assert chat["complete"] is True
    assert (chat["input_tokens"], chat["output_tokens"]) == (1200, 240)
    assert chat["observed_subtotal"]["by_model"] == {
        "fake-nova": {"input_tokens": 1200, "output_tokens": 240, "total_tokens": 1440}
    }
    assert chat["questions"] == {"reported": 12, "known_zero": 0, "unknown": 0}
    assert result["cost"]["chat_usd"] == pytest.approx(0.1296)
    assert result["cost"]["chat_usd_observed_subtotal"] == pytest.approx(0.1296)


def _reply(with_usage: bool, model_name: str | None = "fake-nova") -> AIMessage:
    usage = {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}
    return AIMessage(
        content="ok",
        usage_metadata=usage if with_usage else None,
        response_metadata={"model_name": model_name} if model_name else {},
    )


def _generate_with_calls(replies: dict[str, list[Any]], default: list[Any]) -> Any:
    """Call a fake chat model once per listed reply; an exception fails that call."""

    def generate(request: str, documents: list, facts: dict, feedback: str) -> Any:
        planned = replies.get(ID_BY_TEXT[request], default)
        for reply in planned:
            GenericFakeChatModel(
                messages=iter([reply] if isinstance(reply, AIMessage) else [])
            ).invoke(request)
        return honest_generate(request, documents, facts, feedback)

    return generate


def _usage_of(result: dict[str, Any], question_id: str) -> str:
    return next(r for r in result["questions"] if r["id"] == question_id)["usage"]


def test_usage_from_one_of_twelve_calls_is_a_subtotal_not_the_run_cost() -> None:
    generate = _generate_with_calls({"Q01": [_reply(True)]}, [_reply(False)])
    result = evaluate_components(
        3, retrieve=RankedRetriever(), generate=generate, rates=TEST_RATES
    )
    chat, cost = result["usage"]["chat"], result["cost"]
    assert chat["questions"] == {"reported": 1, "known_zero": 0, "unknown": 11}
    assert chat["complete"] is False
    assert chat["input_tokens"] == chat["output_tokens"] == UNAVAILABLE
    assert chat["observed_subtotal"]["input_tokens"] == 100
    assert chat["observed_subtotal"]["output_tokens"] == 20
    assert cost["chat_usd_observed_subtotal"] == pytest.approx(0.0108)
    assert cost["chat_usd"] == UNAVAILABLE
    assert cost["total_usd_including_estimate"] == UNAVAILABLE

    table, _ = compare_table(result, result)
    assert "| Chat cost USD (observed subtotal) | 0.0108 (partial) |" in table
    assert "| Total cost USD (includes estimate) | unavailable |" in table


def test_failed_call_is_unknown_and_an_uncalled_model_is_a_known_zero() -> None:
    # Q02: the call fails. Q04: a second call in the same question reports nothing.
    generate = _generate_with_calls(
        {"Q02": [RuntimeError("fails")], "Q04": [_reply(True), _reply(False)]},
        [_reply(True)],
    )
    result = evaluate_components(
        3, retrieve=RankedRetriever(fail_on="Q03"), generate=generate, rates=TEST_RATES
    )
    q02 = next(r for r in result["questions"] if r["id"] == "Q02")
    assert q02["failure"]["stage"] == "generate"
    assert (q02["model_calls_started"], q02["model_calls_with_usage"]) == (1, 0)
    assert _usage_of(result, "Q02") == _usage_of(result, "Q04") == "unknown"
    assert _usage_of(result, "Q03") == "known_zero"  # retrieval failed first
    chat = result["usage"]["chat"]
    assert chat["questions"] == {"reported": 9, "known_zero": 1, "unknown": 2}
    assert chat["observed_subtotal"]["input_tokens"] == 1000  # 9 plus Q04's first


def test_known_zero_questions_keep_the_run_cost_complete() -> None:
    generate = _generate_with_calls({}, [_reply(True)])
    result = evaluate_components(
        3, retrieve=RankedRetriever(fail_on="Q03"), generate=generate, rates=TEST_RATES
    )
    chat = result["usage"]["chat"]
    assert chat["complete"] is True and chat["input_tokens"] == 1100
    assert result["cost"]["chat_usd"] == pytest.approx(1.1 * 0.06 + 0.22 * 0.24)

    def nothing(query: str, k: int = 3, category: str | None = None) -> list:
        return []

    empty = evaluate_components(
        3, retrieve=nothing, generate=honest_generate, rates=TEST_RATES
    )
    assert empty["usage"]["chat"]["questions"]["known_zero"] == 12
    assert empty["usage"]["chat"]["input_tokens"] == 0
    assert empty["cost"]["chat_usd"] == 0


def test_usage_without_a_model_name_is_still_counted() -> None:
    generate = _generate_with_calls({}, [_reply(True, model_name=None)])
    result = evaluate_components(3, retrieve=RankedRetriever(), generate=generate)
    assert result["usage"]["chat"]["input_tokens"] == 1200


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
    assert "| Chat cost USD (whole run) | unavailable | unavailable |" in out
    assert "NOT A CONTROLLED COMPARISON" not in out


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


HASH_A, HASH_B = "a" * 64, "b" * 64
CONTROL_CHANGES = [
    (("run", "fixture", "sha256"), "labelled fixture"),
    (("controls", "corpus_sha256"), "corpus"),
    (("controls", "prompt_sha256"), "prompts"),
    (("controls", "embedding_fingerprint"), "embedding fingerprint"),
    (("controls", "generation_settings"), "generation settings"),
    (("config", "chat_model_id"), "chat model"),
    (("config", "embedding_model_id"), "embedding model"),
    (("config", "region"), "region"),
    (("config", "model_calls"), "real or faked models"),
    (("mode",), "mode"),
]


@pytest.fixture(scope="module", params=["components", "scenarios"])
def report_pair(request: pytest.FixtureRequest) -> list[dict[str, Any]]:
    """A k=3 and a k=5 report of one type, with every control the same."""
    if request.param == "scenarios":
        return [_run_scenarios(FakeGraph(), k=k) for k in (3, 5)]
    return [
        evaluate_components(k, retrieve=RankedRetriever(), generate=honest_generate)
        for k in (3, 5)
    ]


def _compare_files(
    tmp_path: Path, pair: list[dict[str, Any]], capsys: pytest.CaptureFixture[str]
) -> tuple[int, str, str]:
    paths = [str(_write(tmp_path / f"{i}.json", r)) for i, r in enumerate(pair)]
    capsys.readouterr()
    code = main(["compare", *paths])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.mark.parametrize("change", ["differs", "missing in one", "missing in both"])
@pytest.mark.parametrize(("path", "label"), CONTROL_CHANGES)
def test_a_control_that_does_not_match_stops_the_comparison(
    tmp_path: Path, capsys, report_pair, path: tuple[str, ...], label: str, change: str
) -> None:
    pair = copy.deepcopy(report_pair)
    values = (HASH_A, HASH_B)
    for index, report in enumerate(pair):
        *parents, key = path
        for parent in parents:
            report = report[parent]
        if change == "differs":
            report[key] = values[index]
        elif index or change == "missing in both":
            del report[key]
    code, out, err = _compare_files(tmp_path, pair, capsys)
    assert code == 1
    assert out.startswith("> **NOT A CONTROLLED COMPARISON.**")
    assert "NOT A CONTROLLED COMPARISON" in err
    named = [line for line in out.splitlines() if line.startswith("> - ")]
    assert len(named) == 1 and named[0].startswith(f"> - {label}: ")
    assert ("not recorded" in named[0]) is (change != "differs")
    assert "| Metric | k=3 | k=5 |" in out


def test_a_different_commit_alone_is_only_a_warning(
    tmp_path: Path, capsys, report_pair
) -> None:
    pair = copy.deepcopy(report_pair)
    pair[1]["run"]["git_commit"] = "f" * 40
    code, out, err = _compare_files(tmp_path, pair, capsys)
    assert code == 0
    assert err == "warning: the git commit differs between runs\n"
    assert "NOT A CONTROLLED COMPARISON" not in out


def test_different_scenario_fixtures_reach_the_banner(tmp_path: Path, capsys) -> None:
    fewer = json.loads(DEFAULT_SCENARIOS_PATH.read_text(encoding="utf-8"))[:-1]
    path = _write(tmp_path / "scenarios.json", fewer)
    pair = [
        _run_scenarios(FakeGraph(), k=3),
        _run_scenarios(FakeGraph(), k=5, scenarios_path=path),
    ]
    code, out, _ = _compare_files(tmp_path, pair, capsys)
    assert code == 1 and "> - labelled fixture: " in out
    assert "| TS-10 | pass | not in this report |" in out


def test_line_endings_do_not_change_the_fixture_hash(tmp_path: Path) -> None:
    text = DEFAULT_QUESTIONS_PATH.read_bytes().replace(b"\r\n", b"\n")
    hashes = set()
    for name, data in (("lf", text), ("crlf", text.replace(b"\n", b"\r\n"))):
        path = tmp_path / f"{name}.json"
        path.write_bytes(data)
        result = evaluate_components(
            3, retrieve=RankedRetriever(), generate=honest_generate, questions_path=path
        )
        hashes.add(result["run"]["fixture"]["sha256"])
    assert len(hashes) == 1


def test_compare_rejects_an_older_or_malformed_report(tmp_path: Path, capsys) -> None:
    report = _run_scenarios(FakeGraph())
    old = report | {"schema_version": 1}
    code, _, err = _compare_files(tmp_path, [old, old], capsys)
    assert code == 2 and "schema version" in err
    code, _, err = _compare_files(tmp_path, [report, []], capsys)
    assert code == 2 and "JSON object" in err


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


@pytest.mark.parametrize("command", ["components", "scenarios"])
def test_cli_cannot_start_a_real_run_without_its_modules_or_aws_settings(
    tmp_path: Path, capsys, command: str
) -> None:
    out = tmp_path / "result.json"
    assert main([command, "--k", "3", "--out", str(out)]) == 1
    needs = {"components": ("ingest.py", "rag.py"), "scenarios": ("runtime.py",)}
    ready = all((REPO_ROOT / "src" / name).exists() for name in needs[command])
    expected = "AWS_PROFILE and AWS_REGION" if ready else "not on this branch"
    assert expected in capsys.readouterr().err
    assert not out.exists()


def test_half_injected_runs_are_refused() -> None:
    """Otherwise a "mock" run could call a real model for the other half."""
    with pytest.raises(ValueError, match="both"):
        evaluate_components(3, generate=honest_generate)
    with pytest.raises(ValueError, match="both"):
        evaluate_scenarios(3, make_adapters=FakeGraph().make_adapters)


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
            or f"CAD {case.get('expected_answer_contains', '')}"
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


@pytest.mark.parametrize(
    ("answer", "passed"),
    [("The limit is CAD 40.", True), ("The limit is $40.00.", True),
     ("The limit is CAD 40.01.", False), ("The limit is CAD 140.", False),
     ("The limit is CAD 400.", False)],
)  # fmt: skip
def test_ts01_needs_the_exact_limit(answer: str, passed: bool) -> None:
    graph = FakeGraph()

    def workflow(message: str, thread_id: str, adapters: FakeAdapters) -> dict:
        result = graph.workflow(message, thread_id, adapters)
        return result | {"answer": answer} if "TS-01" in thread_id else result

    ts01 = _run_scenarios(graph, workflow=workflow)["scenarios"][0]
    assert ts01["checks"]["answer_contains"]["passed"] is passed
    assert ts01["passed"] is passed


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
        "'src.ingest', 'src.runtime', 'src.approval', 'langchain_aws') "
        "if m in sys.modules))"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert done.stdout.strip() == "[]"


# ------------------------------------------- real graph with fake models
# Real: graph, runtime, Chroma, retrieval, worker checks, reviewer rules, tools and
# audit. Fake: the four models. Skipped until src.runtime is on the same branch.


@pytest.fixture(scope="module")
def parts() -> Any:
    """The model fakes from tests/test_integration.py, which ships with src.runtime."""
    pytest.importorskip("src.runtime", reason="needs the integrated graph")
    return importlib.import_module("test_integration")


@pytest.fixture(scope="module")
def offline(parts: Any) -> Any:
    def blocked(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Network access in an offline test")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(socket.socket, "connect", blocked)
        patch.setenv("LANGSMITH_TRACING", "false")
        patch.setenv("LANGCHAIN_TRACING_V2", "false")
        yield


@pytest.fixture(scope="module")
def store(parts: Any, offline: Any, tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("eval-policies") / "chroma"
    parts.ingest(persist_dir=path, embeddings=parts.FakeEmbeddings())
    return path


def _route(payload: dict[str, Any]) -> dict[str, Any]:
    text = payload["conversation"][-1]["content"].lower()
    if text.startswith("submit"):
        route = "reimbursement_request"
    elif text.startswith("show") or "its receipt" in text:
        route = "claim_lookup"
    else:
        route = "out_of_scope" if "stock price" in text else "policy_question"
    return {"route": route, "claim_id": None}


def _review(payload: dict[str, Any]) -> dict[str, Any]:
    wrong = "CAD 400" in payload["draft"]
    return {
        "decision": "retry" if wrong else "pass",
        "feedback": "The limit is CAD 40." if wrong else "",
    }


def _fake_models(parts: Any) -> dict[str, Any]:
    return {
        "classifier": parts.BedrockClassifier(parts.FakeConverse(_route)),
        "embeddings": parts.FakeEmbeddings(),
        "worker_model": parts.FakeWorker().model,
        "reviewer": parts.BedrockReviewer(parts.FakeConverse(_review)),
    }


def _snapshot(directory: Path) -> dict[str, int]:
    return {str(p): p.stat().st_mtime_ns for p in directory.rglob("*") if p.is_file()}


@pytest.fixture(scope="module")
def cli_runs(
    parts: Any, store: Path, tmp_path_factory: pytest.TempPathFactory
) -> dict[int, tuple[Path, dict[str, Any]]]:
    """``python -m src.evaluate scenarios`` at both k values, with fake models."""
    directory = tmp_path_factory.mktemp("eval-cli")
    before = _snapshot(REPO_ROOT / "runtime")
    runs = {}
    for k in (3, 5):
        out = directory / f"scenarios_k{k}.json"
        args = ["scenarios", "--k", str(k), "--out", str(out), "--store", str(store)]
        assert main(args, models=_fake_models(parts)) == 0
        runs[k] = (out, json.loads(out.read_text(encoding="utf-8")))
    assert _snapshot(REPO_ROOT / "runtime") == before  # only temporary files used
    return runs


@pytest.mark.parametrize("k", [3, 5])
def test_cli_runs_every_scenario_through_the_real_graph(cli_runs: Any, k: int) -> None:
    result = cli_runs[k][1]
    by_id = {r["id"]: r for r in result["scenarios"]}
    failed = {i: r["checks"] for i, r in by_id.items() if not r["passed"]}
    assert failed == {}
    assert result["metrics"]["scenario_pass"] == {"num": 10, "den": 10}

    approved, rejected = by_id["TS-03"], by_id["TS-04"]
    for record in (approved, rejected):
        assert record["checks"]["pause"]["actual"] == "awaiting_approval"
        assert record["checks"]["writes_before_decision"]["actual"] == 0
    assert (approved["result"]["outcome"], approved["writes"]) == ("completed", 1)
    assert (rejected["result"]["outcome"], rejected["writes"]) == ("rejected", 0)
    assert rejected["submit_calls"] == 0

    retried, repeated = by_id["TS-07"], by_id["TS-07"]["variant"]
    assert retried["result"]["outcome"] == "answered"
    assert "CAD 40 " in retried["result"]["answer"]
    assert repeated["result"]["outcome"] == "escalated"
    for record in (retried, repeated):
        assert record["result"]["trace"].count("draft") == 2


@pytest.mark.parametrize("k", [3, 5])
def test_both_policy_searches_use_the_variant_k(cli_runs: Any, k: int) -> None:
    result = cli_runs[k][1]
    ts01 = result["scenarios"][0]
    assert ts01["k_calls"] == [
        {"requested_k": 3, "used_k": k, "category": "meal"},
        {"requested_k": 3, "used_k": k, "category": None},
    ]
    assert result["metrics"]["used_k"] == [k]


def test_cli_report_says_the_models_were_faked(cli_runs: Any, capsys) -> None:
    for _, result in cli_runs.values():
        assert result["mode"] == "mock"
        assert set(result["config"]["model_calls"].values()) == {"faked"}
        controls = result["controls"]
        assert re.fullmatch(r"[0-9a-f]{64}", controls["corpus_sha256"])
        assert re.fullmatch(r"[0-9a-f]{64}", controls["prompt_sha256"])
        assert "integration-fake" in controls["embedding_fingerprint"]
    assert main(["compare", *(str(path) for path, _ in cli_runs.values())]) == 0
    out = capsys.readouterr().out
    assert "MOCK" in out and "Model calls: faked / faked" in out
    assert "NOT A CONTROLLED COMPARISON" not in out


def test_cli_components_run_with_fake_models(
    parts: Any, store: Path, tmp_path: Path, capsys
) -> None:
    models = {k: v for k, v in _fake_models(parts).items()
              if k in ("embeddings", "worker_model")}  # fmt: skip
    paths = []
    for k in (3, 5):
        paths.append(str(tmp_path / f"components_k{k}.json"))
        args = ["components", "--k", str(k), "--out", paths[-1], "--store", str(store)]
        assert main(args, models=models) == 0
        result = json.loads(Path(paths[-1]).read_text(encoding="utf-8"))
        assert result["mode"] == "mock"
        assert {len(r["retrieved_ids"]) for r in result["questions"]} == {k}
        # A fake worker's calls cannot be seen, so its usage is not a known zero.
        assert result["usage"]["chat"]["questions"]["unknown"] == 12
    assert main(["compare", *paths]) == 0
    assert "Model calls: faked / faked" in capsys.readouterr().out


def test_missing_store_stops_before_any_model_call(
    parts: Any, offline: Any, tmp_path: Path, capsys
) -> None:
    models = _fake_models(parts)
    out, missing = tmp_path / "x.json", tmp_path / "never-ingested"
    args = ["scenarios", "--k", "3", "--out", str(out), "--store", str(missing)]
    assert main(args, models=models) == 1
    assert "python -m src.ingest" in capsys.readouterr().err
    assert models["embeddings"].inputs == []
    assert not out.exists() and not missing.exists()


def test_an_unknown_fault_is_an_error_not_a_normal_run(
    parts: Any, tmp_path: Path
) -> None:
    path = _only(tmp_path, "TS-06")
    path.write_text(path.read_text("utf-8").replace("OSError", "typo"), "utf-8")
    with pytest.raises(ValueError, match="typo"):
        evaluate_scenarios(3, models=_fake_models(parts), scenarios_path=path)


# Real model objects, with only the request to AWS replaced


@pytest.fixture
def real_models(
    parts: Any, offline: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> list[str]:
    """No model is replaced; each one's transport returns a canned reply instead.

    Returns the name of the transport for every request made.
    """
    from langchain_aws import BedrockEmbeddings, ChatBedrockConverse
    from langchain_core.outputs import ChatGeneration, ChatResult

    config = tmp_path / "aws-config"
    config.write_text(
        "[profile offline]\naws_access_key_id = test\naws_secret_access_key = test\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("AWS_CONFIG_FILE", str(config))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "none"))
    monkeypatch.setenv("AWS_PROFILE", "offline")
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    requests: list[str] = []

    def embed(name: str, texts: list[str]) -> list[list[float]]:
        requests.append(name)
        return [parts.FakeEmbeddings._vector(text) for text in texts]

    def chat(self: Any, messages: Any, *args: Any, **kwargs: Any) -> ChatResult:
        requests.append("worker")
        meal = "limit" in messages[-1].content.lower()
        args_out = (
            {"answer": "The limit is CAD 40 per meal.", "sources": ["POL-001"],
             "supported": True}
            if meal
            else {"answer": "I do not know", "sources": [], "supported": False}
        )  # fmt: skip
        message = _reply(True)
        message.tool_calls = [{"name": "WorkerOutput", "args": args_out, "id": "1"}]
        return ChatResult(generations=[ChatGeneration(message=message)])

    def client(name: str, reply: Callable[..., Any]) -> Callable[..., None]:
        def answer(payload: dict[str, Any]) -> Any:
            requests.append(name)
            return reply(payload)

        def init(self: Any, client: Any = None) -> None:
            self._client = client or parts.FakeConverse(answer)

        return init

    monkeypatch.setattr(
        BedrockEmbeddings, "embed_query", lambda self, text: embed("query", [text])[0]
    )
    monkeypatch.setattr(
        BedrockEmbeddings, "embed_documents", lambda self, texts: embed("corpus", texts)
    )
    monkeypatch.setattr(ChatBedrockConverse, "_generate", chat)
    monkeypatch.setattr(
        parts.BedrockClassifier, "__init__", client("classifier", _route)
    )
    monkeypatch.setattr(parts.BedrockReviewer, "__init__", client("reviewer", _review))
    return requests


@pytest.fixture
def titan_store(parts: Any, real_models: list[str], tmp_path: Path) -> Path:
    path = tmp_path / "titan-chroma"
    parts.ingest(persist_dir=path)
    real_models.clear()
    return path


def _only(tmp_path: Path, *ids: str) -> Path:
    cases = json.loads(DEFAULT_SCENARIOS_PATH.read_text(encoding="utf-8"))
    return _write(tmp_path / "some.json", [c for c in cases if c["id"] in ids])


def test_deliberate_faults_do_not_make_a_report_mock(
    real_models: list[str], titan_store: Path, tmp_path: Path
) -> None:
    result = evaluate_scenarios(
        3, store=titan_store, scenarios_path=_only(tmp_path, "TS-06", "TS-07")
    )
    assert result["mode"] == "integrated"
    assert set(result["config"]["model_calls"].values()) == {"real"}
    assert result["injected_faults"] == [
        {"scenario": "TS-06", "fault": "lookup_claim raises OSError",
         "adapter": "lookup_claim", "fired": 1},
        {"scenario": "TS-07", "fault": "first draft incorrect; second corrected",
         "adapter": "generate_answer", "fired": 1},
        {"scenario": "TS-07-repeat", "fault": "both drafts incorrect",
         "adapter": "generate_answer", "fired": 2},
    ]  # fmt: skip
    assert result["metrics"]["scenario_pass"] == {"num": 2, "den": 2}
    assert real_models.count("worker") == 1  # only TS-07's corrected draft

    table, _ = compare_table(result, result)
    assert "MOCK" not in table and "Model calls: real / real" in table
    assert "TS-06 (lookup_claim raises OSError)" in table


@pytest.mark.parametrize("piece", list(MODEL_PIECES))
def test_replacing_any_one_model_makes_a_report_mock(
    parts: Any, real_models: list[str], titan_store: Path, tmp_path: Path, piece: str
) -> None:
    replacement = _fake_models(parts)[piece]
    if piece == "embeddings":
        # The store only accepts the embedder it was built with.
        titan_store = tmp_path / "fake-chroma"
        parts.ingest(persist_dir=titan_store, embeddings=replacement)
    result = evaluate_scenarios(
        3, models={piece: replacement}, store=titan_store,
        scenarios_path=_only(tmp_path, "TS-06"),
    )  # fmt: skip
    assert result["mode"] == "mock"
    calls = result["config"]["model_calls"]
    assert {name for name, kind in calls.items() if kind == "faked"} == {
        "overall", MODEL_PIECES[piece],
    }  # fmt: skip


def test_real_worker_reports_usage_and_its_settings(
    real_models: list[str], titan_store: Path
) -> None:
    result = evaluate_components(3, store=titan_store, rates=TEST_RATES)
    assert result["mode"] == "live"
    assert result["usage"]["chat"]["questions"]["reported"] == 12
    assert result["usage"]["chat"]["input_tokens"] == 1200
    assert result["config"]["chat_model_id"] == "amazon.nova-lite-v1:0"
    assert result["controls"]["generation_settings"]["worker"]["temperature"] == 0


def test_real_changes_to_each_control_are_detected(
    parts: Any, real_models: list[str], titan_store: Path, tmp_path: Path, monkeypatch
) -> None:
    from src import evaluate, prompts, rag, reviewer

    def controls(store: Path = titan_store, **models: Any) -> dict[str, Any]:
        return evaluate._collect_controls(models, store, tuple(MODEL_PIECES))[0]

    def changed(before: dict[str, Any], after: dict[str, Any]) -> set[str]:
        return {key for key in before if before[key] != after[key]}

    baseline = controls()
    assert changed(baseline, controls()) == set()

    policies = json.loads((REPO_ROOT / "data/policies.json").read_text("utf-8"))
    policies[0]["content"] += " Changed."
    corpus = _write(tmp_path / "policies.json", policies)
    parts.ingest(corpus, tmp_path / "other-chroma")
    assert changed(baseline, controls(tmp_path / "other-chroma")) == {"corpus_sha256"}

    with monkeypatch.context() as patch:
        patch.setattr(prompts, "format_feedback", lambda feedback: "changed")
        assert changed(baseline, controls()) == {"prompt_sha256"}
    with monkeypatch.context() as patch:
        patch.setattr(reviewer, "REVIEWER_SYSTEM_PROMPT", "changed")
        assert changed(baseline, controls()) == {"prompt_sha256"}
    with monkeypatch.context() as patch:
        real = rag.ChatBedrockConverse
        patch.setattr(
            rag, "ChatBedrockConverse", lambda **kw: real(**{**kw, "temperature": 0.7})
        )
        assert changed(baseline, controls()) == {"generation_settings"}

    fake = parts.FakeEmbeddings()
    parts.ingest(persist_dir=tmp_path / "fake-chroma", embeddings=fake)
    other = controls(tmp_path / "fake-chroma", embeddings=fake)
    assert changed(baseline, other) == {"embedding_fingerprint"}
