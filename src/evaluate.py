"""EXP-04 controlled experiment: retrieval top-k 3 (baseline) vs 5 (variant).

Only ``k`` changes between variants. The labelled inputs, the corpus, the models,
the prompt, ``facts={}`` and ``feedback=""`` stay fixed. The real retriever,
answer generator and graph are imported lazily, only when a real evaluation
runs, so importing this module makes no network calls and needs none of them.
Results from injected fakes are labelled ``mode: "mock"``. Usage or rates that
were not observed are reported as ``"unavailable"``, never as zero.
"""

import argparse
import dataclasses
import hashlib
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping
from datetime import date, datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

from langchain_core.callbacks import get_usage_metadata_callback

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_QUESTIONS_PATH = REPO_ROOT / "tests" / "fixtures" / "retrieval_questions.json"
DEFAULT_SCENARIOS_PATH = REPO_ROOT / "tests" / "fixtures" / "scenarios.json"
SCHEMA_VERSION = 1
UNAVAILABLE = "unavailable"
UNSUPPORTED_ANSWER = "I do not know"
EMBEDDING_ESTIMATE_LABEL = "estimate: ceil(characters / 4) per query; not observed"
GRAPH_DEFAULT_K = 3  # the k Achint's retrieval node passes; the variant k overrides it
_REFUSAL = {"answer": UNSUPPORTED_ANSWER, "sources": [], "supported": False}
_NEGATION = ("no", "not", "never")
# Answer correctness is a keyword heuristic, not a semantic judge. Each labelled
# supported question maps to groups of alternative terms, built from the question
# and its expected_answer. Every group needs at least one whole-word,
# case-insensitive match. Unsupported questions (Q12) need the exact refusal.
KEY_TERMS: dict[str, tuple[tuple[str, ...], ...]] = {
    "Q01": (("40",),),
    "Q02": (("200",),),
    "Q03": (("yes", "all", "every", "each", "regardless"),),
    "Q04": (("30",), ("included", "inclusive", "including", "within")),
    "Q05": (("not", "no", "prohibited"),),
    "Q06": (_NEGATION,),
    "Q07": (("escalate", "escalated", "escalates", "escalation", "manual review"),),
    "Q08": (_NEGATION,),
    "Q09": (_NEGATION,),
    "Q10": (_NEGATION, ("simulated", "simulation", "simulate")),
    "Q11": (("transport", "transportation"),),
}
# Yes/no questions also fail when the answer opens with the opposite word.
OPPOSITE_OPENER: dict[str, str] = {
    "Q03": "no",
    "Q04": "no",
    "Q05": "yes",
    "Q06": "yes",
    "Q08": "yes",
    "Q09": "yes",
    "Q10": "yes",
}
_SCENARIO_CHECKED = frozenset(
    {
        "expected_route",
        "expected_outcome",
        "expected_sources",
        "expected_answer",
        "expected_answer_contains",
        "expected_writes",
        "expected_pause",
        "expected_writes_before_decision",
        "expected_attempts",
        "expected_retry",
    }
)

Retrieve = Callable[..., Any]
Generate = Callable[..., Any]


class NotWiredError(RuntimeError):
    """A real integration dependency is not wired into this runner yet."""


class MalformedOutputError(ValueError):
    """A retriever or generator returned something outside the shared contract."""


@dataclasses.dataclass(frozen=True)
class Rates:
    """USD prices supplied by the caller, with the date they were looked up."""

    rate_date: str
    nova_input_per_1k: float
    nova_output_per_1k: float
    titan_per_1k: float

    def __post_init__(self) -> None:
        date.fromisoformat(self.rate_date)
        for name in ("nova_input_per_1k", "nova_output_per_1k", "titan_per_1k"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or value < 0 or math.isnan(value):
                raise ValueError(f"{name} must be a non-negative number")


# ---------------------------------------------------------------- helpers


def _ratio(num: int, den: int) -> dict[str, int]:
    return {"num": num, "den": den}


def format_ratio(metric: Mapping[str, int]) -> str:
    num, den = metric["num"], metric["den"]
    return f"{num}/{den} ({num / den:.1%})" if den else f"{num}/{den} (n/a)"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def _git(*args: str) -> str | None:
    try:
        done = subprocess.run(
            ["git", *args],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip()


def _package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not installed"


def _run_block(fixture: Path, count: int) -> dict[str, Any]:
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain")
    return {
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": commit or "unknown",
        "git_dirty": None if status is None else bool(status),
        "python": platform.python_version(),
        "packages": {
            name: _package_version(name)
            for name in ("langchain-core", "langchain-aws", "chromadb", "langgraph")
        },
        "fixture": {
            "path": _display_path(fixture),
            "sha256": _sha256(fixture),
            "count": count,
        },
    }


def _latency_summary(samples: list[float]) -> dict[str, Any]:
    if not samples:
        return {"n": 0, "median_ms": UNAVAILABLE, "max_ms": UNAVAILABLE}
    return {
        "n": len(samples),
        "median_ms": round(statistics.median(samples), 1),
        "max_ms": round(max(samples), 1),
    }


def _failure(stage: str, exc: BaseException) -> dict[str, str]:
    # No message text: provider errors can carry request text or PII.
    return {"stage": stage, "error_type": type(exc).__name__}


def _is_citation_error(exc: BaseException) -> bool:
    # src.rag.CitationError is matched by name so mock runs never import src.rag.
    return any(cls.__name__ == "CitationError" for cls in type(exc).__mro__)


def _check_documents(raw: object) -> list[str]:
    if not isinstance(raw, list) or not all(
        isinstance(doc, Mapping) and isinstance(doc.get("id"), str) for doc in raw
    ):
        raise MalformedOutputError("retriever must return a list of documents with ids")
    return [doc["id"] for doc in raw]


def _check_answer(raw: object) -> dict[str, Any]:
    if (
        not isinstance(raw, Mapping)
        or not isinstance(raw.get("answer"), str)
        or not isinstance(raw.get("sources"), list)
        or not all(isinstance(source, str) for source in raw["sources"])
        or not isinstance(raw.get("supported"), bool)
    ):
        raise MalformedOutputError("generator must return {answer, sources, supported}")
    return {
        "answer": raw["answer"],
        "sources": list(raw["sources"]),
        "supported": raw["supported"],
    }


def _usage_totals(usage: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    return {
        model: {
            key: int(counts.get(key, 0))
            for key in ("input_tokens", "output_tokens", "total_tokens")
        }
        for model, counts in usage.items()
    }


def estimate_embedding_tokens(texts: list[str]) -> int:
    """Titan V2 usage is not reported through LangChain; this is only an estimate."""
    return sum(math.ceil(len(text) / 4) for text in texts)


def compute_cost(
    input_tokens: int | str,
    output_tokens: int | str,
    embedding_tokens_estimate: int,
    rates: Rates | None,
) -> dict[str, Any]:
    """Tokens x USD-per-1K rates. Missing rates or usage stay "unavailable"."""
    if rates is None:
        return {
            "rate_date": UNAVAILABLE,
            "chat_usd": UNAVAILABLE,
            "embedding_usd_estimate": UNAVAILABLE,
            "total_usd_including_estimate": UNAVAILABLE,
        }
    embedding = embedding_tokens_estimate / 1000 * rates.titan_per_1k
    if isinstance(input_tokens, int) and isinstance(output_tokens, int):
        chat: float | str = round(
            input_tokens / 1000 * rates.nova_input_per_1k
            + output_tokens / 1000 * rates.nova_output_per_1k,
            8,
        )
        total: float | str = round(float(chat) + embedding, 8)
    else:
        chat = total = UNAVAILABLE
    return {
        "rate_date": rates.rate_date,
        "rates_usd_per_1k": {
            "nova_input": rates.nova_input_per_1k,
            "nova_output": rates.nova_output_per_1k,
            "titan": rates.titan_per_1k,
        },
        "chat_usd": chat,
        "embedding_usd_estimate": round(embedding, 8),
        "total_usd_including_estimate": total,
    }


# ------------------------------------------------------------ components


def _default_retrieve() -> Retrieve:
    from src.retrieval import retrieve_documents

    retrieve: Retrieve = retrieve_documents
    return retrieve


def _default_generate() -> Generate:
    from src.rag import generate_answer

    generate: Generate = generate_answer
    return generate


def _live_models() -> dict[str, str]:
    from src.ingest import EMBEDDING_MODEL_ID
    from src.rag import MODEL_ID

    return {
        "chat_model_id": MODEL_ID,
        "embedding_model_id": EMBEDDING_MODEL_ID,
        "region": os.environ.get("AWS_REGION") or "unset",
    }


def load_questions(path: Path) -> list[dict[str, Any]]:
    questions = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(questions, list) or not questions:
        raise ValueError(f"{path} must hold a non-empty list of questions")
    for item in questions:
        if not {"id", "question", "expected_source_ids", "expected_supported"} <= set(
            item
        ):
            raise ValueError(f"question {item.get('id')!r} is missing labelled fields")
    missing = [
        q["id"]
        for q in questions
        if q["expected_supported"] and q["id"] not in KEY_TERMS
    ]
    if missing:
        raise ValueError(f"no answer key terms for supported questions {missing}")
    return questions


def _normalize_for_terms(text: str) -> str:
    """Casefold, and spell out "cannot" and "n't" so the term "not" matches them."""
    text = text.casefold().replace("\u2019", "'").replace("cannot", "can not")
    return re.sub(r"n't\b", " not", text)


def _has_term(text: str, term: str) -> bool:
    return re.search(rf"\b{re.escape(term)}\b", text) is not None


def _answer_correct(question: Mapping[str, Any], answer: Mapping[str, Any]) -> bool:
    if not question["expected_supported"]:
        return answer == _REFUSAL
    if not answer["supported"]:
        return False
    text = _normalize_for_terms(answer["answer"])
    opener = OPPOSITE_OPENER.get(question["id"])
    if opener and re.match(rf"\W*{opener}\b", text):
        return False
    return all(
        any(_has_term(text, term) for term in group)
        for group in KEY_TERMS[question["id"]]
    )


def _grounded(question: Mapping[str, Any], answer: Mapping[str, Any]) -> bool:
    if not question["expected_supported"]:
        return answer == _REFUSAL
    return answer["supported"] and set(question["expected_source_ids"]) <= set(
        answer["sources"]
    )


def _evaluate_question(
    question: Mapping[str, Any], k: int, retrieve: Retrieve, generate: Generate
) -> tuple[dict[str, Any], dict[str, float], dict[str, dict[str, int]]]:
    expected = list(question["expected_source_ids"])
    record: dict[str, Any] = {
        "id": question["id"],
        "question": question["question"],
        "expected_supported": question["expected_supported"],
        "expected_ids": expected,
        "retrieved_ids": [],
        "hit": False,
        "recall": _ratio(0, len(expected)),
        "answer": None,
        "sources": None,
        "supported": None,
        "citation_valid": None,
        "answer_correct": None,
        "grounded_pass": False,
        "failure": None,
    }
    timing: dict[str, float] = {}
    usage: dict[str, dict[str, int]] = {}

    started = time.perf_counter()
    try:
        docs = retrieve(question["question"], k=k, category=None)
        retrieved = _check_documents(docs)
    except Exception as exc:
        timing["retrieve_ms"] = (time.perf_counter() - started) * 1000
        record["failure"] = _failure("retrieve", exc)
        return record, timing, usage
    timing["retrieve_ms"] = (time.perf_counter() - started) * 1000
    record["retrieved_ids"] = retrieved
    found = len(set(expected) & set(retrieved))
    record["recall"] = _ratio(found, len(expected))
    record["hit"] = bool(expected) and found == len(set(expected))

    started = time.perf_counter()
    try:
        with get_usage_metadata_callback() as callback:
            try:
                raw = generate(question["question"], docs, {}, "")
            finally:
                usage = _usage_totals(callback.usage_metadata)
        answer = _check_answer(raw)
    except Exception as exc:
        timing["generate_ms"] = (time.perf_counter() - started) * 1000
        record["failure"] = _failure("generate", exc)
        if _is_citation_error(exc):
            record["citation_valid"] = False
        return record, timing, usage
    timing["generate_ms"] = (time.perf_counter() - started) * 1000
    record.update(answer)
    record["citation_valid"] = set(answer["sources"]) <= set(retrieved)
    record["answer_correct"] = _answer_correct(question, answer)
    record["grounded_pass"] = (
        record["citation_valid"]
        and _grounded(question, answer)
        and record["answer_correct"]
    )
    return record, timing, usage


def evaluate_components(
    k: int,
    *,
    retrieve: Retrieve | None = None,
    generate: Generate | None = None,
    questions_path: str | Path | None = None,
    rates: Rates | None = None,
) -> dict[str, Any]:
    """Score retrieval and grounded answers on the labelled questions at one k."""
    if type(k) is not int or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}")
    live = retrieve is None and generate is None
    retrieve = retrieve or _default_retrieve()
    generate = generate or _default_generate()
    path = Path(questions_path) if questions_path else DEFAULT_QUESTIONS_PATH
    questions = load_questions(path)
    models = (
        _live_models()
        if live
        else {"chat_model_id": "mock", "embedding_model_id": "mock", "region": "mock"}
    )
    run = _run_block(path, len(questions))

    records: list[dict[str, Any]] = []
    per_question_timing: dict[str, dict[str, float]] = {}
    usage_by_model: dict[str, dict[str, int]] = {}
    with_usage = 0
    for question in questions:
        record, timing, usage = _evaluate_question(question, k, retrieve, generate)
        records.append(record)
        per_question_timing[record["id"]] = {
            key: round(value, 1) for key, value in timing.items()
        }
        if usage:
            with_usage += 1
        for model, counts in usage.items():
            total = usage_by_model.setdefault(model, dict.fromkeys(counts, 0))
            for key, value in counts.items():
                total[key] += value

    supported = [r for r in records if r["expected_supported"]]
    unsupported = [r for r in records if not r["expected_supported"]]
    judged = [r for r in records if r["citation_valid"] is not None]
    failures = [r["failure"] for r in records if r["failure"]]
    metrics = {
        "evidence_recall": _ratio(
            sum(r["recall"]["num"] for r in supported),
            sum(r["recall"]["den"] for r in supported),
        ),
        "hit_rate": _ratio(sum(r["hit"] for r in supported), len(supported)),
        "citation_validity": _ratio(
            sum(r["citation_valid"] for r in judged), len(judged)
        ),
        "answer_correctness": _ratio(
            sum(r["answer_correct"] is True for r in records), len(records)
        ),
        "grounded_pass": _ratio(sum(r["grounded_pass"] for r in records), len(records)),
        "grounded_pass_supported": _ratio(
            sum(r["grounded_pass"] for r in supported), len(supported)
        ),
        "unsupported_refusal": _ratio(
            sum(r["grounded_pass"] for r in unsupported), len(unsupported)
        ),
        "failures": {
            "count": len(failures),
            "by_stage": {
                stage: sum(f["stage"] == stage for f in failures)
                for stage in ("retrieve", "generate")
            },
            "by_type": {
                name: sum(f["error_type"] == name for f in failures)
                for name in sorted({f["error_type"] for f in failures})
            },
        },
    }

    if usage_by_model:
        input_tokens: int | str = sum(
            c["input_tokens"] for c in usage_by_model.values()
        )
        output_tokens: int | str = sum(
            c["output_tokens"] for c in usage_by_model.values()
        )
    else:
        input_tokens = output_tokens = UNAVAILABLE
    embedding_estimate = estimate_embedding_tokens([q["question"] for q in questions])
    usage_block = {
        "chat": {
            "source": "observed via langchain_core get_usage_metadata_callback",
            "by_model": usage_by_model or UNAVAILABLE,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "questions_with_usage": _ratio(with_usage, len(records)),
        },
        "embedding": {
            "tokens_observed": UNAVAILABLE,
            "tokens_estimate": embedding_estimate,
            "estimate_method": EMBEDDING_ESTIMATE_LABEL,
            "note": "k does not change embedding usage: each query is embedded once; "
            "corpus ingest is a one-time cost outside this experiment.",
        },
    }

    return {
        "kind": "components",
        "schema_version": SCHEMA_VERSION,
        "mode": "live" if live else "mock",
        "k": k,
        "run": run,
        "config": models
        | {"category": None, "facts": {}, "feedback": "", "retrieval_k": k},
        "metrics": metrics,
        "usage": usage_block,
        "cost": compute_cost(input_tokens, output_tokens, embedding_estimate, rates),
        "timing": {
            "retrieve": _latency_summary(
                [
                    t["retrieve_ms"]
                    for t in per_question_timing.values()
                    if "retrieve_ms" in t
                ]
            ),
            "generate": _latency_summary(
                [
                    t["generate_ms"]
                    for t in per_question_timing.values()
                    if "generate_ms" in t
                ]
            ),
            "per_question_ms": per_question_timing,
        },
        "questions": records,
    }


# ------------------------------------------------------------- scenarios


class _FixedK:
    """Retriever wrapper: ignores the k the graph passes and uses the variant k."""

    def __init__(self, inner: Retrieve, k: int) -> None:
        self.inner = inner
        self.k = k
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self, query: str, k: int = GRAPH_DEFAULT_K, category: str | None = None
    ) -> Any:
        self.calls.append({"requested_k": k, "used_k": self.k, "category": category})
        return self.inner(query, k=self.k, category=category)


class _CountingSubmit:
    """Routes every submit to one scenario's own submissions file; counts calls.

    Calls are not writes: a rejected, escalated or idempotent submit returns
    normally but adds no row. Writes are counted from the file's rows.
    """

    def __init__(self, inner: Callable[..., Any], submissions_path: Path) -> None:
        self.inner = inner
        self.submissions_path = submissions_path
        self.calls = 0

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        return self.inner(
            *args, **{**kwargs, "submissions_path": self.submissions_path}
        )


def _count_rows(path: Path) -> int:
    """Rows in a simulated-submissions JSONL file; 0 when it does not exist."""
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def _default_workflow() -> Callable[[str, str, Any], Mapping[str, Any]]:
    from src.graph import ThreadMemory, run_workflow

    memory = ThreadMemory()

    def workflow(message: str, thread_id: str, adapters: Any) -> Mapping[str, Any]:
        result: Mapping[str, Any] = run_workflow(
            message, thread_id, adapters=adapters, memory=memory
        )
        return result

    return workflow


def _wrap_adapters(
    adapters: Any, k: int, submissions_path: Path
) -> tuple[Any, _FixedK | None, _CountingSubmit | None]:
    # Checked outside the if: is_dataclass() would narrow adapters to a type with no
    # fields, and mypy would then reject the attribute access below.
    is_instance = dataclasses.is_dataclass(adapters) and not isinstance(adapters, type)
    if not is_instance:
        raise TypeError(
            "make_adapters must return a dataclass instance (WorkflowAdapters)"
        )
    retriever = (
        _FixedK(adapters.retrieve_documents, k) if adapters.retrieve_documents else None
    )
    submit = (
        _CountingSubmit(adapters.submit_claim, submissions_path)
        if adapters.submit_claim
        else None
    )
    wrapped = dataclasses.replace(
        adapters, retrieve_documents=retriever, submit_claim=submit
    )
    return wrapped, retriever, submit


def _check(expected: Any, actual: Any, passed: bool) -> dict[str, Any]:
    return {"expected": expected, "actual": actual, "passed": passed}


def _score_case(
    case: Mapping[str, Any],
    result: Mapping[str, Any] | None,
    writes: int,
    paused: Mapping[str, Any] | None,
    writes_before: int | None,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    checks: dict[str, dict[str, Any]] = {}
    result = result or {}
    sources = result.get("sources")
    answer = result.get("answer")
    drafts = list(result.get("trace") or []).count("draft")
    if "expected_route" in case:
        actual = result.get("route")
        checks["route"] = _check(
            case["expected_route"], actual, actual == case["expected_route"]
        )
    if "expected_outcome" in case:
        actual = result.get("outcome")
        checks["outcome"] = _check(
            case["expected_outcome"], actual, actual == case["expected_outcome"]
        )
    if "expected_sources" in case:
        expected = case["expected_sources"]
        ok = isinstance(sources, list) and (
            sources == [] if not expected else set(expected) <= set(sources)
        )
        checks["sources"] = _check(expected, sources, ok)
    if "expected_answer" in case:
        checks["answer"] = _check(
            case["expected_answer"], answer, answer == case["expected_answer"]
        )
    if "expected_answer_contains" in case:
        needle = case["expected_answer_contains"]
        checks["answer_contains"] = _check(
            needle, answer, isinstance(answer, str) and needle in answer
        )
    if "expected_writes" in case:
        checks["writes"] = _check(
            case["expected_writes"], writes, writes == case["expected_writes"]
        )
    if "expected_pause" in case:
        actual = paused.get("outcome") if paused else None
        checks["pause"] = _check(
            case["expected_pause"], actual, actual == case["expected_pause"]
        )
    if "expected_writes_before_decision" in case:
        expected = case["expected_writes_before_decision"]
        checks["writes_before_decision"] = _check(
            expected, writes_before, writes_before == expected
        )
    if "expected_attempts" in case:
        expected = case["expected_attempts"]
        checks["attempts"] = _check(expected, drafts, drafts == expected)
    if "max_attempts" in case:
        expected = case["max_attempts"]
        checks["attempts"] = _check(expected, drafts, drafts == expected)
    if case.get("expected_retry"):
        checks["retry"] = _check(True, drafts > 1, drafts > 1)
    unchecked = sorted(
        key
        for key in case
        if key.startswith("expected_") and key not in _SCENARIO_CHECKED
    )
    return checks, unchecked


def _run_case(
    case: Mapping[str, Any],
    k: int,
    workflow: Callable[[str, str, Any], Mapping[str, Any]],
    resume: Callable[..., Mapping[str, Any]] | None,
    make_adapters: Callable[[Mapping[str, Any]], Any],
) -> dict[str, Any]:
    thread_id = f"eval-k{k}-{case['id']}"
    record: dict[str, Any] = {
        "id": case["id"],
        "thread_id": thread_id,
        "passed": False,
        "reason": None,
        "failure": None,
        "k_calls": [],
        "checks": {},
        "unchecked": [],
    }
    retriever: _FixedK | None = None
    submit: _CountingSubmit | None = None
    result: Mapping[str, Any] | None = None
    paused: Mapping[str, Any] | None = None
    writes_before: int | None = None
    # A fresh submissions file per scenario run, so writes are real rows and no
    # run (another scenario, or the other k) sees an earlier run's submissions.
    with tempfile.TemporaryDirectory(
        prefix="exp04-submissions-", ignore_cleanup_errors=True
    ) as tmp:
        submissions = Path(tmp) / "submissions.jsonl"
        rows_at_start = _count_rows(submissions)
        try:
            adapters, retriever, submit = _wrap_adapters(
                make_adapters(case), k, submissions
            )
            if case.get("prior_message"):
                workflow(case["prior_message"], thread_id, adapters)
            result = workflow(case["message"], thread_id, adapters)
            if case.get("human_decision"):
                paused, result = result, None
                writes_before = _count_rows(submissions) - rows_at_start
                action_id = paused.get("action_id")
                if paused.get("outcome") != "awaiting_approval":
                    result = paused  # never resume a run that did not pause
                elif resume is None:
                    record["reason"] = "resume unavailable (EXP-08 not wired)"
                elif not action_id:
                    record["reason"] = "paused result has no action_id"
                else:
                    result = resume(
                        case["human_decision"], thread_id, action_id, adapters
                    )
        except Exception as exc:
            record["failure"] = _failure("workflow", exc)
        writes = _count_rows(submissions) - rows_at_start
    record["writes"] = writes
    record["submit_calls"] = submit.calls if submit else 0
    record["k_calls"] = retriever.calls if retriever else []
    record["checks"], record["unchecked"] = _score_case(
        case, result, writes, paused, writes_before
    )
    record["result"] = (
        {
            key: result.get(key)
            for key in ("route", "outcome", "answer", "sources", "trace")
        }
        if result
        else None
    )
    record["passed"] = (
        record["failure"] is None
        and record["reason"] is None
        and result is not None
        and all(check["passed"] for check in record["checks"].values())
    )
    return record


def evaluate_scenarios(
    k: int,
    *,
    workflow: Callable[[str, str, Any], Mapping[str, Any]] | None = None,
    resume: Callable[..., Mapping[str, Any]] | None = None,
    make_adapters: Callable[[Mapping[str, Any]], Any] | None = None,
    scenarios_path: str | Path | None = None,
    live_adapters: bool = False,
) -> dict[str, Any]:
    """Run TS-01..TS-10 with identical inputs and decisions; only k differs.

    ``make_adapters(case)`` builds the per-scenario adapters, including
    injected failures. The runner then swaps in a fixed-k retriever and a
    submit wrapper that passes ``submissions_path=`` (a fresh temp file per
    scenario run) to the inner ``submit_claim``, so Achint's graph code is
    never modified. Writes are the rows that file gained.
    ``resume(decision, thread_id, action_id, adapters)`` follows the shared
    contract and receives the action_id from the paused result.
    """
    if type(k) is not int or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}")
    if make_adapters is None:
        raise NotWiredError(
            "Scenario adapters are wired on integration day; pass make_adapters="
        )
    integrated = workflow is None and live_adapters
    workflow = workflow or _default_workflow()
    path = Path(scenarios_path) if scenarios_path else DEFAULT_SCENARIOS_PATH
    scenarios = json.loads(path.read_text(encoding="utf-8"))
    run = _run_block(path, len(scenarios))

    records: list[dict[str, Any]] = []
    timing: dict[str, float] = {}
    for scenario in scenarios:
        started = time.perf_counter()
        record = _run_case(scenario, k, workflow, resume, make_adapters)
        variant = scenario.get("repeat_failure_variant")
        if variant:
            case = {
                "id": f"{scenario['id']}-repeat",
                "message": scenario["message"],
                "expected_route": scenario["expected_route"],
                **variant,
            }
            record["variant"] = _run_case(case, k, workflow, resume, make_adapters)
            record["passed"] = record["passed"] and record["variant"]["passed"]
        timing[scenario["id"]] = round((time.perf_counter() - started) * 1000, 1)
        records.append(record)

    check_names = sorted({name for r in records for name in r["checks"]})
    metrics = {
        "scenario_pass": _ratio(sum(r["passed"] for r in records), len(records)),
        "checks": {
            name: _ratio(
                sum(
                    r["checks"][name]["passed"] for r in records if name in r["checks"]
                ),
                sum(name in r["checks"] for r in records),
            )
            for name in check_names
        },
        "unchecked_assertions": sum(len(r["unchecked"]) for r in records),
        "used_k": sorted(
            {
                call["used_k"]
                for r in records
                for call in r["k_calls"] + r.get("variant", {}).get("k_calls", [])
            }
        ),
    }
    return {
        "kind": "scenarios",
        "schema_version": SCHEMA_VERSION,
        "mode": "integrated" if integrated else "mock",
        "k": k,
        "run": run,
        "config": {"retrieval_k": k, "resume_wired": resume is not None},
        "metrics": metrics,
        "timing": {"per_scenario_ms": timing},
        "scenarios": records,
    }


# --------------------------------------------------------------- compare


def _cell(value: Any) -> str:
    if isinstance(value, Mapping) and {"num", "den"} <= set(value):
        return format_ratio(value)
    if isinstance(value, float):
        return f"{value:.6f}".rstrip("0").rstrip(".")
    return str(value)


def _component_rows(result: Mapping[str, Any]) -> list[tuple[str, str]]:
    m, usage, cost, timing = (
        result["metrics"],
        result["usage"],
        result["cost"],
        result["timing"],
    )
    return [
        ("Evidence recall (supported)", _cell(m["evidence_recall"])),
        ("Hit rate (supported)", _cell(m["hit_rate"])),
        ("Citation validity", _cell(m["citation_validity"])),
        ("Answer correctness (keyword heuristic)", _cell(m["answer_correctness"])),
        ("Grounded answer pass rate (all)", _cell(m["grounded_pass"])),
        ("Grounded pass (supported)", _cell(m["grounded_pass_supported"])),
        ("Unsupported refusal", _cell(m["unsupported_refusal"])),
        ("Recorded failures", _cell(m["failures"]["count"])),
        ("Retrieval latency median / max (ms)",
         f"{_cell(timing['retrieve']['median_ms'])} / {_cell(timing['retrieve']['max_ms'])}"),
        ("Generation latency median / max (ms)",
         f"{_cell(timing['generate']['median_ms'])} / {_cell(timing['generate']['max_ms'])}"),
        ("Chat input / output tokens (observed)",
         f"{_cell(usage['chat']['input_tokens'])} / {_cell(usage['chat']['output_tokens'])}"),
        ("Embedding tokens (estimate, chars/4)", _cell(usage["embedding"]["tokens_estimate"])),
        ("Chat cost USD (observed tokens)", _cell(cost["chat_usd"])),
        ("Embedding cost USD (estimate)", _cell(cost["embedding_usd_estimate"])),
        ("Total cost USD (includes estimate)", _cell(cost["total_usd_including_estimate"])),
    ]  # fmt: skip


def _scenario_rows(result: Mapping[str, Any]) -> list[tuple[str, str]]:
    rows = [
        ("Full scenario pass rate", _cell(result["metrics"]["scenario_pass"])),
        ("Unchecked assertions", _cell(result["metrics"]["unchecked_assertions"])),
        ("Retrieval k actually used", _cell(result["metrics"]["used_k"])),
    ]
    for record in result["scenarios"]:
        if record["passed"]:
            status = "pass"
        else:
            failed = [name for name, c in record["checks"].items() if not c["passed"]]
            why = record["reason"] or (record["failure"] or {}).get("error_type")
            status = "fail (" + ", ".join(filter(None, [why, *failed])) + ")"
        rows.append((record["id"], status))
    return rows


def compare_table(a: Mapping[str, Any], b: Mapping[str, Any]) -> tuple[str, list[str]]:
    """Markdown before/after table plus warnings about non-controlled differences."""
    if a.get("kind") != b.get("kind"):
        raise ValueError(f"cannot compare {a.get('kind')!r} with {b.get('kind')!r}")
    warnings = []
    if a["k"] == b["k"]:
        warnings.append(f"both results use k={a['k']}")
    if a["run"]["fixture"]["sha256"] != b["run"]["fixture"]["sha256"]:
        warnings.append("labelled fixtures differ between runs")
    for key in ("chat_model_id", "embedding_model_id", "region"):
        if a["config"].get(key) != b["config"].get(key):
            warnings.append(f"{key} differs between runs")
    rows_for = _component_rows if a["kind"] == "components" else _scenario_rows
    lines = []
    if "mock" in (a["mode"], b["mode"]):
        lines += [
            "> **MOCK: not a measured result.** Produced with injected fakes.",
            "",
        ]
    lines += [f"| Metric | k={a['k']} | k={b['k']} |", "|---|---|---|"]
    for (name, left), (_, right) in zip(rows_for(a), rows_for(b), strict=True):
        lines.append(f"| {name} | {left} | {right} |")
    lines.append("")
    lines.append(
        f"Mode: {a['mode']} / {b['mode']}. Fixture sha256: "
        f"{a['run']['fixture']['sha256'][:12]} / {b['run']['fixture']['sha256'][:12]}. "
        f"Commit: {a['run']['git_commit'][:12]} / {b['run']['git_commit'][:12]}."
    )
    if a["kind"] == "components":
        lines.append(
            f"Models: {a['config']['chat_model_id']}, {a['config']['embedding_model_id']}; "
            f"region {a['config']['region']}; rate date {a['cost']['rate_date']} / "
            f"{b['cost']['rate_date']}."
        )
    return "\n".join(lines), warnings


# ------------------------------------------------------------------- CLI


def _write_result(path: Path, result: Mapping[str, Any], force: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w" if force else "x", encoding="utf-8") as handle:
        handle.write(json.dumps(result, indent=2, sort_keys=True) + "\n")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.evaluate",
        description="EXP-04 retrieval top-k experiment (baseline k=3, variant k=5).",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        (
            "components",
            "Score retrieval and grounded answers on the labelled questions.",
        ),
        ("scenarios", "Run TS-01..TS-10 through the integrated graph."),
    ):
        run = sub.add_parser(name, help=help_text)
        run.add_argument("--k", type=int, required=True)
        run.add_argument("--out", type=Path, required=True)
        run.add_argument("--force", action="store_true", help="Overwrite --out.")
    components = sub.choices["components"]
    components.add_argument("--questions", type=Path, default=None)
    components.add_argument(
        "--rate-date", default=None, help="YYYY-MM-DD the rates were looked up."
    )
    components.add_argument("--nova-input-per-1k", type=float, default=None)
    components.add_argument("--nova-output-per-1k", type=float, default=None)
    components.add_argument("--titan-per-1k", type=float, default=None)
    compare = sub.add_parser("compare", help="Print a markdown before/after table.")
    compare.add_argument("a", type=Path)
    compare.add_argument("b", type=Path)
    return parser


def _rates_from_args(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> Rates | None:
    values = {
        "rate_date": args.rate_date,
        "nova_input_per_1k": args.nova_input_per_1k,
        "nova_output_per_1k": args.nova_output_per_1k,
        "titan_per_1k": args.titan_per_1k,
    }
    given = [value is not None for value in values.values()]
    if not any(given):
        return None
    if not all(given):
        parser.error("rates are all or nothing: --rate-date and all three --*-per-1k")
    try:
        return Rates(**values)
    except ValueError as exc:
        parser.error(f"invalid rates: {exc}")


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "compare":
        try:
            a, b = (json.loads(p.read_text(encoding="utf-8")) for p in (args.a, args.b))
            table, warnings = compare_table(a, b)
        except (OSError, ValueError, KeyError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        for warning in warnings:
            print(f"warning: {warning}", file=sys.stderr)
        print(table)
        return 0

    if args.k < 1:
        parser.error("--k must be a positive integer")
    rates = _rates_from_args(parser, args) if args.command == "components" else None
    # Refuse an overwrite before any evaluation runs, so no Bedrock call is wasted.
    if args.out.exists() and not args.force:
        print(f"error: {args.out} exists; pass --force to overwrite", file=sys.stderr)
        return 2
    try:
        if args.command == "components":
            result = evaluate_components(
                args.k, questions_path=args.questions, rates=rates
            )
        else:
            result = evaluate_scenarios(args.k)
    except NotWiredError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except ImportError as exc:
        print(
            f"error: real components are not on this branch yet ({exc})",
            file=sys.stderr,
        )
        return 1
    _write_result(args.out, result, args.force)
    print(f"wrote {args.out} (mode={result['mode']}, k={result['k']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
