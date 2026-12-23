"""EXP-04 controlled experiment: retrieval top-k 3 (baseline) vs 5 (variant).

Only ``k`` changes between variants. The labelled inputs, the corpus, the models,
the prompt, ``facts={}`` and ``feedback=""`` stay fixed. The real retriever,
answer generator and graph are imported lazily, only when a real evaluation
runs, so importing this module makes no network calls and needs none of them.
Replacing a model with a fake labels the result ``mode: "mock"``; the deliberate
TS-06 and TS-07 faults do not. Usage or rates that were not observed are reported
as ``"unavailable"``, never as zero. ``compare`` refuses to call two results a
controlled comparison unless every recorded control matches.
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
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from datetime import date, datetime, timezone
from decimal import Decimal
from functools import partial
from importlib import import_module, metadata
from pathlib import Path
from threading import Lock
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult
from langchain_core.tracers.context import register_configure_hook

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_QUESTIONS_PATH = REPO_ROOT / "tests" / "fixtures" / "retrieval_questions.json"
DEFAULT_SCENARIOS_PATH = REPO_ROOT / "tests" / "fixtures" / "scenarios.json"
SCHEMA_VERSION = 2
UNAVAILABLE = "unavailable"
MOCK = "mock"
NOT_RECORDED = "not recorded"
NOT_CONTROLLED = "NOT A CONTROLLED COMPARISON"
AWS_SETTINGS = ("AWS_PROFILE", "AWS_REGION")
# build_adapters argument -> name in the report. Replacing one of these four with a
# fake is the only thing that makes an integrated report "mock".
MODEL_PIECES = {
    "classifier": "classifier",
    "embeddings": "embeddings",
    "worker_model": "worker",
    "reviewer": "reviewer",
}
COMPONENT_PIECES = ("embeddings", "worker_model")
UNSUPPORTED_ANSWER = "I do not know"
EMBEDDING_ESTIMATE_LABEL = "estimate: ceil(characters / 4) per query; not observed"
GRAPH_DEFAULT_K = 3  # the k Achint's retrieval node passes; the variant k overrides it
_REFUSAL = {"answer": UNSUPPORTED_ANSWER, "sources": [], "supported": False}
_NEGATION = ("no", "not", "never")
# Answer correctness is a keyword heuristic, not a semantic judge. Each labelled
# supported question maps to groups of alternative terms, built from the question
# and its expected_answer. Every group needs at least one whole-word,
# case-insensitive match. Unsupported questions (Q12) need the exact refusal.
# Numeric limits are not keywords: EXACT_NUMBERS compares their parsed values.
KEY_TERMS: dict[str, tuple[tuple[str, ...], ...]] = {
    "Q01": (),
    "Q02": (),
    "Q03": (("yes", "all", "every", "each", "regardless"),),
    "Q04": (("included", "inclusive", "including", "within"),),
    "Q05": (("not", "no", "prohibited"),),
    "Q06": (_NEGATION,),
    "Q07": (("escalate", "escalated", "escalates", "escalation", "manual review"),),
    "Q08": (_NEGATION,),
    "Q09": (_NEGATION,),
    "Q10": (_NEGATION, ("simulated", "simulation", "simulate")),
    "Q11": (("transport", "transportation"),),
}
# Every CAD amount (or day count) in the answer must equal this value, and the
# answer must give at least one.
EXACT_NUMBERS: dict[str, tuple[str, Decimal]] = {
    "Q01": ("cad", Decimal(40)),
    "Q02": ("cad", Decimal(200)),
    "Q04": ("days", Decimal(30)),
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
CONTROL_LABELS = {
    "corpus_sha256": "corpus",
    "prompt_sha256": "prompts",
    "embedding_fingerprint": "embedding fingerprint",
    "generation_settings": "generation settings",
}
CONFIG_LABELS = {
    "chat_model_id": "chat model",
    "embedding_model_id": "embedding model",
    "region": "region",
    "model_calls": "real or faked models",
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


class SetupError(RuntimeError):
    """The run cannot start. The message is safe to print: no values or details."""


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
            # bool is an int subclass, so True would otherwise be a rate of 1.
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite, non-negative number")


# ---------------------------------------------------------------- helpers


def _ratio(num: int, den: int) -> dict[str, int]:
    return {"num": num, "den": den}


def format_ratio(metric: Mapping[str, int]) -> str:
    num, den = metric["num"], metric["den"]
    return f"{num}/{den} ({num / den:.1%})" if den else f"{num}/{den} (n/a)"


def _sha256(path: Path) -> str:
    # Git may check the same file out with CRLF or LF; that is not a difference.
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _sha256_json(value: object) -> str:
    text = json.dumps(value, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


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


class _CallTracker(BaseCallbackHandler):
    """Counts model calls and the ones that reported usage.

    LangChain's own usage callback cannot show that a call reported nothing, and
    it drops usage that has no model name.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self.started = 0
        self.reported = 0
        self.by_model: dict[str, dict[str, int]] = {}

    def _start(self) -> None:
        with self._lock:
            self.started += 1

    def on_chat_model_start(self, *args: Any, **kwargs: Any) -> None:
        self._start()

    def on_llm_start(self, *args: Any, **kwargs: Any) -> None:
        self._start()

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        for generation in (g for group in response.generations for g in group):
            message = getattr(generation, "message", None)
            usage = getattr(message, "usage_metadata", None)
            if not usage:
                continue
            counts = {
                key: int(usage[key])
                for key in ("input_tokens", "output_tokens", "total_tokens")
            }
            name = message.response_metadata.get("model_name") if message else None
            with self._lock:
                self.reported += 1
                _add_counts(self.by_model, str(name or "unnamed model"), counts)
            return


_TRACKER: ContextVar[_CallTracker | None] = ContextVar(
    "exp04_call_tracker", default=None
)
register_configure_hook(_TRACKER, inheritable=True)


def _add_counts(
    totals: dict[str, dict[str, int]], model: str, counts: Mapping[str, int]
) -> None:
    total = totals.setdefault(model, dict.fromkeys(counts, 0))
    for key, value in counts.items():
        total[key] += value


def _question_usage(tracker: _CallTracker | None, zero_is_known: bool) -> str:
    """ "reported", "known_zero" (no model call was made) or "unknown"."""
    if tracker is None:
        return "known_zero"
    if tracker.started > tracker.reported:
        return "unknown"
    if tracker.started:
        return "reported"
    return "known_zero" if zero_is_known else "unknown"


def estimate_embedding_tokens(texts: list[str]) -> int:
    """Titan V2 usage is not reported through LangChain; this is only an estimate."""
    return sum(math.ceil(len(text) / 4) for text in texts)


def compute_cost(
    input_tokens: int | str,
    output_tokens: int | str,
    embedding_tokens_estimate: int,
    rates: Rates | None,
    *,
    observed: tuple[int | str, int | str] | None = None,
) -> dict[str, Any]:
    """Tokens x USD-per-1K rates. Missing rates or usage stay "unavailable".

    ``observed`` holds the tokens that were reported when the run total is unknown.
    They are priced as a subtotal only, never as the cost of the run.
    """
    if rates is None:
        return {
            "rate_date": UNAVAILABLE,
            "chat_usd": UNAVAILABLE,
            "chat_usd_observed_subtotal": UNAVAILABLE,
            "embedding_usd_estimate": UNAVAILABLE,
            "total_usd_including_estimate": UNAVAILABLE,
        }

    def chat_cost(tokens_in: int | str, tokens_out: int | str) -> float | None:
        if not isinstance(tokens_in, int) or not isinstance(tokens_out, int):
            return None
        return round(
            tokens_in / 1000 * rates.nova_input_per_1k
            + tokens_out / 1000 * rates.nova_output_per_1k,
            8,
        )

    embedding = embedding_tokens_estimate / 1000 * rates.titan_per_1k
    chat = chat_cost(input_tokens, output_tokens)
    subtotal = chat_cost(*(observed or (input_tokens, output_tokens)))
    return {
        "rate_date": rates.rate_date,
        "rates_usd_per_1k": {
            "nova_input": rates.nova_input_per_1k,
            "nova_output": rates.nova_output_per_1k,
            "titan": rates.titan_per_1k,
        },
        "chat_usd": UNAVAILABLE if chat is None else chat,
        "chat_usd_observed_subtotal": UNAVAILABLE if subtotal is None else subtotal,
        "embedding_usd_estimate": round(embedding, 8),
        "total_usd_including_estimate": (
            UNAVAILABLE if chat is None else round(chat + embedding, 8)
        ),
    }


# -------------------------------------------------------- exact numbers

_NUM = r"(?:\d[\d,]*+(?:\.\d++)?+|\.\d++)"
_TO = r"\s*(?:[-\u2013\u2014]|\b(?:to|or|and)\b)\s*"
_CODES = "CAD|USD|EUR|GBP|AUD"
_BEFORE = rf"(?<![A-Za-z])(?:[A-Za-z]{{0,3}}\$|(?:{_CODES})(?![A-Za-z])(?:\s*\$)?|[\u20ac\u00a3])"
_AFTER = (
    rf"\s*(?:(?:{_CODES}|(?:Canadian\s+|US\s+)?dollars?)(?![A-Za-z])|[$\u20ac\u00a3])"
    r"(?!\s*\$?\s*\d)"
)
_NOT_MONEY = r"(?!\s*-?\s*(?:days?|nights?|meals?|months?|hours?|km|%))"
_AMOUNT = re.compile(
    rf"(?P<before>{_BEFORE}(?=\s*-?[\d.]))\s*(?P<first>-?{_NUM})(?P<unit>[A-Za-z]*)"
    rf"(?:{_TO}(?P<second>{_NUM}){_NOT_MONEY})?(?P<after>{_AFTER})?"
    rf"|(?<![\w.,-])(?:(?P<low>{_NUM}){_TO})?(?P<only>-?{_NUM})(?P<suffix>{_AFTER})",
    re.IGNORECASE,
)
_DAYS = re.compile(
    rf"\bdays?\s*(?P<first>{_NUM})(?:{_TO}(?P<second>{_NUM}))?"
    rf"|(?<![\w.,-])(?:(?P<low>{_NUM}){_TO})?(?P<only>{_NUM})"
    r"(?:st|nd|rd|th)?[\s-]*(?:calendar\s+)?days?\b",
    re.IGNORECASE,
)
_CAD_MARKS = frozenset(
    {"", "$", "c$", "ca$", "cad$", "cad", "dollar", "dollars"}
    | {"canadiandollar", "canadiandollars"}
)


def _numbers(match: re.Match[str], names: Sequence[str]) -> list[Decimal]:
    return [Decimal(match[n].replace(",", "")) for n in names if match[n]]


def _cad_amounts(text: str) -> list[Decimal | None]:
    """Every money amount in the text; None for another currency or a bad number."""
    amounts: list[Decimal | None] = []
    for match in _AMOUNT.finditer(re.sub(r"[*_`\\]", "", text)):
        marks = (
            "".join((match[n] or "").split()) for n in ("before", "after", "suffix")
        )
        is_cad = all(mark.casefold() in _CAD_MARKS for mark in marks)
        if not is_cad or (match["unit"] or "").casefold() not in ("", "cad"):
            amounts.append(None)
        else:
            amounts.extend(_numbers(match, ("first", "second", "low", "only")))
    return amounts


def _day_counts(text: str) -> list[Decimal | None]:
    text = re.sub(r"[*_`\\]", "", text)
    names = ("first", "second", "low", "only")
    return [n for match in _DAYS.finditer(text) for n in _numbers(match, names)]


def _only_number(text: str, unit: str, expected: Decimal) -> bool:
    """True when the text gives the expected number and no other one of its unit."""
    found = _cad_amounts(text) if unit == "cad" else _day_counts(text)
    return bool(found) and all(number == expected for number in found)


# ------------------------------------------------------------- controls
# Teammates' modules are loaded by name, only when a real run starts, because they
# are not on this branch yet.


class _RequestProbe:
    """Takes the place of a Bedrock client to record a request; nothing is sent."""

    class Recorded(Exception):
        pass

    def __init__(self) -> None:
        self.request: dict[str, Any] = {}

    def converse(self, **request: Any) -> None:
        self.request = request
        raise self.Recorded


def _recorded_request(call: Callable[[_RequestProbe], object]) -> dict[str, Any]:
    probe = _RequestProbe()
    try:
        call(probe)
    except _RequestProbe.Recorded:
        pass
    if not probe.request:
        raise SetupError("A model request could not be recorded.")
    return probe.request


def _worker_prompt() -> dict[str, Any]:
    """The worker prompt with fixed sample values, so formatting changes count too."""
    prompts, rag = import_module("src.prompts"), import_module("src.rag")
    sample = {"id": "POL-000", "chunk_id": "c", "category": "meal", "content": "<x>"}
    rendered = [
        [
            [message.type, message.content]
            for message in prompts.WORKER_PROMPT.invoke(
                {
                    "request": prompts.format_request("<request>"),
                    "policies": prompts.format_policies(documents),
                    "facts": prompts.format_facts(facts),
                    "feedback": prompts.format_feedback(feedback),
                }
            ).to_messages()
        ]
        for documents, facts, feedback in (
            ([sample, sample], {"claim_id": "EXP000"}, "<feedback>"),
            ([], {}, ""),
        )
    ]
    return {"messages": rendered, "tool": rag._worker_tool()}


def _worker_settings() -> dict[str, Any]:
    """Read from the model object the worker builds; building it calls nothing."""
    binding = import_module("src.rag")._default_model().first
    model = binding.bound
    return {
        "model_id": model.model_id,
        "temperature": model.temperature,
        "max_tokens": model.max_tokens,
        "top_p": model.top_p,
        "stop_sequences": model.stop_sequences,
        "additional_model_request_fields": model.additional_model_request_fields,
        "tool_choice": binding.kwargs.get("tool_choice"),
    }


def _store_sha256(store: Path | None, embeddings: Any) -> str:
    """Hash the chunks the run will search, which may differ from policies.json."""
    ingest = import_module("src.ingest")
    with ingest.open_store(store, None, embeddings, create=False) as chroma:
        found = chroma.get(include=["documents", "metadatas"])
    chunks = zip(found["ids"], found["documents"], found["metadatas"], strict=True)
    return _sha256_json(sorted(chunks, key=lambda chunk: str(chunk[0])))


def _faked_pieces(models: Mapping[str, Any], pieces: Sequence[str]) -> set[str]:
    unknown = sorted(set(models) - set(pieces))
    if unknown:
        raise ValueError(f"models can replace only {list(pieces)}, not {unknown}")
    return {piece for piece in pieces if models.get(piece) is not None}


def _model_calls(faked: set[str], pieces: Sequence[str]) -> dict[str, str]:
    return {"overall": "faked" if faked else "real"} | {
        MODEL_PIECES[p]: "faked" if p in faked else "real" for p in pieces
    }


def _collect_controls(
    models: Mapping[str, Any], store: Path | None, pieces: Sequence[str]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (controls, model config) before any model call is made."""
    ingest = import_module("src.ingest")
    faked = _faked_pieces(models, pieces)
    missing = [name for name in AWS_SETTINGS if not os.environ.get(name, "").strip()]
    if missing and len(faked) < len(pieces):
        raise SetupError(f"Set {' and '.join(missing)} to use Bedrock.")
    sample = "sample request"
    try:
        embeddings = models.get("embeddings")
        if embeddings is None:
            embeddings = ingest.get_embeddings()
        prompts: dict[str, Any] = {"worker": _worker_prompt()}
        settings: dict[str, Any] = {
            "worker": MOCK if "worker_model" in faked else _worker_settings()
        }
        if "classifier" in pieces:
            classifier = import_module("src.classifier").BedrockClassifier
            reviewer = import_module("src.reviewer").BedrockReviewer
            history = [{"role": "user", "content": sample}]
            requests = {
                "classifier": _recorded_request(
                    lambda client: classifier(client).classify(history)
                ),
                "reviewer": _recorded_request(
                    lambda client: reviewer(client).review({"request": sample})
                ),
            }
            for name, request in requests.items():
                generation = {
                    "model_id": request.pop("modelId"),
                    "inference": request.pop("inferenceConfig"),
                }
                settings[name] = MOCK if name in faked else generation
                prompts[name] = request
        controls = {
            "corpus_sha256": _store_sha256(store, embeddings),
            "prompt_sha256": _sha256_json(prompts),
            "embedding_fingerprint": ingest.embedding_fingerprint(embeddings),
            "generation_settings": settings,
        }
    except (ImportError, SetupError):
        raise
    except Exception as exc:
        # Only the store's fixed guidance is safe to show.
        fallback = f"The experiment controls could not be read ({type(exc).__name__})."
        raise SetupError(getattr(exc, "guidance", fallback)) from exc
    worker = settings["worker"]
    return controls, {
        "chat_model_id": MOCK if worker == MOCK else worker["model_id"],
        "embedding_model_id": (
            MOCK if "embeddings" in faked else ingest.EMBEDDING_MODEL_ID
        ),
        "region": MOCK if len(faked) == len(pieces) else os.environ["AWS_REGION"],
        "model_calls": _model_calls(faked, pieces),
    }


def _mock_controls(pieces: Sequence[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    """For fully injected callables, which use no corpus, prompt or model."""
    controls = dict.fromkeys(CONTROL_LABELS, MOCK)
    models = dict.fromkeys(("chat_model_id", "embedding_model_id", "region"), MOCK)
    return dict(controls), {**models, "model_calls": _model_calls(set(pieces), pieces)}


# ------------------------------------------------------------ components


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
    exact = EXACT_NUMBERS.get(question["id"])
    if exact and not _only_number(answer["answer"], *exact):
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
    question: Mapping[str, Any],
    k: int,
    retrieve: Retrieve,
    generate: Generate,
    *,
    calls_visible: bool,
) -> tuple[dict[str, Any], dict[str, float], dict[str, dict[str, int]]]:
    """``calls_visible``: a model call by ``generate`` always reaches the tracker."""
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
        "usage": _question_usage(None, True),
        "model_calls_started": 0,
        "model_calls_with_usage": 0,
        "failure": None,
    }
    timing: dict[str, float] = {}

    started = time.perf_counter()
    try:
        docs = retrieve(question["question"], k=k, category=None)
        retrieved = _check_documents(docs)
    except Exception as exc:
        timing["retrieve_ms"] = (time.perf_counter() - started) * 1000
        record["failure"] = _failure("retrieve", exc)
        return record, timing, {}  # The model was never called: a known zero.
    timing["retrieve_ms"] = (time.perf_counter() - started) * 1000
    record["retrieved_ids"] = retrieved
    found = len(set(expected) & set(retrieved))
    record["recall"] = _ratio(found, len(expected))
    record["hit"] = bool(expected) and found == len(set(expected))

    tracker = _CallTracker()
    started = time.perf_counter()
    try:
        token = _TRACKER.set(tracker)
        try:
            raw = generate(question["question"], docs, {}, "")
        finally:
            _TRACKER.reset(token)
            # The worker answers without a model call when there is no evidence.
            record["usage"] = _question_usage(tracker, calls_visible or not docs)
            record["model_calls_started"] = tracker.started
            record["model_calls_with_usage"] = tracker.reported
        answer = _check_answer(raw)
    except Exception as exc:
        timing["generate_ms"] = (time.perf_counter() - started) * 1000
        record["failure"] = _failure("generate", exc)
        if _is_citation_error(exc):
            record["citation_valid"] = False
        return record, timing, tracker.by_model
    timing["generate_ms"] = (time.perf_counter() - started) * 1000
    record.update(answer)
    record["citation_valid"] = set(answer["sources"]) <= set(retrieved)
    record["answer_correct"] = _answer_correct(question, answer)
    record["grounded_pass"] = (
        record["citation_valid"]
        and _grounded(question, answer)
        and record["answer_correct"]
    )
    return record, timing, tracker.by_model


def evaluate_components(
    k: int,
    *,
    retrieve: Retrieve | None = None,
    generate: Generate | None = None,
    models: Mapping[str, Any] | None = None,
    store: Path | None = None,
    questions_path: str | Path | None = None,
    rates: Rates | None = None,
) -> dict[str, Any]:
    """Score retrieval and grounded answers on the labelled questions at one k.

    ``models`` replaces ``embeddings`` or ``worker_model`` and keeps the real
    retriever and worker. ``retrieve`` and ``generate`` replace those completely.
    """
    if type(k) is not int or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}")
    if (retrieve is None) != (generate is None):
        raise ValueError("pass both retrieve= and generate=, or neither")
    path = Path(questions_path) if questions_path else DEFAULT_QUESTIONS_PATH
    questions = load_questions(path)
    models = models or {}
    calls_visible = False
    if retrieve is None or generate is None:
        retrieval, rag = import_module("src.retrieval"), import_module("src.rag")
        retrieve = partial(
            retrieval.retrieve_documents,
            persist_dir=store,
            embeddings=models.get("embeddings"),
        )
        generate = partial(rag.generate_answer, model=models.get("worker_model"))
        calls_visible = models.get("worker_model") is None
        controls, config = _collect_controls(models, store, COMPONENT_PIECES)
    else:
        controls, config = _mock_controls(COMPONENT_PIECES)
    live = config["model_calls"]["overall"] == "real"
    run = _run_block(path, len(questions))

    records: list[dict[str, Any]] = []
    per_question_timing: dict[str, dict[str, float]] = {}
    usage_by_model: dict[str, dict[str, int]] = {}
    for question in questions:
        record, timing, usage = _evaluate_question(
            question, k, retrieve, generate, calls_visible=calls_visible
        )
        records.append(record)
        per_question_timing[record["id"]] = {
            key: round(value, 1) for key, value in timing.items()
        }
        for model, counts in usage.items():
            _add_counts(usage_by_model, model, counts)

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

    usage_states = {
        state: sum(r["usage"] == state for r in records)
        for state in ("reported", "known_zero", "unknown")
    }
    complete = usage_states["unknown"] == 0
    observed: tuple[int | str, int | str] = (UNAVAILABLE, UNAVAILABLE)
    if usage_by_model or complete:
        observed = (
            sum(c["input_tokens"] for c in usage_by_model.values()),
            sum(c["output_tokens"] for c in usage_by_model.values()),
        )
    input_tokens, output_tokens = observed if complete else (UNAVAILABLE, UNAVAILABLE)
    embedding_estimate = estimate_embedding_tokens([q["question"] for q in questions])
    usage_block = {
        "chat": {
            "source": "observed per model call through a LangChain callback",
            "complete": complete,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "observed_subtotal": {
                "input_tokens": observed[0],
                "output_tokens": observed[1],
                "by_model": usage_by_model or ({} if complete else UNAVAILABLE),
            },
            "questions": usage_states,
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
        "mode": "live" if live else MOCK,
        "k": k,
        "run": run,
        "controls": controls,
        "config": config
        | {"category": None, "facts": {}, "feedback": "", "retrieval_k": k},
        "metrics": metrics,
        "usage": usage_block,
        "cost": compute_cost(
            input_tokens, output_tokens, embedding_estimate, rates, observed=observed
        ),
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


# ``open_session(adapters)`` returns run(message, thread_id) and, when resuming is
# possible, resume(decision, thread_id, action_id). Both share one runtime.
Run = Callable[[str, str], Mapping[str, Any]]
Resume = Callable[[str, str, str], Mapping[str, Any]]
OpenSession = Callable[[Any], tuple[Run, Resume | None]]


class _LookupFault:
    """TS-06: every claim lookup fails."""

    adapter = "lookup_claim"

    def __init__(self, inner: Callable[..., Any]) -> None:
        self.fired = 0

    def __call__(self, claim_id: str) -> Any:
        self.fired += 1
        raise OSError("injected lookup failure")


class _WrongDraftFault:
    """TS-07: a fixed wrong draft replaces the first ``limit`` drafts (None: all)."""

    adapter = "generate_answer"

    def __init__(self, inner: Callable[..., Any], *, limit: int | None) -> None:
        self.inner = inner
        self.limit = limit
        self.fired = 0

    def __call__(self, request: str, documents: Any, facts: Any, feedback: str) -> Any:
        if self.limit is not None and self.fired >= self.limit:
            return self.inner(request, documents, facts, feedback)
        self.fired += 1
        return {
            "answer": "The limit is CAD 400 per meal.",
            "sources": ["POL-001"],
            "supported": True,
        }


Fault = _LookupFault | _WrongDraftFault
FAULTS: dict[str, Callable[[Callable[..., Any]], Fault]] = {
    "lookup_claim raises OSError": _LookupFault,
    "first draft incorrect; second corrected": partial(_WrongDraftFault, limit=1),
    "both drafts incorrect": partial(_WrongDraftFault, limit=None),
}


def _inject_fault(case: Mapping[str, Any], adapters: Any) -> tuple[Any, Fault | None]:
    """Wrap one adapter with the scenario's deliberate fault, if it has one."""
    if "inject" not in case:
        return adapters, None
    build = FAULTS[case["inject"]]
    fault = build(
        adapters.lookup_claim if build is _LookupFault else adapters.generate_answer
    )
    return dataclasses.replace(adapters, **{fault.adapter: fault}), fault


def _wrap_adapters(
    adapters: Any, k: int, submissions_path: Path, audit_path: Path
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
    changes: dict[str, Any] = {"retrieve_documents": retriever, "submit_claim": submit}
    write_log = getattr(adapters, "write_log", None)
    if write_log is not None:
        changes["write_log"] = partial(write_log, log_path=audit_path)
    return dataclasses.replace(adapters, **changes), retriever, submit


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
        # A number is a CAD limit (TS-01), so "40" must not match CAD 40.01 or 140.
        ok = isinstance(answer, str) and (
            _only_number(answer, "cad", Decimal(needle))
            if re.fullmatch(_NUM, needle)
            else needle in answer
        )
        checks["answer_contains"] = _check(needle, answer, ok)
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
    open_session: OpenSession,
    make_adapters: Callable[[Mapping[str, Any]], tuple[Any, Fault | None]],
) -> dict[str, Any]:
    thread_id = f"eval-k{k}-{case['id']}"
    record: dict[str, Any] = {
        "id": case["id"],
        "thread_id": thread_id,
        "passed": False,
        "reason": None,
        "failure": None,
        "injected_fault": None,
        "k_calls": [],
        "checks": {},
        "unchecked": [],
    }
    retriever: _FixedK | None = None
    submit: _CountingSubmit | None = None
    fault: Fault | None = None
    result: Mapping[str, Any] | None = None
    paused: Mapping[str, Any] | None = None
    writes_before: int | None = None
    # Fresh submissions and audit files per scenario run, so writes are real rows and
    # no run (another scenario, or the other k) sees an earlier run's records.
    with tempfile.TemporaryDirectory(
        prefix="exp04-submissions-", ignore_cleanup_errors=True
    ) as tmp:
        submissions = Path(tmp) / "submissions.jsonl"
        rows_at_start = _count_rows(submissions)
        try:
            adapters, fault = make_adapters(case)
            adapters, retriever, submit = _wrap_adapters(
                adapters, k, submissions, Path(tmp) / "audit.jsonl"
            )
            run, resume = open_session(adapters)
            if case.get("prior_message"):
                run(case["prior_message"], thread_id)
            result = run(case["message"], thread_id)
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
                    result = resume(case["human_decision"], thread_id, action_id)
        except Exception as exc:
            record["failure"] = _failure("workflow", exc)
        writes = _count_rows(submissions) - rows_at_start
    if fault is not None:
        record["injected_fault"] = {
            "scenario": case["id"],
            "fault": case["inject"],
            "adapter": fault.adapter,
            "fired": fault.fired,
        }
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
    models: Mapping[str, Any] | None = None,
    store: Path | None = None,
    scenarios_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run TS-01..TS-10 with identical inputs and decisions; only k differs.

    By default every scenario gets its own ``WorkflowRuntime`` over
    ``src.runtime.build_adapters``. ``models`` replaces any of its four models with
    a fake. The runner wraps the adapters with a fixed-k retriever, temporary
    submissions and audit files, and the TS-06 or TS-07 fault, so the graph code is
    never modified. Writes are the rows the submissions file gained.

    ``workflow(message, thread_id, adapters)``, ``make_adapters(case)`` and
    ``resume(decision, thread_id, action_id, adapters)`` replace the real graph.
    """
    if type(k) is not int or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}")
    path = Path(scenarios_path) if scenarios_path else DEFAULT_SCENARIOS_PATH
    scenarios = json.loads(path.read_text(encoding="utf-8"))
    pieces = tuple(MODEL_PIECES)
    models = models or {}
    build: Callable[[Mapping[str, Any]], tuple[Any, Fault | None]]
    open_session: OpenSession
    if workflow is None and make_adapters is None and resume is None:
        runtime, approval = import_module("src.runtime"), import_module("src.approval")
        injected = [
            case["inject"]
            for scenario in scenarios
            for case in (scenario, scenario.get("repeat_failure_variant") or {})
            if "inject" in case
        ]
        if unknown := sorted(set(injected) - set(FAULTS)):
            raise ValueError(f"no fault is defined for {unknown}")
        controls, config = _collect_controls(models, store, pieces)
        options = {**models, "persist_dir": store}

        def build(case: Mapping[str, Any]) -> tuple[Any, Fault | None]:
            return _inject_fault(case, runtime.build_adapters(**options))

        def open_session(adapters: Any) -> tuple[Run, Resume | None]:
            session = approval.WorkflowRuntime(adapters)
            return session.run, session.resume

        resume_wired = True
    elif workflow is not None and make_adapters is not None:
        run_injected, adapters_for, resume_injected = workflow, make_adapters, resume
        controls, config = _mock_controls(pieces)

        def build(case: Mapping[str, Any]) -> tuple[Any, Fault | None]:
            return adapters_for(case), None

        def open_session(adapters: Any) -> tuple[Run, Resume | None]:
            def run(message: str, thread_id: str) -> Mapping[str, Any]:
                return run_injected(message, thread_id, adapters)

            if resume_injected is None:
                return run, None
            return run, lambda *args: resume_injected(*args, adapters)

        resume_wired = resume is not None
    else:
        raise ValueError("pass both workflow= and make_adapters=, or neither")
    integrated = config["model_calls"]["overall"] == "real"
    run_block = _run_block(path, len(scenarios))

    records: list[dict[str, Any]] = []
    timing: dict[str, float] = {}
    for scenario in scenarios:
        started = time.perf_counter()
        record = _run_case(scenario, k, open_session, build)
        variant = scenario.get("repeat_failure_variant")
        if variant:
            case = {
                "id": f"{scenario['id']}-repeat",
                "message": scenario["message"],
                "expected_route": scenario["expected_route"],
                **variant,
            }
            record["variant"] = _run_case(case, k, open_session, build)
            record["passed"] = record["passed"] and record["variant"]["passed"]
        timing[scenario["id"]] = round((time.perf_counter() - started) * 1000, 1)
        records.append(record)

    runs = [r for record in records for r in (record, record.get("variant")) if r]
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
        "used_k": sorted({call["used_k"] for r in runs for call in r["k_calls"]}),
    }
    return {
        "kind": "scenarios",
        "schema_version": SCHEMA_VERSION,
        "mode": "integrated" if integrated else MOCK,
        "k": k,
        "run": run_block,
        "controls": controls,
        "config": config | {"retrieval_k": k, "resume_wired": resume_wired},
        # Part of the test on purpose. They do not affect "mode".
        "injected_faults": [r["injected_fault"] for r in runs if r["injected_fault"]],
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


def _recorded(result: Mapping[str, Any], *keys: str) -> str:
    """A value for the footer. A missing one must not hide the banner."""
    value: Any = result
    for key in keys:
        value = value.get(key) if isinstance(value, Mapping) else None
    return NOT_RECORDED if value is None else str(value)


def _overall_calls(result: Mapping[str, Any]) -> str:
    return _recorded(result, "config", "model_calls", "overall")


def _component_rows(result: Mapping[str, Any]) -> list[tuple[str, str]]:
    m, usage, cost, timing = (
        result["metrics"],
        result["usage"],
        result["cost"],
        result["timing"],
    )
    subtotal = usage["chat"]["observed_subtotal"]
    partial_note = "" if usage["chat"]["complete"] else " (partial)"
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
        ("Chat input / output tokens (whole run)",
         f"{_cell(usage['chat']['input_tokens'])} / {_cell(usage['chat']['output_tokens'])}"),
        ("Chat input / output tokens (observed subtotal)",
         f"{_cell(subtotal['input_tokens'])} / {_cell(subtotal['output_tokens'])}{partial_note}"),
        ("Questions with unknown usage", _cell(usage["chat"]["questions"]["unknown"])),
        ("Embedding tokens (estimate, chars/4)", _cell(usage["embedding"]["tokens_estimate"])),
        ("Chat cost USD (whole run)", _cell(cost["chat_usd"])),
        ("Chat cost USD (observed subtotal)",
         f"{_cell(cost['chat_usd_observed_subtotal'])}{partial_note}"),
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


def _short(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True)
    return f"{text[:12]}..." if re.fullmatch(r"[0-9a-f]{64}", text) else text


def control_differences(a: Mapping[str, Any], b: Mapping[str, Any]) -> list[str]:
    """Everything except k that must match. A control that is missing cannot match."""
    values = [
        ("labelled fixture", *(r.get("run", {}).get("fixture", {}).get("sha256") for r in (a, b))),
        ("mode", a.get("mode"), b.get("mode")),
    ]  # fmt: skip
    for block, labels in (("controls", CONTROL_LABELS), ("config", CONFIG_LABELS)):
        for key, label in labels.items():
            values.append((label, *(r.get(block, {}).get(key) for r in (a, b))))
    return [
        f"{label}: {_short(left or NOT_RECORDED)} vs {_short(right or NOT_RECORDED)}"
        for label, left, right in values
        if left != right or not left
    ]


def compare_table(a: Mapping[str, Any], b: Mapping[str, Any]) -> tuple[str, list[str]]:
    """Markdown before/after table, with a banner if anything but k differs.

    Also returns warnings about differences that do not break the comparison.
    """
    if a.get("kind") != b.get("kind"):
        raise ValueError(f"cannot compare {a.get('kind')!r} with {b.get('kind')!r}")
    if {a.get("schema_version"), b.get("schema_version")} != {SCHEMA_VERSION}:
        raise ValueError(f"both results must use schema version {SCHEMA_VERSION}")
    warnings = []
    if a["k"] == b["k"]:
        warnings.append(f"both results use k={a['k']}")
    if a["run"]["git_commit"] != b["run"]["git_commit"]:
        warnings.append("the git commit differs between runs")
    if a["run"].get("packages") != b["run"].get("packages"):
        warnings.append("package versions differ between runs")
    if any(
        a.get("cost", {}).get(key) != b.get("cost", {}).get(key)
        for key in ("rate_date", "rates_usd_per_1k")
    ):
        warnings.append("rates differ between runs, so the cost rows do not compare")
    rows_for = _component_rows if a["kind"] == "components" else _scenario_rows
    lines = []
    if differences := control_differences(a, b):
        lines.append(f"> **{NOT_CONTROLLED}.** More than k differs between these runs:")
        lines += [f"> - {difference}" for difference in differences]
        lines.append("")
    if MOCK in (a.get("mode"), b.get("mode")):
        lines += [
            "> **MOCK: not a measured result.** Model calls were faked.",
            "",
        ]
    lines += [f"| Metric | k={a['k']} | k={b['k']} |", "|---|---|---|"]
    left, right = dict(rows_for(a)), dict(rows_for(b))
    for name in dict.fromkeys([*left, *right]):  # different fixtures: different rows
        cells = (side.get(name, "not in this report") for side in (left, right))
        lines.append(f"| {name} | {' | '.join(cells)} |")
    lines.append("")
    lines.append(
        f"Mode: {_recorded(a, 'mode')} / {_recorded(b, 'mode')}. Model calls: "
        f"{_overall_calls(a)} / {_overall_calls(b)}. Fixture sha256: "
        f"{_recorded(a, 'run', 'fixture', 'sha256')[:12]} / "
        f"{_recorded(b, 'run', 'fixture', 'sha256')[:12]}. "
        f"Commit: {a['run']['git_commit'][:12]} / {b['run']['git_commit'][:12]}."
    )
    faults = {
        f"{fault['scenario']} ({fault['fault']})"
        for result in (a, b)
        for fault in result.get("injected_faults", [])
    }
    if faults:
        lines.append(f"Deliberate faults in the test: {'; '.join(sorted(faults))}.")
    if a["kind"] == "components":
        lines.append(
            f"Models: {_recorded(a, 'config', 'chat_model_id')}, "
            f"{_recorded(a, 'config', 'embedding_model_id')}; "
            f"region {_recorded(a, 'config', 'region')}; rate date "
            f"{a['cost']['rate_date']} / {b['cost']['rate_date']}."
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
        run.add_argument(
            "--store",
            type=Path,
            default=None,
            help="Ingested Chroma directory (default: runtime/chroma).",
        )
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


def main(
    argv: list[str] | None = None, *, models: Mapping[str, Any] | None = None
) -> int:
    """Exit 0 on success, 1 if a run cannot start or the comparison is not
    controlled, and 2 for bad arguments or files.

    ``models`` replaces real models with fakes. It is for tests, so the command line
    has no option for it.
    """
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "compare":
        try:
            a, b = (json.loads(p.read_text(encoding="utf-8")) for p in (args.a, args.b))
            if not isinstance(a, dict) or not isinstance(b, dict):
                raise ValueError("each result file must hold one JSON object")
            table, warnings = compare_table(a, b)
            differences = control_differences(a, b)
        except KeyError as exc:
            print(f"error: a result file has no {exc} field", file=sys.stderr)
            return 2
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        for warning in warnings:
            print(f"warning: {warning}", file=sys.stderr)
        print(table)
        if differences:
            print(f"error: {NOT_CONTROLLED}", file=sys.stderr)
            return 1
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
                args.k,
                questions_path=args.questions,
                rates=rates,
                models=models,
                store=args.store,
            )
        else:
            result = evaluate_scenarios(args.k, models=models, store=args.store)
    except SetupError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except ImportError as exc:
        print(
            f"error: real components are not on this branch yet ({exc})",
            file=sys.stderr,
        )
        return 1
    _write_result(args.out, result, args.force)
    print(
        f"wrote {args.out} (mode={result['mode']}, k={result['k']}, "
        f"model calls: {_overall_calls(result)})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
