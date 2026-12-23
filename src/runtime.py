"""The one place that connects the real ExpenseGuard parts (issue #29).

``build_adapters`` returns the configured adapters for the graph, and
``build_runtime`` wraps them in a checkpointed ``WorkflowRuntime``. Neither calls
AWS: every Bedrock client is created on first use. The keyword arguments replace
only the four model calls and the file paths, so tests keep everything else real.

This module must not import ``src.graph`` at the top level, because
``src.graph.build_adapters`` imports this one.

Run ``python -m src.runtime --check`` before a demo. The graph turns every
failure into the same escalation, so this is what shows a broken AWS setup.
"""

import argparse
import math
import os
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from botocore.exceptions import ClientError
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import LanguageModelInput
from langchain_core.runnables import Runnable
from pydantic import ValidationError

from src.approval import WorkflowRuntime
from src.audit import write_log
from src.classifier import BedrockClassifier, Classification, ClassifierProtocol
from src.ingest import StoreUnavailableError, get_embeddings, open_store
from src.nodes import WorkflowAdapters
from src.rag import generate_answer
from src.retrieval import get_policy_documents, retrieve_documents
from src.reviewer import BedrockReviewer, ReviewerProtocol, ReviewOutput, review_draft
from src.tools import lookup_claim, submit_claim

AWS_SETTINGS = ("AWS_PROFILE", "AWS_REGION")
# A provider's error code, like its message, can contain arbitrary text.
_SAFE_ERROR_CODES = {
    "AccessDeniedException",
    "ExpiredTokenException",
    "InternalServerException",
    "ModelErrorException",
    "ModelNotReadyException",
    "ModelTimeoutException",
    "ResourceNotFoundException",
    "ServiceQuotaExceededException",
    "ServiceUnavailableException",
    "ThrottlingException",
    "UnrecognizedClientException",
    "ValidationException",
}

_CHECK_REQUEST = "What is the meal expense limit?"
_CHECK_POLICY = {
    "id": "POL-001",
    "chunk_id": "POL-001-000",
    "category": "meal",
    "content": "Meal expenses have a maximum reimbursable amount of CAD 40 per meal.",
}


class RuntimeConfigError(RuntimeError):
    """A required setting is missing; the message has its name, never a value."""


def _missing_settings() -> list[str]:
    return [name for name in AWS_SETTINGS if not os.environ.get(name, "").strip()]


def build_adapters(
    *,
    classifier: ClassifierProtocol | None = None,
    embeddings: Embeddings | None = None,
    worker_model: Runnable[LanguageModelInput, Any] | None = None,
    reviewer: ReviewerProtocol | None = None,
    persist_dir: str | Path | None = None,
    claims_path: str | Path | None = None,
    submissions_path: str | Path | None = None,
    log_path: str | Path | None = None,
) -> WorkflowAdapters:
    """Connect the real tools, audit, retrieval, worker and reviewer.

    Raises RuntimeConfigError if a model call would use Bedrock and AWS_PROFILE or
    AWS_REGION is missing, so the UI reports a setup problem at startup.

    ``submit_claim`` gets only its file paths here. The graph must supply
    ``approved_claim``. Looking the claim up again here would defeat the check
    that it has not changed since the human approved it.
    """
    missing = _missing_settings()
    if missing and None in (classifier, embeddings, worker_model, reviewer):
        raise RuntimeConfigError(f"Set {' and '.join(missing)} to use Bedrock.")
    return WorkflowAdapters(
        classifier=classifier if classifier is not None else BedrockClassifier(),
        retrieve_documents=partial(
            retrieve_documents, persist_dir=persist_dir, embeddings=embeddings
        ),
        get_policy_documents=partial(get_policy_documents, persist_dir=persist_dir),
        generate_answer=partial(generate_answer, model=worker_model),
        lookup_claim=partial(lookup_claim, claims_path=claims_path),
        submit_claim=partial(
            submit_claim, claims_path=claims_path, submissions_path=submissions_path
        ),
        write_log=partial(write_log, log_path=log_path),
        reviewer=partial(
            review_draft,
            reviewer=reviewer if reviewer is not None else BedrockReviewer(),
        ),
    )


def build_runtime(**options: Any) -> WorkflowRuntime:
    """A new checkpointed runtime; takes the same arguments as build_adapters."""
    return WorkflowRuntime(build_adapters(**options))


def _error_name(error: BaseException) -> str:
    """The class name, or the AWS error code when boto3 has no class for it."""
    if isinstance(error, ClientError):
        code = error.response.get("Error", {}).get("Code")
        if isinstance(code, str) and code in _SAFE_ERROR_CODES:
            return code
        return "ClientError"
    return type(error).__name__


def _cause(error: BaseException) -> BaseException | None:
    if isinstance(error, ValidationError):
        # LangChain builds its clients inside Pydantic validators. Pydantic keeps
        # the original error, such as ProfileNotFound, here instead of chaining it.
        for detail in error.errors(include_url=False, include_input=False):
            original = detail.get("ctx", {}).get("error")
            if isinstance(original, BaseException):
                return original
    if error.__cause__ is not None or error.__suppress_context__:
        return error.__cause__
    return error.__context__


def _error_type(error: BaseException) -> str:
    """Name the error and its root cause. Messages may hold account details."""
    root = error
    seen = {id(root)}
    while (cause := _cause(root)) is not None and id(cause) not in seen:
        seen.add(id(cause))
        root = cause
    name = _error_name(error)
    return name if root is error else f"{name} ({_error_name(root)})"


def run_checks(
    *,
    classifier: ClassifierProtocol | None = None,
    embeddings: Embeddings | None = None,
    worker_model: Runnable[LanguageModelInput, Any] | None = None,
    reviewer: ReviewerProtocol | None = None,
    persist_dir: str | Path | None = None,
) -> bool:
    """Print one line per check; return True only if every check passed.

    The model checks call the providers directly, because ``classify_request`` and
    ``review_draft`` hide the error type. OK means the call returned valid output,
    not that the answer was good. If a setting is missing the model checks are
    skipped, because boto3 could otherwise use a different account.
    """
    missing = _missing_settings()
    stored_dimensions = None

    def check_store() -> None:
        nonlocal stored_dimensions
        embedder = embeddings
        if embedder is None and not missing:
            try:
                embedder = get_embeddings()
            except Exception:
                pass  # The embeddings check reports it. Still check the store.
        with open_store(persist_dir, None, embedder, create=False) as store:
            sample = store.get(limit=1, include=["embeddings"])["embeddings"]
            if sample is None or not len(sample) or not len(sample[0]):
                raise StoreUnavailableError("No policy vectors")
            stored_dimensions = len(sample[0])

    def check_embeddings() -> None:
        embedder = embeddings if embeddings is not None else get_embeddings()
        vector = embedder.embed_query(_CHECK_REQUEST)
        if (
            not isinstance(vector, list)
            or not vector
            or (stored_dimensions is not None and len(vector) != stored_dimensions)
            or not all(type(x) in (int, float) and math.isfinite(x) for x in vector)
        ):
            raise ValueError("Invalid query embedding")

    def check_classifier() -> None:
        model = classifier if classifier is not None else BedrockClassifier()
        raw = model.classify([{"role": "user", "content": _CHECK_REQUEST}])
        Classification.model_validate(raw)

    def check_worker() -> None:
        generate_answer(_CHECK_REQUEST, [_CHECK_POLICY], {}, "", model=worker_model)

    def check_reviewer() -> None:
        model = reviewer if reviewer is not None else BedrockReviewer()
        raw = model.review(
            {
                "request": _CHECK_REQUEST,
                "documents": [_CHECK_POLICY],
                "facts": {},
                "draft": "The limit is CAD 40 per meal.",
                "sources": ["POL-001"],
                "history": [],
                "feedback": "",
            }
        )
        ReviewOutput.model_validate(raw)

    passed = not missing

    def report(name: str, result: str) -> None:
        print(f"{name:<13} {result}", flush=True)

    def run(name: str, check: Callable[[], None]) -> None:
        nonlocal passed
        try:
            check()
        except Exception as error:
            passed = False
            report(name, f"FAIL {_error_type(error)}")
        else:
            report(name, "OK")

    for setting in AWS_SETTINGS:
        report(setting, "FAIL not set" if setting in missing else "OK")
    run("policy store", check_store)
    for name, check in (
        ("embeddings", check_embeddings),
        ("classifier", check_classifier),
        ("worker", check_worker),
        ("reviewer", check_reviewer),
    ):
        if missing:
            report(name, "SKIPPED")
        else:
            run(name, check)
    return passed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.runtime",
        description="Check the ExpenseGuard real-mode setup.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        required=True,
        help="Check settings and the policy store, then make four small Bedrock calls.",
    )
    parser.parse_args(argv)
    return 0 if run_checks() else 1


if __name__ == "__main__":
    raise SystemExit(main())
