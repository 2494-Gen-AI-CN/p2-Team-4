"""EXP-03 grounded worker: the model proposes, Python verifies.

``generate_answer`` masks its inputs, renders the worker prompt, calls Nova Lite
with structured output, and then checks every citation against the supplied
documents. Any invalid output raises; there is no success-shaped fallback.
AWS settings come only from the ``AWS_PROFILE`` / ``AWS_REGION`` environment
variables, and the Bedrock client is built only when no model is injected.
"""

import os
import re
import string
from collections.abc import Callable, Mapping
from typing import Annotated, Any

from botocore.config import Config
from langchain_aws import ChatBedrockConverse
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import LanguageModelInput
from langchain_core.runnables import Runnable
from langchain_core.utils.function_calling import convert_to_openai_function
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.prompts import (
    WORKER_PROMPT,
    format_facts,
    format_feedback,
    format_policies,
    format_request,
)

MODEL_ID = "amazon.nova-lite-v1:0"
BEDROCK_RETRY_CONFIG = Config(retries={"mode": "adaptive", "total_max_attempts": 5})
# Nova supports only these top-level fields in a tool inputSchema:
# https://docs.aws.amazon.com/nova/latest/userguide/tool-use-definition.html
NOVA_SCHEMA_KEYS = ("type", "properties", "required")
UNSUPPORTED_ANSWER = "I do not know"
CATEGORIES = ("meal", "hotel", "transport", "general", "approval", "prohibited")
DOCUMENT_KEYS = frozenset({"id", "chunk_id", "category", "content"})
POLICY_ID_PATTERN = re.compile(r"POL-[0-9]{3}")
# Same pattern as EXP-06's _INLINE_POLICY_ID, so both sides agree on what counts
# as an inline citation.
_INLINE_POLICY_ID = re.compile(r"\bPOL-[A-Za-z0-9_-]+", re.I)


class WorkerError(RuntimeError):
    """Model setup, the provider or the network failed; the cause is chained."""


class WorkerOutputError(ValueError):
    """The model output does not match the structured answer schema."""


class CitationError(ValueError):
    """A supported answer cites evidence that was not supplied, or none at all."""


class MaskUnavailableError(RuntimeError):
    """src.privacy.mask_pii (EXP-05) cannot be imported; nothing is sent unmasked."""


class WorkerOutput(BaseModel):
    """Structured answer the model must return."""

    model_config = ConfigDict(extra="forbid", strict=True)

    answer: Annotated[
        str,
        Field(description='The answer or recommendation, or exactly "I do not know".'),
    ]
    sources: Annotated[
        list[str],
        Field(
            description="Every policy ID cited, taken only from the supplied policies."
        ),
    ]
    supported: Annotated[
        bool,
        Field(description="True only if the supplied evidence answers the request."),
    ]


def _refusal() -> dict[str, Any]:
    return {"answer": UNSUPPORTED_ANSWER, "sources": [], "supported": False}


def _worker_tool() -> dict[str, Any]:
    """WorkerOutput as a tool definition with only Nova-supported schema fields.

    This drops additionalProperties from the request; _parse still rejects extra keys.
    """
    tool = convert_to_openai_function(WorkerOutput)
    schema = tool["parameters"]
    return {**tool, "parameters": {key: schema[key] for key in NOVA_SCHEMA_KEYS}}


def _default_model() -> Runnable[LanguageModelInput, Any]:
    """Nova Lite with structured output; building it performs no network call."""
    llm = ChatBedrockConverse(
        model=MODEL_ID,
        temperature=0,
        region_name=os.environ.get("AWS_REGION"),
        credentials_profile_name=os.environ.get("AWS_PROFILE"),
        config=BEDROCK_RETRY_CONFIG,
    )
    return llm.with_structured_output(_worker_tool())


def _default_mask() -> Callable[[str], str]:
    try:
        from src.privacy import mask_pii
    except ImportError as exc:
        raise MaskUnavailableError(
            "PII masking is unavailable: src.privacy.mask_pii (EXP-05) could not be "
            "imported. Pass mask= explicitly; unmasked text is never sent."
        ) from exc
    mask: Callable[[str], str] = mask_pii
    return mask


def _check_inputs(
    request: object, documents: object, facts: object, feedback: object
) -> None:
    if not isinstance(request, str):
        raise TypeError("request must be a str")
    if not request.strip():
        raise ValueError("request must not be blank")
    if not isinstance(feedback, str):
        raise TypeError("feedback must be a str")
    if not isinstance(documents, list):
        raise TypeError("documents must be a list")
    for doc in documents:
        if not isinstance(doc, dict):
            raise TypeError("each document must be a dict")
        if set(doc) != DOCUMENT_KEYS:
            raise ValueError(
                "each document must have exactly id, chunk_id, category, content"
            )
        for key in DOCUMENT_KEYS:
            if not isinstance(doc[key], str):
                raise TypeError(f"document {key} must be a str")
            if not doc[key].strip():
                raise ValueError(f"document {key} must not be blank")
        if not POLICY_ID_PATTERN.fullmatch(doc["id"]):
            raise ValueError("document id must match POL-NNN")
        if doc["category"] not in CATEGORIES:
            raise ValueError("document category is not a policy category")
    if not isinstance(facts, dict):
        raise TypeError("facts must be a dict")
    if not all(isinstance(key, str) for key in facts):
        raise TypeError("facts keys must be str")


def _apply_mask(mask: Callable[[str], str], text: str) -> str:
    masked = mask(text)
    if not isinstance(masked, str):
        raise TypeError("mask must return a str")
    return masked


def _mask_value(mask: Callable[[str], str], value: object) -> object:
    """Mask strings at any depth, including dict keys; keep other scalars.

    Sets become lists, so two items that mask to the same token are both kept.
    """
    if isinstance(value, str):
        return _apply_mask(mask, value)
    if isinstance(value, dict):
        return _mask_dict(mask, value)
    if isinstance(value, (list, set, frozenset)):
        return [_mask_value(mask, item) for item in value]
    if isinstance(value, tuple):
        return tuple(_mask_value(mask, item) for item in value)
    return value


def _mask_dict(
    mask: Callable[[str], str], value: Mapping[Any, object]
) -> dict[Any, object]:
    """Mask keys and values; number keys that mask to the same token, losing none."""
    masked: dict[Any, object] = {}
    for key, item in value.items():
        base = _mask_value(mask, key)
        if isinstance(base, (list, tuple)):
            base = str(base)
        name, count = base, 2
        while name in masked:
            name, count = f"{base} ({count})", count + 1
        masked[name] = _mask_value(mask, item)
    return masked


def _is_refusal(answer: str) -> bool:
    """True for "I do not know" up to case, spacing, trailing punctuation and "don't"."""
    text = " ".join(answer.casefold().replace("\u2019", "'").split())
    text = text.rstrip(string.punctuation).rstrip()
    return text.replace("don't", "do not") == "i do not know"


def _parse(raw: object) -> WorkerOutput:
    if isinstance(raw, BaseModel):
        raw = raw.model_dump()
    try:
        return WorkerOutput.model_validate(raw)
    except ValidationError as exc:
        raise WorkerOutputError(
            "The model returned invalid structured output."
        ) from exc


def generate_answer(
    request: str,
    documents: list[dict[str, str]],
    facts: dict[str, Any],
    feedback: str,
    *,
    model: Runnable[LanguageModelInput, Any] | None = None,
    mask: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Return exactly {"answer": str, "sources": list[str], "supported": bool}.

    Raises TypeError/ValueError for bad input, MaskUnavailableError when no mask
    is available, WorkerError for model setup and provider failures,
    WorkerOutputError for malformed output and CitationError for invalid or
    missing citations.
    """
    _check_inputs(request, documents, facts, feedback)
    if not documents and not facts:
        return _refusal()

    if mask is None:
        mask = _default_mask()
    elif not callable(mask):
        raise TypeError("mask must be callable")

    masked_docs: list[Mapping[str, str]] = [
        {**doc, "content": _apply_mask(mask, doc["content"])} for doc in documents
    ]
    # Masked before rendering: str() of a nested value escapes non-breaking spaces,
    # which would hide a phone number from the mask.
    masked_facts = _mask_dict(mask, facts)
    prompt = WORKER_PROMPT.invoke(
        {
            "request": format_request(_apply_mask(mask, request)),
            "policies": format_policies(masked_docs),
            "facts": format_facts(masked_facts),
            "feedback": format_feedback(_apply_mask(mask, feedback)),
        }
    )

    if model is not None:
        runnable = model
    else:
        try:
            runnable = _default_model()
        except Exception as exc:
            raise WorkerError("The answer model could not be set up.") from exc
    try:
        raw = runnable.invoke(prompt)
    except (ValidationError, OutputParserException) as exc:
        raise WorkerOutputError(
            "The model returned invalid structured output."
        ) from exc
    except Exception as exc:
        raise WorkerError("Answer generation failed at the model provider.") from exc
    output = _parse(raw)
    # A refusal is canonical whatever supported/sources the model attached to it.
    if _is_refusal(output.answer):
        return _refusal()

    if not output.supported:
        return _refusal()
    if not output.answer.strip():
        raise WorkerOutputError("A supported answer must not be blank.")

    sources = list(dict.fromkeys(output.sources))
    retrieved_ids = {doc["id"] for doc in documents}
    if not set(sources) <= retrieved_ids:
        raise CitationError("The answer cites a policy ID that was not supplied.")
    if not set(_INLINE_POLICY_ID.findall(output.answer)) <= set(sources):
        raise CitationError(
            "The answer text mentions a policy ID missing from sources."
        )
    if not sources and documents:
        raise CitationError("A supported policy answer must cite supplied evidence.")

    return {
        "answer": _apply_mask(mask, output.answer),
        "sources": sources,
        "supported": True,
    }
