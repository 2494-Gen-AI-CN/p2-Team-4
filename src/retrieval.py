"""EXP-02 policy retrieval for the shared EXP-03/EXP-06 contract.

Both functions return dicts with exactly ``id``, ``chunk_id``, ``category``
and ``content`` (all ``str``). Provider and store failures raise
RetrievalError; they are never turned into an empty result. A store that was
never ingested, or whose last sync did not finish, also raises, so the graph
escalates instead of answering "I do not know" or citing stale policies.
"""

from collections.abc import Mapping
from pathlib import Path

from chromadb.base_types import InclusionExclusionOperator, LiteralValue
from langchain_core.embeddings import Embeddings

from src.ingest import (
    CATEGORIES,
    POLICY_ID_PATTERN,
    StoreUnavailableError,
    get_embeddings,
    open_store,
)

INVALID_CHUNK_GUIDANCE = (
    "The policy store returned an invalid chunk. "
    "Delete the store and run `python -m src.ingest` to rebuild it."
)


class RetrievalError(RuntimeError):
    """Embedding or vector-store failure during retrieval; the cause is chained."""


def _to_document(chunk_id: object, text: object, metadata: object) -> dict[str, str]:
    meta = metadata if isinstance(metadata, Mapping) else {}
    policy_id = meta.get("policy_id")
    category = meta.get("category")
    if (
        not isinstance(policy_id, str)
        or not POLICY_ID_PATTERN.fullmatch(policy_id)
        or not isinstance(chunk_id, str)
        or not chunk_id.strip()
        or not isinstance(category, str)
        or category not in CATEGORIES
        or not isinstance(text, str)
        or not text.strip()
    ):
        raise RetrievalError(INVALID_CHUNK_GUIDANCE)
    return {
        "id": policy_id,
        "chunk_id": chunk_id,
        "category": category,
        "content": text,
    }


def retrieve_documents(
    query: str,
    k: int = 3,
    category: str | None = None,
    *,
    persist_dir: str | Path | None = None,
    collection_name: str | None = None,
    embeddings: Embeddings | None = None,
) -> list[dict[str, str]]:
    """Return up to k chunks in similarity order, optionally within one category."""
    if type(k) is not int or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}.")
    if category is not None and category not in CATEGORIES:
        raise ValueError(
            f"category must be one of {', '.join(CATEGORIES)} or None, got {category!r}."
        )
    if not isinstance(query, str):
        raise TypeError("query must be a string.")
    if not query.strip():
        return []
    search_filter = {"category": category} if category is not None else None
    try:
        embedder = embeddings if embeddings is not None else get_embeddings()
        with open_store(persist_dir, collection_name, embedder, create=False) as store:
            results = store.similarity_search(query, k=k, filter=search_filter)
    except StoreUnavailableError as exc:
        raise RetrievalError(exc.guidance) from exc
    except Exception as exc:
        raise RetrievalError(
            f"Policy retrieval failed ({type(exc).__name__})."
        ) from exc
    return [_to_document(doc.id, doc.page_content, doc.metadata) for doc in results]


def get_policy_documents(
    ids: list[str],
    *,
    persist_dir: str | Path | None = None,
    collection_name: str | None = None,
) -> list[dict[str, str]]:
    """Return every chunk of the requested policy IDs (no embedding call).

    Results follow the order of ``ids``, then chunk_index. Unknown IDs are
    absent, and no unrequested ID is ever returned.
    """
    if not isinstance(ids, list | tuple) or not all(isinstance(i, str) for i in ids):
        raise TypeError("ids must be a list of policy ID strings.")
    requested = list(dict.fromkeys(ids))
    if not requested:
        return []
    in_requested: dict[InclusionExclusionOperator, list[LiteralValue]] = {
        "$in": list(requested)
    }
    try:
        with open_store(persist_dir, collection_name, None, create=False) as store:
            found = store.get(
                where={"policy_id": in_requested},
                include=["documents", "metadatas"],
            )
    except StoreUnavailableError as exc:
        raise RetrievalError(exc.guidance) from exc
    except Exception as exc:
        raise RetrievalError(f"Policy lookup failed ({type(exc).__name__}).") from exc
    ranked = []
    for chunk_id, text, metadata in zip(
        found["ids"], found["documents"], found["metadatas"], strict=True
    ):
        document = _to_document(chunk_id, text, metadata)
        chunk_index = metadata.get("chunk_index")
        if document["id"] not in requested or type(chunk_index) is not int:
            raise RetrievalError(INVALID_CHUNK_GUIDANCE)
        ranked.append((requested.index(document["id"]), chunk_index, document))
    ranked.sort(key=lambda row: row[:2])
    return [document for _, _, document in ranked]
