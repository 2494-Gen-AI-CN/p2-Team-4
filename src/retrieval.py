"""EXP-02 policy retrieval for the shared EXP-03/EXP-06 contract.

Both functions return dicts with exactly ``id``, ``chunk_id``, ``category``
and ``content`` (all ``str``). Provider and store failures raise
RetrievalError; they are never turned into an empty result. A store that was
never ingested also raises, so the graph escalates instead of answering
"I do not know".
"""

from collections.abc import Mapping
from pathlib import Path

from langchain_core.embeddings import Embeddings

from src.ingest import (
    CATEGORIES,
    POLICY_ID_PATTERN,
    StoreNotFoundError,
    get_embeddings,
    open_store,
)


class RetrievalError(RuntimeError):
    """Embedding or vector-store failure during retrieval; the cause is chained."""


def _missing_store(exc: StoreNotFoundError) -> RetrievalError:
    return RetrievalError(f"{exc} Run `python -m src.ingest` first.")


def _to_document(chunk_id: object, text: object, metadata: object) -> dict[str, str]:
    meta = metadata if isinstance(metadata, Mapping) else {}
    document = {
        "id": meta.get("policy_id"),
        "chunk_id": chunk_id,
        "category": meta.get("category"),
        "content": text,
    }
    if (
        not all(isinstance(value, str) and value.strip() for value in document.values())
        or not POLICY_ID_PATTERN.fullmatch(document["id"])
        or document["category"] not in CATEGORIES
    ):
        raise RetrievalError(f"Stored chunk {chunk_id!r} has invalid fields.")
    return document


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
            if not store.get(limit=1, include=[])["ids"]:
                return []
            results = store.similarity_search(query, k=k, filter=search_filter)
    except StoreNotFoundError as exc:
        raise _missing_store(exc) from exc
    except Exception as exc:
        raise RetrievalError(f"Policy retrieval failed: {exc}") from exc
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
    try:
        with open_store(persist_dir, collection_name, None, create=False) as store:
            found = store.get(
                where={"policy_id": {"$in": requested}},
                include=["documents", "metadatas"],
            )
    except StoreNotFoundError as exc:
        raise _missing_store(exc) from exc
    except Exception as exc:
        raise RetrievalError(f"Policy lookup failed: {exc}") from exc
    ranked = []
    for chunk_id, text, metadata in zip(
        found["ids"], found["documents"], found["metadatas"], strict=True
    ):
        document = _to_document(chunk_id, text, metadata)
        chunk_index = metadata.get("chunk_index")
        if document["id"] not in requested or type(chunk_index) is not int:
            raise RetrievalError(f"Store returned unexpected chunk {chunk_id!r}.")
        ranked.append((requested.index(document["id"]), chunk_index, document))
    ranked.sort(key=lambda row: row[:2])
    return [document for _, _, document in ranked]
