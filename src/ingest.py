"""EXP-02 policy corpus validation, chunking and idempotent Chroma ingestion.

Run ``python -m src.ingest`` to sync ``data/policies.json`` into
``runtime/chroma``. Only new or changed chunks are embedded; unchanged chunks
are skipped and chunks no longer in the corpus are deleted. AWS settings come
only from the ``AWS_PROFILE`` / ``AWS_REGION`` environment variables.

The collection metadata records the embedder's fingerprint and a sync state, so
an incompatible or half-synced store is rejected instead of being served.
"""

import argparse
import hashlib
import json
import logging
import os
import re
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast

import chromadb
from botocore.config import Config
from chromadb.api.client import Client
from chromadb.api.types import Metadata
from chromadb.config import Settings
from chromadb.errors import NotFoundError
from langchain_aws import BedrockEmbeddings
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = REPO_ROOT / "data" / "policies.json"
DEFAULT_PERSIST_DIR = REPO_ROOT / "runtime" / "chroma"
DEFAULT_COLLECTION = "expenseguard_policies"
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
EMBEDDING_MODEL_ID = "amazon.titan-embed-text-v2:0"
CATEGORIES = ("meal", "hotel", "transport", "general", "approval", "prohibited")
POLICY_ID_PATTERN = re.compile(r"^POL-[0-9]{3}$")
CHUNK_SIZE = 500
CHUNK_OVERLAP = 80
DISTANCE_SPACE: Final = "cosine"
BEDROCK_RETRY_CONFIG = Config(retries={"mode": "adaptive", "total_max_attempts": 5})
FINGERPRINT_KEY = "embedding_fingerprint"
SYNC_STATE_KEY = "sync_state"
SYNCING = "syncing"
READY = "ready"
NOT_INGESTED_GUIDANCE = (
    "The policy store has not been ingested. Run `python -m src.ingest` first."
)
INCOMPLETE_GUIDANCE = (
    "The policy store is incomplete. Run `python -m src.ingest` again to repair it."
)
REBUILD_GUIDANCE = (
    "The policy store was built with different embedding or distance settings. "
    "Delete the store and run `python -m src.ingest` to rebuild it."
)

# langchain_aws logs the raw provider traceback when a Bedrock call fails. Without
# any logging configured, Python would print it to stderr. An application that
# configures logging still receives the record.
logging.getLogger("langchain_aws").addHandler(logging.NullHandler())


class CorpusValidationError(ValueError):
    """The policy corpus file is missing, malformed or violates the schema."""


class IngestionError(RuntimeError):
    """Embedding or vector-store failure during ingestion; the cause is chained."""


class StoreUnavailableError(RuntimeError):
    """The store must not be used; ``guidance`` is fixed text that is safe to show."""

    def __init__(self, guidance: str) -> None:
        super().__init__(guidance)
        self.guidance = guidance


class StoreNotFoundError(StoreUnavailableError):
    """The persisted store or collection does not exist (nothing was created)."""


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    text: str
    metadata: dict[str, str | int]


def get_embeddings() -> Embeddings:
    """Shared Titan v2 embeddings for both indexing and queries.

    Building the client performs no network call; credentials resolve through
    the boto3 default chain from AWS_PROFILE / AWS_REGION. Adaptive retries
    back off client-side on ThrottlingException (5 attempts in total) instead
    of failing after the default 3.
    """
    return BedrockEmbeddings(
        model_id=EMBEDDING_MODEL_ID,
        region_name=os.environ.get("AWS_REGION"),
        credentials_profile_name=os.environ.get("AWS_PROFILE"),
        config=BEDROCK_RETRY_CONFIG,
    )


def embedding_fingerprint(embeddings: Embeddings) -> str:
    """Identify the vector space an embedder writes to, as canonical JSON.

    The AWS profile and region are left out on purpose: switching accounts does
    not change the vectors. An embedder other than BedrockEmbeddings must expose
    ``model_id`` for two of its models to be told apart.
    """
    cls = type(embeddings)
    return json.dumps(
        {
            "class": f"{cls.__module__}.{cls.__qualname__}",
            "model_id": getattr(embeddings, "model_id", None),
            "dimensions": getattr(embeddings, "dimensions", None),
            "normalize": getattr(embeddings, "normalize", None),
            "model_kwargs": getattr(embeddings, "model_kwargs", None) or {},
        },
        sort_keys=True,
        default=str,
    )


def _check_fingerprint(collection: chromadb.Collection, embeddings: Embeddings) -> None:
    recorded = (collection.metadata or {}).get(FINGERPRINT_KEY)
    if recorded is None and collection.count() == 0:
        return  # No vectors yet, so there is nothing to be incompatible with.
    if recorded != embedding_fingerprint(embeddings):
        raise StoreUnavailableError(REBUILD_GUIDANCE)


def _set_sync_state(
    collection: chromadb.Collection, embeddings: Embeddings, state: str
) -> None:
    """Record the state; modify() replaces all metadata, so write every key."""
    collection.modify(
        metadata={
            FINGERPRINT_KEY: embedding_fingerprint(embeddings),
            SYNC_STATE_KEY: state,
        }
    )


@contextmanager
def _open_collection(
    persist_dir: str | Path | None,
    collection_name: str | None,
    embeddings: Embeddings | None,
    *,
    create: bool,
) -> Iterator[tuple[Client, chromadb.Collection]]:
    """Open and validate the collection; see open_store for the rules."""
    path = Path(persist_dir) if persist_dir is not None else DEFAULT_PERSIST_DIR
    name = collection_name or DEFAULT_COLLECTION
    if not create and not path.is_dir():
        raise StoreNotFoundError(NOT_INGESTED_GUIDANCE)
    # PersistentClient is annotated as ClientAPI, which does not declare close().
    client = cast(
        Client,
        chromadb.PersistentClient(
            path=str(path), settings=Settings(anonymized_telemetry=False)
        ),
    )
    try:
        try:
            collection = client.get_collection(name=name)
        except NotFoundError as exc:
            if not create:
                raise StoreNotFoundError(NOT_INGESTED_GUIDANCE) from exc
            collection = client.create_collection(
                name=name,
                configuration={"hnsw": {"space": DISTANCE_SPACE}},
                embedding_function=None,
            )
        hnsw = collection.configuration.get("hnsw") or {}
        if hnsw.get("space") != DISTANCE_SPACE:
            raise StoreUnavailableError(REBUILD_GUIDANCE)
        if not create and (collection.metadata or {}).get(SYNC_STATE_KEY) != READY:
            raise StoreUnavailableError(INCOMPLETE_GUIDANCE)
        if embeddings is not None:
            _check_fingerprint(collection, embeddings)
        yield client, collection
    finally:
        client.close()


@contextmanager
def open_store(
    persist_dir: str | Path | None,
    collection_name: str | None,
    embeddings: Embeddings | None,
    *,
    create: bool,
) -> Iterator[Chroma]:
    """Open the cosine-space collection and always release the client.

    With ``create=False`` a missing directory or collection raises
    StoreNotFoundError instead of creating anything on disk, and a store whose
    last sync did not finish raises StoreUnavailableError. A distance or
    embedder mismatch always raises StoreUnavailableError. Closing the client
    releases Chroma's SQLite handles, which matters on Windows.
    """
    with _open_collection(persist_dir, collection_name, embeddings, create=create) as (
        client,
        collection,
    ):
        yield Chroma(
            client=client,
            collection_name=collection.name,
            embedding_function=embeddings,
            create_collection_if_not_exists=False,
        )


def load_corpus(data_path: str | Path | None = None) -> list[dict[str, str]]:
    """Load and validate the policy list; raise CorpusValidationError."""
    path = Path(data_path) if data_path is not None else DEFAULT_DATA_PATH
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise CorpusValidationError(f"Corpus file {path} does not exist.") from exc
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CorpusValidationError(f"Corpus file {path} is not valid JSON.") from exc
    if not isinstance(raw, list) or not raw:
        raise CorpusValidationError("Corpus must be a non-empty JSON list of policies.")
    policies: list[dict[str, str]] = []
    seen: set[str] = set()
    for index, record in enumerate(raw):
        where = f"Policy #{index}"
        if not isinstance(record, dict):
            raise CorpusValidationError(f"{where} must be an object.")
        for field in ("id", "category", "content"):
            value = record.get(field)
            if not isinstance(value, str) or not value.strip():
                raise CorpusValidationError(
                    f"{where} field {field!r} must be a non-blank string."
                )
        policy_id = record["id"]
        where = f"Policy #{index} ({policy_id})"
        if not POLICY_ID_PATTERN.fullmatch(policy_id):
            raise CorpusValidationError(f"{where} id must match POL-<3 digits>.")
        if policy_id in seen:
            raise CorpusValidationError(f"{where} id is duplicated.")
        if record["category"] not in CATEGORIES:
            raise CorpusValidationError(
                f"{where} category {record['category']!r} is not one of "
                f"{', '.join(CATEGORIES)}."
            )
        seen.add(policy_id)
        policies.append(
            {
                "id": policy_id,
                "category": record["category"],
                "content": record["content"],
            }
        )
    return policies


def chunk_policies(policies: list[dict[str, str]]) -> list[Chunk]:
    """Split only content longer than CHUNK_SIZE; IDs look like POL-001-000."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks: list[Chunk] = []
    for policy in policies:
        content = policy["content"]
        texts = splitter.split_text(content) if len(content) > CHUNK_SIZE else [content]
        for index, text in enumerate(texts):
            chunks.append(
                Chunk(
                    chunk_id=f"{policy['id']}-{index:03d}",
                    text=text,
                    metadata={
                        "policy_id": policy["id"],
                        "category": policy["category"],
                        "chunk_index": index,
                        "content_hash": hashlib.sha256(
                            text.encode("utf-8")
                        ).hexdigest(),
                    },
                )
            )
    return chunks


def ingest(
    data_path: str | Path | None = None,
    persist_dir: str | Path | None = None,
    collection_name: str | None = None,
    embeddings: Embeddings | None = None,
) -> dict[str, int]:
    """Sync the corpus into Chroma and return added/updated/unchanged/deleted/total.

    A chunk counts as unchanged only when its stored metadata (including the
    content hash and category) is identical; unchanged chunks are not embedded.
    New vectors are computed before the store is touched, so an embedding failure
    leaves the previous corpus readable. A failure after that leaves the store
    marked as syncing, and readers reject it until a rerun succeeds.
    """
    chunks = chunk_policies(load_corpus(data_path))
    try:
        embedder = embeddings if embeddings is not None else get_embeddings()
        with _open_collection(persist_dir, collection_name, embedder, create=True) as (
            _,
            collection,
        ):
            existing = collection.get(include=["metadatas"])
            stored = dict(
                zip(existing["ids"], existing["metadatas"] or [], strict=True)
            )
            pending: list[Chunk] = []
            added = updated = unchanged = 0
            for chunk in chunks:
                previous = stored.get(chunk.chunk_id)
                if previous is None:
                    added += 1
                    pending.append(chunk)
                elif dict(previous) != chunk.metadata:
                    updated += 1
                    pending.append(chunk)
                else:
                    unchanged += 1
            current_ids = {chunk.chunk_id for chunk in chunks}
            stale = sorted(
                chunk_id for chunk_id in stored if chunk_id not in current_ids
            )
            vectors: list[Sequence[float]] = []
            if pending:
                vectors.extend(
                    embedder.embed_documents([chunk.text for chunk in pending])
                )
            state = (collection.metadata or {}).get(SYNC_STATE_KEY)
            if pending or stale or state != READY:
                _set_sync_state(collection, embedder, SYNCING)
                if pending:
                    metadatas: list[Metadata] = [chunk.metadata for chunk in pending]
                    collection.upsert(
                        ids=[chunk.chunk_id for chunk in pending],
                        embeddings=vectors,
                        metadatas=metadatas,
                        documents=[chunk.text for chunk in pending],
                    )
                if stale:
                    collection.delete(ids=stale)
                _set_sync_state(collection, embedder, READY)
    except StoreUnavailableError as exc:
        raise IngestionError(exc.guidance) from exc
    except Exception as exc:
        raise IngestionError(
            f"Policy ingestion failed ({type(exc).__name__})."
        ) from exc
    return {
        "added": added,
        "updated": updated,
        "unchanged": unchanged,
        "deleted": len(stale),
        "total": len(chunks),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.ingest",
        description="Sync the ExpenseGuard policy corpus into local Chroma.",
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--store", type=Path, default=DEFAULT_PERSIST_DIR)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument(
        "--allow-fixtures",
        action="store_true",
        help="Permit a data path under tests/fixtures/ (never for the real store).",
    )
    args = parser.parse_args(argv)
    if not args.allow_fixtures and args.data.resolve().is_relative_to(
        FIXTURES_DIR.resolve()
    ):
        parser.error(
            f"refusing to ingest test fixtures ({args.data}); "
            "pass --allow-fixtures to override."
        )
    try:
        summary = ingest(args.data, args.store, args.collection)
    except (CorpusValidationError, IngestionError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
