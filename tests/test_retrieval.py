"""EXP-02 offline tests with a deterministic fake embedder; fictional data only.

The keyword fake proves ingestion/retrieval plumbing, not retrieval quality.
The live Titan smoke test at the bottom is skipped unless RUN_LIVE_BEDROCK=1.
"""

import hashlib
import itertools
import json
import math
import os
import re
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Literal

import chromadb
import pytest
from chromadb.config import Settings
from langchain_aws import BedrockEmbeddings
from langchain_core.embeddings import Embeddings
from pydantic import BaseModel, ConfigDict, Field

from src.ingest import (
    DEFAULT_DATA_PATH,
    EMBEDDING_MODEL_ID,
    FIXTURES_DIR,
    REPO_ROOT,
    CorpusValidationError,
    IngestionError,
    chunk_policies,
    embedding_fingerprint,
    get_embeddings,
    ingest,
    load_corpus,
    main,
    open_store,
)
from src.retrieval import (
    RetrievalError,
    _to_document,
    get_policy_documents,
    retrieve_documents,
)

_STOPWORDS = {
    "a", "an", "and", "are", "be", "can", "do", "does", "for", "how", "i", "in",
    "is", "it", "must", "not", "of", "or", "per", "the", "this", "to", "what",
}  # fmt: skip


class KeywordEmbeddings(Embeddings):
    """Hashed bag of words plus a bias dimension, so no vector is ever zero.

    ``model_id`` feeds the store fingerprint; ``error`` simulates a provider
    failure without changing the embedder's identity.
    """

    def __init__(
        self, model_id: str = "keyword-a", error: Exception | None = None
    ) -> None:
        self.model_id = model_id
        self.error = error
        self.embedded_texts: list[str] = []
        self.queries: list[str] = []

    @staticmethod
    def _vector(text: str) -> list[float]:
        vector = [0.0] * 512
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            if token not in _STOPWORDS:
                vector[int(hashlib.sha256(token.encode()).hexdigest(), 16) % 512] += 1
        vector.append(0.01)
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.embedded_texts.extend(texts)
        if self.error:
            raise self.error
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        if self.error:
            raise self.error
        return self._vector(text)


class _Document(BaseModel):
    """Local copy of Achint's strict EXP-06 boundary model."""

    model_config = ConfigDict(extra="forbid", strict=True)
    id: Annotated[str, Field(pattern=r"^POL-[0-9]{3}$")]
    chunk_id: Annotated[str, Field(min_length=1)]
    category: Literal["meal", "hotel", "transport", "general", "approval", "prohibited"]
    content: Annotated[str, Field(min_length=1)]


def assert_contract(docs: list[dict]) -> None:
    for doc in docs:
        assert set(doc) == {"id", "chunk_id", "category", "content"}
        _Document.model_validate(doc)


LONG_POLICY = " ".join(
    f"Rule {n:02d}: fictional staff keep itemized receipts for conference meals."
    for n in range(1, 21)
)


def write_corpus(path: Path, policies: list[dict]) -> Path:
    path.write_text(json.dumps(policies), encoding="utf-8")
    return path


@pytest.fixture
def corpus() -> list[dict]:
    return load_corpus()


@pytest.fixture
def store(tmp_path):
    """Kwargs pointing at an isolated store under tmp_path."""
    return {"persist_dir": tmp_path / "chroma", "collection_name": "test_policies"}


@pytest.fixture
def fake() -> KeywordEmbeddings:
    return KeywordEmbeddings()


@pytest.fixture
def ingested(store, fake):
    ingest(DEFAULT_DATA_PATH, embeddings=fake, **store)
    return store


@contextmanager
def raw_collection(store: dict):
    """The Chroma collection with none of our checks, for setup and inspection."""
    client = chromadb.PersistentClient(
        path=str(store["persist_dir"]), settings=Settings(anonymized_telemetry=False)
    )
    try:
        yield client.get_or_create_collection(
            store["collection_name"], embedding_function=None
        )
    finally:
        client.close()


def stored_ids(store: dict) -> list[str]:
    with raw_collection(store) as collection:
        return sorted(collection.get(include=[])["ids"])


def snapshot(store: dict) -> tuple[dict, dict]:
    with raw_collection(store) as collection:
        rows = collection.get(include=["documents", "metadatas", "embeddings"])
        return dict(collection.metadata), {
            chunk_id: (text, dict(metadata), list(vector))
            for chunk_id, text, metadata, vector in zip(
                rows["ids"], rows["documents"], rows["metadatas"], rows["embeddings"]
            )
        }


def assert_unavailable(store: dict, match: str) -> None:
    """Both readers reject the store. Each call reopens it from disk."""
    embedder = KeywordEmbeddings()
    with pytest.raises(RetrievalError, match=match):
        retrieve_documents("meal maximum", embeddings=embedder, **store)
    with pytest.raises(RetrievalError, match=match):
        get_policy_documents(["POL-001"], **store)
    assert embedder.queries == []


def fail_with(error: Exception):
    def fail(*args, **kwargs):
        raise error

    return fail


# Ingestion


def test_ingest_twice_is_idempotent(store, fake, corpus):
    first = ingest(DEFAULT_DATA_PATH, embeddings=fake, **store)
    assert first == {
        "added": len(corpus), "updated": 0, "unchanged": 0, "deleted": 0,
        "total": len(corpus),
    }  # fmt: skip
    rerun = KeywordEmbeddings()
    second = ingest(DEFAULT_DATA_PATH, embeddings=rerun, **store)
    assert second == {
        "added": 0, "updated": 0, "unchanged": len(corpus), "deleted": 0,
        "total": len(corpus),
    }  # fmt: skip
    assert rerun.embedded_texts == []
    assert len(stored_ids(store)) == len(corpus)


def test_editing_one_policy_reembeds_only_that_chunk(tmp_path, ingested, corpus):
    corpus[0]["content"] = "Meal expenses have a maximum of CAD 40 per meal (edited)."
    fake = KeywordEmbeddings()
    summary = ingest(
        write_corpus(tmp_path / "p.json", corpus), embeddings=fake, **ingested
    )
    assert summary["updated"] == 1 and summary["added"] == 0
    assert summary["unchanged"] == len(corpus) - 1
    assert fake.embedded_texts == [corpus[0]["content"]]
    [doc] = get_policy_documents(["POL-001"], **ingested)
    assert doc["content"] == corpus[0]["content"]


def test_category_only_change_is_an_update(tmp_path, ingested, corpus):
    corpus[3]["category"] = "approval"
    summary = ingest(
        write_corpus(tmp_path / "p.json", corpus),
        embeddings=KeywordEmbeddings(),
        **ingested,
    )
    assert summary["updated"] == 1
    assert get_policy_documents(["POL-004"], **ingested)[0]["category"] == "approval"


def test_removing_a_policy_deletes_its_chunks(tmp_path, ingested, corpus):
    kept = [policy for policy in corpus if policy["id"] != "POL-010"]
    summary = ingest(
        write_corpus(tmp_path / "p.json", kept),
        embeddings=KeywordEmbeddings(),
        **ingested,
    )
    assert summary["deleted"] == 1 and summary["total"] == len(kept)
    assert get_policy_documents(["POL-010"], **ingested) == []
    assert stored_ids(ingested) == sorted(f"{p['id']}-000" for p in kept)


def test_long_policy_splits_into_overlapping_chunks(tmp_path, store, fake):
    assert len(LONG_POLICY) > 1000
    policies = [{"id": "POL-901", "category": "meal", "content": LONG_POLICY}]
    chunks = chunk_policies(policies)
    assert len(chunks) >= 3
    assert [c.chunk_id for c in chunks] == [
        f"POL-901-{i:03d}" for i in range(len(chunks))
    ]
    for chunk in chunks:
        assert len(chunk.text) <= 500
        assert chunk.metadata["policy_id"] == "POL-901"
        assert chunk.metadata["category"] == "meal"
    for previous, following in itertools.pairwise(chunks):
        assert following.text[:20] in previous.text

    ingest(write_corpus(tmp_path / "p.json", policies), embeddings=fake, **store)
    docs = get_policy_documents(["POL-901"], **store)
    assert [d["chunk_id"] for d in docs] == [c.chunk_id for c in chunks]
    assert {(d["id"], d["category"]) for d in docs} == {("POL-901", "meal")}
    assert_contract(docs)


def test_short_policies_are_single_chunks(corpus):
    chunks = chunk_policies(corpus)
    assert [c.chunk_id for c in chunks] == [f"{p['id']}-000" for p in corpus]
    assert all(c.text == p["content"] for c, p in zip(chunks, corpus))


def test_collection_uses_cosine_space(ingested):
    with raw_collection(ingested) as collection:
        assert collection.configuration["hnsw"]["space"] == "cosine"


def test_other_distance_space_is_rejected(store, fake):
    with raw_collection(store):  # Chroma's default distance is L2.
        pass
    with pytest.raises(IngestionError, match="rebuild"):
        ingest(DEFAULT_DATA_PATH, embeddings=fake, **store)
    assert_unavailable(store, "rebuild")
    assert fake.embedded_texts == []


def test_shared_embeddings_use_adaptive_retries(monkeypatch):
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    retries = get_embeddings().client.meta.config.retries
    assert retries["mode"] == "adaptive"
    assert retries["total_max_attempts"] == 5


# Embedding fingerprint


def test_same_dimension_embedder_mismatch_is_rejected(tmp_path, ingested, corpus):
    other = KeywordEmbeddings(model_id="keyword-b")
    assert len(other._vector("x")) == len(KeywordEmbeddings()._vector("x"))
    before = snapshot(ingested)
    corpus[0]["content"] = "Meal expenses have a maximum of CAD 40 per meal (edited)."
    edited = write_corpus(tmp_path / "p.json", corpus)
    for data in (DEFAULT_DATA_PATH, edited):
        with pytest.raises(IngestionError, match="rebuild"):
            ingest(data, embeddings=other, **ingested)
    with pytest.raises(RetrievalError, match="rebuild"):
        retrieve_documents("meal maximum", embeddings=other, **ingested)
    assert other.embedded_texts == [] and other.queries == []
    assert snapshot(ingested) == before


def bedrock(**overrides) -> BedrockEmbeddings:
    """A real BedrockEmbeddings with a stub client, so no AWS lookup happens."""
    settings = {"model_id": EMBEDDING_MODEL_ID, "client": object(), **overrides}
    return BedrockEmbeddings(**settings)


def test_fingerprint_ignores_aws_profile_and_region():
    first = bedrock(region_name="us-east-1", credentials_profile_name="account-one")
    second = bedrock(region_name="ca-central-1", credentials_profile_name="account-two")
    assert embedding_fingerprint(first) == embedding_fingerprint(second)
    for private in ("us-east-1", "account-one"):
        assert private not in embedding_fingerprint(first)


@pytest.mark.parametrize(
    "change",
    [
        {"model_id": "amazon.titan-embed-text-v1"},
        {"dimensions": 256},
        {"normalize": True},
        {"model_kwargs": {"normalize": False}},
    ],
)
def test_fingerprint_changes_with_embedding_options(change):
    assert embedding_fingerprint(bedrock(**change)) != embedding_fingerprint(bedrock())


def test_store_without_a_fingerprint_needs_a_rebuild(ingested, fake):
    """A store written before fingerprints existed has vectors of unknown origin."""
    with raw_collection(ingested) as collection:
        collection.modify(metadata={"written_by": "older version"})
    calls = len(fake.embedded_texts)
    with pytest.raises(IngestionError, match="rebuild"):
        ingest(DEFAULT_DATA_PATH, embeddings=fake, **ingested)
    assert len(fake.embedded_texts) == calls
    assert_unavailable(ingested, "incomplete")


# Sync state


@pytest.mark.parametrize("operation", ["upsert", "delete"])
def test_interrupted_sync_is_unavailable_until_repaired(
    tmp_path, ingested, corpus, monkeypatch, operation
):
    corpus[0]["content"] = "Meal expenses have a maximum of CAD 40 per meal (edited)."
    kept = [policy for policy in corpus if policy["id"] != "POL-010"]
    data = write_corpus(tmp_path / "p.json", kept)
    with monkeypatch.context() as patched:
        patched.setattr(
            chromadb.Collection, operation, fail_with(OSError("simulated disk error"))
        )
        with pytest.raises(IngestionError) as caught:
            ingest(data, embeddings=KeywordEmbeddings(), **ingested)
    assert isinstance(caught.value.__cause__, OSError)
    assert "POL-010-000" in stored_ids(ingested)  # The stale policy is still there.
    assert_unavailable(ingested, "incomplete")

    summary = ingest(data, embeddings=KeywordEmbeddings(), **ingested)
    assert summary["deleted"] == 1
    assert get_policy_documents(["POL-010"], **ingested) == []
    [doc] = get_policy_documents(["POL-001"], **ingested)
    assert doc["content"] == corpus[0]["content"]


def test_failure_while_publishing_ready_is_repaired_by_a_rerun(
    store, fake, monkeypatch
):
    modify = chromadb.Collection.modify

    def fail_on_ready(self, *args, metadata, **kwargs):
        if metadata["sync_state"] == "ready":
            raise OSError("simulated disk error")
        modify(self, *args, metadata=metadata, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(chromadb.Collection, "modify", fail_on_ready)
        with pytest.raises(IngestionError):
            ingest(DEFAULT_DATA_PATH, embeddings=fake, **store)
    assert_unavailable(store, "incomplete")
    rerun = KeywordEmbeddings()
    summary = ingest(DEFAULT_DATA_PATH, embeddings=rerun, **store)
    assert summary["unchanged"] == summary["total"] and rerun.embedded_texts == []
    assert len(get_policy_documents(["POL-001"], **store)) == 1


def test_failed_first_ingest_is_unavailable_not_empty(store, fake):
    throttled = KeywordEmbeddings(error=ConnectionError("simulated throttle"))
    with pytest.raises(IngestionError):
        ingest(DEFAULT_DATA_PATH, embeddings=throttled, **store)
    assert_unavailable(store, "incomplete")
    ingest(DEFAULT_DATA_PATH, embeddings=fake, **store)
    assert len(retrieve_documents("meal maximum", embeddings=fake, **store)) == 3


def test_throttled_update_leaves_the_old_store_readable(
    tmp_path, ingested, corpus, fake
):
    original = corpus[0]["content"]
    corpus[0]["content"] = "Meal expenses have a maximum of CAD 40 per meal (edited)."
    kept = [policy for policy in corpus if policy["id"] != "POL-010"]
    before = snapshot(ingested)
    throttled = KeywordEmbeddings(error=ConnectionError("simulated throttle"))
    with pytest.raises(IngestionError):
        ingest(
            write_corpus(tmp_path / "p.json", kept), embeddings=throttled, **ingested
        )
    assert throttled.embedded_texts == [corpus[0]["content"]]
    assert snapshot(ingested) == before
    docs = retrieve_documents("meal maximum", embeddings=fake, **ingested)
    assert docs[0]["content"] == original
    assert len(get_policy_documents(["POL-001", "POL-010"], **ingested)) == 2


# Retrieval


def test_meal_maximum_retrieves_pol_001_first(ingested, fake):
    """Plumbing check against the keyword fake, not evidence of retrieval quality."""
    docs = retrieve_documents("meal maximum", embeddings=fake, **ingested)
    assert len(docs) == 3
    assert docs[0]["id"] == "POL-001"
    assert docs[0]["chunk_id"] == "POL-001-000"
    assert_contract(docs)


@pytest.mark.parametrize(
    ("query", "category", "expected"),
    [("alcohol purchase", "prohibited", {"POL-005"}),
     ("meal limit", "meal", {"POL-001", "POL-015"})],
)  # fmt: skip
def test_category_filter_excludes_other_categories(
    ingested, fake, query, category, expected
):
    docs = retrieve_documents(
        query, k=3, category=category, embeddings=fake, **ingested
    )
    assert {doc["id"] for doc in docs} == expected
    assert {doc["category"] for doc in docs} == {category}
    assert_contract(docs)


def test_exact_ids_return_evidence_similarity_missed(ingested, fake):
    similar = retrieve_documents("hotel", k=3, embeddings=fake, **ingested)
    assert "POL-005" not in {doc["id"] for doc in similar}
    fake.queries.clear()
    docs = get_policy_documents(["POL-005"], **ingested)
    assert [doc["id"] for doc in docs] == ["POL-005"]
    assert fake.queries == []
    assert_contract(docs)


def test_exact_ids_keep_request_order_and_only_requested(ingested):
    docs = get_policy_documents(
        ["POL-007", "POL-999", "POL-001", "POL-007"], **ingested
    )
    assert [doc["id"] for doc in docs] == ["POL-007", "POL-001"]
    assert get_policy_documents([], **ingested) == []
    assert_contract(docs)


def test_exact_ids_make_no_embedding_call(store, fake):
    ingest(DEFAULT_DATA_PATH, embeddings=fake, **store)
    calls = (len(fake.embedded_texts), len(fake.queries))
    get_policy_documents(["POL-001", "POL-003"], **store)
    assert (len(fake.embedded_texts), len(fake.queries)) == calls


def test_blank_query_returns_empty_without_embedding(ingested, fake):
    assert retrieve_documents("   ", embeddings=fake, **ingested) == []
    assert fake.queries == []


def test_empty_collection_raises(store, fake):
    with open_store(store["persist_dir"], store["collection_name"], fake, create=True):
        pass
    assert_unavailable(store, "incomplete")


def test_no_match_on_a_ready_store_returns_empty(tmp_path, store, fake, corpus):
    meals = [policy for policy in corpus if policy["category"] == "meal"]
    ingest(write_corpus(tmp_path / "p.json", meals), embeddings=fake, **store)
    assert retrieve_documents("room", category="hotel", embeddings=fake, **store) == []
    assert get_policy_documents(["POL-999"], **store) == []


def test_missing_store_raises_and_creates_nothing(store, fake):
    with pytest.raises(RetrievalError, match="src.ingest"):
        retrieve_documents("meal maximum", embeddings=fake, **store)
    with pytest.raises(RetrievalError, match="src.ingest"):
        get_policy_documents(["POL-001"], **store)
    assert not store["persist_dir"].exists()


def test_missing_collection_raises(ingested, fake):
    other = {**ingested, "collection_name": "never_ingested"}
    with pytest.raises(RetrievalError, match="has not been ingested"):
        retrieve_documents("meal maximum", embeddings=fake, **other)


@pytest.mark.parametrize("k", [0, -1, True, "3", 2.0, None])
def test_invalid_k_raises(ingested, fake, k):
    with pytest.raises(ValueError, match="k must be"):
        retrieve_documents("meal", k=k, embeddings=fake, **ingested)


@pytest.mark.parametrize("category", ["alcohol", "Meal", ""])
def test_invalid_category_raises(ingested, fake, category):
    with pytest.raises(ValueError, match="category must be"):
        retrieve_documents("meal", category=category, embeddings=fake, **ingested)


# Malformed stored chunks


@pytest.mark.parametrize(
    "change",
    [
        {"policy_id": None},
        {"policy_id": 1},
        {"policy_id": "POL-1"},
        {"category": None},
        {"category": 7},
        {"category": "alcohol"},
        {"content": "   "},
    ],
)
def test_malformed_stored_fields_are_rejected(store, fake, change):
    fields = {"policy_id": "POL-001", "category": "meal", "content": "Meal", **change}
    one_policy = [{"id": "POL-001", "category": "meal", "content": "Meal"}]
    ingest(
        write_corpus(store["persist_dir"].parent / "p.json", one_policy),
        embeddings=fake,
        **store,
    )
    content = fields.pop("content")
    metadata = {key: value for key, value in fields.items() if value is not None}
    with raw_collection(store) as collection:
        collection.delete(ids=["POL-001-000"])
        collection.add(
            ids=["POL-001-000"],
            embeddings=[fake._vector("meal")],
            documents=[content],
            metadatas=[{**metadata, "chunk_index": 0}],
        )
    with pytest.raises(RetrievalError, match="invalid chunk"):
        retrieve_documents("meal", embeddings=fake, **store)
    if fields["policy_id"] == "POL-001":  # Otherwise an exact lookup can't match it.
        with pytest.raises(RetrievalError, match="invalid chunk"):
            get_policy_documents(["POL-001"], **store)


@pytest.mark.parametrize(
    ("chunk_id", "text", "metadata"),
    [
        (None, "Meal", {"policy_id": "POL-001", "category": "meal"}),
        (" ", "Meal", {"policy_id": "POL-001", "category": "meal"}),
        ("POL-001-000", None, {"policy_id": "POL-001", "category": "meal"}),
        ("POL-001-000", 5, {"policy_id": "POL-001", "category": "meal"}),
        ("POL-001-000", "Meal", {"policy_id": "POL-001", "category": ["meal"]}),
        ("POL-001-000", "Meal", None),
    ],
)
def test_malformed_values_are_rejected_before_returning(chunk_id, text, metadata):
    with pytest.raises(RetrievalError, match="invalid chunk"):
        _to_document(chunk_id, text, metadata)


@pytest.mark.parametrize("chunk_index", ["0", 0.5, True])
def test_malformed_chunk_index_is_rejected(ingested, chunk_index):
    with raw_collection(ingested) as collection:
        collection.update(ids=["POL-001-000"], metadatas=[{"chunk_index": chunk_index}])
    with pytest.raises(RetrievalError, match="invalid chunk"):
        get_policy_documents(["POL-001"], **ingested)


# Validation and surfaced errors


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda c: c.append(dict(c[0])), "duplicated"),
        (lambda c: c[1].update(content="   "), "non-blank"),
        (lambda c: c[2].update(category="alcohol"), "not one of"),
        (lambda c: c[3].update(id="POL-4"), "POL-<3 digits>"),
        (lambda c: c[4].pop("category"), "non-blank"),
        (lambda c: c.__setitem__(5, "not a record"), "object"),
    ],
)
def test_invalid_corpus_raises(tmp_path, corpus, mutate, message):
    mutate(corpus)
    with pytest.raises(CorpusValidationError, match=message):
        load_corpus(write_corpus(tmp_path / "bad.json", corpus))


@pytest.mark.parametrize(
    "content", ['{"id": "POL-001"}', "not json", '"a string"', "[]"]
)  # fmt: skip
def test_non_list_corpus_raises(tmp_path, content):
    path = tmp_path / "bad.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(CorpusValidationError):
        load_corpus(path)


def test_missing_corpus_file_raises(tmp_path):
    with pytest.raises(CorpusValidationError, match="does not exist"):
        load_corpus(tmp_path / "absent.json")


MARKER = "arn:aws:iam::000000000000:user/fictional-marker"


def test_ingestion_error_is_sanitized_and_keeps_the_cause(store):
    cause = ConnectionError(MARKER)
    with pytest.raises(IngestionError) as caught:
        ingest(DEFAULT_DATA_PATH, embeddings=KeywordEmbeddings(error=cause), **store)
    assert str(caught.value) == "Policy ingestion failed (ConnectionError)."
    assert caught.value.__cause__ is cause


def test_retrieval_error_is_sanitized_and_keeps_the_cause(ingested):
    cause = ConnectionError(MARKER)
    failing = KeywordEmbeddings(error=cause)
    with pytest.raises(RetrievalError) as caught:
        retrieve_documents("meal maximum", embeddings=failing, **ingested)
    assert str(caught.value) == "Policy retrieval failed (ConnectionError)."
    assert caught.value.__cause__ is cause


def test_lookup_error_is_sanitized_and_keeps_the_cause(ingested, monkeypatch):
    cause = OSError(MARKER)
    monkeypatch.setattr(chromadb.Collection, "get", fail_with(cause))
    with pytest.raises(RetrievalError) as caught:
        get_policy_documents(["POL-001"], **ingested)
    assert str(caught.value) == "Policy lookup failed (OSError)."
    assert caught.value.__cause__ is cause


def test_store_failure_surfaces_as_ingestion_error(tmp_path, fake):
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("occupied", encoding="utf-8")
    with pytest.raises(IngestionError) as caught:
        ingest(DEFAULT_DATA_PATH, persist_dir=blocker, embeddings=fake)
    assert caught.value.__cause__ is not None


# CLI


def test_cli_refuses_fixtures_by_default(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(REPO_ROOT)
    target = tmp_path / "chroma"
    for data in ("tests/fixtures/sample_documents.json", FIXTURES_DIR / "x.json"):
        with pytest.raises(SystemExit) as caught:
            main(["--data", str(data), "--store", str(target)])
        assert caught.value.code == 2
        assert "refusing to ingest test fixtures" in capsys.readouterr().err
    assert not target.exists()


def test_cli_ingests_with_configurable_paths(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("src.ingest.get_embeddings", KeywordEmbeddings)
    args = ["--store", str(tmp_path / "chroma"), "--collection", "cli_policies"]
    assert main(args) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["added"] == summary["total"] == 24
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["unchanged"] == 24


def test_cli_reports_invalid_corpus(tmp_path, capsys):
    bad = write_corpus(tmp_path / "bad.json", [{"id": "POL-1"}])
    assert main(["--data", str(bad), "--store", str(tmp_path / "chroma")]) == 1
    assert "error:" in capsys.readouterr().err


def test_cli_stderr_is_sanitized(tmp_path, monkeypatch, capsys):
    failing = KeywordEmbeddings(error=ConnectionError(MARKER))
    monkeypatch.setattr("src.ingest.get_embeddings", lambda: failing)
    assert main(["--store", str(tmp_path / "chroma")]) == 1
    captured = capsys.readouterr()
    assert captured.err == "error: Policy ingestion failed (ConnectionError).\n"
    assert captured.out == ""


def test_cli_stderr_hides_provider_logging(tmp_path):
    """langchain_aws logs the raw provider error, which Python prints by default.

    This needs a fresh interpreter: pytest installs its own log handlers, which
    would hide the leak. The Bedrock client is a stub, so nothing calls AWS.
    """
    script = """
import sys
import src.ingest as ingest_module
from langchain_aws import BedrockEmbeddings

class StubClient:
    def invoke_model(self, **kwargs):
        raise ConnectionError(sys.argv[2])

ingest_module.get_embeddings = lambda: BedrockEmbeddings(
    model_id=ingest_module.EMBEDDING_MODEL_ID, client=StubClient()
)
sys.exit(ingest_module.main(["--store", sys.argv[1]]))
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path / "chroma"), MARKER],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 1
    assert "Policy ingestion failed (ConnectionError)." in result.stderr
    assert MARKER not in result.stderr + result.stdout


# Live smoke test (asks before running; never part of the offline suite)


@pytest.mark.skipif(
    os.environ.get("RUN_LIVE_BEDROCK") != "1",
    reason="set RUN_LIVE_BEDROCK=1 to call Titan",
)
def test_live_titan_smoke(tmp_path):
    store = {"persist_dir": tmp_path / "chroma", "collection_name": "live_smoke"}
    summary = ingest(DEFAULT_DATA_PATH, **store)
    docs = retrieve_documents("meal maximum", **store)
    print(f"\nlive ingest summary: {summary}")
    print(f"live 'meal maximum' ids: {[doc['chunk_id'] for doc in docs]}")
    assert "POL-001" in {doc["id"] for doc in docs}
    assert_contract(docs)
