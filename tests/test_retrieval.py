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
from pathlib import Path
from typing import Annotated, Literal

import chromadb
import pytest
from chromadb.config import Settings
from langchain_core.embeddings import Embeddings
from pydantic import BaseModel, ConfigDict, Field

from src.ingest import (
    DEFAULT_DATA_PATH,
    FIXTURES_DIR,
    REPO_ROOT,
    CorpusValidationError,
    IngestionError,
    chunk_policies,
    get_embeddings,
    ingest,
    load_corpus,
    main,
    open_store,
)
from src.retrieval import RetrievalError, get_policy_documents, retrieve_documents

_STOPWORDS = {
    "a", "an", "and", "are", "be", "can", "do", "does", "for", "how", "i", "in",
    "is", "it", "must", "not", "of", "or", "per", "the", "this", "to", "what",
}  # fmt: skip


class KeywordEmbeddings(Embeddings):
    """Hashed bag of words plus a bias dimension, so no vector is ever zero."""

    def __init__(self) -> None:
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
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return self._vector(text)


class FailingEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise ConnectionError("simulated Bedrock outage")

    def embed_query(self, text: str) -> list[float]:
        raise ConnectionError("simulated Bedrock outage")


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


def stored_ids(store: dict) -> list[str]:
    with open_store(
        store["persist_dir"], store["collection_name"], None, create=False
    ) as db:
        return sorted(db.get(include=[])["ids"])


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
    client = chromadb.PersistentClient(
        path=str(ingested["persist_dir"]), settings=Settings(anonymized_telemetry=False)
    )
    try:
        collection = client.get_collection(ingested["collection_name"])
        assert collection.configuration["hnsw"]["space"] == "cosine"
    finally:
        client.close()


def test_shared_embeddings_use_adaptive_retries(monkeypatch):
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    retries = get_embeddings().client.meta.config.retries
    assert retries["mode"] == "adaptive"
    assert retries["total_max_attempts"] == 5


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


def test_empty_collection_returns_empty(store, fake):
    with open_store(store["persist_dir"], store["collection_name"], fake, create=True):
        pass
    assert retrieve_documents("meal maximum", embeddings=fake, **store) == []
    assert get_policy_documents(["POL-001"], **store) == []


def test_missing_store_raises_and_creates_nothing(store, fake):
    with pytest.raises(RetrievalError, match="src.ingest"):
        retrieve_documents("meal maximum", embeddings=fake, **store)
    with pytest.raises(RetrievalError, match="src.ingest"):
        get_policy_documents(["POL-001"], **store)
    assert not store["persist_dir"].exists()


def test_missing_collection_raises(ingested, fake):
    other = {**ingested, "collection_name": "never_ingested"}
    with pytest.raises(RetrievalError, match="never_ingested"):
        retrieve_documents("meal maximum", embeddings=fake, **other)


@pytest.mark.parametrize("k", [0, -1, True, "3", 2.0, None])
def test_invalid_k_raises(ingested, fake, k):
    with pytest.raises(ValueError, match="k must be"):
        retrieve_documents("meal", k=k, embeddings=fake, **ingested)


@pytest.mark.parametrize("category", ["alcohol", "Meal", ""])
def test_invalid_category_raises(ingested, fake, category):
    with pytest.raises(ValueError, match="category must be"):
        retrieve_documents("meal", category=category, embeddings=fake, **ingested)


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


def test_embedding_failure_surfaces_as_ingestion_error(store):
    with pytest.raises(IngestionError) as caught:
        ingest(DEFAULT_DATA_PATH, embeddings=FailingEmbeddings(), **store)
    assert isinstance(caught.value.__cause__, ConnectionError)


def test_embedding_failure_surfaces_as_retrieval_error(ingested):
    with pytest.raises(RetrievalError) as caught:
        retrieve_documents("meal maximum", embeddings=FailingEmbeddings(), **ingested)
    assert isinstance(caught.value.__cause__, ConnectionError)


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
