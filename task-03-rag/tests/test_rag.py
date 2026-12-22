from types import SimpleNamespace

import pytest

from rag import (
    NOT_IN_DOCUMENTS,
    answer_question,
    build_index,
    chunk_text,
    load_index,
    retrieve_passages,
)


def vector_for(text: str) -> list[float]:
    text = text.lower()
    if "leave" in text or "holiday" in text or "annual" in text:
        return [1.0, 0.0, 0.0]
    if "remote" in text or "office" in text:
        return [0.0, 1.0, 0.0]
    return [0.0, 0.0, 1.0]


class FakeEmbeddings:
    def __init__(self, query_vector=None):
        self.query_vector = query_vector
        self.calls = []

    def create(self, *, model, input):
        self.calls.append({"model": model, "input": input})
        data = []
        for index, text in enumerate(input):
            embedding = (
                self.query_vector
                if self.query_vector is not None and len(input) == 1
                else vector_for(text)
            )
            data.append(SimpleNamespace(index=index, embedding=embedding))
        return SimpleNamespace(data=data)


class FakeResponses:
    def __init__(self, output_text=None):
        self.output_text = output_text or (
            "The handbook provides 15 annual leave days. "
            "[source: handbook.md, chunk: 1]"
        )
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(output_text=self.output_text)


class FakeClient:
    def __init__(self, *, query_vector=None, output_text=None):
        self.embeddings = FakeEmbeddings(query_vector=query_vector)
        self.responses = FakeResponses(output_text)


def test_chunk_text_creates_overlapping_chunks():
    text = " ".join(f"word{i}" for i in range(50))
    chunks = chunk_text(text, chunk_size=80, overlap=15)

    assert len(chunks) > 1
    assert all(chunks)
    assert set(chunks[0].split()).intersection(chunks[1].split())


def test_chunk_text_rejects_invalid_settings():
    with pytest.raises(ValueError):
        chunk_text("some text", chunk_size=10, overlap=10)


def make_documents(tmp_path):
    folder = tmp_path / "documents"
    folder.mkdir()
    (folder / "handbook.md").write_text(
        "Employees receive 15 annual leave days every year.",
        encoding="utf-8",
    )
    (folder / "remote.txt").write_text(
        "Remote work is allowed two days per week.",
        encoding="utf-8",
    )
    return folder


def test_build_and_load_index_saves_chunks_and_embeddings(tmp_path):
    docs = make_documents(tmp_path)
    path = tmp_path / "index.json"
    client = FakeClient()

    index = build_index(
        docs, path, client=client, chunk_size=300, overlap=20
    )
    loaded = load_index(path)

    assert len(index["chunks"]) == 2
    assert len(loaded["chunks"][0]["embedding"]) == 3
    assert loaded["chunks"][0]["source"] == "handbook.md"
    assert len(client.embeddings.calls) == 1


def test_retrieval_returns_relevant_source_passage(tmp_path):
    docs = make_documents(tmp_path)
    index = build_index(
        docs,
        tmp_path / "index.json",
        client=FakeClient(),
        chunk_size=300,
        overlap=20,
    )

    passages = retrieve_passages(
        index, [1.0, 0.0, 0.0], top_k=2, min_similarity=0.2
    )

    assert passages
    assert passages[0].source == "handbook.md"
    assert "15 annual leave days" in passages[0].text


def test_answer_shows_retrieved_passages_and_model_citation(tmp_path):
    docs = make_documents(tmp_path)
    index = build_index(
        docs,
        tmp_path / "index.json",
        client=FakeClient(),
        chunk_size=300,
        overlap=20,
    )
    client = FakeClient()

    result = answer_question(
        "How many annual leave days do employees receive?",
        index,
        client=client,
        min_similarity=0.2,
    )

    assert "15 annual leave days" in result["answer"]
    assert "[source: handbook.md, chunk: 1]" in result["answer"]
    assert result["retrieved_passages"][0]["source"] == "handbook.md"
    assert result["retrieved_passages"][0]["text"]
    assert len(client.responses.calls) == 1


def test_unrelated_question_abstains_without_calling_answer_model(tmp_path):
    docs = make_documents(tmp_path)
    index = build_index(
        docs,
        tmp_path / "index.json",
        client=FakeClient(),
        chunk_size=300,
        overlap=20,
    )
    client = FakeClient(query_vector=[0.0, 0.0, 1.0])

    result = answer_question(
        "What is the weather on Mars?",
        index,
        client=client,
        min_similarity=0.8,
    )

    assert result["answer"] == NOT_IN_DOCUMENTS
    assert result["retrieved_passages"] == []
    assert client.responses.calls == []


def test_empty_question_is_rejected(tmp_path):
    docs = make_documents(tmp_path)
    index = build_index(
        docs,
        tmp_path / "index.json",
        client=FakeClient(),
        chunk_size=300,
        overlap=20,
    )

    with pytest.raises(ValueError, match="cannot be empty"):
        answer_question("  ", index, client=FakeClient())
