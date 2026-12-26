"""Synthetic fixtures exercise real PDF parsing, dense embeddings and ChromaDB.

All generated PDFs stay in pytest's temporary directory. The DeepSeek transport
is replaced with a controlled test response; no external LLM requests are made.
"""

import json
import sqlite3
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient

from app import generation, main, storage
from app import ingest as ingestion_module
from app.config import CORPUS_ID, MODEL_ID, MODEL_REVISION
from app.embeddings import get_model
from app.ingest import chunk_page, extract_pdf, ingest
from app.retrieval import Evidence, retrieve
from app.schemas import SourceDocument


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "retrieve", lambda query: retrieve(query, tmp_path))
    monkeypatch.setattr(main, "log_request", lambda *args: storage.log_request(*args, data_dir=tmp_path))
    return TestClient(main.app)


def test_web_and_empty_index(client):
    page = client.get("/")
    assert page.status_code == 200 and "Academic Assistant" in page.text
    assert client.get("/static/chat.js").status_code == 200
    icon = client.get("/favicon.ico")
    assert icon.status_code == 200 and icon.headers["content-type"] == "image/x-icon"
    response = client.post("/ask", json={"query": "What is the graduation requirement?"})
    assert response.status_code == 200
    result = response.json()
    assert result["sources"] == [] and result["configuration"] == "A"
    assert "No sufficient verified UKM evidence" in result["answer"]
    assert len(result["request_id"]) == 36
    response = client.post("/ask", json={"query": "Syarat tamat pengajian?", "language": "ms"})
    assert "Tiada sumber" in response.json()["answer"]


def test_ask_keeps_query_and_retrieval_order(client, monkeypatch):
    """Academic wording must not trigger a separate search or answer path."""
    query = "Which courses can a first-year student take in Computer Science?"
    metadata = {"title": "TEST ONLY", "pdf_page": 1, "location": "PDF p. 1",
                "corpus_id": CORPUS_ID, "rights_verified": True, "llm_allowed": True,
                "embedding_model": MODEL_ID, "model_revision": MODEL_REVISION}
    passages = [Evidence("TEST ONLY", metadata | {"source_id": key}, score)
                for key, score in [("TEST-B", 0.9), ("TEST-A", 0.7)]]

    def lookup(text):
        assert text == query
        return passages

    def completion(prompt, payload):
        body = json.loads(payload)
        assert body["question"] == query
        assert [item["id"] for item in body["evidence"]] == ["TEST-B", "TEST-A"]
        return "NO_EVIDENCE"

    monkeypatch.setattr(main, "retrieve", lookup)
    monkeypatch.setattr(generation, "deepseek_completion", completion)
    result = client.post("/ask", json={"query": query})
    assert result.status_code == 200
    assert set(result.json()) == {"answer", "sources", "configuration", "request_id"}
    assert result.json()["answer"] == generation.no_evidence("auto")
    assert result.json()["sources"] == []


@pytest.mark.parametrize("payload", [
    {"query": " "}, {"query": "a" * 501}, {"query": 123}, {"language": "en"},
    {"query": "Test", "language": "fr"}, {"query": "Test", "configuration": "B"},
    {"query": "Test", "corpus_id": "software_engineering_interview"},
    {"query": "Test", "study_context": {}},
])
def test_invalid_request(client, payload):
    response = client.post("/ask", json=payload)
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "VALIDATION_ERROR"


def test_malformed_json(client):
    response = client.post("/ask", content="{", headers={"Content-Type": "application/json"})
    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "MALFORMED_JSON"


def make_pdf(path: Path, text: str):
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 500), text, fontsize=12)
        doc.save(path)


def test_real_pdf_embedding_chroma_and_ask(tmp_path, client, monkeypatch):
    # Deliberately fictional institution and facts; never part of a UKM index.
    make_pdf(tmp_path / "demo.pdf", "TEST ONLY - Fictional Example Institute.\n"
             "The DEMO101 research methods practice module uses an amber notebook.")
    make_pdf(tmp_path / "denied.pdf", "TEST ONLY - Fictional Example Institute.\n"
             "The DEMO101 research methods practice module uses a restricted violet notebook.")
    make_pdf(tmp_path / "unrelated.pdf", "TEST ONLY - Fictional Example Institute.\n"
             "The DEMO202 gardening practice module uses a ceramic plant pot.")
    source = dict(source_id="TEST-DEMO", file="demo.pdf", title="TEST ONLY - Synthetic practice document",
                  source_url="https://example.invalid/test-only", publisher="Synthetic test fixture",
                  language="en", version="test", licence="Synthetic fixture", rights_verified=True,
                  llm_allowed=True, rights_reviewed_on="2026-12-23", collected_at="2026-12-23",
                  academic_session="TEST ONLY", printed_pages={"1": "T1"})
    denied = source | {"source_id": "TEST-DENIED", "file": "denied.pdf", "llm_allowed": False}
    unrelated = source | {"source_id": "TEST-UNRELATED", "file": "unrelated.pdf"}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"corpus_id": CORPUS_ID, "sources": [source, denied, unrelated]}), encoding="utf-8")
    version, count = ingest(manifest, tmp_path)
    assert count == 3 and storage.active_version(tmp_path) == version
    matches = retrieve("What notebook does DEMO101 use?", tmp_path)
    assert len(matches) == 2 and "amber notebook" in matches[0].text
    assert matches[0].score >= matches[1].score
    assert matches[0].score_type == "dense_cosine"
    assert matches[0].metadata["pdf_page"] == 1 and matches[0].metadata["printed_page"] == "T1"
    assert matches[0].metadata["embedding_model"] == MODEL_ID

    def fake_completion(prompt, payload):
        evidence = json.loads(payload)["evidence"]
        assert len(evidence) == 2 and evidence[0]["id"] == "TEST-DEMO"
        assert "amber notebook" in evidence[0]["text"] and "restricted violet" not in payload
        return "TEST ONLY: The fictional module uses an amber notebook. [Source 1]"

    monkeypatch.setattr(generation, "deepseek_completion", fake_completion)
    response = client.post("/ask", json={"query": "What notebook does DEMO101 use?", "configuration": "A"})
    assert response.status_code == 200, response.text
    answer = response.json()
    assert "[Source 1]" in answer["answer"] and answer["sources"][0]["id"] == "TEST-DEMO"
    assert answer["sources"][0]["pdf_page"] == 1 and answer["sources"][0]["printed_page"] == "T1"
    with sqlite3.connect(tmp_path / "metadata.sqlite3") as db:
        row = db.execute("SELECT status_code, result_count FROM retrieval_log WHERE request_id = ?",
                         (answer["request_id"],)).fetchone()
        assert row == (200, 1)

    # Simulate a failure after the new Chroma collection has been staged.
    def failed_embedding(texts):
        raise RuntimeError("TEST ONLY: embedding dependency failed")

    monkeypatch.setattr(ingestion_module, "embed", failed_embedding)
    with pytest.raises(RuntimeError, match="embedding dependency"):
        ingest(manifest, tmp_path)
    assert storage.active_version(tmp_path) == version
    assert len(storage.chroma_client(tmp_path).list_collections()) == 1

    # A bad replacement manifest leaves the currently published index available.
    manifest.write_text(json.dumps({"corpus_id": CORPUS_ID, "sources": [source | {"rights_verified": False}]}),
                        encoding="utf-8")
    with pytest.raises(ValueError):
        ingest(manifest, tmp_path)
    assert storage.active_version(tmp_path) == version


def test_token_chunking():
    tokenizer = get_model().tokenizer
    content = "# Test section\n" + "\n".join(f"Synthetic test record {i}." for i in range(200))
    chunks = list(chunk_page(content, tokenizer))
    assert len(chunks) > 1
    assert all(0 < count <= 512 and heading == "Test section" for _, heading, count in chunks)
    assert "Synthetic test record 199." in chunks[-1][0]


def test_pdf_table_markdown(tmp_path):
    path = tmp_path / "table.pdf"
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((50, 50), "TEST ONLY - Synthetic table", fontsize=15)
        for y in [80, 110, 140, 170]:
            page.draw_line((50, y), (370, y))
        for x in [50, 210, 370]:
            page.draw_line((x, 80), (x, 170))
        for x, y, value in [(60, 100, "Module"), (220, 100, "Units"), (60, 130, "DEMO101"),
                            (220, 130, "3"), (60, 160, "DEMO202"), (220, 160, "4")]:
            page.insert_text((x, y), value)
        document.save(path)
    source = SourceDocument(source_id="TEST-TABLE", file="table.pdf", title="TEST ONLY",
                            source_url="https://example.invalid/table", publisher="Synthetic fixture",
                            language="en", version="test", licence="Synthetic fixture", rights_verified=True,
                            llm_allowed=True, rights_reviewed_on="2026-12-23", collected_at="2026-12-23")
    chunks = extract_pdf(path, source, get_model().tokenizer)
    combined = "\n".join(chunk["text"] for chunk in chunks)
    assert "|Module|Units|" in combined and "|DEMO101|3|" in combined and "|DEMO202|4|" in combined


def test_privacy_gate_and_citation_validation(monkeypatch):
    metadata = {"source_id": "TEST", "title": "TEST ONLY", "pdf_page": 1, "location": "PDF p. 1",
                "corpus_id": CORPUS_ID, "rights_verified": True, "llm_allowed": True,
                "embedding_model": MODEL_ID, "model_revision": MODEL_REVISION}
    permitted = Evidence("TEST ONLY: approved fixture [contact](mailto:test@example.invalid)", metadata, 0.8)
    restricted = Evidence("TEST ONLY: restricted fixture", metadata | {"corpus_id": "software_engineering_interview"}, 0.9)

    def fake_completion(prompt, payload):
        assert "restricted fixture" not in payload
        assert "example.invalid" not in payload and "mailto:" not in payload
        assert json.loads(payload)["question"] == "test [redacted]"
        return "Invalid answer [Source 9]"

    monkeypatch.setattr(generation, "deepseek_completion", fake_completion)
    assert generation.generate_answer("test", "en", [restricted])[1] == []
    assert generation.generate_answer("test student@example.invalid", "en", [permitted, restricted])[1] == []
    assert "test@example.invalid" in permitted.text


def test_dependency_error(client, monkeypatch):
    def unavailable(query):
        raise RuntimeError("test storage error")

    monkeypatch.setattr(main, "retrieve", unavailable)
    response = client.post("/ask", json={"query": "Test"})
    assert response.status_code == 503 and response.json()["detail"]["code"] == "DEPENDENCY_UNAVAILABLE"


def test_deepseek_sdk_serialization(monkeypatch):
    import httpx2
    import openai

    original_client = openai.OpenAI
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-only-key")

    def mock_api(request):
        assert str(request.url) == "https://api.deepseek.com/chat/completions"
        assert request.headers["Authorization"] == "Bearer test-only-key"
        payload = json.loads(request.content)
        assert payload["model"] == "deepseek-flash"
        assert payload["thinking"] == {"type": "disabled"}
        assert payload["messages"][0]["role"] == "system"
        return httpx2.Response(200, json={
            "id": "test-only", "object": "chat.completion", "created": 1, "model": "deepseek-flash",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "TEST ONLY [Source 1]"}}],
        })

    def client_with_mock_transport(**kwargs):
        return original_client(**kwargs, http_client=httpx2.Client(transport=httpx2.MockTransport(mock_api)))

    monkeypatch.setattr(openai, "OpenAI", client_with_mock_transport)
    assert generation.deepseek_completion("Test system prompt", "TEST ONLY fixture") == "TEST ONLY [Source 1]"


def test_missing_key(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(generation.DependencyUnavailable, match="key"):
        generation.deepseek_completion("Test", "TEST ONLY")
