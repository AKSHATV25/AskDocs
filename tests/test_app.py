import io

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from reportlab.pdfgen import canvas

import app as service
from askdocs import answer
from askdocs.documents import chunk_document
from askdocs.retrieval import EMBEDDING_FEATURES, FEATURES, HybridIndex

PAGES = ["The refund window is 14 days from delivery. Refunds are paid to the original card.",
         "Support is open from 9 am to 6 pm on weekdays. The office is in Pune.",
         "Standard delivery takes five working days. Express delivery takes two days."]


def make_pdf():
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    for text in PAGES:
        c.drawString(40, 700, text)
        c.showPage()
    c.save()
    return buf.getvalue()


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    service.state.update(chunks=[], index=None)
    return TestClient(service.app)


def upload(client):
    return client.post("/upload", files={"file": ("policy.pdf", make_pdf())})


def fake_groq(monkeypatch, text):
    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setenv("GROQ_MODEL", "test")
    monkeypatch.setattr(answer.httpx, "post", lambda url, **kw: httpx.Response(
        200, json={"choices": [{"message": {"content": text}}]}, request=httpx.Request("POST", url)))


def test_chunks_overlap_and_cover_everything():
    words = [f"w{i}" for i in range(300)]
    chunks = chunk_document("a.txt", " ".join(words).encode())
    assert chunks[0].text.split()[-30:] == chunks[1].text.split()[:30]
    assert {w for c in chunks for w in c.text.split()} == set(words)


def test_answer_cites_the_right_page(client):
    assert upload(client).status_code == 200
    r = client.post("/ask", json={"question": "Where is the office?"}).json()
    assert "Pune" in r["answer"] and r["sources"][0]["page"] == 2


def test_off_topic_question_is_refused(client):
    upload(client)
    r = client.post("/ask", json={"question": "Who painted the Mona Lisa?"}).json()
    assert r["mode"] == "refused" and r["sources"] == []


def test_no_quote_without_a_shared_word_even_at_a_high_score(client, monkeypatch):
    monkeypatch.setitem(service.reranker, "threshold", 0.0)     # every passage counts as relevant
    upload(client)
    assert client.post("/ask", json={"question": "Who painted the Mona Lisa?"}).json()["mode"] == "refused"
    assert client.post("/ask", json={"question": "Where is the office?"}).json()["mode"] == "quote"


def test_same_file_replaces_the_old_copy(client):
    assert upload(client).json()["chunks_total"] == upload(client).json()["chunks_total"]


def test_llm_answer_is_used_when_citations_are_real(client, monkeypatch):
    upload(client)
    fake_groq(monkeypatch, "The office is in Pune [1].")
    assert client.post("/ask", json={"question": "Where is the office?"}).json()["mode"] == "llm"


def test_other_citation_brackets_are_accepted(client, monkeypatch):
    upload(client)
    fake_groq(monkeypatch, "The office is in **Pune** 【1】.")
    assert client.post("/ask", json={"question": "Where is the office?"}).json()["answer"] == "The office is in Pune [1]."


def test_small_document_goes_to_the_llm_even_with_no_word_match(client, monkeypatch):
    upload(client)
    question = {"question": "Which city hosts headquarters?"}
    assert client.post("/ask", json=question).json()["mode"] == "refused"      # no LLM: search decides
    fake_groq(monkeypatch, "Pune [2].")
    r = client.post("/ask", json=question).json()
    assert r["mode"] == "llm" and len(r["sources"]) == len(PAGES)
    fake_groq(monkeypatch, answer.NOT_FOUND)
    assert client.post("/ask", json=question).json()["mode"] == "refused"
    fake_groq(monkeypatch, "Paris, with no citation.")
    assert client.post("/ask", json=question).json()["mode"] == "refused"      # no low-confidence quotes


def test_llm_answer_with_invented_citation_is_dropped(client, monkeypatch):
    upload(client)
    fake_groq(monkeypatch, "The office is in Delhi [9].")
    r = client.post("/ask", json={"question": "Where is the office?"}).json()
    assert r["mode"] == "quote" and "Pune" in r["answer"]


def test_bad_requests(client):
    assert client.post("/ask", json={"question": "Anything here?"}).status_code == 409
    assert client.post("/upload", files={"file": ("x.exe", b"hi")}).status_code == 415
    assert client.post("/upload", files={"file": ("x.pdf", b"not a pdf")}).status_code == 422
    assert client.post("/upload", files={"file": ("x.txt", b"  ")}).status_code == 422


def toy_encoder(texts):
    """Stands in for the real model: one axis per topic, so synonyms share a vector."""
    topics = [("refund", "money"), ("office", "located"), ("delivery", "arrive")]
    v = np.array([[any(w in t.lower() for w in words) for words in topics] + [0.1] for t in texts], float)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_embeddings_find_a_passage_with_no_shared_words():
    question = "Can I get my money back?"
    assert HybridIndex(PAGES).search(question) == []
    index = HybridIndex(PAGES, toy_encoder)
    assert index.search(question)[0][0] == 0
    assert "refund" in index.best_sentence(question, 0).lower()


def test_faiss_scores_match_plain_cosine_and_feature_count():
    index = HybridIndex(PAGES, toy_encoder)
    qs = ["Where is the office located?", "When will it arrive?"]
    q, scores = index.score_all(qs)
    assert np.allclose(scores[2], toy_encoder(qs) @ toy_encoder(PAGES).T, atol=1e-6)
    rows = [m[0] for m in scores]
    cand = index.candidates(rows)
    assert index.features(qs[0], q[0], rows, cand).shape == (3, len(FEATURES + EMBEDDING_FEATURES))
