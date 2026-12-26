import json, urllib.error
import pytest
import rag

@pytest.fixture(scope="module")
def index():
    return rag.Index()

PIN = "What is the UPI limit after resetting my PIN?"

def reply(hits, **change):
    n, c = next((n, c) for n, c in enumerate(hits, 1) if "5,000" in c["text"])
    line = next(l for l in c["text"].split("\n") if "5,000" in l)
    data = {"status": "answered", "answer": "The limit is ₹5,000.", "citations": [{"id": f"C{n}", "quote": line}]}
    return json.dumps({**data, **change})

def test_chunks(index):
    assert len({c["chunk_id"] for c in index.chunks}) == len(index.chunks)
    assert {c["file"] for c in index.chunks} == {f"sample_{n}.pdf" for n in range(1, 7)}
    assert not any("■" in c["text"] or "[Reference" in c["text"] for c in index.chunks)

def test_bad_pdf(tmp_path):
    (tmp_path / "bad.pdf").write_bytes(b"not a pdf")
    with pytest.raises(RuntimeError):
        rag.load_chunks(str(tmp_path))

def test_retrieval(index):
    assert any("5,000" in h["text"] for h in index.search(PIN))

def test_rewrite():
    query, topic = rag.rewrite("what about senior citizens?", "FD rate for 1 year")
    assert "FD rate" in query and topic == "FD rate for 1 year"
    assert rag.rewrite("How do I block my card?", "FD rate")[0] == "How do I block my card?"

def test_validation(index):
    hits = index.search(PIN)
    assert rag.validate(reply(hits), hits, PIN)[1]
    assert rag.validate(reply(hits, status="insufficient"), hits, PIN) is None
    for bad in ({"citations": [{"id": "C9", "quote": "x" * 20}]}, {"citations": []},
                {"citations": [{"id": "C1", "quote": "invented text here"}]},
                {"answer": "The limit is ₹7,777."}):
        with pytest.raises(ValueError):
            rag.validate(reply(hits, **bad), hits, PIN)

def test_answer_paths(index, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert rag.answer(index, PIN)["status"] == "answered"
    assert rag.answer(index, "Who won the cricket world cup?")["status"] == "unsupported"
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    monkeypatch.setattr(rag, "llm", lambda p: reply(index.search(PIN)))
    assert rag.answer(index, PIN)["mode"] == "gemini"
    monkeypatch.setattr(rag, "llm", lambda p: "not json")
    assert rag.answer(index, PIN)["status"] == "insufficient"
    def quota(p):
        raise urllib.error.HTTPError("u", 429, "quota", {}, None)
    monkeypatch.setattr(rag, "llm", quota)
    assert "usage limit" in rag.answer(index, PIN)["notice"]
