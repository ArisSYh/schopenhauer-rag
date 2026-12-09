# -*- coding: utf-8 -*-
"""Service-layer tests: reuse the pipeline with a fake generator (no Ollama)."""
import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from schopenhauer_rag import service  # noqa: E402
from schopenhauer_rag.generation import CitationCheck  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def fake_generate(answer, check):
    def _gen(prompt, model_name, host, hits):
        return answer, check, check  # first == final: no retry happened
    return _gen


def build_state():
    return service._load_state("data", "BAAI/bge-small-zh-v1.5", ".rag_index/chunks.npz", None)


def test_refusal_never_calls_generator():
    called = []
    state = build_state()
    result = service.answer_question(
        "庄子对快乐的看法是什么？", _state=state,
        _generate=lambda *a: called.append(a))
    assert result["refused"] is True
    assert result["answer"] is None
    assert called == []  # gate refused before generation
    assert len(result["hits"]) > 0  # evidence still shown for transparency


def test_normal_flow_cited_flags():
    state = build_state()
    cited_id = "02_什么是人格:028"
    answer = "人生在痛苦和无聊之间摆动。[02_什么是人格.txt#02_什么是人格:028]"
    result = service.answer_question(
        "叔本华用钟摆比喻说明什么？", _state=state,
        _generate=fake_generate(answer, CitationCheck(True, (cited_id,), ())))
    assert result["refused"] is False
    assert result["answer"] == answer
    assert result["citation_check"]["valid"] is True
    cited = [h for h in result["hits"] if h["cited"]]
    assert len(cited) == 1 and cited[0]["chunk_id"] == cited_id


def test_http_roundtrip(monkeypatch):
    answer = "答。[02_什么是人格.txt#02_什么是人格:028]"
    monkeypatch.setattr(service, "ask_with_citation_check",
                        fake_generate(answer, CitationCheck(True, ("02_什么是人格:028",), ())))
    app = service.create_app()
    with TestClient(app) as client:  # triggers startup (loads model once)
        assert "人生的智慧" in client.get("/").text
        assert client.get("/icon.svg").status_code == 200
        bad = client.post("/ask", json={"question": "  "})
        assert bad.status_code == 400
        r = client.post("/ask", json={"question": "叔本华用钟摆比喻说明什么？"})
        assert r.status_code == 200
        body = r.json()
        assert body["refused"] is False and body["citation_check"]["valid"] is True
        r2 = client.post("/ask", json={"question": "庄子对快乐的看法是什么？"})
        assert r2.json()["refused"] is True
