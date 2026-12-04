"""Pengujian layanan chatbot (service/) dengan LLM, retriever, dan klien status tiruan.

Tidak memerlukan Ollama, model embedding, maupun E-Office: yang diuji adalah perutean,
pemilihan SOP, susunan prompt, penolakan sebelum LLM, jawaban status, endpoint FastAPI,
dan reindex alias.
"""
import ast
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from service.app import create_app  # noqa: E402
from service.config import Settings  # noqa: E402
from service.llm import LLMResult  # noqa: E402
from service.prompts import PROMPT_TEMPLATE, REFUSAL_MESSAGE  # noqa: E402
from service.retriever import Chunk  # noqa: E402
from service.routing import classify  # noqa: E402
from service.sop_graph import load_workflow_graph, match_with_score  # noqa: E402
from service.status_answer import NO_LETTER_MESSAGE, STATUS_ERROR_MESSAGE  # noqa: E402
from service.workflow import Deps, Engine  # noqa: E402

TOKEN = "test-token"
BENCH = json.loads((ROOT / "benchmark" / "sop_benchmark_v1.json").read_text(encoding="utf-8"))["items"]


class FakeLLM:
    model = "fake-gemma"

    def __init__(self):
        self.prompts = []

    def available(self):
        return True

    def generate(self, prompt):
        self.prompts.append(prompt)
        return LLMResult(text="JAWABAN-TIRUAN", prompt_tokens=len(prompt.split()), completion_tokens=3)


class FakeRetriever:
    """Mengembalikan potongan tetap; kemiripan diatur per uji."""

    def __init__(self, sim=0.62, source="SOP_Legalisir_Ijazah_Dan_Transkrip.pdf"):
        self.sim, self.source, self.calls, self.rebuilds = sim, source, [], 0

    def search(self, expanded_query, query, k):
        self.calls.append((expanded_query, query, k))
        return [Chunk(id=f"data/{self.source}:0:{i}", source=self.source, page=0,
                      content=f"isi potongan {i}", similarity=self.sim - 0.05 * i) for i in range(k)]

    def rebuild(self):
        self.rebuilds += 1
        return 7

    def count(self):
        return 7


class FakeStatus:
    def __init__(self, letters_by_user=None, fail=False):
        self.letters_by_user, self.fail, self.calls = letters_by_user or {}, fail, []

    def get_letters(self, user_id):
        self.calls.append(user_id)
        if self.fail:
            raise ConnectionError("E-Office mati")
        return self.letters_by_user.get(user_id, [])


LETTER_AT_MTU = {
    "id": "cmletter000000000000000001", "letterType": "AK006",
    "letterTypeDescription": "Surat Pernyataan Masih Kuliah", "status": "IN_PROGRESS", "currentStep": 2,
    "createdAt": "2026-12-03T02:00:00.000Z", "letterNumber": None,
    "timeline": [
        {"step": 0, "role": "Mahasiswa", "status": "APPROVED", "statusLabel": "Diajukan",
         "date": "2026-12-03T02:00:00.000Z", "isCompleted": True},
        {"step": 1, "role": "Supervisor Akademik", "status": "APPROVED", "statusLabel": "Disetujui",
         "date": "2026-12-03T03:00:00.000Z", "isCompleted": True},
        {"step": 2, "role": "Manajer TU", "status": "PENDING", "statusLabel": "Menunggu", "isCurrent": True},
    ],
}


def make_engine(tmp_path, retriever=None, status=None, alias_file=None):
    settings = Settings()
    settings.alias_file = str(alias_file or (tmp_path / "aliases.json"))
    settings.service_token = TOKEN
    deps = Deps(settings=settings, sop_graph=load_workflow_graph(settings.alias_file),
                retriever=retriever or FakeRetriever(), llm=FakeLLM(), status_client=status or FakeStatus())
    return Engine(deps)


# ---------------------------------------------------------------- kesetaraan dengan benchmark

def _engine_constant(name):
    tree = ast.parse((ROOT / "src" / "engine.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(name)


def test_prompt_template_identical_to_benchmark():
    assert PROMPT_TEMPLATE == _engine_constant("PROMPT_TEMPLATE")


def test_refusal_message_identical_to_benchmark():
    src = (ROOT / "src" / "engine.py").read_text(encoding="utf-8")
    assert f'"{REFUSAL_MESSAGE}"' in src


@pytest.mark.parametrize("item", BENCH, ids=[i["id"] for i in BENCH])
def test_sop_selection_equals_match_sop(item, tmp_path):
    graph = load_workflow_graph(str(tmp_path / "none.json"))
    meta, _ = match_with_score(graph, item["question"])
    ref = graph.match_sop(item["question"])
    assert (meta or {}).get("id") == (ref or {}).get("id")


def test_graph_size_unchanged_without_overrides(tmp_path):
    graph = load_workflow_graph(str(tmp_path / "none.json"))
    assert (len(graph.sop_metadata), graph.graph.number_of_nodes(), graph.graph.number_of_edges()) == (7, 66, 125)


# ---------------------------------------------------------------- perutean

@pytest.mark.parametrize("q", [
    "surat saya sudah sampai mana?",
    "status surat saya bagaimana?",
    "pengajuan saya sudah diproses belum statusnya?",
    "tolong cek status surat cmletter000000000000000001",
    "surat AK006 saya posisinya di mana sekarang",
])
def test_route_status(q):
    assert classify(q) == "status"


@pytest.mark.parametrize("q", [i["question"] for i in BENCH])
def test_route_benchmark_questions_are_procedure(q):
    assert classify(q) == "procedure"


# ---------------------------------------------------------------- cabang prosedur

def test_procedure_flow_matches_benchmark_pipeline(tmp_path):
    engine = make_engine(tmp_path)
    q = "bagaimana cara legalisir ijazah?"
    out = engine.answer(q, "u1")
    graph = engine.deps.sop_graph
    meta = graph.sop_metadata["SOP_LEGALISIR"]
    assert out["route"] == "procedure" and out["sop_id"] == "SOP_LEGALISIR"
    expected_expanded = q + f" {meta['title']} " + " ".join(s["action"] for s in meta["steps"][:3])
    assert engine.deps.retriever.calls == [(expected_expanded, q, 3)]
    prompt = engine.deps.llm.prompts[0]
    assert prompt.startswith(PROMPT_TEMPLATE.split("{context}")[0])
    assert graph.get_workflow_context("SOP_LEGALISIR") in prompt
    assert "Konteks Dokumen Pendukung:\nisi potongan 0\n\n---\n\nisi potongan 1" in prompt
    assert out["answer"] == "JAWABAN-TIRUAN" and out["llm_calls"] == 1 and not out["refused"]
    assert out["sources"][0] == {"kind": "workflow", "sop_id": "SOP_LEGALISIR",
                                 "title": meta["title"], "file": meta["source_pdf"]}
    assert set(out["timings_ms"]) == {"route", "select_sop", "build_context", "retrieve", "generate"}


def test_priority_rule_selects_active_after_leave(tmp_path):
    out = make_engine(tmp_path).answer("saya sudah selesai cuti, mau aktif lagi", "u1")
    assert out["sop_id"] == "SOP_AKTIF_SETELAH_CUTI" and out["score"] is None


def test_out_of_scope_refused_before_llm(tmp_path):
    engine = make_engine(tmp_path, retriever=FakeRetriever(sim=0.21))
    out = engine.answer("bagaimana prosedur pendaftaran wisuda?", "u1")
    assert out["sop_id"] is None and out["refused"] and out["answer"] == REFUSAL_MESSAGE
    assert engine.deps.llm.prompts == [] and out["llm_calls"] == 0
    assert engine.deps.retriever.calls[0][0] == "bagaimana prosedur pendaftaran wisuda?"  # tanpa perluasan


def test_no_sop_but_similar_chunks_goes_to_llm(tmp_path):
    engine = make_engine(tmp_path, retriever=FakeRetriever(sim=0.55))
    out = engine.answer("bagaimana cara mengurus legalisasi?", "u1")
    assert out["sop_id"] is None and not out["refused"] and len(engine.deps.llm.prompts) == 1
    assert engine.deps.llm.prompts[0].count("=== STRUKTUR WORKFLOW") == 0


# ---------------------------------------------------------------- cabang status

def test_status_in_progress_shows_step_and_actor(tmp_path):
    status = FakeStatus({"mhs": [LETTER_AT_MTU]})
    engine = make_engine(tmp_path, status=status)
    out = engine.answer("surat saya sudah sampai mana?", "mhs")
    assert out["route"] == "status" and status.calls == ["mhs"] and out["llm_calls"] == 0
    assert "IN_PROGRESS" in out["answer"] and "tahap 2 dari 3" in out["answer"] and "Manajer TU" in out["answer"]
    assert engine.deps.llm.prompts == []


def test_status_without_letters(tmp_path):
    out = make_engine(tmp_path, status=FakeStatus({})).answer("status surat saya bagaimana?", "lain")
    assert out["answer"] == NO_LETTER_MESSAGE


def test_status_only_uses_session_user(tmp_path):
    status = FakeStatus({"mhs": [LETTER_AT_MTU]})
    out = make_engine(tmp_path, status=status).answer(
        "tolong cek status surat cmletter000000000000000001", "pengguna-lain")
    assert status.calls == ["pengguna-lain"] and "cmletter" not in out["answer"]
    assert out["answer"] == NO_LETTER_MESSAGE


def test_status_backend_down(tmp_path):
    out = make_engine(tmp_path, status=FakeStatus(fail=True)).answer("surat saya sudah sampai mana?", "mhs")
    assert out["answer"] == STATUS_ERROR_MESSAGE


# ---------------------------------------------------------------- API

@pytest.fixture()
def client(tmp_path):
    engine = make_engine(tmp_path)
    with TestClient(create_app(engine=engine)) as c:
        c.engine = engine
        yield c


def test_answer_requires_service_token(client):
    assert client.post("/rag/answer", json={"question": "cuti"}).status_code == 401
    assert client.post("/rag/answer", json={"question": "cuti"},
                       headers={"X-Service-Token": "salah"}).status_code == 401


def test_answer_endpoint(client):
    r = client.post("/rag/answer", json={"question": "bagaimana cara cuti kuliah?", "user_id": "u1"},
                    headers={"X-Service-Token": TOKEN})
    body = r.json()
    assert r.status_code == 200 and body["sop_id"] == "SOP_CUTI_AKADEMIK"
    assert body["sources"][0]["title"] == "Permohonan Izin Cuti Akademik"
    assert body["latency_ms"] >= 0 and body["prompt_tokens"] > 0


def test_answer_rejects_empty_question(client):
    r = client.post("/rag/answer", json={"question": ""}, headers={"X-Service-Token": TOKEN})
    assert r.status_code == 422


def test_answer_503_when_llm_fails(client):
    def boom(prompt):
        raise ConnectionError("ollama mati")
    client.engine.deps.llm.generate = boom
    r = client.post("/rag/answer", json={"question": "bagaimana cara cuti kuliah?"},
                    headers={"X-Service-Token": TOKEN})
    assert r.status_code == 503


def test_health(client):
    body = client.get("/rag/health").json()
    assert body["ollama"] is True and body["sops"] == 7 and body["graph_nodes"] == 66 and body["index_chunks"] == 7


def test_reindex_adds_alias_and_rebuilds(client):
    q = "bagaimana cara mengurus legalisasi?"
    before = client.post("/rag/answer", json={"question": q}, headers={"X-Service-Token": TOKEN}).json()
    assert before.get("sop_id") is None
    r = client.post("/rag/reindex", json={"aliases": {"SOP_LEGALISIR": ["legalisasi"]}},
                    headers={"X-Service-Token": TOKEN})
    assert r.status_code == 200, r.text
    assert r.json()["alias_overrides"] == {"SOP_LEGALISIR": ["legalisasi"]}
    assert client.engine.deps.retriever.rebuilds == 1
    after = client.post("/rag/answer", json={"question": q}, headers={"X-Service-Token": TOKEN}).json()
    assert after["sop_id"] == "SOP_LEGALISIR"


def test_reindex_rejects_unknown_sop_and_keeps_file(client):
    r = client.post("/rag/reindex", json={"aliases": {"SOP_TIDAK_ADA": ["x"]}},
                    headers={"X-Service-Token": TOKEN})
    assert r.status_code == 422
    assert not Path(client.engine.deps.settings.alias_file).exists()


def test_reindex_requires_token(client):
    assert client.post("/rag/reindex", json={}).status_code == 401


@pytest.mark.parametrize("q", [
    "bagaimana cara legalisir ijazah?",
    "berapa biaya legalisir per lembar?",
    "apa saja syarat rekomendasi beasiswa?",
    "siapa yang memberi nomor surat izin cuti?",
    "kak aku telat bayar ukt, harus ngurus apa aja?",
])
def test_route_sop_questions_mentioning_letters(q):
    assert classify(q) == "procedure"
