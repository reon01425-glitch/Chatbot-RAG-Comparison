"""Alur LangGraph chatbot (Gambar 3.x pada skripsi).

START -> route -> (status)    fetch_status -> answer_status -> END
               -> (prosedur)  select_sop -> (s>=3) build_context -> retrieve
                                         -> (s<3)  retrieve
                  retrieve -> (SOP terpilih atau max_sim >= tau) generate -> END
                           -> (tanpa SOP dan max_sim < tau)       refuse   -> END

Cabang prosedur mereplikasi engine.execute_workflow_graph_rag langkah demi langkah:
pemilihan SOP, serialisasi blok alur kerja, perluasan kueri dengan judul dan tiga aksi
pertama, temu kembali k=3 dengan skor ulang kosinus, penolakan sebelum LLM, lalu satu
panggilan LLM dengan PROMPT_TEMPLATE yang sama.
"""
from __future__ import annotations

import operator
import threading
import time
from dataclasses import dataclass, field
from typing import Annotated, Any, Callable, Dict, List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from service.config import Settings
from service.llm import LLM
from service.prompts import PROMPT_TEMPLATE, REFUSAL_MESSAGE, build_full_context
from service.retriever import Retriever
from service.routing import classify
from service.sop_graph import match_with_score
from service.status_answer import format_status_answer
from service.status_client import StatusClient


def _merge(a: Dict[str, float], b: Dict[str, float]) -> Dict[str, float]:
    return {**(a or {}), **(b or {})}


class ChatState(TypedDict, total=False):
    question: str
    user_id: Optional[str]
    route: str                      # "status" | "procedure"
    sop_id: Optional[str]
    sop_title: Optional[str]
    score: Optional[float]
    workflow_block: str
    expanded_query: str
    chunks: List[Dict[str, Any]]
    max_sim: float
    letters: List[Dict[str, Any]]
    status_error: Optional[str]
    answer: str
    sources: List[Dict[str, Any]]
    refused: bool
    prompt_tokens: int
    completion_tokens: int
    llm_calls: int
    timings_ms: Annotated[Dict[str, float], _merge]
    trace: Annotated[List[str], operator.add]


@dataclass
class Deps:
    settings: Settings
    sop_graph: Any                  # SOPWorkflowGraph (dapat diganti saat reindex)
    retriever: Retriever
    llm: LLM
    status_client: StatusClient
    lock: threading.RLock = field(default_factory=threading.RLock)


def _timed(name: str, fn: Callable[[ChatState], Dict[str, Any]]):
    def wrapper(state: ChatState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        update = fn(state)
        update["timings_ms"] = {name: round((time.perf_counter() - t0) * 1000.0, 2)}
        return update
    wrapper.__name__ = name
    return wrapper


def _title_for_pdf(sop_graph: Any) -> Dict[str, str]:
    return {meta["source_pdf"]: meta["title"] for meta in sop_graph.sop_metadata.values()}


def build_graph(deps: Deps):
    s = deps.settings

    def route(state: ChatState) -> Dict[str, Any]:
        r = classify(state["question"])
        return {"route": r, "trace": [f"route={r}"]}

    def fetch_status(state: ChatState) -> Dict[str, Any]:
        user_id = state.get("user_id")
        if not user_id:
            return {"letters": [], "status_error": "user_id kosong", "trace": ["fetch_status: tanpa user_id"]}
        try:
            letters = deps.status_client.get_letters(user_id)
            return {"letters": letters, "status_error": None, "trace": [f"fetch_status: {len(letters)} surat"]}
        except Exception as exc:  # E-Office tidak dapat dihubungi
            return {"letters": [], "status_error": str(exc), "trace": [f"fetch_status: gagal ({exc})"]}

    def answer_status(state: ChatState) -> Dict[str, Any]:
        answer = format_status_answer(state.get("letters"), state.get("status_error"))
        sources = [{"kind": "eoffice", "title": "Data surat E-Office", "letter_id": l.get("id")}
                   for l in state.get("letters") or []]
        return {"answer": answer, "sources": sources, "refused": False, "llm_calls": 0}

    def select_sop(state: ChatState) -> Dict[str, Any]:
        meta, score = match_with_score(deps.sop_graph, state["question"])
        if meta is None:
            return {"sop_id": None, "sop_title": None, "score": score,
                    "trace": [f"select_sop: tidak ada SOP (skor {score:.1f} < 3)"]}
        return {"sop_id": meta["id"], "sop_title": meta["title"], "score": score,
                "trace": [f"select_sop: {meta['id']} (skor {'prioritas' if score is None else f'{score:.1f}'})"]}

    def build_context(state: ChatState) -> Dict[str, Any]:
        meta = deps.sop_graph.sop_metadata[state["sop_id"]]
        block = deps.sop_graph.get_workflow_context(meta["id"])
        expanded = state["question"] + f" {meta['title']} " + " ".join(
            st["action"] for st in meta["steps"][: s.expansion_steps])
        return {"workflow_block": block, "expanded_query": expanded,
                "trace": [f"build_context: {len(meta['steps'])} langkah diserialisasi"]}

    def retrieve(state: ChatState) -> Dict[str, Any]:
        query = state["question"]
        expanded = state.get("expanded_query") or query
        chunks = deps.retriever.search(expanded, query, s.top_k)
        max_sim = chunks[0].similarity if chunks else 0.0
        return {"chunks": [c.__dict__ for c in chunks], "max_sim": max_sim,
                "trace": [f"retrieve: {len(chunks)} potongan, max_sim={max_sim:.4f}"]}

    def generate(state: ChatState) -> Dict[str, Any]:
        chunks = state.get("chunks") or []
        context = build_full_context(state.get("workflow_block", ""), [c["content"] for c in chunks])
        prompt = PROMPT_TEMPLATE.format(context=context, question=state["question"])
        result = deps.llm.generate(prompt)
        titles = _title_for_pdf(deps.sop_graph)
        sources: List[Dict[str, Any]] = []
        seen = set()
        if state.get("sop_id"):
            meta = deps.sop_graph.sop_metadata[state["sop_id"]]
            sources.append({"kind": "workflow", "sop_id": meta["id"], "title": meta["title"],
                            "file": meta["source_pdf"]})
            seen.add(meta["source_pdf"])
        for c in chunks:
            if c["source"] in seen:
                continue
            seen.add(c["source"])
            sources.append({"kind": "chunk", "title": titles.get(c["source"], c["source"]),
                            "file": c["source"], "page": c.get("page"),
                            "similarity": round(float(c["similarity"]), 4)})
        return {"answer": result.text, "sources": sources, "refused": False,
                "prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens,
                "llm_calls": 1, "trace": [f"generate: {result.prompt_tokens} token prompt"]}

    def refuse(state: ChatState) -> Dict[str, Any]:
        return {"answer": REFUSAL_MESSAGE, "sources": [], "refused": True, "llm_calls": 0,
                "trace": ["refuse: tanpa SOP dan kemiripan di bawah ambang"]}

    def after_route(state: ChatState) -> str:
        return "fetch_status" if state["route"] == "status" else "select_sop"

    def after_select(state: ChatState) -> str:
        return "build_context" if state.get("sop_id") else "retrieve"

    def after_retrieve(state: ChatState) -> str:
        if not state.get("sop_id") and state.get("max_sim", 0.0) < s.sim_threshold:
            return "refuse"
        return "generate"

    g = StateGraph(ChatState)
    for name, fn in [("route", route), ("fetch_status", fetch_status), ("answer_status", answer_status),
                     ("select_sop", select_sop), ("build_context", build_context), ("retrieve", retrieve),
                     ("generate", generate), ("refuse", refuse)]:
        g.add_node(name, _timed(name, fn))
    g.add_edge(START, "route")
    g.add_conditional_edges("route", after_route, ["fetch_status", "select_sop"])
    g.add_edge("fetch_status", "answer_status")
    g.add_edge("answer_status", END)
    g.add_conditional_edges("select_sop", after_select, ["build_context", "retrieve"])
    g.add_edge("build_context", "retrieve")
    g.add_conditional_edges("retrieve", after_retrieve, ["generate", "refuse"])
    g.add_edge("generate", END)
    g.add_edge("refuse", END)
    return g.compile()


class Engine:
    """Membungkus graf LangGraph beserta dependensinya; dipakai oleh FastAPI dan pengujian."""

    def __init__(self, deps: Deps):
        self.deps = deps
        self.graph = build_graph(deps)

    def answer(self, question: str, user_id: Optional[str] = None) -> Dict[str, Any]:
        t0 = time.perf_counter()
        with self.deps.lock:
            state = self.graph.invoke({"question": question, "user_id": user_id, "timings_ms": {}, "trace": []})
        state["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return state
