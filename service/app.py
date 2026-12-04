"""Layanan FastAPI chatbot SOP FSM UNDIP.

Endpoint (semua dipanggil oleh backend E-Office dengan header X-Service-Token):
  POST /rag/answer   menjalankan alur LangGraph untuk satu pertanyaan
  POST /rag/reindex  membangun ulang graf alur kerja (+ alias tambahan) dan indeks vektor
  GET  /rag/health   memeriksa ketersediaan layanan, indeks, dan Ollama

Jalankan dari akar repositori:
  uvicorn service.app:app --host 127.0.0.1 --port 8001
"""
from __future__ import annotations

import hmac
import os
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from service.config import Settings
from service.sop_graph import load_workflow_graph, read_alias_overrides, write_alias_overrides
from service.workflow import Deps, Engine


class AnswerRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    user_id: Optional[str] = None
    session_id: Optional[str] = None


class Source(BaseModel):
    kind: str
    title: str
    file: Optional[str] = None
    page: Optional[int] = None
    similarity: Optional[float] = None
    sop_id: Optional[str] = None
    letter_id: Optional[str] = None


class AnswerResponse(BaseModel):
    answer: str
    route: str
    sop_id: Optional[str] = None
    sop_title: Optional[str] = None
    score: Optional[float] = None
    max_sim: Optional[float] = None
    refused: bool = False
    sources: List[Source] = []
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_calls: int = 0
    latency_ms: float
    timings_ms: Dict[str, float] = {}
    trace: List[str] = []


class ReindexRequest(BaseModel):
    aliases: Optional[Dict[str, List[str]]] = Field(
        default=None, description="Alias tambahan per ID SOP; menggantikan alias tambahan lama untuk SOP tersebut."
    )


def create_default_engine(settings: Settings) -> Engine:
    from service.llm import OllamaLLM
    from service.retriever import ChromaRetriever
    from service.status_client import EOfficeStatusClient

    deps = Deps(
        settings=settings,
        sop_graph=load_workflow_graph(settings.alias_file),
        retriever=ChromaRetriever(settings.chroma_path, settings.embedding_model, settings.data_path),
        llm=OllamaLLM(settings.ollama_host, settings.ollama_model, settings.llm_timeout_s, options={
            "temperature": settings.llm_temperature, "seed": settings.llm_seed,
            "num_predict": settings.llm_num_predict, "num_ctx": settings.llm_num_ctx}),
        status_client=EOfficeStatusClient(settings.eoffice_url, settings.service_token, settings.status_timeout_s),
    )
    return Engine(deps)


def create_app(engine: Optional[Engine] = None, settings: Optional[Settings] = None) -> FastAPI:
    settings = settings or (engine.deps.settings if engine else Settings())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if getattr(app.state, "engine", None) is None:
            app.state.engine = await run_in_threadpool(create_default_engine, settings)
        yield

    app = FastAPI(title="Chatbot SOP FSM UNDIP (Workflow GraphRAG)", version="1.0.0", lifespan=lifespan)
    app.state.engine = engine
    app.state.settings = settings

    def require_service_token(x_service_token: Optional[str] = Header(default=None)) -> None:
        if not x_service_token or not hmac.compare_digest(x_service_token, settings.service_token):
            raise HTTPException(status_code=401, detail="Token layanan tidak valid")

    def get_engine(request: Request) -> Engine:
        return request.app.state.engine

    @app.post("/rag/answer", response_model=AnswerResponse, dependencies=[Depends(require_service_token)])
    async def answer(req: AnswerRequest, engine: Engine = Depends(get_engine)) -> Dict[str, Any]:
        try:
            state = await run_in_threadpool(engine.answer, req.question.strip(), req.user_id)
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Model bahasa atau indeks tidak tersedia: {exc}") from exc
        return {k: state.get(k) for k in AnswerResponse.model_fields if state.get(k) is not None}

    @app.post("/rag/reindex", dependencies=[Depends(require_service_token)])
    async def reindex(req: ReindexRequest, engine: Engine = Depends(get_engine)) -> Dict[str, Any]:
        def _run() -> Dict[str, Any]:
            t0 = time.perf_counter()
            deps = engine.deps
            with deps.lock:
                overrides = read_alias_overrides(settings.alias_file)
                if req.aliases is not None:
                    candidate = {k: v for k, v in {**overrides, **req.aliases}.items() if v}
                    # validasi lebih dulu agar berkas alias tidak rusak oleh ID SOP yang salah
                    tmp_file = settings.alias_file + ".candidate"
                    write_alias_overrides(tmp_file, candidate)
                    try:
                        load_workflow_graph(tmp_file)
                    finally:
                        os.remove(tmp_file)
                    write_alias_overrides(settings.alias_file, candidate)
                    overrides = candidate
                graph = load_workflow_graph(settings.alias_file)
                chunks = deps.retriever.rebuild()
                deps.sop_graph = graph
            return {
                "status": "ok",
                "sops": len(graph.sop_metadata),
                "nodes": graph.graph.number_of_nodes(),
                "edges": graph.graph.number_of_edges(),
                "chunks": chunks,
                "alias_overrides": overrides,
                "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        try:
            return await run_in_threadpool(_run)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/rag/health")
    async def health(engine: Engine = Depends(get_engine)) -> Dict[str, Any]:
        deps = engine.deps
        ollama_ok = await run_in_threadpool(deps.llm.available)
        return {
            "status": "ok" if ollama_ok else "degraded",
            "model": deps.llm.model,
            "ollama": ollama_ok,
            "sops": len(deps.sop_graph.sop_metadata),
            "graph_nodes": deps.sop_graph.graph.number_of_nodes(),
            "graph_edges": deps.sop_graph.graph.number_of_edges(),
            "index_chunks": deps.retriever.count(),
            "top_k": deps.settings.top_k,
            "sim_threshold": deps.settings.sim_threshold,
        }

    return app


app = create_app()
