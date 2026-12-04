"""Konfigurasi layanan dari variabel lingkungan (nilai bawaan = konfigurasi benchmark)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value not in (None, "") else default


@dataclass
class Settings:
    # Model dan indeks (sama dengan run benchmark: embedding v3, k=3, tau=0.3, gemma4:e2b)
    embedding_model: str = field(default_factory=lambda: _env("EMBEDDING_MODEL_PATH", str(ROOT / "indo_finetuned_embedding_v3")))
    chroma_path: str = field(default_factory=lambda: _env("SERVICE_CHROMA_PATH", str(ROOT / "chroma_service")))
    data_path: str = field(default_factory=lambda: _env("DATA_PATH", str(ROOT / "data")))
    alias_file: str = field(default_factory=lambda: _env("SOP_ALIAS_FILE", str(ROOT / "service" / "sop_aliases.json")))
    top_k: int = field(default_factory=lambda: int(_env("RAG_TOP_K", "3")))
    sim_threshold: float = field(default_factory=lambda: float(_env("RAG_SIM_THRESHOLD", "0.3")))
    expansion_steps: int = 3

    # LLM lokal
    ollama_host: str = field(default_factory=lambda: _env("OLLAMA_HOST", "http://127.0.0.1:11434"))
    ollama_model: str = field(default_factory=lambda: _env("OLLAMA_MODEL", "gemma4:e2b"))
    llm_timeout_s: float = field(default_factory=lambda: float(_env("LLM_TIMEOUT_S", "300")))
    # opsi generasi = run_config.json benchmark (results/full_v3_20261008)
    llm_temperature: float = 0.0
    llm_seed: int = field(default_factory=lambda: int(_env("LLM_SEED", "42")))
    llm_num_predict: int = 2048
    llm_num_ctx: int = 8192

    # Integrasi E-Office
    eoffice_url: str = field(default_factory=lambda: _env("EOFFICE_API_URL", "http://127.0.0.1:20022"))
    service_token: str = field(default_factory=lambda: _env("CHATBOT_SERVICE_TOKEN", "dev-chatbot-token"))
    status_timeout_s: float = field(default_factory=lambda: float(_env("STATUS_TIMEOUT_S", "10")))
