"""Klien LLM lokal melalui REST API Ollama (/api/chat, non-streaming).

Permintaannya setara dengan ChatOllama(model, temperature=0, seed=42, num_predict=2048,
num_ctx=8192).invoke(prompt) pada harness benchmark (evaluate_benchmark._make_llm): satu pesan
"user" berisi prompt lengkap. Klien langsung dipakai agar jumlah token prompt/keluaran
(prompt_eval_count, eval_count) ikut tercatat.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

import httpx


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    duration_ms: float = 0.0


class LLM(Protocol):
    model: str

    def generate(self, prompt: str) -> LLMResult: ...
    def available(self) -> bool: ...


class OllamaLLM:
    def __init__(self, host: str, model: str, timeout_s: float = 300.0, options: dict | None = None):
        self.host = host.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self.options = options if options is not None else {
            "temperature": 0.0, "seed": 42, "num_predict": 2048, "num_ctx": 8192}

    def available(self) -> bool:
        try:
            r = httpx.get(f"{self.host}/api/tags", timeout=2.0)
            r.raise_for_status()
            names = {m.get("name") for m in r.json().get("models", [])}
            return self.model in names or f"{self.model}:latest" in names
        except Exception:
            return False

    def generate(self, prompt: str) -> LLMResult:
        start = time.perf_counter()
        r = httpx.post(
            f"{self.host}/api/chat",
            json={"model": self.model, "messages": [{"role": "user", "content": prompt}], "stream": False,
                  "options": self.options},
            timeout=self.timeout_s,
        )
        r.raise_for_status()
        data = r.json()
        text = (data.get("message") or {}).get("content", "").strip()
        return LLMResult(
            text=text,
            prompt_tokens=int(data.get("prompt_eval_count") or 0),
            completion_tokens=int(data.get("eval_count") or 0),
            duration_ms=(time.perf_counter() - start) * 1000.0,
        )
