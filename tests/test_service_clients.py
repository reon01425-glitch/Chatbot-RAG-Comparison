"""Klien Ollama dan E-Office diuji dengan respons HTTP tiruan."""
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from service.llm import OllamaLLM  # noqa: E402
from service.status_client import EOfficeStatusClient  # noqa: E402


def test_ollama_request_and_token_counts(monkeypatch):
    seen = {}

    def fake_post(url, json, timeout):
        seen.update(url=url, json=json)
        return httpx.Response(200, json={"message": {"content": "  jawaban  "}, "prompt_eval_count": 812,
                                         "eval_count": 140}, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", fake_post)
    res = OllamaLLM("http://127.0.0.1:11434/", "gemma4:e2b").generate("PROMPT")
    assert seen["url"] == "http://127.0.0.1:11434/api/chat"
    assert seen["json"] == {"model": "gemma4:e2b", "messages": [{"role": "user", "content": "PROMPT"}], "stream": False,
                            "options": {"temperature": 0.0, "seed": 42, "num_predict": 2048, "num_ctx": 8192}}
    assert (res.text, res.prompt_tokens, res.completion_tokens) == ("jawaban", 812, 140)


def test_ollama_available_checks_model(monkeypatch):
    def fake_get(url, timeout):
        return httpx.Response(200, json={"models": [{"name": "gemma4:e2b"}, {"name": "llama3.1:8b"}]},
                              request=httpx.Request("GET", url))
    monkeypatch.setattr(httpx, "get", fake_get)
    assert OllamaLLM("http://x", "gemma4:e2b").available()
    assert not OllamaLLM("http://x", "qwen3:4b").available()


def test_status_client_sends_service_token(monkeypatch):
    seen = {}

    def fake_get(url, params, headers, timeout):
        seen.update(url=url, params=params, headers=headers)
        return httpx.Response(200, json={"success": True, "data": [{"id": "L1"}]}, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", fake_get)
    letters = EOfficeStatusClient("http://127.0.0.1:20022", "rahasia").get_letters("user-1")
    assert seen == {"url": "http://127.0.0.1:20022/internal/letters/status", "params": {"userId": "user-1"},
                    "headers": {"X-Service-Token": "rahasia"}}
    assert letters == [{"id": "L1"}]


def test_generation_options_match_benchmark_run_config():
    import json
    from service.config import Settings
    cfg = json.loads((ROOT / "results" / "full_v3_20261008" / "run_config.json").read_text(encoding="utf-8"))
    s = Settings()
    assert (s.ollama_model, s.llm_temperature, s.llm_seed, s.llm_num_predict, s.llm_num_ctx, s.top_k, s.sim_threshold,
            s.llm_timeout_s) == (cfg["generator_model"], cfg["temperature"], cfg["seed"], cfg["max_tokens"],
                                 cfg["num_ctx"], cfg["retrieval_k"], cfg["retrieval_threshold"], cfg["llm_timeout_s"])
    assert Path(s.embedding_model).name == Path(cfg["embedding_model"]).name
