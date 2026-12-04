"""Klien ke endpoint internal E-Office untuk status surat milik pengguna.

Identitas pengguna (user_id) selalu berasal dari sesi E-Office yang diteruskan backend,
bukan dari teks pertanyaan, sehingga pengguna hanya dapat melihat suratnya sendiri.
"""
from __future__ import annotations

from typing import Any, Dict, List, Protocol

import httpx


class StatusClient(Protocol):
    def get_letters(self, user_id: str) -> List[Dict[str, Any]]: ...


class EOfficeStatusClient:
    def __init__(self, base_url: str, service_token: str, timeout_s: float = 10.0):
        self.base_url = base_url.rstrip("/")
        self.service_token = service_token
        self.timeout_s = timeout_s

    def get_letters(self, user_id: str) -> List[Dict[str, Any]]:
        r = httpx.get(
            f"{self.base_url}/internal/letters/status",
            params={"userId": user_id},
            headers={"X-Service-Token": self.service_token},
            timeout=self.timeout_s,
        )
        r.raise_for_status()
        return list(r.json().get("data", []))
