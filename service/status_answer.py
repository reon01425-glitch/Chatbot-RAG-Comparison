"""Penyusunan jawaban status surat secara deterministik (tanpa LLM).

Masukan berasal dari endpoint internal E-Office GET /internal/letters/status yang
membungkus LetterInstanceService.getTimeline untuk surat milik pengguna.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any

LETTER_STATUS_LABEL = {
    "PENDING": "menunggu verifikasi",
    "IN_PROGRESS": "sedang diproses",
    "COMPLETED": "selesai",
    "REJECTED": "ditolak",
    "REVISION": "perlu revisi",
}

STEP_LABEL = {
    1: ("verifikasi dokumen", "Supervisor Akademik"),
    2: ("penandatanganan", "Manajer TU"),
    3: ("penomoran dan pengarsipan", "UPA"),
}
TOTAL_STEPS = 3

_BULAN = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus",
          "September", "Oktober", "November", "Desember"]

NO_LETTER_MESSAGE = (
    "Anda belum memiliki surat yang diajukan melalui E-Office, sehingga belum ada status yang dapat ditampilkan."
)
STATUS_ERROR_MESSAGE = (
    "Maaf, status surat tidak dapat diambil dari E-Office saat ini. Silakan coba lagi beberapa saat lagi "
    "atau buka menu Surat pada E-Office."
)


def _tanggal(value: Any) -> str:
    if not value:
        return "-"
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return str(value)
    return f"{dt.day} {_BULAN[dt.month - 1]} {dt.year}"


def _letter_name(letter: dict[str, Any]) -> str:
    code = letter.get("letterType") or "Surat"
    desc = letter.get("letterTypeDescription")
    return f"{desc} ({code})" if desc else str(code)


def describe_letter(letter: dict[str, Any]) -> str:
    status = str(letter.get("status", ""))
    label = LETTER_STATUS_LABEL.get(status, status.lower() or "tidak diketahui")
    step = int(letter.get("currentStep") or 0)
    lines = [f"{_letter_name(letter)}, diajukan {_tanggal(letter.get('createdAt'))}",
             f"   Status: {label} ({status})"]
    if status in ("PENDING", "IN_PROGRESS") and step in STEP_LABEL:
        tahap, aktor = STEP_LABEL[step]
        lines.append(f"   Tahap berjalan: tahap {step} dari {TOTAL_STEPS}, {tahap} oleh {aktor}")
    elif status == "REVISION":
        lines.append("   Surat dikembalikan untuk diperbaiki. Silakan perbarui data surat pada E-Office.")
    elif status == "COMPLETED":
        nomor = letter.get("letterNumber")
        lines.append("   Surat telah terbit" + (f" dengan nomor {nomor}" if nomor else "") + " dan dapat diunduh.")
    done = [t for t in letter.get("timeline", []) if t.get("isCompleted") or t.get("isRejected") or t.get("isRevision")]
    if done:
        riwayat = "; ".join(
            f"{t.get('statusLabel', t.get('status'))} oleh {t.get('role')} ({_tanggal(t.get('date'))})" for t in done
        )
        lines.append(f"   Riwayat: {riwayat}")
    return "\n".join(lines)


def format_status_answer(letters: list[dict[str, Any]] | None, error: str | None = None) -> str:
    if error:
        return STATUS_ERROR_MESSAGE
    if not letters:
        return NO_LETTER_MESSAGE
    header = "Berikut status surat Anda di E-Office:"
    body = "\n".join(f"{i}. {describe_letter(letter)}" for i, letter in enumerate(letters, start=1))
    return f"{header}\n{body}"
