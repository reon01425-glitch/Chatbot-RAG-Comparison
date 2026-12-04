"""Perutean pertanyaan: status surat E-Office atau prosedur SOP.

Aturan berbasis kata kunci (retriever router). Pertanyaan diarahkan ke status surat jika
(1) menyebut ID/nomor surat E-Office, (2) memuat frasa "status surat/pengajuan", atau
(3) merujuk surat milik penanya ("surat saya", "pengajuanku") disertai penanda status
seperti "sampai mana" atau "diproses". Perutean dijalankan sebelum pemilih SOP karena
kata "surat" juga merupakan alias SOP (mis. "surat beasiswa").
"""
from __future__ import annotations

import re

_STATUS_MARKERS = (
    "status", "sampai mana", "sudah sampai", "sampai dimana", "sampai di mana", "posisi", "progres",
    "progress", "lacak", "tracking", "diproses", "kapan selesai", "sudah jadi", "sudah terbit",
    "ditandatangani", "disetujui", "ditolak", "revisi", "nomor", "cek",
)
_LETTER_REFS = ("surat", "pengajuan", "permohonan", "berkas")
_STATUS_PHRASE = re.compile(r"\bstatus\s+(?:surat|pengajuan|permohonan|berkas)\b")
# rujukan ke surat milik penanya: "surat saya", "surat cuti saya", "pengajuanku", "berkas gue"
_OWN_LETTER = re.compile(
    r"\b(?:surat|pengajuan|permohonan|berkas)(?:ku\b|(?:\s+\w+){0,2}\s+(?:saya|aku|gue|gua|gw)\b)"
)
_LETTER_ID = re.compile(r"\b(?:ak\d{3}[-/]\S+|c[a-z0-9]{20,})\b", re.IGNORECASE)


def classify(question: str) -> str:
    """Mengembalikan "status" atau "procedure".

    Pertanyaan prosedur umum yang menyebut surat (mis. "siapa yang memberi nomor surat
    rekomendasi beasiswa?") tetap "procedure" karena tidak merujuk surat milik penanya.
    """
    q = " ".join(question.lower().split())
    if _LETTER_ID.search(q) and any(ref in q for ref in _LETTER_REFS):
        return "status"
    if _STATUS_PHRASE.search(q):
        return "status"
    if _OWN_LETTER.search(q) and any(m in q for m in _STATUS_MARKERS):
        return "status"
    return "procedure"
