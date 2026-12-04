"""Teks prompt dan pesan tetap.

PROMPT_TEMPLATE dan REFUSAL_MESSAGE disalin apa adanya dari src/engine.py
(execute_workflow_graph_rag) agar chatbot yang dipasang identik dengan metode yang
di-benchmark. tests/test_prompt_parity.py memastikan keduanya tidak menyimpang.
"""

PROMPT_TEMPLATE = """
Anda adalah asisten layanan mahasiswa Fakultas Sains dan Matematika Universitas Diponegoro 
yang membantu menjawab pertanyaan berdasarkan dokumen resmi SOP kampus.
Jawablah dengan bahasa Indonesia yang jelas, runut, akurat, dan sopan.
Gunakan hanya fakta yang ada di dalam konteks di bawah ini. Jika informasi tidak tersedia di konteks, 
katakan secara jujur bahwa informasi tersebut tidak ditemukan dalam SOP resmi.

Konteks:
{context}

---

Pertanyaan: {question}

Jawaban sebagai asisten layanan mahasiswa:
"""

REFUSAL_MESSAGE = (
    "Maaf, prosedur atau informasi terkait pertanyaan Anda tidak ditemukan dalam dokumen SOP resmi FSM UNDIP."
)

SUPPORT_HEADER = "Konteks Dokumen Pendukung:"
CHUNK_SEPARATOR = "\n\n---\n\n"


def build_full_context(workflow_block: str, chunk_texts: list[str]) -> str:
    """Susunan konteks sama dengan engine.execute_workflow_graph_rag."""
    doc_context_text = CHUNK_SEPARATOR.join(chunk_texts)
    return f"{workflow_block}\n\n{SUPPORT_HEADER}\n{doc_context_text}"
