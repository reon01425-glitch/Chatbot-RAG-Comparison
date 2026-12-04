# Integrasi chatbot SOP ke E-Office

Metode terbaik hasil benchmark (Process-Aware Workflow GraphRAG) disajikan sebagai layanan
FastAPI + LangGraph dan dihubungkan ke backend E-Office (Bun + Elysia + Prisma).

```
Widget Next.js ──cookie──> Backend E-Office :20022 ──X-Service-Token──> Layanan RAG :8001 ──> Ollama :11434
                           POST /chat, GET /chat/history                POST /rag/answer        gemma4:e2b
                           GET /internal/letters/status <────────────── simpul fetch_status
```

## Isi

| Lokasi | Isi |
|---|---|
| `service/` | Layanan RAG: graf LangGraph (`workflow.py`), FastAPI (`app.py`), retriever Chroma, klien Ollama dan E-Office |
| `tests/test_service_*.py` | 115 uji dengan LLM/retriever/E-Office tiruan (kesetaraan prompt, pemilihan SOP, perutean, penolakan, status, API, reindex) |
| `integration/blackbox/run_blackbox.py` | 16 skenario black-box (Lampiran 2) terhadap sistem terintegrasi |
| `integration/webapp/ChatWidget.tsx` | Widget percakapan untuk `e-office-webapp-v2` |
| `integration/run_mac.sh` | Menjalankan semuanya di Mac lalu menjalankan uji black-box |
| `integration/e-office-api-chatbot.patch` | Perubahan backend (cabang `feat/chatbot-sop`) |

## Menjalankan di Mac

1. Terapkan perubahan backend pada repositori `e-office-api-v2`:
   ```bash
   cd ~/path/ke/e-office-api-v2
   git checkout -b feat/chatbot-sop
   git am ~/path/ke/Chatbot-RAG-Comparison/integration/e-office-api-chatbot.patch
   ```
2. Pastikan Ollama berjalan dan `gemma4:e2b` sudah ditarik, serta PostgreSQL E-Office menyala
   (`docker compose -f docker-compose.dev.yml up -d` atau Postgres lokal) dan backend lama tidak sedang berjalan di port 20022.
3. Dari akar `Chatbot-RAG-Comparison`:
   ```bash
   EOFFICE_API_DIR=~/path/ke/e-office-api-v2 PYTHON=~/path/ke/venv/bin/python bash integration/run_mac.sh
   ```
   Skrip menyalakan layanan RAG dan backend, menjalankan 16 skenario, lalu mematikannya lagi.
   Hasil tersimpan di `results/blackbox/<waktu>/` (`results.json`, `results.csv`, `lampiran_rows.tex`,
   `latency.json`, `transcripts.md`) beserta log di `results/blackbox/logs-<waktu>/`.

## Menjalankan manual

```bash
# layanan RAG (indeks chroma_service dibangun otomatis saat pertama kali)
CHATBOT_SERVICE_TOKEN=rahasia EOFFICE_API_URL=http://127.0.0.1:20022 \
  uvicorn service.app:app --host 127.0.0.1 --port 8001

# backend E-Office
cd e-office-api-v2 && bunx prisma migrate deploy && bunx prisma generate
CHATBOT_SERVICE_TOKEN=rahasia RAG_SERVICE_URL=http://127.0.0.1:8001 bun dev
```

## Widget

Salin `integration/webapp/ChatWidget.tsx` ke `e-office-webapp-v2/src/components/chatbot/ChatWidget.tsx`,
lalu render `<ChatWidget />` pada layout halaman setelah masuk. Widget memakai
`NEXT_PUBLIC_API_URL` (bawaan `http://localhost:20022`) dan cookie Better Auth.

## Endpoint

| Metode | Endpoint | Keterangan |
|---|---|---|
| POST | `/chat` | Pertanyaan pengguna masuk; disimpan ke `chat_messages` beserta `sop_id`, `route`, `latency_ms`, `prompt_tokens` |
| GET | `/chat/history` | Riwayat sesi terbaru (atau `?sessionId=`), hanya milik pengguna |
| GET | `/chat/sessions` | Daftar sesi pengguna |
| POST | `/chat/reindex` | Khusus `superadmin`; meneruskan ke `/rag/reindex`, opsional `{"aliases": {"SOP_ID": ["alias"]}}` |
| GET | `/internal/letters/status?userId=` | Internal (header `X-Service-Token`); status + linimasa surat milik pengguna |
| POST | `/rag/answer` | Layanan RAG; menjalankan graf LangGraph |
| POST | `/rag/reindex` | Layanan RAG; memuat ulang graf + alias tambahan dan membangun ulang indeks |
| GET | `/rag/health` | Layanan RAG; status Ollama, ukuran graf, jumlah potongan indeks |

## Kesetaraan dengan benchmark

Cabang prosedur graf LangGraph mereplikasi `engine.execute_workflow_graph_rag`: pemilihan SOP yang sama
(diuji pada 40 pertanyaan benchmark), blok alur kerja yang sama, perluasan kueri dengan judul dan tiga aksi
pertama, temu kembali k=3 dengan skor ulang kosinus, ambang penolakan 0,3, `PROMPT_TEMPLATE` yang sama
persis (diuji terhadap `src/engine.py`), serta opsi generasi yang sama dengan `run_config.json` benchmark
(temperatur 0, seed 42, num_predict 2048, num_ctx 8192, batas waktu 300 s; diuji). Seperti harness benchmark,
tidak ada jawaban ekstraktif cadangan: bila Ollama gagal, layanan mengembalikan 503.
