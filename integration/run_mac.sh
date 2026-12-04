#!/usr/bin/env bash
# Menjalankan chatbot SOP terintegrasi di Mac lalu menjalankan 16 skenario black-box.
#
# Pemakaian (dari akar repositori Chatbot-RAG-Comparison):
#   EOFFICE_API_DIR=~/path/ke/e-office-api-v2 bash integration/run_mac.sh
#
# Variabel opsional:
#   PYTHON=~/venv/bin/python   interpreter yang sudah berisi dependensi benchmark (langchain, chroma, dll.)
#   OLLAMA_MODEL=gemma4:e2b    API_PORT=20022    RAG_PORT=8001
#   SKIP_SEED=1                lewati seed akun demo (seed bersifat upsert, tidak menghapus data)
#   KEEP_RUNNING=1             biarkan layanan menyala setelah uji (untuk tangkapan layar widget)
#
# Yang dilakukan skrip:
#   1. memeriksa Ollama + model, bun, dan interpreter Python;
#   2. memasang fastapi/langgraph (service/requirements.txt);
#   3. menerapkan migrasi tabel percakapan + prisma generate + seed akun demo pada backend;
#   4. menyalakan layanan RAG (port 8001) dan backend E-Office (port 20022) di latar belakang;
#   5. menjalankan integration/blackbox/run_blackbox.py dan menyimpan hasil ke results/blackbox/<waktu>/;
#   6. mematikan kedua layanan yang dinyalakan skrip ini.
set -euo pipefail

RAG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EOFFICE_API_DIR="${EOFFICE_API_DIR:?Isi EOFFICE_API_DIR dengan folder e-office-api-v2}"
EOFFICE_API_DIR="$(cd "$EOFFICE_API_DIR" && pwd)"
PYTHON="${PYTHON:-python3}"
OLLAMA_MODEL="${OLLAMA_MODEL:-gemma4:e2b}"
API_PORT="${API_PORT:-20022}"
RAG_PORT="${RAG_PORT:-8001}"
TOKEN="${CHATBOT_SERVICE_TOKEN:-chatbot-$(date +%s)-$RANDOM}"
STAMP="$(date +%Y%m%d-%H%M%S)"
LOG_DIR="$RAG_DIR/results/blackbox/logs-$STAMP"
mkdir -p "$LOG_DIR"

say() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
die() { printf '\n\033[1;31mGAGAL: %s\033[0m\n' "$*" >&2; exit 1; }

PIDS=()
cleanup() {
  for pid in "${PIDS[@]:-}"; do [ -n "$pid" ] && kill "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT

wait_http() {  # url, label, timeout_s
  local url="$1" label="$2" limit="${3:-180}" t=0
  until curl -fsS -o /dev/null "$url"; do
    sleep 2; t=$((t + 2))
    if [ "$t" -ge "$limit" ]; then die "$label tidak menyala dalam ${limit} s (lihat $LOG_DIR)"; fi
  done
}

say "1/6 Memeriksa prasyarat"
curl -fsS http://127.0.0.1:11434/api/tags >/dev/null || die "Ollama belum berjalan (jalankan aplikasi Ollama)"
curl -fsS http://127.0.0.1:11434/api/tags | grep -q "\"$OLLAMA_MODEL\"" || die "Model $OLLAMA_MODEL belum ada: ollama pull $OLLAMA_MODEL"
command -v bun >/dev/null || die "bun tidak ditemukan"
"$PYTHON" -c "import langchain_chroma, langchain_huggingface, langchain_community" 2>/dev/null \
  || die "Interpreter $PYTHON belum berisi dependensi benchmark; set PYTHON=... ke venv yang dipakai saat benchmark"
[ -f "$RAG_DIR/indo_finetuned_embedding_v3/model.safetensors" ] \
  || die "Bobot embedding v3 (indo_finetuned_embedding_v3/model.safetensors) tidak ada"
[ -f "$EOFFICE_API_DIR/src/routes/chat.ts" ] \
  || die "Kode chatbot belum ada di backend; terapkan dulu patch e-office (lihat integration/README.md)"
lsof -iTCP:"$API_PORT" -sTCP:LISTEN >/dev/null 2>&1 && die "Port $API_PORT sedang dipakai; matikan backend yang sedang berjalan"
lsof -iTCP:"$RAG_PORT" -sTCP:LISTEN >/dev/null 2>&1 && die "Port $RAG_PORT sedang dipakai"
{ sysctl -n machdep.cpu.brand_string; sysctl -n hw.memsize; sw_vers; ollama --version 2>/dev/null || true; } > "$LOG_DIR/host.txt" 2>&1 || true

say "2/6 Memasang dependensi layanan RAG"
"$PYTHON" -m pip install -q -r "$RAG_DIR/service/requirements.txt"

say "3/6 Menyiapkan basis data E-Office (migrasi tabel percakapan, generate, seed)"
cd "$EOFFICE_API_DIR"
bun install >"$LOG_DIR/bun-install.log" 2>&1
if ! bunx prisma migrate deploy >"$LOG_DIR/prisma-migrate.log" 2>&1; then
  echo "migrate deploy gagal (riwayat migrasi berbeda); menerapkan SQL tabel percakapan langsung" | tee -a "$LOG_DIR/prisma-migrate.log"
  bunx prisma db execute --schema prisma/schema.prisma \
    --file prisma/migrations/20261204000000_chatbot_sop/migration.sql >>"$LOG_DIR/prisma-migrate.log" 2>&1 \
    || grep -q "already exists" "$LOG_DIR/prisma-migrate.log" \
    || die "Migrasi tabel percakapan gagal (lihat $LOG_DIR/prisma-migrate.log)"
fi
bunx prisma generate >"$LOG_DIR/prisma-generate.log" 2>&1 || die "prisma generate gagal"
[ "${SKIP_SEED:-0}" = "1" ] || bun run src/db/seed.ts >"$LOG_DIR/seed.log" 2>&1 || die "seed gagal (lihat $LOG_DIR/seed.log)"

say "4/6 Menyalakan layanan RAG (:$RAG_PORT) dan backend E-Office (:$API_PORT)"
cd "$RAG_DIR"
CHATBOT_SERVICE_TOKEN="$TOKEN" EOFFICE_API_URL="http://127.0.0.1:$API_PORT" OLLAMA_MODEL="$OLLAMA_MODEL" \
  "$PYTHON" -m uvicorn service.app:app --host 127.0.0.1 --port "$RAG_PORT" >"$LOG_DIR/rag.log" 2>&1 &
PIDS+=($!)
cd "$EOFFICE_API_DIR"
PORT="$API_PORT" CHATBOT_SERVICE_TOKEN="$TOKEN" RAG_SERVICE_URL="http://127.0.0.1:$RAG_PORT" \
  bun run src/index.ts >"$LOG_DIR/backend.log" 2>&1 &
PIDS+=($!)
wait_http "http://127.0.0.1:$RAG_PORT/rag/health" "Layanan RAG" 600
wait_http "http://127.0.0.1:$API_PORT/swagger" "Backend E-Office" 180
curl -fsS "http://127.0.0.1:$RAG_PORT/rag/health" | tee "$LOG_DIR/rag-health.json"; echo

say "5/6 Pemanasan model (1 pertanyaan, tidak dihitung)"
curl -fsS -X POST "http://127.0.0.1:$RAG_PORT/rag/answer" -H "Content-Type: application/json" \
  -H "X-Service-Token: $TOKEN" -d '{"question":"bagaimana cara cuti kuliah?"}' -o "$LOG_DIR/warmup.json" \
  || die "Pemanasan gagal (lihat $LOG_DIR/rag.log)"

say "6/6 Menjalankan 16 skenario black-box"
cd "$RAG_DIR"
set +e
"$PYTHON" integration/blackbox/run_blackbox.py --api "http://127.0.0.1:$API_PORT" --rag "http://127.0.0.1:$RAG_PORT" \
  2>&1 | tee "$LOG_DIR/blackbox.log"
STATUS=${PIPESTATUS[0]}
set -e
say "Selesai (kode keluar $STATUS). Hasil: results/blackbox/ (folder waktu terbaru) dan log: $LOG_DIR"
if [ "${KEEP_RUNNING:-0}" = "1" ]; then
  say "Layanan RAG (:$RAG_PORT) dan backend (:$API_PORT) tetap menyala. Tekan Ctrl+C untuk mematikan."
  wait
fi
exit 0
