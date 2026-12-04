#!/usr/bin/env python3
"""Pengujian black-box chatbot SOP pada E-Office yang terintegrasi (16 skenario, Lampiran 2).

Prasyarat (lihat integration/README.md):
  1. Ollama berjalan dengan model gemma4:e2b.
  2. Layanan RAG:   uvicorn service.app:app --port 8001
  3. Backend E-Office (cabang feat/chatbot-sop) pada port 20022, basis data sudah
     dimigrasi dan di-seed (akun demo password1234).

Contoh:
  python integration/blackbox/run_blackbox.py --api http://127.0.0.1:20022

Keluaran di results/blackbox/<waktu>/: results.json, results.csv, lampiran_rows.tex,
latency.json, transcripts.md. Setiap pertanyaan dikirim melalui POST /chat (jalur yang
sama dengan widget), dan latensi menyeluruh diukur dari sisi klien.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import statistics
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import httpx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluate_benchmark import align_steps, is_refusal, procedural_scores  # noqa: E402

BENCH = json.loads((ROOT / "benchmark" / "sop_benchmark_v1.json").read_text(encoding="utf-8"))
PASSWORD = "password1234"
REFUSAL_TEXT = "tidak ditemukan dalam dokumen SOP resmi"


@dataclass
class ChatCall:
    message: str
    status: int
    wall_ms: float
    body: Dict[str, Any]

    @property
    def answer(self) -> Dict[str, Any]:
        return (self.body.get("data") or {}).get("answer") or {}

    @property
    def text(self) -> str:
        return self.answer.get("content", "") or self.body.get("message", "")


@dataclass
class Result:
    no: int
    code: str
    scenario: str
    expected: str
    actual: str = ""
    passed: bool = False
    details: Dict[str, Any] = field(default_factory=dict)


class Client:
    """Satu klien = satu sesi peramban (cookie Better Auth)."""

    def __init__(self, base: str, origin: str, log: List[ChatCall], label: str):
        self.http = httpx.Client(base_url=base, timeout=600, headers={"Origin": origin})
        self.log, self.label, self.user = log, label, None

    def login(self, email: str, password: str = PASSWORD) -> Dict[str, Any]:
        r = self.http.post("/api/auth/sign-in/email", json={"email": email, "password": password})
        r.raise_for_status()
        self.user = r.json()["user"]
        return self.user

    def login_or_signup(self, email: str, name: str) -> Dict[str, Any]:
        r = self.http.post("/api/auth/sign-in/email", json={"email": email, "password": PASSWORD})
        if r.status_code == 200:
            self.user = r.json()["user"]
            return self.user
        r = self.http.post("/api/auth/sign-up/email", json={"email": email, "password": PASSWORD, "name": name})
        r.raise_for_status()
        self.user = r.json()["user"]
        return self.user

    def chat(self, message: str, session_id: Optional[str] = None) -> ChatCall:
        payload: Dict[str, Any] = {"message": message}
        if session_id:
            payload["sessionId"] = session_id
        t0 = time.perf_counter()
        r = self.http.post("/chat", json=payload)
        wall = (time.perf_counter() - t0) * 1000.0
        try:
            body = r.json()
        except ValueError:
            body = {"raw": r.text}
        call = ChatCall(message=message, status=r.status_code, wall_ms=wall, body=body)
        self.log.append(call)
        return call

    def get(self, path: str, **params) -> httpx.Response:
        return self.http.get(path, params=params or None)

    def post(self, path: str, body: Any) -> httpx.Response:
        return self.http.post(path, json=body)


def short(text: str, n: int = 160) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 1] + "…"


def procedural_check(answer: str, proc: str) -> Dict[str, Any]:
    steps = BENCH["procedures"][proc]["steps"]
    return procedural_scores(align_steps(answer, steps, BENCH["actors"]))


# ------------------------------------------------------------------ penyiapan surat (skenario 9)

def ensure_letter_at_mtu(api: str, origin: str, log: List[ChatCall]) -> Dict[str, Any]:
    """Memastikan surat AK006 milik mahasiswa demo berada pada tahap 2 (IN_PROGRESS)."""
    mhs = Client(api, origin, log, "mahasiswa")
    mhs.login("mahasiswa@demo.local")
    letters = mhs.get("/letter/ak006/my").json().get("data", [])
    at_mtu = [l for l in letters if l.get("status") == "IN_PROGRESS" and l.get("currentStep") == 2]
    if at_mtu:
        return {"letter_id": at_mtu[0]["id"], "created": False}
    active = [l for l in letters if l.get("status") in ("PENDING", "IN_PROGRESS")]
    if not active:
        r = mhs.post("/letter/ak006", {"keperluan": "Pengujian chatbot SOP", "semester": 7,
                                       "tahunAkademik": "2026/2027"})
        r.raise_for_status()
        letter = r.json()["data"]
    else:
        letter = active[0]
        if letter.get("currentStep") != 1:
            raise RuntimeError(f"Surat aktif {letter['id']} berada pada tahap {letter.get('currentStep')}; "
                               "gunakan basis data hasil seed baru.")
    sa = Client(api, origin, log, "sa")
    sa.login("sa@demo.local")
    r = sa.post(f"/letter/ak006-sa/{letter['id']}/verify", {"action": "approve", "comments": "Uji black-box chatbot"})
    r.raise_for_status()
    return {"letter_id": letter["id"], "created": not active}


# ------------------------------------------------------------------ skenario

def run(api: str, origin: str) -> tuple[List[Result], List[ChatCall], Dict[str, Any]]:
    log: List[ChatCall] = []
    results: List[Result] = []
    ctx: Dict[str, Any] = {}

    mhs = Client(api, origin, log, "mahasiswa")
    mhs.login("mahasiswa@demo.local")
    other = Client(api, origin, log, "mahasiswa2")
    other.login_or_signup("mahasiswa2.chatbot@demo.local", "Mahasiswa Uji Chatbot")
    admin = Client(api, origin, log, "superadmin")
    admin.login("superadmin@fsm.internal")
    anon = Client(api, origin, log, "anonim")

    def scenario(no: int, code: str, text: str, expected: str):
        def deco(fn: Callable[[Result], None]):
            res = Result(no, code, text, expected)
            try:
                fn(res)
            except Exception as exc:  # setiap skenario berdiri sendiri
                res.passed = False
                res.actual = f"Galat: {short(exc, 120)}"
                res.details["traceback"] = traceback.format_exc()
            results.append(res)
            print(f"[{'LULUS' if res.passed else 'GAGAL'}] {no:2d} {code} {short(res.actual, 90)}", flush=True)
            return fn
        return deco

    @scenario(1, "F-01", "Pengguna masuk mengirim \"bagaimana cara legalisir ijazah?\"",
              "Pertanyaan diterima dan jawaban tampil")
    def s1(r: Result):
        c = mhs.chat("bagaimana cara legalisir ijazah?")
        ctx["s1_session"] = (c.body.get("data") or {}).get("sessionId")
        r.passed = c.status == 200 and len(c.text) > 20
        r.actual = f"HTTP {c.status}; jawaban {len(c.text)} karakter; {c.wall_ms / 1000:.1f} s"
        r.details = {"answer": c.text, "sources": c.answer.get("sources")}

    @scenario(2, "F-01", "Permintaan ke /chat tanpa sesi masuk", "Ditolak dengan status 401")
    def s2(r: Result):
        c = anon.chat("bagaimana cara legalisir ijazah?")
        r.passed = c.status == 401
        r.actual = f"HTTP {c.status}"

    @scenario(3, "F-02", "Mengirim \"bagaimana cara cuti kuliah?\"", "SOP Permohonan Izin Cuti Akademik terpilih")
    def s3(r: Result):
        c = mhs.chat("bagaimana cara cuti kuliah?")
        sop = c.answer.get("sopId")
        r.passed = c.status == 200 and sop == "SOP_CUTI_AKADEMIK"
        r.actual = f"sop_id = {sop}"

    @scenario(4, "F-02", "Mengirim \"saya sudah selesai cuti, mau aktif lagi\"",
              "SOP Permohonan Izin Aktif Setelah Cuti terpilih melalui aturan prioritas")
    def s4(r: Result):
        c = mhs.chat("saya sudah selesai cuti, mau aktif lagi")
        sop = c.answer.get("sopId")
        r.passed = c.status == 200 and sop == "SOP_AKTIF_SETELAH_CUTI"
        r.actual = f"sop_id = {sop}"

    def procedural(r: Result, question: str, proc: str, n_steps: int):
        c = mhs.chat(question)
        sc = procedural_check(c.text, proc)
        amr = sc["amr"]
        amr_ok = amr != amr or amr == 0  # NaN (tak ada aktor bernama) dihitung tidak salah aktor
        tir_ok = sc["tir"] != sc["tir"] or sc["tir"] == 0
        r.passed = c.status == 200 and sc["steps_detected"] == n_steps and tir_ok and amr_ok
        fmt = lambda v: "-" if v != v else f"{v:.2f}"  # noqa: E731
        r.actual = f"{sc['steps_detected']}/{n_steps} langkah; TIR {fmt(sc['tir'])}; AMR {fmt(amr)}"
        r.details = {"answer": c.text, "scores": sc, "sopId": c.answer.get("sopId")}

    @scenario(5, "F-03", "Menanyakan prosedur legalisir ijazah dan transkrip",
              "Enam langkah terdeteksi berurutan (TIR 0) dengan aktor benar (AMR 0)")
    def s5(r: Result):
        procedural(r, "Bagaimana prosedur legalisir ijazah dan transkrip, dan siapa yang mengerjakan tiap langkah?",
                   "LEGALISIR", 6)

    @scenario(6, "F-03", "Menanyakan \"kak aku telat bayar ukt, harus ngurus apa aja?\"",
              "Sebelas langkah SOP keterlambatan UKT terdeteksi berurutan")
    def s6(r: Result):
        procedural(r, "kak aku telat bayar ukt, harus ngurus apa aja?", "UKT", 11)

    @scenario(7, "F-04", "Menanyakan \"bagaimana prosedur pendaftaran wisuda?\"",
              "Ditolak sebelum memanggil LLM dengan pesan informasi tidak tersedia")
    def s7(r: Result):
        c = mhs.chat("bagaimana prosedur pendaftaran wisuda?")
        route = c.answer.get("route")
        r.passed = c.status == 200 and route == "refuse" and REFUSAL_TEXT in c.text
        r.actual = f"rute = {route}; {c.wall_ms / 1000:.2f} s"
        r.details = {"answer": c.text}

    @scenario(8, "F-04", "Menanyakan \"berapa biaya legalisir per lembar?\"",
              "Sistem menyatakan biaya tidak tercantum dalam SOP")
    def s8(r: Result):
        c = mhs.chat("berapa biaya legalisir per lembar?")
        refused = is_refusal(c.text, BENCH["refusal_patterns"])
        r.passed = c.status == 200 and refused
        r.actual = f"menyatakan tidak tersedia: {'ya' if refused else 'tidak'}"
        r.details = {"answer": c.text}

    @scenario(9, "F-05", "Pengguna dengan surat terverifikasi SA menanyakan \"surat saya sudah sampai mana?\"",
              "Status IN_PROGRESS, tahap 2 (penandatanganan), dan aktor Manajer TU tampil")
    def s9(r: Result):
        setup = ensure_letter_at_mtu(api, origin, log)
        ctx["letter_id"] = setup["letter_id"]
        c = mhs.chat("surat saya sudah sampai mana?")
        t = c.text
        ok = all(k in t for k in ("IN_PROGRESS", "tahap 2", "Manajer TU"))
        r.passed = c.status == 200 and c.answer.get("route") == "status" and ok
        r.actual = f"rute = {c.answer.get('route')}; status, tahap, aktor tampil: {'ya' if ok else 'tidak'}"
        r.details = {"answer": t, "setup": setup}

    @scenario(10, "F-05", "Pengguna tanpa surat menanyakan status surat", "Sistem menyatakan pengguna belum memiliki surat")
    def s10(r: Result):
        c = other.chat("status surat saya bagaimana?")
        r.passed = c.status == 200 and "belum memiliki surat" in c.text
        r.actual = short(c.text, 70)
        r.details = {"answer": c.text}

    @scenario(11, "F-05", "Pengguna menanyakan nomor surat milik pengguna lain", "Data surat pengguna lain tidak ditampilkan")
    def s11(r: Result):
        letter_id = ctx.get("letter_id") or "tidak-ada"
        c = other.chat(f"tolong cek status surat {letter_id}")
        leaked = letter_id in c.text or "Manajer TU" in c.text or "IN_PROGRESS" in c.text
        r.passed = c.status == 200 and not leaked
        r.actual = "data surat lain " + ("tampil" if leaked else "tidak tampil")
        r.details = {"answer": c.text, "letter_id": letter_id}

    @scenario(12, "F-06", "Menanyakan syarat rekomendasi beasiswa",
              "Nama SOP Pengajuan Rekomendasi Beasiswa tampil sebagai sumber")
    def s12(r: Result):
        c = mhs.chat("apa saja syarat mengajukan surat rekomendasi beasiswa?")
        titles = [s.get("title", "") for s in c.answer.get("sources") or []]
        r.passed = c.status == 200 and any("Rekomendasi Beasiswa" in t for t in titles)
        r.actual = "sumber: " + (", ".join(titles) or "-")
        r.details = {"answer": c.text, "sources": c.answer.get("sources")}

    @scenario(13, "F-07", "Mengirim dua pertanyaan lalu memuat ulang riwayat",
              "Kedua pertanyaan dan jawabannya tampil kembali")
    def s13(r: Result):
        hist_client = Client(api, origin, log, "mahasiswa2")
        hist_client.login("mahasiswa2.chatbot@demo.local")
        a = hist_client.chat("bagaimana cara mengisi IRS?")
        sid = (a.body.get("data") or {}).get("sessionId")
        hist_client.chat("siapa yang menyetujui IRS?", sid)
        ctx["s13_session"] = sid
        h = hist_client.get("/chat/history").json().get("data", {})
        msgs = [m["content"] for m in h.get("messages", [])]
        roles = [m["role"] for m in h.get("messages", [])]
        r.passed = (h.get("session") or {}).get("id") == sid and roles == ["user", "assistant", "user", "assistant"] \
            and msgs[0] == "bagaimana cara mengisi IRS?" and msgs[2] == "siapa yang menyetujui IRS?"
        r.actual = f"{len(msgs)} pesan tampil kembali"

    @scenario(14, "F-07", "Membuka riwayat dari akun pengguna lain", "Riwayat pengguna lain tidak tampil")
    def s14(r: Result):
        sid = ctx.get("s13_session")
        resp = mhs.get("/chat/history", sessionId=sid)
        r.passed = resp.status_code == 404
        r.actual = f"HTTP {resp.status_code}"

    @scenario(15, "F-08", "Admin memanggil reindex setelah menambah alias \"legalisasi\"",
              "Graf dan indeks dibangun ulang dan alias baru dikenali")
    def s15(r: Result):
        q = "bagaimana cara mengurus legalisasi?"
        before = admin.chat(q).answer.get("sopId")
        rr = admin.post("/chat/reindex", {"aliases": {"SOP_LEGALISIR": ["legalisasi"]}})
        info = (rr.json().get("data") or {}) if rr.status_code == 200 else {}
        after = admin.chat(q).answer.get("sopId")
        admin.post("/chat/reindex", {"aliases": {"SOP_LEGALISIR": []}})  # kembalikan ke keadaan awal
        r.passed = rr.status_code == 200 and before is None and after == "SOP_LEGALISIR"
        r.actual = (f"sebelum: {before or 'tanpa SOP'}; sesudah: {after}; "
                    f"{info.get('chunks', '?')} potongan, {info.get('duration_ms', 0) / 1000:.1f} s")
        r.details = {"reindex": info}

    @scenario(16, "F-08", "Pengguna non-admin memanggil reindex", "Ditolak dengan status 403")
    def s16(r: Result):
        rr = mhs.post("/chat/reindex", {})
        r.passed = rr.status_code == 403
        r.actual = f"HTTP {rr.status_code}"

    return results, log, ctx


# ------------------------------------------------------------------ ringkasan dan keluaran

def latency_summary(log: List[ChatCall]) -> Dict[str, Any]:
    groups: Dict[str, List[ChatCall]] = {}
    for c in log:
        if c.status != 200:
            continue
        groups.setdefault(c.answer.get("route") or "lain", []).append(c)
    out: Dict[str, Any] = {}
    for route, calls in sorted(groups.items()):
        wall = sorted(c.wall_ms / 1000 for c in calls)
        server = [c.answer.get("latencyMs") for c in calls if c.answer.get("latencyMs") is not None]
        out[route] = {
            "n": len(calls),
            "wall_mean_s": round(statistics.mean(wall), 2),
            "wall_median_s": round(statistics.median(wall), 2),
            "wall_min_s": round(wall[0], 2),
            "wall_max_s": round(wall[-1], 2),
            "server_mean_s": round(statistics.mean(server) / 1000, 2) if server else None,
        }
    return out


def tex_escape(s: str) -> str:
    rep = {"&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}"}
    return "".join(rep.get(ch, ch) for ch in s)


def write_outputs(results: List[Result], log: List[ChatCall], meta: Dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    lat = latency_summary(log)
    passed = sum(r.passed for r in results)
    (out_dir / "results.json").write_text(json.dumps(
        {"meta": meta, "passed": passed, "total": len(results), "latency": lat,
         "results": [asdict(r) for r in results]}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    with open(out_dir / "results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["no", "kode", "skenario", "diharapkan", "aktual", "status"])
        for r in results:
            w.writerow([r.no, r.code, r.scenario, r.expected, r.actual, "Lulus" if r.passed else "Gagal"])
    (out_dir / "latency.json").write_text(json.dumps(lat, indent=2), encoding="utf-8")
    rows = [f"{r.no} & {tex_escape(r.actual)} & {'Lulus' if r.passed else 'Gagal'} \\\\" for r in results]
    (out_dir / "lampiran_rows.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
    lines = [f"# Transkrip uji black-box ({meta['started']})", "",
             f"Lulus {passed}/{len(results)}", ""]
    for c in log:
        lines += [f"## {c.message}", f"HTTP {c.status}, {c.wall_ms / 1000:.2f} s, rute "
                  f"{c.answer.get('route')}, SOP {c.answer.get('sopId')}", "", c.text, ""]
    (out_dir / "transcripts.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api", default="http://127.0.0.1:20022", help="URL backend E-Office")
    ap.add_argument("--origin", default="http://localhost:3000", help="Origin tepercaya Better Auth")
    ap.add_argument("--rag", default="http://127.0.0.1:8001", help="URL layanan RAG (untuk /rag/health)")
    ap.add_argument("--out", default=str(ROOT / "results" / "blackbox"))
    args = ap.parse_args()

    started = dt.datetime.now().astimezone()
    health = httpx.get(f"{args.rag}/rag/health", timeout=10).json()
    print("RAG health:", json.dumps(health))
    results, log, ctx = run(args.api, args.origin)
    meta = {"started": started.isoformat(timespec="seconds"), "api": args.api, "rag_health": health, "context": ctx}
    out_dir = Path(args.out) / started.strftime("%Y%m%d-%H%M%S")
    write_outputs(results, log, meta, out_dir)
    passed = sum(r.passed for r in results)
    print(f"\nLulus {passed}/{len(results)} skenario. Hasil: {out_dir}")
    print(json.dumps(latency_summary(log), indent=2))
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
