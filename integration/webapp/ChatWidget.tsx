"use client";

// Widget percakapan chatbot SOP untuk e-office-webapp-v2 (Next.js + Tailwind).
// Tempel di layout setelah pengguna masuk, misalnya src/app/(dashboard)/layout.tsx:
//   import { ChatWidget } from "@/components/chatbot/ChatWidget";
//   ... <ChatWidget />
// Semua permintaan memakai cookie Better Auth (credentials: "include") ke backend E-Office:
//   GET /chat/history  saat panel dibuka (riwayat tampil kembali setelah halaman dimuat ulang)
//   POST /chat         saat pertanyaan dikirim

import { type FormEvent, type KeyboardEvent, useCallback, useEffect, useRef, useState } from "react";

type Source = { kind: string; title: string; file?: string | null; page?: number | null };
type Message = {
	id: string;
	role: "user" | "assistant";
	content: string;
	route?: string | null;
	sopId?: string | null;
	sources?: Source[];
	pending?: boolean;
	error?: boolean;
};

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:20022";
const SUGGESTIONS = [
	"Bagaimana cara mengajukan cuti akademik?",
	"Apa saja syarat rekomendasi beasiswa?",
	"Surat saya sudah sampai mana?",
];

async function api<T>(path: string, init?: RequestInit): Promise<{ status: number; body: T }> {
	const res = await fetch(`${API_URL}${path}`, {
		credentials: "include",
		headers: { "Content-Type": "application/json" },
		...init,
	});
	const body = (await res.json().catch(() => ({}))) as T;
	return { status: res.status, body };
}

function FormattedText({ text }: { text: string }) {
	// Paragraf dan daftar bernomor/berpoin dari jawaban LLM, tanpa pustaka markdown.
	const blocks = text.split(/\n{2,}/);
	return (
		<div className="space-y-2">
			{blocks.map((block, i) => {
				const lines = block.split("\n").filter((l) => l.trim());
				const isList = lines.length > 1 && lines.every((l) => /^\s*(\d+[.)]|[-*•])\s+/.test(l));
				if (isList) {
					const ordered = /^\s*\d/.test(lines[0] ?? "");
					const items = lines.map((l) => l.replace(/^\s*(\d+[.)]|[-*•])\s+/, ""));
					const List = ordered ? "ol" : "ul";
					return (
						<List key={i} className={`${ordered ? "list-decimal" : "list-disc"} space-y-1 pl-5`}>
							{items.map((item, j) => (
								<li key={j}>{item.replace(/\*\*/g, "")}</li>
							))}
						</List>
					);
				}
				return (
					<p key={i} className="whitespace-pre-line">
						{block.replace(/\*\*/g, "")}
					</p>
				);
			})}
		</div>
	);
}

function SourceChips({ message }: { message: Message }) {
	if (message.route === "status") {
		return <span className="mt-2 inline-block rounded-full bg-emerald-50 px-2 py-0.5 text-xs text-emerald-700">Sumber: data surat E-Office</span>;
	}
	const titles = Array.from(new Set((message.sources ?? []).map((s) => s.title)));
	if (!titles.length) return null;
	return (
		<div className="mt-2 flex flex-wrap items-center gap-1">
			<span className="text-xs text-slate-500">Sumber:</span>
			{titles.map((t) => (
				<span key={t} className="rounded-full bg-blue-50 px-2 py-0.5 text-xs text-blue-700" title={t}>
					SOP {t}
				</span>
			))}
		</div>
	);
}

export function ChatWidget() {
	const [open, setOpen] = useState(false);
	const [messages, setMessages] = useState<Message[]>([]);
	const [sessionId, setSessionId] = useState<string | null>(null);
	const [input, setInput] = useState("");
	const [busy, setBusy] = useState(false);
	const [loaded, setLoaded] = useState(false);
	const logRef = useRef<HTMLDivElement>(null);

	useEffect(() => {
		if (!open || loaded) return;
		api<{ data?: { session: { id: string } | null; messages: Message[] } }>("/chat/history").then(({ status, body }) => {
			if (status === 200 && body.data) {
				setSessionId(body.data.session?.id ?? null);
				setMessages(body.data.messages);
			}
			setLoaded(true);
		});
	}, [open, loaded]);

	useEffect(() => {
		logRef.current?.scrollTo({ top: logRef.current.scrollHeight, behavior: "smooth" });
	}, [messages]);

	const send = useCallback(
		async (text: string) => {
			const question = text.trim();
			if (!question || busy) return;
			setBusy(true);
			setInput("");
			const tempId = `tmp-${Date.now()}`;
			setMessages((m) => [
				...m,
				{ id: `${tempId}-q`, role: "user", content: question },
				{ id: `${tempId}-a`, role: "assistant", content: "Mencari di SOP FSM…", pending: true },
			]);
			const { status, body } = await api<{
				message?: string;
				data?: { sessionId: string; answer: Message };
			}>("/chat", { method: "POST", body: JSON.stringify({ message: question, sessionId: sessionId ?? undefined }) });

			setMessages((m) =>
				m.map((msg) => {
					if (msg.id !== `${tempId}-a`) return msg;
					if (status === 200 && body.data) return { ...body.data.answer, role: "assistant" };
					const content =
						status === 401
							? "Sesi Anda telah berakhir. Silakan masuk kembali ke E-Office."
							: body.message ?? "Maaf, terjadi kesalahan. Silakan coba lagi.";
					return { ...msg, content, pending: false, error: true };
				}),
			);
			if (status === 200 && body.data) setSessionId(body.data.sessionId);
			setBusy(false);
		},
		[busy, sessionId],
	);

	const onSubmit = (e: FormEvent) => {
		e.preventDefault();
		void send(input);
	};
	const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
		if (e.key === "Enter" && !e.shiftKey) {
			e.preventDefault();
			void send(input);
		}
	};
	const newChat = () => {
		setSessionId(null);
		setMessages([]);
	};

	return (
		<div className="fixed bottom-5 right-5 z-50 flex flex-col items-end gap-3">
			{open && (
				<section
					aria-label="Asisten SOP FSM"
					className="flex h-[min(620px,80vh)] w-[min(400px,calc(100vw-2.5rem))] flex-col overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-2xl"
				>
					<header className="flex items-center justify-between bg-blue-700 px-4 py-3 text-white">
						<div>
							<h2 className="text-sm font-semibold">Asisten SOP FSM</h2>
							<p className="text-xs text-blue-100">Menjawab dari 7 SOP resmi layanan akademik dan kemahasiswaan</p>
						</div>
						<div className="flex gap-1">
							<button type="button" onClick={newChat} className="rounded-md px-2 py-1 text-xs hover:bg-blue-600" aria-label="Percakapan baru">
								Baru
							</button>
							<button type="button" onClick={() => setOpen(false)} className="rounded-md px-2 py-1 text-lg leading-none hover:bg-blue-600" aria-label="Tutup">
								×
							</button>
						</div>
					</header>

					<div ref={logRef} role="log" aria-live="polite" className="flex-1 space-y-3 overflow-y-auto bg-slate-50 px-3 py-4 text-sm">
						{loaded && messages.length === 0 && (
							<div className="space-y-2">
								<p className="text-slate-600">Tanyakan prosedur layanan akademik atau status surat Anda di E-Office.</p>
								{SUGGESTIONS.map((s) => (
									<button
										key={s}
										type="button"
										onClick={() => void send(s)}
										className="block w-full rounded-lg border border-blue-200 bg-white px-3 py-2 text-left text-blue-700 hover:bg-blue-50"
									>
										{s}
									</button>
								))}
							</div>
						)}
						{messages.map((m) => (
							<div key={m.id} className={`flex ${m.role === "user" ? "justify-end" : "justify-start"}`}>
								<div
									className={
										m.role === "user"
											? "max-w-[85%] rounded-2xl rounded-br-sm bg-blue-600 px-3 py-2 text-white"
											: `max-w-[90%] rounded-2xl rounded-bl-sm border px-3 py-2 ${
													m.error ? "border-red-200 bg-red-50 text-red-700" : "border-slate-200 bg-white text-slate-800"
												} ${m.pending ? "animate-pulse text-slate-500" : ""}`
									}
								>
									{m.role === "assistant" && !m.pending ? <FormattedText text={m.content} /> : m.content}
									{m.role === "assistant" && !m.pending && !m.error && <SourceChips message={m} />}
								</div>
							</div>
						))}
					</div>

					<form onSubmit={onSubmit} className="flex items-end gap-2 border-t border-slate-200 p-3">
						<textarea
							value={input}
							onChange={(e) => setInput(e.target.value)}
							onKeyDown={onKeyDown}
							rows={2}
							maxLength={1000}
							placeholder="Tulis pertanyaan…"
							aria-label="Pertanyaan"
							className="flex-1 resize-none rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-blue-500 focus:outline-none"
						/>
						<button
							type="submit"
							disabled={busy || !input.trim()}
							className="rounded-lg bg-blue-700 px-4 py-2 text-sm font-medium text-white disabled:opacity-40"
						>
							Kirim
						</button>
					</form>
				</section>
			)}
			<button
				type="button"
				onClick={() => setOpen((o) => !o)}
				className="rounded-full bg-blue-700 px-5 py-3 text-sm font-semibold text-white shadow-lg hover:bg-blue-800"
				aria-expanded={open}
			>
				{open ? "Tutup" : "Tanya SOP"}
			</button>
		</div>
	);
}

export default ChatWidget;
