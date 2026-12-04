"""Temu kembali potongan pendukung dari Chroma, identik dengan engine.execute_workflow_graph_rag.

Langkah: similarity_search(kueri yang diperluas, k) lalu setiap potongan diberi skor ulang
dengan kosinus antara embedding pertanyaan asli dan embedding isi potongan, diurutkan
menurun. Indeks layanan disimpan terpisah dari indeks benchmark (chroma_v3) agar
/rag/reindex tidak mengubah artefak eksperimen; isi dan pemotongannya sama.
"""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import List, Protocol

import numpy as np

CHUNK_SIZE = 1700
CHUNK_OVERLAP = 100


@dataclass
class Chunk:
    id: str
    source: str
    page: int | None
    content: str
    similarity: float


class Retriever(Protocol):
    def search(self, expanded_query: str, query: str, k: int) -> List[Chunk]: ...
    def rebuild(self) -> int: ...
    def count(self) -> int: ...


def _cosine(a: List[float], b: List[float]) -> float:
    va, vb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    return float(va @ vb / denom) if denom else 0.0


def calculate_chunk_ids(chunks):
    """Salinan embeddings.calculate_chunk_ids (ID "sumber:halaman:urutan"); diuji setara."""
    last_page_id = None
    current_chunk_index = 0

    for chunk in chunks:
        source = chunk.metadata.get("source")
        page = chunk.metadata.get("page")
        current_page_id = f"{source}:{page}"

        if current_page_id == last_page_id:
            current_chunk_index += 1
        else:
            current_chunk_index = 0

        chunk_id = f"{current_page_id}:{current_chunk_index}"
        last_page_id = current_page_id

        chunk.metadata["id"] = chunk_id

    return chunks


def load_chunks(data_path: str):
    """Pemuatan dan pemotongan PDF yang sama dengan build_indexes.build_index."""
    from langchain_community.document_loaders import PyPDFDirectoryLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    documents = PyPDFDirectoryLoader(data_path).load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, length_function=len, is_separator_regex=False
    )
    return calculate_chunk_ids(splitter.split_documents(documents))


class ChromaRetriever:
    def __init__(self, chroma_path: str, embedding_model: str, data_path: str, embedding=None):
        from langchain_chroma import Chroma

        self.chroma_path = chroma_path
        self.data_path = data_path
        self._lock = threading.RLock()
        if embedding is None:
            from langchain_huggingface import HuggingFaceEmbeddings
            embedding = HuggingFaceEmbeddings(model_name=embedding_model)
        self.embedding = embedding
        self.db = Chroma(
            persist_directory=chroma_path,
            embedding_function=self.embedding,
            collection_metadata={"hnsw:space": "cosine"},
        )
        if self.count() == 0:
            self.rebuild()

    def count(self) -> int:
        return int(self.db._collection.count())

    def rebuild(self) -> int:
        with self._lock:
            chunks = load_chunks(self.data_path)
            self.db.reset_collection()
            self.db.add_documents(chunks, ids=[c.metadata["id"] for c in chunks])
            return len(chunks)

    def search(self, expanded_query: str, query: str, k: int) -> List[Chunk]:
        with self._lock:
            docs = self.db.similarity_search(expanded_query, k=k)
            q_emb = self.embedding.embed_query(query)
            out = []
            for doc in docs:
                d_emb = self.embedding.embed_query(doc.page_content)
                meta = doc.metadata or {}
                out.append(Chunk(
                    id=str(meta.get("id", "")),
                    source=os.path.basename(str(meta.get("source", "SOP.pdf"))),
                    page=meta.get("page"),
                    content=doc.page_content,
                    similarity=_cosine(q_emb, d_emb),
                ))
        out.sort(key=lambda c: c.similarity, reverse=True)
        return out
