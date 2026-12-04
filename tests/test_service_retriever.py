"""ChromaRetriever diuji dengan embedding deterministik (tanpa unduhan model)."""
import hashlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

pytest.importorskip("langchain_chroma")
from service.retriever import ChromaRetriever  # noqa: E402


class HashEmbeddings:
    """Bag-of-words ter-hash 256 dimensi: cukup untuk menguji alur, bukan kualitas."""

    def _vec(self, text):
        v = [0.0] * 256
        for tok in text.lower().split():
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % 256] += 1.0
        return v

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


def test_build_search_rebuild(tmp_path):
    r = ChromaRetriever(str(tmp_path / "idx"), "unused", str(ROOT / "data"), embedding=HashEmbeddings())
    n = r.count()
    assert n > 0
    hits = r.search("legalisir ijazah transkrip", "legalisir ijazah", 3)
    assert len(hits) == 3
    assert hits[0].similarity >= hits[1].similarity >= hits[2].similarity
    assert hits[0].source.endswith(".pdf") and ":" in hits[0].id
    assert r.rebuild() == n and r.count() == n


def _func_ast(path, name):
    import ast
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
    fn.body = [b for b in fn.body if not (isinstance(b, ast.Expr) and isinstance(getattr(b, "value", None), ast.Constant))]
    return ast.dump(fn)


def test_chunk_ids_identical_to_index_builder():
    assert _func_ast(ROOT / "service" / "retriever.py", "calculate_chunk_ids") == \
        _func_ast(ROOT / "embeddings.py", "calculate_chunk_ids")
