"""Memuat graf alur kerja SOP beserta alias tambahan yang dapat diubah admin.

Graf dasar (66 simpul, 125 sisi) berasal dari src/graph_sop/workflow_graph.py dan tidak
diubah. Alias tambahan disimpan di berkas JSON {sop_id: [alias, ...]} sehingga admin
dapat menambah sinonim (mis. "legalisasi") lalu memanggil /rag/reindex tanpa mengubah kode.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

from src.graph_sop.workflow_graph import SOPWorkflowGraph

_ACTION_CUES = ["syarat", "cara", "alur", "prosedur", "bagaimana", "dokumen"]


def match_with_score(graph: SOPWorkflowGraph, query: str) -> Tuple[Optional[Dict[str, Any]], Optional[float]]:
    """Salinan logika SOPWorkflowGraph.match_sop yang juga mengembalikan skor s(q,p).

    Kesetaraan pilihan SOP dengan match_sop diuji pada seluruh pertanyaan benchmark
    (tests/test_service_graph.py). Aturan prioritas mengembalikan skor None.
    """
    q_lower = query.lower()
    if "aktif" in q_lower and ("cuti" in q_lower or "kembali" in q_lower):
        return graph.sop_metadata.get("SOP_AKTIF_SETELAH_CUTI"), None
    best_sop, best_score = None, 0.0
    for meta in graph.sop_metadata.values():
        score = 0.0
        if meta["title"].lower() in q_lower:
            score += 15
        for alias in meta["aliases"]:
            if alias in q_lower:
                score += 8
            else:
                tokens = [t for t in alias.split() if len(t) > 2]
                score += sum(1 for t in tokens if t in q_lower) * 2.0
        for s in meta["steps"]:
            if any(k in q_lower for k in _ACTION_CUES):
                if any(w in s["action"].lower() for w in q_lower.split() if len(w) > 4):
                    score += 1.0
        if score > best_score:
            best_score, best_sop = score, meta
    if best_score >= 3:
        return best_sop, best_score
    return None, best_score


def read_alias_overrides(path: str) -> Dict[str, List[str]]:
    if not path or not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    return {str(k): [str(a).strip().lower() for a in v if str(a).strip()] for k, v in data.items()}


def write_alias_overrides(path: str, overrides: Dict[str, List[str]]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(overrides, fh, ensure_ascii=False, indent=2, sort_keys=True)
    os.replace(tmp, path)


def load_workflow_graph(alias_file: str) -> SOPWorkflowGraph:
    graph = SOPWorkflowGraph()
    overrides = read_alias_overrides(alias_file)
    unknown = sorted(set(overrides) - set(graph.sop_metadata))
    if unknown:
        raise ValueError(f"ID SOP tidak dikenal pada berkas alias: {', '.join(unknown)}")
    for sop_id, extra in overrides.items():
        meta = graph.sop_metadata[sop_id]
        merged = list(meta["aliases"]) + [a for a in extra if a not in meta["aliases"]]
        meta["aliases"] = merged
        graph.graph.nodes[sop_id]["aliases"] = merged
    return graph
