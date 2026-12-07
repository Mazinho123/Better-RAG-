"""
LLM-free retrieval ablation on the answerable benchmark questions.

Uses the project's own components (chunker, BM25 tokenizer, RRF fusion,
cross-encoder reranker); only the vector store is replaced by exact in-memory
cosine search so several embedding models can be compared in one run.

Usage:
    python -m benchmark.retrieval_eval [--heavy]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from benchmark.paths import RESULTS_DIR, use_benchmark_storage

use_benchmark_storage()

from rank_bm25 import BM25Okapi  # noqa: E402

from benchmark.build_dataset import load_dataset  # noqa: E402
from benchmark.metrics import retrieval_metrics  # noqa: E402
from layer1_data.chunker import chunk_document  # noqa: E402
from layer1_data.embedder import embed_query, embed_texts  # noqa: E402
from layer1_data.indexer import tokenize  # noqa: E402
from layer2_retrieval.hybrid_fusion import reciprocal_rank_fusion  # noqa: E402
from layer2_retrieval.reranker import rerank  # noqa: E402

BGE_PREFIX = "Represent this sentence for searching relevant passages: "
EMBEDDERS = {
    "all-MiniLM-L6-v2": ("sentence-transformers/all-MiniLM-L6-v2", ""),
    "bge-small-en-v1.5": ("BAAI/bge-small-en-v1.5", BGE_PREFIX),
}
HEAVY_EMBEDDERS = {"bge-base-en-v1.5": ("BAAI/bge-base-en-v1.5", BGE_PREFIX)}
RERANKERS = {
    "MiniLM-L6 CE": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "MiniLM-L12 CE": "cross-encoder/ms-marco-MiniLM-L-12-v2",
}
HEAVY_RERANKERS = {"bge-reranker-base": "BAAI/bge-reranker-base"}
TOP_K = 30


def _chunks(corpus: list[dict]) -> list[dict]:
    out = []
    for doc in corpus:
        for c in chunk_document(doc["text"], source=doc["title"], title=doc["title"], doc_type="wiki"):
            out.append({"id": c.chunk_id, "text": c.text, "metadata": c.metadata})
    return out


def _summ(rows: list[dict]) -> dict:
    return {k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--heavy", action="store_true",
                    help="also evaluate bge-base embeddings and bge-reranker-base (slow on CPU)")
    ap.add_argument("--include-bge-base", action="store_true",
                    help="include the larger dense retriever without the extra reranker")
    args = ap.parse_args()

    questions, corpus, meta = load_dataset()
    qs = [q for q in questions if q["answerable"]]
    chunks = _chunks(corpus)
    print(f"{len(qs)} answerable questions, {len(chunks)} chunks")

    def as_hits(idx_scores):
        return [{**chunks[i], "score": float(s)} for i, s in idx_scores]

    # ── BM25
    bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
    bm25_hits = {}
    for q in qs:
        s = bm25.get_scores(tokenize(q["question"]))
        top = np.argsort(-s)[:TOP_K]
        bm25_hits[q["id"]] = as_hits([(i, s[i]) for i in top if s[i] > 0])

    # ── Dense
    dense_hits: dict[str, dict] = {}
    timings = {}
    embedders = dict(EMBEDDERS, **(HEAVY_EMBEDDERS if args.heavy or args.include_bge_base else {}))
    for name, (model, prefix) in embedders.items():
        t0 = time.perf_counter()
        emb = embed_texts([c["text"] for c in chunks], model_name=model)
        hits = {}
        for q in qs:
            qv = embed_query(q["question"], model_name=model, query_prefix=prefix)
            s = emb @ qv
            top = np.argsort(-s)[:TOP_K]
            hits[q["id"]] = as_hits([(i, s[i]) for i in top])
        dense_hits[name] = hits
        timings[name] = round(time.perf_counter() - t0, 1)
        print(f"  embedded with {name} in {timings[name]}s")

    configs: dict[str, dict] = {"BM25": bm25_hits}
    for name in embedders:
        configs[f"Vector ({name})"] = dense_hits[name]

    best_dense = "bge-small-en-v1.5"
    hybrid = {
        q["id"]: reciprocal_rank_fusion(dense_hits[best_dense][q["id"]], bm25_hits[q["id"]])
        for q in qs
    }
    configs[f"Hybrid RRF ({best_dense} + BM25)"] = hybrid

    # Does BM25 still add value once a reranker sees the candidates?
    t0 = time.perf_counter()
    configs[f"Vector ({best_dense}) + rerank (MiniLM-L6 CE)"] = {
        q["id"]: rerank(q["question"], dense_hits[best_dense][q["id"]], top_n=TOP_K, pool=TOP_K,
                        model_name=RERANKERS["MiniLM-L6 CE"])
        for q in qs
    }
    timings["vector+rerank"] = round(time.perf_counter() - t0, 1)

    rerankers = dict(RERANKERS, **(HEAVY_RERANKERS if args.heavy else {}))
    for rname, rmodel in rerankers.items():
        t0 = time.perf_counter()
        configs[f"Hybrid + rerank ({rname})"] = {
            q["id"]: rerank(q["question"], hybrid[q["id"]], top_n=TOP_K, pool=TOP_K, model_name=rmodel)
            for q in qs
        }
        timings[rname] = round(time.perf_counter() - t0, 1)
        print(f"  reranked with {rname} in {timings[rname]}s")

    results = {}
    for cname, hits in configs.items():
        per_split = {}
        for split in ("dev", "test", "all"):
            rows = [
                retrieval_metrics([h["metadata"]["title"] for h in hits[q["id"]]], q["supporting_titles"])
                for q in qs if split == "all" or q["split"] == split
            ]
            per_split[split] = _summ(rows)
        results[cname] = per_split

    # Breakdown by HotpotQA question type for the best configuration
    by_type = {}
    for cname in configs:
        by_type[cname] = {
            t: _summ([
                retrieval_metrics([h["metadata"]["title"] for h in configs[cname][q["id"]]],
                                  q["supporting_titles"])
                for q in qs if q["type"] == t and q["split"] == "test"
            ])["full@5"]
            for t in ("bridge", "comparison")
        }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = {"meta": meta, "n_questions": len(qs), "results": results,
           "full@5_by_type_test": by_type, "timings_s": timings}
    (RESULTS_DIR / "retrieval.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"\n{'Configuration':48} {'R@5':>6} {'Full@5':>7} {'Full@10':>8} {'MRR':>6} {'nDCG@10':>8}   (test split)")
    for cname, r in results.items():
        t = r["test"]
        print(f"{cname:48} {t['recall@5']:6.3f} {t['full@5']:7.3f} {t['full@10']:8.3f} {t['mrr']:6.3f} {t['ndcg@10']:8.3f}")


if __name__ == "__main__":
    main()
