"""
End-to-end benchmark runner (needs GROQ_API_KEY).

Systems
-------
naive       vector top-5 → plain "answer from the context" prompt (classic naive RAG)
naive_idk   same retrieval, prompt that tells the model to refuse when unsupported
fast        this repo's fast path: hybrid BM25+vector → cross-encoder rerank →
            grounded prompt; NLI claim grounding + calibration features
agentic     this repo's agentic loop (route → plan → step-wise retrieval →
            evidence chain → reasoning → gap detection → retries). The same run
            also produces the *original* v1 design ("legacy": polish pass + LLM
            verifier + hand-weighted confidence) for two extra LLM calls.

The adaptive system is simulated offline (benchmark.report) from the fast and
agentic records with the exact decision rule used by the server.

Runs are resumable: finished questions are skipped, and all LLM responses are
cached on disk, so a re-run after hitting a rate limit costs nothing extra.

Usage:
    python -m benchmark.run --systems naive,naive_idk,fast,agentic [--limit 20] [--workers 2]
    python -m benchmark.run --check-limits
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

from benchmark.paths import RUNS_DIR, use_benchmark_storage

use_benchmark_storage()

import config  # noqa: E402
from benchmark.build_dataset import load_dataset  # noqa: E402
from benchmark.metrics import is_correct, token_f1  # noqa: E402
from layer1_data.chunker import chunk_document  # noqa: E402
from layer1_data.indexer import get_collection, index_chunks, rebuild_bm25_index  # noqa: E402
from layer2_retrieval.context_packer import pack_context  # noqa: E402
from layer2_retrieval.vector_search import vector_search  # noqa: E402
from layer3_agentic.llm_client import llm_call, track_usage  # noqa: E402
from layer4_answer.citation_extractor import normalize_citations  # noqa: E402
from layer4_answer.confidence_scorer import legacy_confidence  # noqa: E402
from layer4_answer.generator import generate_answer, generate_grounded  # noqa: E402
from layer4_answer.grounding import is_abstention  # noqa: E402
from layer4_answer.response_builder import run_agentic, run_fast  # noqa: E402
from layer4_answer.verifier import verify_answer  # noqa: E402

logger = logging.getLogger("benchmark")

NAIVE_PROMPT = (
    "You are a helpful assistant. Answer the question using the context below. "
    "Cite sources with [Source N] markers."
)


def model_slug() -> str:
    return re.sub(r"[^a-z0-9]+", "-", config.GROQ_MODEL.lower()).strip("-")


# ─── Index ──────────────────────────────────────────────────


def ensure_index(corpus: list[dict]) -> None:
    """Index the benchmark corpus into the isolated store (idempotent)."""
    chunks = []
    for doc in corpus:
        chunks += chunk_document(doc["text"], source=doc["title"], title=doc["title"], doc_type="wiki")
    collection = get_collection()
    indexed = set(collection.get(include=[])["ids"])
    expected = {c.chunk_id for c in chunks}
    if indexed - expected:
        raise SystemExit("Benchmark index contains a different corpus. Set RAG_STORAGE_DIR to a fresh directory.")
    if indexed == expected and config.BM25_PATH.exists():
        return
    missing = [c for c in chunks if c.chunk_id not in indexed]
    print(f"Indexing {len(missing)} missing chunks into {config.CHROMA_DIR} ...")
    index_chunks(missing, rebuild_bm25=False)
    rebuild_bm25_index()


# ─── Systems ────────────────────────────────────────────────


def _titles(chunks: list[dict]) -> list[str]:
    return [c.get("metadata", {}).get("title", "") for c in chunks]


def _naive(q: str, prompt: str | None) -> dict:
    hits = vector_search(q, top_k=5)
    context, included = pack_context(hits)
    if prompt is None:
        answer = generate_grounded(q, context, stage="naive_idk")
    else:
        answer = llm_call(prompt, f"Context:\n{context}\n\nQuestion: {q}",
                          temperature=0.0, max_tokens=512, stage="naive")
    return {"answer": normalize_citations(answer), "retrieved": _titles(included)}


def sys_naive(q: str) -> dict:
    return _naive(q, NAIVE_PROMPT)


def sys_naive_idk(q: str) -> dict:
    return _naive(q, None)


def sys_fast(q: str) -> dict:
    c = run_fast(q)
    return {"answer": c.answer, "retrieved": _titles(c.included_chunks),
            "features": c.features, "grounding": _slim(c.grounding)}


def sys_agentic(q: str) -> dict:
    c = run_agentic(q)
    rec = {"answer": c.answer, "retrieved": _titles(c.included_chunks),
           "features": c.features, "grounding": _slim(c.grounding), "meta": _slim_meta(c.meta)}

    # Original v1 design on top of the same control-loop run
    with track_usage() as extra:
        if c.meta.get("route") == "out_of_scope":
            legacy_answer, ratio = c.answer, 0.0
        else:
            legacy_answer = normalize_citations(generate_answer(
                query=q, context=c.context, draft_answer=c.answer,
                is_partial=c.meta.get("is_partial", False), route=c.meta.get("route", "simple"),
                reasoning_pattern=c.meta.get("reasoning_pattern", "direct_lookup"),
                intent=c.meta.get("intent", "factual"),
            ))
            ratio = verify_answer(legacy_answer, c.context, q).get("overall_supported_ratio", 0.0)
    rec["legacy"] = {
        "answer": legacy_answer,
        "verification_ratio": ratio,
        "confidence": legacy_confidence(
            judge_confidence=c.meta.get("judge_confidence", 0.0),
            judge_verdict=c.meta.get("judge_verdict", ""),
            verification_ratio=ratio,
            num_chunks=len(c.included_chunks),
            retries=c.meta.get("retries", 0),
        ),
        "extra_usage": extra.as_dict(),
    }
    return rec


def _slim(grounding: dict) -> dict:
    return {k: v for k, v in grounding.items() if k != "claims"} | {
        "claims": [{k: c[k] for k in ("claim", "entailment", "contradiction", "supported")}
                   for c in grounding.get("claims", [])]
    }


def _slim_meta(meta: dict) -> dict:
    keep = ("route", "intent", "reasoning_pattern", "retries", "judge_verdict",
            "judge_confidence", "is_partial", "queries_tried")
    return {k: meta.get(k) for k in keep}


SYSTEMS = {"naive": sys_naive, "naive_idk": sys_naive_idk, "fast": sys_fast, "agentic": sys_agentic}


# ─── Runner ─────────────────────────────────────────────────


def _score_answer(answer: str, q: dict) -> dict:
    abstained = is_abstention(answer)
    return {
        "self_abstained": abstained,
        "correct": bool(q["answerable"] and not abstained and is_correct(answer, q["answer"])),
        "f1": 0.0 if abstained else token_f1(answer, q["answer"]),
    }


def run_one(system: str, q: dict) -> dict:
    started = time.perf_counter()
    with track_usage() as usage:
        out = SYSTEMS[system](q["question"])
    rec = {
        "id": q["id"], "split": q["split"], "answerable": q["answerable"],
        "type": q["type"], "gold": q["answer"],
        **out, **_score_answer(out["answer"], q),
        "usage": usage.as_dict(),
        "latency_s": round(time.perf_counter() - started, 3),
    }
    if "legacy" in rec:
        rec["legacy"].update(_score_answer(rec["legacy"]["answer"], q))
    return rec


def _load_done(path) -> dict[str, dict]:
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if "error" not in rec:
                    done[rec["id"]] = rec
    return done


def run_system(system: str, questions: list[dict], workers: int) -> None:
    out_dir = RUNS_DIR / model_slug()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{system}.jsonl"
    done = _load_done(path)
    # keep only successful records, then append new ones
    path.write_text("".join(json.dumps(r) + "\n" for r in done.values()), encoding="utf-8")
    todo = [q for q in questions if q["id"] not in done]
    print(f"[{system}] {len(done)} done, {len(todo)} to run -> {path}")

    lock = threading.Lock()
    failures = 0

    def work(q):
        try:
            return run_one(system, q)
        except Exception as e:
            return {"id": q["id"], "error": f"{type(e).__name__}: {e}",
                    "trace": traceback.format_exc(limit=3)}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(work, q) for q in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            rec = fut.result()
            with lock, path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            if "error" in rec:
                failures += 1
                print(f"  ! {rec['id']}: {rec['error'][:160]}")
                if "rate limit" in rec["error"].lower() or "RateLimit" in rec["error"]:
                    if failures >= 3:
                        print("  Rate limit keeps failing (daily quota?). Stopping; re-run later to resume.")
                        for f_ in futures:
                            f_.cancel()
                        break
            elif i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}  last: correct={rec['correct']} "
                      f"abstained={rec['self_abstained']} calls={rec['usage']['calls']}")


def check_limits() -> None:
    """Print the account's Groq rate limits for the configured model."""
    from layer3_agentic.llm_client import _get_groq_client

    raw = _get_groq_client().chat.completions.with_raw_response.create(
        model=config.GROQ_MODEL, messages=[{"role": "user", "content": "ping"}], max_tokens=1,
    )
    h = raw.headers
    print(f"model={config.GROQ_MODEL}")
    for k in ("x-ratelimit-limit-requests", "x-ratelimit-limit-tokens",
              "x-ratelimit-remaining-requests", "x-ratelimit-remaining-tokens"):
        print(f"  {k}: {h.get(k)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--systems", default="naive,naive_idk,fast,agentic")
    ap.add_argument("--split", choices=["dev", "test", "all"], default="all")
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions (smoke test)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--check-limits", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    if args.check_limits:
        check_limits()
        return

    questions, corpus, _ = load_dataset()
    if args.split != "all":
        questions = [q for q in questions if q["split"] == args.split]
    if args.limit:
        questions = questions[: args.limit]
    ensure_index(corpus)
    for system in args.systems.split(","):
        run_system(system.strip(), questions, args.workers)


if __name__ == "__main__":
    main()
