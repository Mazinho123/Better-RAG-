"""Measure the serving escalation policy against the exact fast answer it received."""
import argparse
import hashlib
import json
import random
import statistics
import time

from benchmark.paths import BUILT_DIR, RESULTS_DIR, use_benchmark_storage

use_benchmark_storage()

import config  # noqa: E402
from benchmark.build_dataset import load_dataset  # noqa: E402
from benchmark.metrics import is_correct  # noqa: E402
from benchmark.run import ensure_index, sys_naive  # noqa: E402
from layer3_agentic.llm_client import track_usage  # noqa: E402
from layer4_answer.confidence_scorer import escalation_threshold, get_calibrator  # noqa: E402
from layer4_answer.grounding import is_abstention  # noqa: E402
from layer4_answer.response_builder import escalate_if_needed, run_fast  # noqa: E402


def sample(questions, size):
    heldout = [q for q in questions if q["split"] == "test"]
    if not 1 <= size <= len(heldout):
        raise ValueError(f"Choose a sample size between 1 and {len(heldout)}")
    rng = random.Random(13)
    positive = [q for q in heldout if q["answerable"]]
    negative = [q for q in heldout if not q["answerable"]]
    n = round(size * len(positive) / len(heldout))
    chosen = rng.sample(positive, n) + rng.sample(negative, size - n)
    rng.shuffle(chosen)
    return chosen


def measure(fn, *args):
    start = time.perf_counter()
    with track_usage() as usage:
        result = fn(*args)
    return result, usage.calls, time.perf_counter() - start


def outcome(q, answer, status, calls, seconds):
    withheld = status in ("abstained", "out_of_scope") or is_abstention(answer)
    return dict(shown=not withheld, correct=bool(not withheld and q["answerable"]
                and is_correct(answer, q["answer"])), calls=calls, seconds=round(seconds, 3),
                answer=None if withheld else answer)


def evaluate(q):
    query = q["question"]
    naive, calls, seconds = measure(sys_naive, query)
    base = outcome(q, naive["answer"], "", calls, seconds)
    fast, calls, seconds = measure(run_fast, query)
    first = outcome(q, fast.answer, fast.confidence["status"], calls, seconds)
    best, extra, elapsed = measure(escalate_if_needed, query, None, fast)
    adaptive = outcome(q, best.answer, best.confidence["status"], calls + extra, seconds + elapsed)
    return dict(id=q["id"], question=query, gold=q["answer"], answerable=q["answerable"],
                naive=base, fast=first, adaptive=adaptive, escalated=best.path != "fast")


def summarize(rows, mode):
    records = [q[mode] for q in rows]
    return dict(correct_delivered=sum(r["correct"] for r in records),
                answered_without_gold_evidence=sum(q[mode]["shown"] and not q["answerable"] for q in rows),
                declined=sum(not r["shown"] for r in records),
                mean_calls=round(statistics.mean(r["calls"] for r in records), 2),
                median_seconds=round(statistics.median(r["seconds"] for r in records), 2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--size", type=int, default=100, help="stratified held-out sample size")
    args = ap.parse_args()
    if config.LLM_CACHE_ENABLED or config.LLM_FALLBACK_TO_OLLAMA:
        raise SystemExit("Set LLM_CACHE_ENABLED=0 and LLM_FALLBACK_TO_OLLAMA=0 for timed runs")
    questions, corpus, _ = load_dataset()
    qs = sample(questions, args.size)
    ensure_index(corpus)
    rows = []
    for i, q in enumerate(qs, 1):
        rows.append(evaluate(q))
        print(f"{i}/{len(qs)} {q['id']}", flush=True)
    report = dict(model=config.GROQ_MODEL, embedding=config.EMBEDDING_MODEL, reranker=config.RERANKER_MODEL,
                  nli=config.NLI_MODEL, calibrated=bool(get_calibrator()), threshold=escalation_threshold(),
                  dataset_sha256=hashlib.sha256((BUILT_DIR / "benchmark.json").read_bytes()).hexdigest(),
                  n_questions=len(qs), n_answerable=sum(q["answerable"] for q in qs),
                  systems={k: summarize(rows, k) for k in ("naive", "fast", "adaptive")}, rows=rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / f"paired-{args.size}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["systems"], indent=2))


if __name__ == "__main__":
    main()
