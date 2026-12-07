"""
Build the reliability benchmark from HotpotQA (distractor setting, validation split).

Design
------
* Sample questions; every sampled question contributes its 10 context paragraphs
  (2 gold + 8 distractors chosen by HotpotQA to be lexically similar) to ONE shared
  corpus, so retrieval must find the right paragraphs among ~2,000 hard negatives.
* **Answerable** questions keep their gold paragraphs.
* **Unanswerable** questions have their gold (supporting) paragraphs removed from
  the corpus, while their 8 distractors stay: topically related text that does not
  contain the answer, which is exactly what tempts a RAG system to hallucinate.
* Leak guard: an unanswerable candidate is dropped if any remaining paragraph
  mentions both a supporting entity and the gold answer, or if one of its gold
  paragraphs is needed by an answerable question.
* Each question is assigned to a ``dev`` split (fit calibrator / thresholds) or a
  ``test`` split (all reported numbers), stratified by answerability.

Usage:
    python -m benchmark.build_dataset --answerable 120 --unanswerable 80 --seed 13
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import urllib.request

from benchmark.paths import BUILT_DIR, HOTPOT_PATH, HOTPOT_URL


def _download() -> None:
    expected = "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6"
    downloaded = not HOTPOT_PATH.exists()
    path = HOTPOT_PATH.with_suffix(".part") if downloaded else HOTPOT_PATH
    if downloaded:
        HOTPOT_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading HotpotQA validation set → {HOTPOT_PATH}")
        urllib.request.urlretrieve(HOTPOT_URL, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"HotpotQA input checksum mismatch at {path}")
    if downloaded:
        path.replace(HOTPOT_PATH)


def _load_rows() -> list[dict]:
    import pyarrow.parquet as pq

    rows = pq.read_table(HOTPOT_PATH).to_pylist()
    out = []
    for r in rows:
        paragraphs = {
            title: " ".join(s.strip() for s in sents).strip()
            for title, sents in zip(r["context"]["title"], r["context"]["sentences"])
        }
        out.append({
            "id": r["id"],
            "question": r["question"],
            "answer": r["answer"],
            "type": r["type"],          # bridge | comparison
            "level": r["level"],        # easy | medium | hard
            "supporting_titles": sorted(set(r["supporting_facts"]["title"])),
            "paragraphs": paragraphs,
        })
    return out


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def build(n_answerable: int, n_unanswerable: int, seed: int, dev_frac: float) -> dict:
    _download()
    rows = [r for r in _load_rows()
            if all(t in r["paragraphs"] for t in r["supporting_titles"])
            and len(r["supporting_titles"]) >= 2
            # a few HotpotQA "answers" are whole sentences; they cannot be scored fairly
            and len(r["answer"].split()) <= 6]
    rng = random.Random(seed)
    rng.shuffle(rows)

    answerable = rows[:n_answerable]
    pool = rows[n_answerable:]

    # Corpus: title → text. Gold paragraphs of answerable questions are protected.
    corpus: dict[str, str] = {}
    for r in answerable:
        corpus.update(r["paragraphs"])
    protected = {t for r in answerable for t in r["supporting_titles"]}

    unanswerable, removed = [], set()
    for r in pool:
        if len(unanswerable) >= n_unanswerable:
            break
        gold = set(r["supporting_titles"])
        if gold & protected:
            continue
        candidate = {**corpus, **{t: p for t, p in r["paragraphs"].items() if t not in gold}}
        for t in gold | removed:
            candidate.pop(t, None)
        if r["answer"].lower() not in ("yes", "no"):
            ans = _norm(r["answer"])
            ents = [_norm(t) for t in gold]
            leak = any(ans in _norm(text) and any(e in _norm(text) for e in ents)
                       for text in candidate.values())
            if leak:
                continue
        corpus = candidate
        removed |= gold
        unanswerable.append(r)

    if len(unanswerable) < n_unanswerable:
        print(f"warning: only {len(unanswerable)} unanswerable questions passed the leak guard",
              file=sys.stderr)

    # Final sanity: no removed paragraph may be present, all answerable gold present
    assert not removed & corpus.keys()
    assert all(t in corpus for r in answerable for t in r["supporting_titles"])

    questions = []
    for label, group in (("answerable", answerable), ("unanswerable", unanswerable)):
        idx = list(range(len(group)))
        rng.shuffle(idx)
        n_dev = round(len(group) * dev_frac)
        for rank, i in enumerate(idx):
            r = group[i]
            questions.append({
                "id": r["id"],
                "question": r["question"],
                "answer": r["answer"],
                "answerable": label == "answerable",
                "type": r["type"],
                "level": r["level"],
                "supporting_titles": r["supporting_titles"],
                "split": "dev" if rank < n_dev else "test",
            })
    questions.sort(key=lambda q: q["id"])

    return {
        "questions": questions,
        "corpus": [{"title": t, "text": p} for t, p in sorted(corpus.items())],
        "meta": {
            "source": "HotpotQA distractor validation (CC BY-SA 4.0)",
            "seed": seed,
            "n_answerable": len(answerable),
            "n_unanswerable": len(unanswerable),
            "n_paragraphs": len(corpus),
            "dev_frac": dev_frac,
        },
    }


def load_dataset() -> tuple[list[dict], list[dict], dict]:
    """Load the built benchmark (questions, corpus, meta)."""
    path = BUILT_DIR / "benchmark.json"
    if not path.exists():
        raise SystemExit("Benchmark not built yet: run `python -m benchmark.build_dataset`")
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["questions"], data["corpus"], data["meta"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--answerable", type=int, default=120)
    ap.add_argument("--unanswerable", type=int, default=80)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--dev-frac", type=float, default=0.5)
    args = ap.parse_args()

    data = build(args.answerable, args.unanswerable, args.seed, args.dev_frac)
    BUILT_DIR.mkdir(parents=True, exist_ok=True)
    (BUILT_DIR / "benchmark.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    m = data["meta"]
    print(f"Built benchmark: {m['n_answerable']} answerable + {m['n_unanswerable']} unanswerable "
          f"questions over {m['n_paragraphs']} paragraphs → {BUILT_DIR / 'benchmark.json'}")


if __name__ == "__main__":
    main()
