"""
Evaluation metrics: answer correctness, selective prediction, calibration, retrieval.

Terminology
-----------
* An answer is **shown** when the system does not abstain.
* An answer is **correct** when the question is answerable, the answer is shown,
  and it matches the gold answer. Any shown answer to an unanswerable question
  is a **hallucination**.
* Confidence metrics treat ``correct`` as the positive label: a good confidence
  score ranks correct answers above everything else (wrong answers,
  hallucinations, refusals).
"""
from __future__ import annotations

import math
import re
import string

import numpy as np

_CITATION_RE = re.compile(r"\[Source\s+\d+\]", re.IGNORECASE)


# ─── Answer matching ────────────────────────────────────────


def normalize(text: str) -> str:
    """SQuAD-style normalisation: lowercase, drop punctuation, articles and extra spaces."""
    text = _CITATION_RE.sub(" ", text or "").lower()
    text = "".join(ch if ch not in string.punctuation else " " for ch in text)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def _first_sentence(text: str) -> str:
    text = _CITATION_RE.sub("", text or "").strip()
    return re.split(r"(?<=[.!?])\s+", text, maxsplit=1)[0]


def is_correct(prediction: str, gold: str) -> bool:
    """
    Answer accuracy for short-answer QA.

    * yes/no questions: the first sentence must contain the right polarity word
      and not the opposite one.
    * otherwise: the normalised gold answer must appear in the normalised
      prediction (the standard "match" metric for long-form RAG outputs).
    """
    g = normalize(gold)
    if g in ("yes", "no"):
        first = set(normalize(_first_sentence(prediction)).split())
        other = "no" if g == "yes" else "yes"
        return g in first and other not in first
    return bool(g) and f" {g} " in f" {normalize(prediction)} "


def token_f1(prediction: str, gold: str) -> float:
    """Token-level F1 between the prediction's first sentence and the gold answer."""
    p = normalize(_first_sentence(prediction)).split()
    g = normalize(gold).split()
    if not p or not g:
        return 0.0
    common = sum(min(p.count(t), g.count(t)) for t in set(p) & set(g))
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


# ─── Selective prediction & calibration ─────────────────────


def auroc(scores, labels) -> float:
    """Area under the ROC curve (probability a positive outranks a negative); ties count half."""
    s, y = np.asarray(scores, float), np.asarray(labels, bool)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    allv = np.concatenate([pos, neg])[order]
    i = 0
    while i < len(allv):  # average ranks over ties
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def risk_coverage(scores, labels) -> tuple[np.ndarray, np.ndarray]:
    """
    Risk–coverage curve: answer the most confident fraction ``c`` of questions;
    risk = share of those answers that are not correct.
    """
    s, y = np.asarray(scores, float), np.asarray(labels, float)
    order = np.argsort(-s, kind="mergesort")
    errors = np.cumsum(1 - y[order])
    n = np.arange(1, len(s) + 1)
    return n / len(s), errors / n


def aurc(scores, labels) -> float:
    """Area under the risk–coverage curve (lower is better)."""
    _, risk = risk_coverage(scores, labels)
    return float(risk.mean()) if len(risk) else float("nan")


def ece(probs, labels, n_bins: int = 10) -> float:
    """Expected calibration error with equal-width bins."""
    p, y = np.asarray(probs, float), np.asarray(labels, float)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            total += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return float(total)


def threshold_for_precision(scores, labels, target: float) -> float:
    """
    Lowest score threshold whose shown answers reach ``target`` precision
    (maximising coverage subject to the precision constraint). Returns +inf if
    the target is unreachable.
    """
    s, y = np.asarray(scores, float), np.asarray(labels, float)
    best = math.inf
    for t in np.unique(s):
        mask = s >= t
        if mask.any() and y[mask].mean() >= target:
            best = min(best, float(t))
    return best


def bootstrap_ci(values, stat=np.mean, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap confidence interval of ``stat`` over ``values``."""
    v = np.asarray(values)
    if len(v) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    samples = [stat(v[rng.integers(0, len(v), len(v))]) for _ in range(n)]
    return float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


# ─── Retrieval ──────────────────────────────────────────────


def retrieval_metrics(ranked_titles: list[str], gold_titles: list[str], ks=(2, 5, 10)) -> dict:
    """Recall@k (share of gold paragraphs found), full-support@k (all found), MRR, nDCG@10."""
    gold = set(gold_titles)
    seen, ranked = set(), []
    for t in ranked_titles:  # several chunks can share a title; rank by first occurrence
        if t not in seen:
            seen.add(t)
            ranked.append(t)
    out = {}
    for k in ks:
        hits = gold & set(ranked[:k])
        out[f"recall@{k}"] = len(hits) / len(gold)
        out[f"full@{k}"] = float(hits == gold)
    first = next((i for i, t in enumerate(ranked) if t in gold), None)
    out["mrr"] = 0.0 if first is None else 1.0 / (first + 1)
    dcg = sum(1 / math.log2(i + 2) for i, t in enumerate(ranked[:10]) if t in gold)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(gold), 10)))
    out["ndcg@10"] = dcg / idcg
    return out
