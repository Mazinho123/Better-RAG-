"""
Confidence scoring — estimates P(answer is correct) from cheap signals.

Signals (no extra LLM calls):
  * retrieval strength: cross-encoder score of the best chunk, its margin over
    the runner-up, the mean of the top 3, and BM25/vector agreement;
  * grounding: NLI support of the answer's claims and citation coverage;
  * self-abstention: whether the generator itself said it could not answer.

A logistic-regression calibrator fitted on the benchmark
(``python -m benchmark.calibrate``) maps these features to a probability.
Without a fitted calibrator, a transparent heuristic is used instead.
:func:`legacy_confidence` keeps the original hand-weighted formula so the
benchmark can compare against it.
"""
from __future__ import annotations

import json
import logging
import math
from functools import lru_cache

import config

logger = logging.getLogger(__name__)

FEATURES = [
    "rr_top1",
    "rr_gap",
    "rr_mean3",
    "retriever_agreement",
    "nli_support_rate",
    "nli_min",
    "nli_mean",
    "citation_coverage",
    "self_abstained",
    "log_claims",
]


def extract_features(included_chunks: list[dict], grounding: dict) -> dict:
    """Build the calibration feature vector for one answer."""
    rr = sorted(
        (c.get("rerank_score") for c in included_chunks if c.get("rerank_score") is not None),
        reverse=True,
    )
    top5 = included_chunks[:5]
    agreement = (
        sum(1 for c in top5 if c.get("vector_rank") and c.get("bm25_rank")) / len(top5)
        if top5 else 0.0
    )
    return {
        "rr_top1": rr[0] if rr else -12.0,
        "rr_gap": (rr[0] - rr[1]) if len(rr) > 1 else 0.0,
        "rr_mean3": sum(rr[:3]) / len(rr[:3]) if rr else -12.0,
        "retriever_agreement": agreement,
        "nli_support_rate": grounding.get("support_rate", 0.0),
        "nli_min": grounding.get("min_support", 0.0),
        "nli_mean": grounding.get("mean_support", 0.0),
        "citation_coverage": grounding.get("citation_coverage", 0.0),
        "self_abstained": float(bool(grounding.get("abstained"))),
        "log_claims": math.log1p(grounding.get("n_claims", 0)),
    }


@lru_cache(maxsize=4)
def _load_calibrator(path: str, mtime: float) -> dict | None:  # mtime busts the cache
    try:
        with open(path, encoding="utf-8") as f:
            cal = json.load(f)
        assert cal["features"] and len(cal["coef"]) == len(cal["features"])
        return cal
    except Exception as e:
        logger.warning(f"Could not load calibrator {path}: {e}")
        return None


def get_calibrator() -> dict | None:
    path = config.CALIBRATOR_PATH
    if not path.exists():
        return None
    return _load_calibrator(str(path), path.stat().st_mtime)


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z))))


def predict_correctness(features: dict, calibrator: dict | None = None) -> tuple[float, str]:
    """Return (P(correct), method) for a feature dict."""
    cal = calibrator if calibrator is not None else get_calibrator()
    if cal:
        z = cal["intercept"]
        for name, coef, mu, sd in zip(cal["features"], cal["coef"], cal["mean"], cal["std"]):
            z += coef * (features.get(name, 0.0) - mu) / (sd or 1.0)
        return _sigmoid(z), "calibrated"

    # Heuristic fallback (used until a calibrator has been fitted)
    if features["self_abstained"] and features["nli_support_rate"] == 0:
        return 0.05, "heuristic"
    retrieval = _sigmoid(features["rr_top1"] / 3.0)
    score = 0.45 * features["nli_support_rate"] + 0.35 * retrieval + 0.20 * features["citation_coverage"]
    return max(0.0, min(1.0, score)), "heuristic"


def thresholds(calibrator: dict | None = None) -> tuple[float, float]:
    """(abstain_below, confident_at_or_above), preferring values tuned on the benchmark."""
    cal = calibrator if calibrator is not None else get_calibrator()
    if cal and "thresholds" in cal:
        t = cal["thresholds"]
        return t.get("abstain", config.CONFIDENCE_LOW), t.get("confident", config.CONFIDENCE_HIGH)
    return config.CONFIDENCE_LOW, config.CONFIDENCE_HIGH


def escalation_threshold(calibrator: dict | None = None) -> float:
    """Fast-path confidence below which adaptive mode escalates (tuned on the benchmark)."""
    cal = calibrator if calibrator is not None else get_calibrator()
    if cal and "escalation" in cal.get("thresholds", {}):
        return cal["thresholds"]["escalation"]
    return config.ESCALATION_THRESHOLD


def compute_confidence(features: dict) -> dict:
    """
    Turn features into the API's confidence object.

    Returns:
        {"score", "status" ("confident" | "cautious" | "abstained"), "reasoning",
         "method", "signals"}
    """
    score, method = predict_correctness(features)
    low, high = thresholds()
    status = "confident" if score >= high else "cautious" if score >= low else "abstained"

    reasons = []
    if features["self_abstained"]:
        reasons.append("the generator reported missing information")
    if features["nli_support_rate"] < 0.7 and not features["self_abstained"]:
        reasons.append(f"only {features['nli_support_rate']:.0%} of claims are entailed by their sources")
    if features["rr_top1"] < 0:
        reasons.append("no retrieved passage is a strong match for the question")
    if features["citation_coverage"] < 0.5 and not features["self_abstained"]:
        reasons.append("many claims carry no citation")

    return {
        "score": round(score, 3),
        "status": status,
        "reasoning": "; ".join(reasons) if reasons else "retrieval and claim-level grounding are strong",
        "method": method,
        "signals": {k: round(float(v), 4) for k, v in features.items()},
    }


def legacy_confidence(
    judge_confidence: float,
    judge_verdict: str,
    verification_ratio: float,
    num_chunks: int,
    retries: int,
) -> float:
    """The original hand-weighted formula, kept as a benchmark baseline."""
    judge_score = judge_confidence
    if judge_verdict == "insufficient":
        judge_score *= 0.3
    elif judge_verdict in ("partial", "has_gaps"):
        judge_score *= 0.7
    chunk_score = min(1.0, num_chunks / 5.0)
    retry_score = max(0.0, 1.0 - retries * 0.25)
    score = 0.30 * judge_score + 0.35 * verification_ratio + 0.20 * chunk_score + 0.15 * retry_score
    return max(0.0, min(1.0, score))
