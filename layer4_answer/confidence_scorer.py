"""
Confidence scorer — computes an overall confidence score for the answer.
"""
import logging
from config import CONFIDENCE_HIGH, CONFIDENCE_LOW

logger = logging.getLogger(__name__)


def compute_confidence(
    judge_confidence: float,
    judge_verdict: str,
    verification_ratio: float,
    num_chunks: int,
    retries: int,
) -> dict:
    """
    Compute an overall confidence score based on multiple signals.

    Signals:
    1. Judge confidence (how well the context matches the query)
    2. Verification ratio (how many claims are supported by context)
    3. Number of supporting chunks
    4. Number of retries needed (more retries = less confident)

    Args:
        judge_confidence: 0-1 score from the judge
        judge_verdict: "sufficient", "partial", "insufficient"
        verification_ratio: 0-1 ratio of supported claims
        num_chunks: Number of relevant chunks found
        retries: Number of retrieval retries used

    Returns:
        {
            "score": float (0-1),
            "status": "confident" | "cautious" | "abstained",
            "reasoning": str,
            "signals": dict
        }
    """
    signals = {
        "judge_confidence": judge_confidence,
        "judge_verdict": judge_verdict,
        "verification_ratio": verification_ratio,
        "num_chunks": num_chunks,
        "retries": retries,
    }

    # Weighted confidence calculation
    weights = {
        "judge": 0.30,
        "verification": 0.35,
        "chunk_coverage": 0.20,
        "retry_penalty": 0.15,
    }

    # Judge component
    judge_score = judge_confidence
    if judge_verdict == "insufficient":
        judge_score *= 0.3
    elif judge_verdict in ("partial", "has_gaps"):
        judge_score *= 0.7

    # Verification component
    verif_score = verification_ratio

    # Chunk coverage component (diminishing returns)
    if num_chunks == 0:
        chunk_score = 0.0
    elif num_chunks >= 5:
        chunk_score = 1.0
    else:
        chunk_score = min(1.0, num_chunks / 5.0)

    # Retry penalty (more retries = less confident)
    retry_score = max(0.0, 1.0 - (retries * 0.25))

    # Weighted sum
    confidence = (
        weights["judge"] * judge_score
        + weights["verification"] * verif_score
        + weights["chunk_coverage"] * chunk_score
        + weights["retry_penalty"] * retry_score
    )

    confidence = max(0.0, min(1.0, confidence))

    # Determine status
    if confidence >= CONFIDENCE_HIGH:
        status = "confident"
    elif confidence >= CONFIDENCE_LOW:
        status = "cautious"
    else:
        status = "abstained"

    # Build reasoning
    reasons = []
    if judge_score < 0.5:
        reasons.append("retrieval confidence is low")
    if verif_score < 0.7:
        reasons.append("some claims may not be fully supported")
    if chunk_score < 0.5:
        reasons.append("few relevant chunks found")
    if retries > 0:
        reasons.append(f"needed {retries} retrieval retries")

    reasoning = "; ".join(reasons) if reasons else "all signals indicate high confidence"

    result = {
        "score": round(confidence, 3),
        "status": status,
        "reasoning": reasoning,
        "signals": signals,
    }

    logger.info(f"Confidence: {confidence:.3f} ({status}) - {reasoning}")
    return result
