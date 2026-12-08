"""
Stage 6 — Gap Detection (Internal Evaluation).

Evaluates three things:
1. Context sufficiency (is the evidence chain complete?)
2. Reasoning gaps (are there logical jumps in the draft?)
3. Unsupported claims (does the draft make claims without evidence?)

If gaps are found, returns structured feedback to guide the retry loop.
"""
import logging

from config import JUDGE_SUFFICIENCY_THRESHOLD
from layer3_agentic.llm_client import llm_json_call

logger = logging.getLogger(__name__)

GAP_DETECTION_PROMPT = """You are an internal evaluator for a RAG system. Given the user's query, the evidence chain, and a draft answer with its reasoning trace, detect any gaps.

Evaluate THREE dimensions and return a JSON object:

{
    "verdict": "sufficient" | "has_gaps" | "insufficient",
    "confidence": 0.0 to 1.0,
    "context_sufficiency": {
        "score": 0.0 to 1.0,
        "missing_info": "What information is missing from the evidence (if any)"
    },
    "reasoning_gaps": [
        {
            "type": "logical_jump" | "missing_link" | "unsupported_claim" | "contradiction",
            "description": "Description of the gap",
            "affected_claim": "The specific claim or reasoning step affected",
            "suggested_query": "A search query that could fill this gap"
        }
    ],
    "overall_reasoning": "Brief explanation of your evaluation",
    "retry_recommendation": {
        "should_retry": true | false,
        "retry_type": "retrieval" | "reasoning" | "none",
        "refined_queries": ["query to fill gap 1", "query to fill gap 2"]
    }
}

VERDICT rules:
- "sufficient": Evidence is complete AND draft answer is well-grounded. No significant gaps.
- "has_gaps": Some good evidence exists but there are specific identifiable gaps that could be filled with targeted retrieval.
- "insufficient": Evidence is fundamentally lacking. The draft cannot be trusted.

GAP types:
- "logical_jump": The draft makes a reasoning leap not supported by evidence
- "missing_link": There is a connection between concepts that needs more evidence
- "unsupported_claim": A specific claim has no source citation or evidence
- "contradiction": The draft contradicts something in the evidence

RETRY rules:
- "retrieval": Gaps can be filled by searching for more specific information
- "reasoning": Evidence is sufficient but the draft needs re-reasoning (rare)
- "none": No retry needed

Be strict but practical. Don't flag trivial formatting issues as gaps.
"""


def detect_gaps(
    query: str,
    evidence_chain: str,
    draft_answer: str,
    reasoning_trace: list[dict],
    key_claims: list[str],
) -> dict:
    """
    Evaluate the draft answer against the evidence chain for gaps.

    Args:
        query: Original user query
        evidence_chain: Structured evidence from Stage 4
        draft_answer: Draft from the reasoning pass (Stage 5)
        reasoning_trace: Step-by-step trace from Stage 5
        key_claims: Extracted claims from Stage 5

    Returns:
        {
            "verdict": str,
            "confidence": float,
            "context_sufficiency": dict,
            "reasoning_gaps": list[dict],
            "overall_reasoning": str,
            "retry_recommendation": dict
        }
    """
    if not evidence_chain.strip():
        return _empty_verdict("insufficient", "No evidence was retrieved.")

    if not draft_answer.strip():
        return _empty_verdict("insufficient", "No draft answer was generated.")

    try:
        # Build a concise summary for the LLM
        trace_text = ""
        if reasoning_trace:
            trace_text = "\nReasoning trace:\n" + "\n".join(
                f"  Step {t.get('step', '?')}: {t.get('thought', '')} → {t.get('conclusion', '')}"
                for t in reasoning_trace[:6]
            )

        claims_text = ""
        if key_claims:
            claims_text = "\nKey claims:\n" + "\n".join(
                f"  - {c}" for c in key_claims[:10]
            )

        user_msg = (
            f"User query: {query}\n\n"
            f"Evidence chain:\n{evidence_chain}\n\n"
            f"Draft answer:\n{draft_answer}\n"
            f"{trace_text}"
            f"{claims_text}"
        )

        result = llm_json_call(
            system_prompt=GAP_DETECTION_PROMPT,
            user_prompt=user_msg,
            temperature=0.0,
            stage="judge",
        )

        # ── Validate ────────────────────────────────────────
        valid_verdicts = {"sufficient", "has_gaps", "insufficient"}
        if result.get("verdict") not in valid_verdicts:
            result["verdict"] = "has_gaps"

        confidence = result.get("confidence", 0.5)
        result["confidence"] = max(0.0, min(1.0, float(confidence)))

        # Auto-promote if confidence is high
        if (
            result["confidence"] >= JUDGE_SUFFICIENCY_THRESHOLD
            and result["verdict"] == "has_gaps"
            and len(result.get("reasoning_gaps", [])) == 0
        ):
            result["verdict"] = "sufficient"

        if not isinstance(result.get("reasoning_gaps"), list):
            result["reasoning_gaps"] = []
        if not isinstance(result.get("context_sufficiency"), dict):
            result["context_sufficiency"] = {"score": result["confidence"], "missing_info": ""}
        if not isinstance(result.get("retry_recommendation"), dict):
            result["retry_recommendation"] = {
                "should_retry": result["verdict"] != "sufficient",
                "retry_type": "retrieval" if result["verdict"] != "sufficient" else "none",
                "refined_queries": [],
            }

        logger.info(
            f"Gap detection: verdict={result['verdict']}, "
            f"confidence={result['confidence']:.2f}, "
            f"gaps={len(result['reasoning_gaps'])}"
        )
        return result

    except Exception as e:
        # Fail closed: an evaluator error must never be read as "all good".
        # "error" is not retried (the failure is usually persistent, e.g. quota)
        # and contributes zero confidence downstream.
        logger.warning(f"Gap detection failed; marking verdict as error: {e}")
        return _empty_verdict("error", f"Gap detection error: {e}")


def _empty_verdict(verdict: str, reasoning: str) -> dict:
    """Build a default verdict."""
    return {
        "verdict": verdict,
        "confidence": 0.5 if verdict == "sufficient" else 0.0,
        "context_sufficiency": {"score": 0.0, "missing_info": reasoning},
        "reasoning_gaps": [],
        "overall_reasoning": reasoning,
        "retry_recommendation": {
            "should_retry": verdict in ("has_gaps", "insufficient"),
            "retry_type": "retrieval" if verdict in ("has_gaps", "insufficient") else "none",
            "refined_queries": [],
        },
    }
