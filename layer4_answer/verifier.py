"""
Verifier — cross-checks generated claims against the source context.
"""
import logging

from layer3_agentic.llm_client import llm_json_call

logger = logging.getLogger(__name__)

VERIFIER_SYSTEM_PROMPT = """You are a fact-checker for a RAG system. Your job is to verify that each claim in the generated answer is supported by the provided source context.

Analyze the answer and context, then return a JSON object:
{
    "verification_results": [
        {
            "claim": "A specific claim from the answer",
            "supported": true | false,
            "source_marker": "[Source N]" or null,
            "reasoning": "Why this claim is or isn't supported"
        }
    ],
    "overall_supported_ratio": 0.0 to 1.0,
    "unsupported_claims": ["list of unsupported claims if any"],
    "contradictions": ["list of contradictions with the context if any"]
}

Rules:
- Extract 3-7 key factual claims from the answer
- Check each claim against the provided context
- Be strict: a claim is only "supported" if the context clearly states or directly implies it
- Flag any claim that goes beyond what the context says
"""


def verify_answer(answer: str, context: str, query: str) -> dict:
    """
    Verify that the generated answer is faithful to the source context.

    Args:
        answer: The generated answer
        context: The source context used for generation
        query: The original user query

    Returns:
        Verification results with supported ratio and flagged claims
    """
    if not answer.strip() or not context.strip():
        return {
            "verification_results": [],
            "overall_supported_ratio": 0.0,
            "unsupported_claims": [],
            "contradictions": [],
        }

    try:
        user_msg = (
            f"Original Question: {query}\n\n"
            f"Generated Answer:\n{answer}\n\n"
            f"Source Context:\n{context}"
        )

        result = llm_json_call(
            system_prompt=VERIFIER_SYSTEM_PROMPT,
            user_prompt=user_msg,
            temperature=0.0,
            stage="verifier",
        )

        # Normalize
        ratio = result.get("overall_supported_ratio", 0.5)
        result["overall_supported_ratio"] = max(0.0, min(1.0, float(ratio)))

        if "verification_results" not in result:
            result["verification_results"] = []
        if "unsupported_claims" not in result:
            result["unsupported_claims"] = []
        if "contradictions" not in result:
            result["contradictions"] = []

        logger.info(
            f"Verified answer: {result['overall_supported_ratio']:.0%} supported, "
            f"{len(result['unsupported_claims'])} unsupported, "
            f"{len(result['contradictions'])} contradictions"
        )
        return result

    except Exception as e:
        logger.warning(f"Verification failed: {e}")
        return {
            "verification_results": [],
            "overall_supported_ratio": 0.0,
            "unsupported_claims": [],
            "contradictions": [],
            "error": str(e),
        }
