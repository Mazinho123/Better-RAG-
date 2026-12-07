"""
Stage 5 — LLM Reasoning Pass.

Internal reasoning step that produces a draft answer with an explicit
reasoning trace.  This is NOT the final answer — it feeds into
Gap Detection for evaluation.
"""
import logging

from layer3_agentic.llm_client import llm_json_call

logger = logging.getLogger(__name__)

REASONING_SYSTEM_PROMPT = """You are a reasoning engine for a RAG system. Given a user query, a structured evidence chain, and the reasoning pattern, produce a draft answer with an explicit reasoning trace.

Return a JSON object:
{
    "draft_answer": "Your draft answer with [Source N] citations",
    "reasoning_trace": [
        {
            "step": 1,
            "thought": "What you're considering",
            "evidence_used": ["Source 1", "Source 3"],
            "conclusion": "What you concluded from this step"
        }
    ],
    "key_claims": [
        "Claim 1 [Source N]",
        "Claim 2 [Source N]"
    ],
    "confidence_notes": "Any caveats or uncertainties about the draft"
}

Reasoning pattern guidelines:
- "direct_lookup": State the answer directly. Short trace.
- "comparison": Build a systematic comparison. Compare each attribute.
- "causal": Trace the cause-effect chain explicitly.
- "aggregation": Collect, group, and summarise. Note coverage gaps.
- "temporal": Build a timeline or chronological narrative.
- "multi_hop_chain": Show each reasoning hop. Step N depends on Step N-1.
- "synthesis": Combine disparate sources. Note where sources agree/disagree.

CRITICAL RULES:
1. ONLY use information from the evidence chain. Do NOT hallucinate.
2. Cite every claim with [Source N] markers.
3. If evidence is insufficient, say so explicitly — do NOT make things up.
4. Keep the reasoning trace honest. If you guessed, mark it.
"""


def run_reasoning_pass(
    query: str,
    evidence_chain: str,
    reasoning_pattern: str,
    intent: str = "factual",
    synthesis_instruction: str = "",
) -> dict:
    """
    Execute the internal LLM reasoning pass.

    Args:
        query: Original user query
        evidence_chain: Structured evidence chain from Stage 4
        reasoning_pattern: From Stage 1
        intent: From Stage 1 (definition, comparison, etc.)
        synthesis_instruction: From the retrieval plan

    Returns:
        {
            "draft_answer": str,
            "reasoning_trace": list[dict],
            "key_claims": list[str],
            "confidence_notes": str
        }
    """
    if not evidence_chain.strip():
        return {
            "draft_answer": (
                "I couldn't find any relevant information in the documents "
                "to answer this question."
            ),
            "reasoning_trace": [],
            "key_claims": [],
            "confidence_notes": "No evidence was retrieved.",
        }

    user_msg = (
        f"User question: {query}\n"
        f"Reasoning pattern: {reasoning_pattern}\n"
        f"Answer intent: {intent}\n"
    )
    if synthesis_instruction:
        user_msg += f"Synthesis instruction: {synthesis_instruction}\n"
    user_msg += f"\nEvidence chain:\n{evidence_chain}"

    try:
        result = llm_json_call(
            system_prompt=REASONING_SYSTEM_PROMPT,
            user_prompt=user_msg,
            temperature=0.1,
            stage="reasoning",
        )

        # Validate structure
        if "draft_answer" not in result or not result["draft_answer"]:
            result["draft_answer"] = "Unable to generate a draft answer."
        if not isinstance(result.get("reasoning_trace"), list):
            result["reasoning_trace"] = []
        if not isinstance(result.get("key_claims"), list):
            result["key_claims"] = []
        if "confidence_notes" not in result:
            result["confidence_notes"] = ""

        logger.info(
            f"Reasoning pass: {len(result['reasoning_trace'])} trace steps, "
            f"{len(result['key_claims'])} claims, "
            f"draft={len(result['draft_answer'])} chars"
        )
        return result

    except Exception as e:
        logger.warning(f"Reasoning pass failed: {e}")
        return {
            "draft_answer": "Reasoning pass failed. Using raw evidence.",
            "reasoning_trace": [],
            "key_claims": [],
            "confidence_notes": f"Reasoning error: {e}",
        }
