"""
Stage 7 (Final) — Response Builder.

Assembles the final response from all pipeline outputs:
1. Takes the validated draft from the control loop
2. Polishes it into a final answer via the generator
3. Extracts citations
4. Verifies the final answer
5. Computes confidence
6. Assembles the response object
"""
import logging
from layer3_agentic.control_loop import ControlState, run_control_loop
from layer4_answer.generator import generate_answer
from layer4_answer.citation_extractor import extract_citations
from layer4_answer.verifier import verify_answer
from layer4_answer.confidence_scorer import compute_confidence

logger = logging.getLogger(__name__)


def build_response(query: str) -> dict:
    """
    Execute the full RAG pipeline and build the final response.

    Pipeline:
    1-6. Control Loop (Query Analysis → Plan → Retrieve → Evidence Chain → Reason → Gap Detect)
    7.   Polish draft into final answer
    8.   Extract citations
    9.   Verify answer
    10.  Score confidence
    11.  Assemble response

    Args:
        query: The user's question

    Returns:
        {
            "answer": str,
            "citations": list[dict],
            "confidence": dict,
            "verification": dict,
            "metadata": dict
        }
    """
    # ─── Run the control loop (Stages 1-6) ──────────────────
    logger.info(f"Processing query: '{query[:80]}...'")
    state = run_control_loop(query)

    # ─── Stage 7: Polish draft → final answer ───────────────
    answer = generate_answer(
        query=query,
        context=state.evidence_chain,
        draft_answer=state.draft_answer,
        is_partial=state.is_partial,
        route=state.route,
        reasoning_pattern=state.reasoning_pattern,
        intent=state.intent,
        synthesis_instruction=state.synthesis_instruction,
    )

    # ─── Stage 8: Extract citations ─────────────────────────
    citations = extract_citations(answer, state.included_chunks)

    # ─── Stage 9: Verify answer ─────────────────────────────
    verification = verify_answer(answer, state.evidence_chain, query)

    # ─── Stage 10: Score confidence ─────────────────────────
    confidence = compute_confidence(
        judge_confidence=state.gap_confidence,
        judge_verdict=state.gap_verdict,
        verification_ratio=verification.get("overall_supported_ratio", 0.5),
        num_chunks=len(state.included_chunks),
        retries=state.retries,
    )

    # ─── Handle abstention ──────────────────────────────────
    if confidence["status"] == "abstained":
        answer = (
            "⚠️ I found some potentially relevant information but I'm not confident "
            "enough to provide a reliable answer. Here's what I found, but please "
            "verify independently:\n\n" + answer
        )

    # ─── Assemble response ──────────────────────────────────
    response = {
        "answer": answer,
        "citations": citations,
        "confidence": confidence,
        "verification": {
            "supported_ratio": verification.get("overall_supported_ratio", 0),
            "unsupported_claims": verification.get("unsupported_claims", []),
            "contradictions": verification.get("contradictions", []),
        },
        "metadata": {
            "route": state.route,
            "route_reasoning": state.route_reasoning,
            "intent": state.intent,
            "reasoning_pattern": state.reasoning_pattern,
            "retries": state.retries,
            "chunks_used": len(state.included_chunks),
            "judge_verdict": state.gap_verdict,
            "judge_confidence": state.gap_confidence,
            "is_partial": state.is_partial,
            "queries_tried": state.all_queries_tried,
            "reasoning_gaps": [
                {"type": g.get("type"), "description": g.get("description")}
                for g in state.reasoning_gaps
            ],
            "evidence_chain_steps": state.chain_steps,
        },
    }

    logger.info(
        f"Response built: confidence={confidence['score']:.2f} ({confidence['status']}), "
        f"citations={len(citations)}, chunks={len(state.included_chunks)}"
    )

    return response
