"""
Response Builder — runs the pipeline and assembles the final answer.

Three modes (``PIPELINE_MODE`` or the per-request ``mode`` field):

  * ``fast``     one hybrid retrieval + rerank, one grounded LLM call.
  * ``agentic``  the full control loop (route → plan → step-wise retrieval →
                 evidence chain → reasoning → gap detection → retries).
  * ``adaptive`` (default) run the fast path; escalate to the agentic loop only
                 when calibrated confidence is below the escalation threshold,
                 then keep whichever answer is more likely correct.

Every answer is then checked claim-by-claim with an NLI model, scored by the
confidence calibrator, and withheld (abstention) when confidence is too low.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import config
from layer2_retrieval.context_packer import pack_context
from layer3_agentic.control_loop import run_control_loop
from layer3_agentic.llm_client import track_usage
from layer3_agentic.retriever_agent import retrieve_ranked
from layer4_answer.citation_extractor import extract_citations, normalize_citations
from layer4_answer.confidence_scorer import (
    compute_confidence,
    escalation_threshold,
    extract_features,
)
from layer4_answer.generator import OUT_OF_SCOPE_RESPONSE, generate_answer, generate_grounded
from layer4_answer.grounding import check_grounding

logger = logging.getLogger(__name__)

ABSTAIN_MESSAGE = (
    "I can't answer this reliably from the uploaded documents. The closest "
    "evidence I found is listed in the sources below, but it does not clearly "
    "support an answer."
)


@dataclass
class Candidate:
    """One answer attempt plus everything needed to score it."""
    path: str
    answer: str
    context: str
    included_chunks: list[dict]
    grounding: dict = field(default_factory=dict)
    features: dict = field(default_factory=dict)
    confidence: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)


def _score(c: Candidate) -> Candidate:
    c.answer = normalize_citations(c.answer)
    report = check_grounding(c.answer, c.included_chunks)
    c.grounding = report.summary()
    c.features = extract_features(c.included_chunks, c.grounding)
    c.confidence = compute_confidence(c.features)
    return c


def run_fast(query: str, metadata_filter: dict | None = None) -> Candidate:
    """Hybrid retrieval → rerank → one grounded generation call."""
    chunks = retrieve_ranked(query, "balanced", metadata_filter)
    context, included = pack_context(chunks) if chunks else ("", [])
    answer = generate_grounded(query, context)
    return _score(Candidate(
        path="fast", answer=answer, context=context, included_chunks=included,
        meta={"route": "fast", "queries_tried": [query]},
    ))


def run_agentic(query: str, metadata_filter: dict | None = None) -> Candidate:
    """The full agentic control loop."""
    state = run_control_loop(query, metadata_filter=metadata_filter)
    meta = {
        "route": state.route,
        "route_reasoning": state.route_reasoning,
        "intent": state.intent,
        "reasoning_pattern": state.reasoning_pattern,
        "retries": state.retries,
        "judge_verdict": state.gap_verdict,
        "judge_confidence": state.gap_confidence,
        "is_partial": state.is_partial,
        "queries_tried": state.all_queries_tried,
        "reasoning_gaps": [
            {"type": g.get("type", ""), "description": g.get("description", "")}
            for g in state.reasoning_gaps
        ],
        "evidence_chain_steps": state.chain_steps,
    }

    if state.route == "out_of_scope":
        cand = _score(Candidate(path="agentic", answer=OUT_OF_SCOPE_RESPONSE, context="",
                                included_chunks=[], meta=meta))
        cand.confidence = {"score": 1.0, "status": "out_of_scope",
                           "reasoning": "question is not about the documents",
                           "method": "router", "signals": {}}
        return cand

    answer = state.draft_answer
    if config.POLISH_ANSWER or not answer.strip():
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
    return _score(Candidate(path="agentic", answer=answer, context=state.evidence_chain,
                            included_chunks=state.included_chunks, meta=meta))


def answer_query(query: str, metadata_filter: dict | None = None, mode: str | None = None) -> Candidate:
    """Run the configured pipeline mode and return the chosen candidate."""
    mode = mode or config.PIPELINE_MODE
    if mode == "agentic":
        return run_agentic(query, metadata_filter)

    fast = run_fast(query, metadata_filter)
    return escalate_if_needed(query, metadata_filter, fast) if mode == "adaptive" else fast


def escalate_if_needed(query: str, metadata_filter: dict | None, fast: Candidate) -> Candidate:
    """Apply the serving escalation policy to an existing first-pass answer."""
    tau = escalation_threshold()
    if fast.confidence["score"] >= tau:
        return fast

    logger.info(f"Fast-path confidence {fast.confidence['score']:.2f} < {tau}; "
                f"escalating to agentic loop")
    agentic = run_agentic(query, metadata_filter)
    if agentic.confidence.get("status") == "out_of_scope":
        agentic.path = "fast→agentic"
        return agentic
    best = agentic if agentic.confidence["score"] >= fast.confidence["score"] else fast
    best.meta = {**best.meta, "escalated": True,
                 "fast_confidence": fast.confidence["score"],
                 "agentic_confidence": agentic.confidence["score"]}
    best.path = f"fast→agentic (kept {best.path})"
    return best


def build_response(query: str, metadata_filter: dict | None = None, mode: str | None = None) -> dict:
    """Execute the pipeline and assemble the API response."""
    logger.info(f"Processing query: '{query[:80]}'")
    started = time.perf_counter()
    with track_usage() as usage:
        cand = answer_query(query, metadata_filter, mode)

    answer, withheld = cand.answer, None
    if cand.confidence.get("status") == "abstained":
        answer, withheld = ABSTAIN_MESSAGE, cand.answer

    citations = extract_citations(cand.answer, cand.included_chunks)
    if withheld and not citations:
        # Show the closest evidence even when no claim cited it
        citations = extract_citations(
            " ".join(f"[Source {c['citation_num']}]" for c in cand.included_chunks[:3]),
            cand.included_chunks,
        )

    g = cand.grounding
    unsupported = [c["claim"] for c in g.get("claims", []) if not c["supported"]]
    contradictions = [c["claim"] for c in g.get("claims", []) if c["contradiction"] > 0.5]

    response = {
        "answer": answer,
        "withheld_answer": withheld,
        "citations": citations,
        "confidence": cand.confidence,
        "verification": {
            "method": "nli",
            "supported_ratio": g.get("support_rate", 0.0),
            "unsupported_claims": unsupported,
            "contradictions": contradictions,
            "claims": g.get("claims", []),
        },
        "metadata": {
            "route": "",
            "intent": "",
            "reasoning_pattern": "",
            "retries": 0,
            "judge_verdict": "",
            "judge_confidence": 0.0,
            "is_partial": False,
            **cand.meta,
            "pipeline": cand.path,
            "chunks_used": len(cand.included_chunks),
            "usage": usage.as_dict(),
            "latency_s": round(time.perf_counter() - started, 3),
        },
    }
    logger.info(
        f"Response built via {cand.path}: confidence={cand.confidence['score']:.2f} "
        f"({cand.confidence['status']}), llm_calls={usage.calls}"
    )
    return response
