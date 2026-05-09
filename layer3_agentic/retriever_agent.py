"""
Stage 3 — Step-wise / Targeted Retrieval.

Executes retrieval steps from the plan in dependency order.
Each step can use different vector/BM25 weights based on
the mechanism hint from the planner.
"""
import logging

from layer2_retrieval.vector_search import vector_search
from layer2_retrieval.bm25_search import bm25_search
from layer2_retrieval.hybrid_fusion import reciprocal_rank_fusion
from layer2_retrieval.reranker import rerank
from layer2_retrieval.context_packer import pack_context
from config import VECTOR_WEIGHT, BM25_WEIGHT

logger = logging.getLogger(__name__)

# Mechanism-specific weight overrides
MECHANISM_WEIGHTS = {
    "vector_heavy":  {"vector": 0.80, "bm25": 0.20},
    "keyword_heavy": {"vector": 0.20, "bm25": 0.80},
    "balanced":      {"vector": VECTOR_WEIGHT, "bm25": BM25_WEIGHT},
}


def retrieve_stepwise(
    plan_steps: list[dict],
    metadata_filter: dict | None = None,
) -> list[dict]:
    """
    Execute retrieval steps in dependency order.

    Each plan step has:
        step, description, search_query, mechanism, depends_on, metadata_filter

    Returns:
        List of step results, each containing:
        {
            "step": int,
            "query": str,
            "mechanism": str,
            "chunks": list[dict],
            "context": str
        }
    """
    step_results: list[dict] = []
    step_lookup: dict[int, dict] = {}           # step_num → result

    # Sort steps so that dependencies are executed first
    ordered = _topological_sort(plan_steps)

    for plan_step in ordered:
        step_num = plan_step["step"]
        search_query = plan_step["search_query"]
        mechanism = plan_step.get("mechanism", "balanced")
        depends_on = plan_step.get("depends_on")
        step_filter = plan_step.get("metadata_filter") or metadata_filter

        # If this step depends on a prior one, augment the query
        if depends_on and depends_on in step_lookup:
            prior_ctx = step_lookup[depends_on].get("context", "")
            if prior_ctx:
                search_query = f"{search_query} | context: {prior_ctx[:300]}"

        logger.info(
            f"Step {step_num}: '{search_query[:60]}...' (mechanism={mechanism})"
        )

        chunks = _retrieve_single(
            query=search_query,
            mechanism=mechanism,
            metadata_filter=step_filter,
        )

        # Build a mini context for dependency chaining
        context_text = ""
        if chunks:
            context_text, _ = pack_context(chunks)

        result = {
            "step": step_num,
            "query": search_query,
            "mechanism": mechanism,
            "chunks": chunks,
            "context": context_text,
        }
        step_results.append(result)
        step_lookup[step_num] = result

    total_chunks = sum(len(r["chunks"]) for r in step_results)
    logger.info(
        f"Step-wise retrieval complete: {len(step_results)} steps, "
        f"{total_chunks} total chunks"
    )
    return step_results


def _retrieve_single(
    query: str,
    mechanism: str = "balanced",
    metadata_filter: dict | None = None,
) -> list[dict]:
    """
    Execute a single retrieval with mechanism-specific weights.
    Returns the reranked chunk list (not packed yet).
    """
    weights = MECHANISM_WEIGHTS.get(mechanism, MECHANISM_WEIGHTS["balanced"])

    # Step 1: Vector search
    vec_results = vector_search(query, metadata_filter=metadata_filter)
    logger.debug(f"  Vector: {len(vec_results)} results")

    # Step 2: BM25 search
    bm25_results = bm25_search(query)
    logger.debug(f"  BM25: {len(bm25_results)} results")

    # Step 3: Hybrid fusion with mechanism-specific weights
    fused = reciprocal_rank_fusion(
        vec_results,
        bm25_results,
        vector_weight=weights["vector"],
        bm25_weight=weights["bm25"],
    )
    logger.debug(f"  Fused: {len(fused)} results (v={weights['vector']}, b={weights['bm25']})")

    if not fused:
        return []

    # Step 4: Reranking
    reranked = rerank(query, fused)
    return reranked


def _topological_sort(steps: list[dict]) -> list[dict]:
    """Sort steps so dependencies come first."""
    by_num = {s["step"]: s for s in steps}
    visited = set()
    ordered = []

    def visit(step):
        num = step["step"]
        if num in visited:
            return
        dep = step.get("depends_on")
        if dep and dep in by_num and dep not in visited:
            visit(by_num[dep])
        visited.add(num)
        ordered.append(step)

    for s in steps:
        visit(s)

    return ordered


# ── Backward-compat wrapper ─────────────────────────────
def retrieve(query: str, metadata_filter: dict | None = None) -> tuple[str, list[dict]]:
    """Legacy wrapper: single-query retrieval returning packed context."""
    chunks = _retrieve_single(query, "balanced", metadata_filter)
    if not chunks:
        return "", []
    context, included = pack_context(chunks)
    return context, included


def retrieve_multi(queries: list[str], metadata_filter: dict | None = None) -> tuple[str, list[dict]]:
    """Legacy wrapper: multi-query retrieval."""
    all_chunks = []
    seen_ids = set()
    for q in queries:
        chunks = _retrieve_single(q, "balanced", metadata_filter)
        for c in chunks:
            if c["id"] not in seen_ids:
                seen_ids.add(c["id"])
                all_chunks.append(c)
    if not all_chunks:
        return "", []
    all_chunks.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)
    context, included = pack_context(all_chunks)
    return context, included
