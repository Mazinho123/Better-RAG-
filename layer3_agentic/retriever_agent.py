"""
Stage 3 — Step-wise / Targeted Retrieval.

Executes retrieval steps from the plan in dependency order.
Each step can use different vector/BM25 weights based on
the mechanism hint from the planner.
"""
import logging

from config import BM25_WEIGHT, VECTOR_WEIGHT
from layer2_retrieval.bm25_search import bm25_search
from layer2_retrieval.context_packer import pack_context
from layer2_retrieval.filters import validate_filter
from layer2_retrieval.hybrid_fusion import reciprocal_rank_fusion
from layer2_retrieval.reranker import rerank
from layer2_retrieval.vector_search import vector_search
from layer3_agentic.llm_client import llm_json_call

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
        # A caller-supplied filter always wins over one invented by the planner
        step_filter = validate_filter(metadata_filter) or validate_filter(
            plan_step.get("metadata_filter")
        )

        # If this step depends on a prior one, rewrite its query using what the
        # prior step actually found (e.g. resolve "the director of X" to a name).
        if depends_on and depends_on in step_lookup:
            prior = step_lookup[depends_on]
            search_query = _rewrite_dependent_query(
                description=plan_step.get("description", ""),
                search_query=search_query,
                prior_query=prior["query"],
                prior_chunks=prior["chunks"],
            )

        logger.info(
            f"Step {step_num}: '{search_query[:60]}...' (mechanism={mechanism})"
        )

        chunks = retrieve_ranked(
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


def retrieve_ranked(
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
    bm25_results = bm25_search(query, metadata_filter=metadata_filter)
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


HOP_REWRITE_PROMPT = """You write search queries for step N of a multi-hop retrieval plan.
You are given what step N must find, its draft query, and passages retrieved by the
step it depends on. Resolve references to earlier findings (names, dates, titles)
into a concrete, self-contained search query.

Return JSON: {"search_query": "..."}
If the passages do not resolve the reference, return the draft query unchanged."""


def _rewrite_dependent_query(
    description: str,
    search_query: str,
    prior_query: str,
    prior_chunks: list[dict],
) -> str:
    """Rewrite a dependent step's query from the prior step's top passages."""
    if not prior_chunks:
        return search_query
    passages = "\n\n".join(c["text"][:600] for c in prior_chunks[:3])
    try:
        result = llm_json_call(
            system_prompt=HOP_REWRITE_PROMPT,
            user_prompt=(
                f"Step goal: {description}\nDraft query: {search_query}\n"
                f"Previous step query: {prior_query}\n\n"
                f"Previous step passages:\n{passages}"
            ),
            temperature=0.0,
            max_tokens=512,
            stage="hop_rewrite",
        )
        rewritten = str(result.get("search_query", "")).strip()
        return rewritten or search_query
    except Exception as e:
        logger.warning(f"Dependent query rewrite failed, using draft query: {e}")
        return search_query


def _topological_sort(steps: list[dict]) -> list[dict]:
    """
    Sort steps so dependencies come first. Plans come from an LLM, so cycles and
    self-references are possible: a dependency that would close a cycle is dropped.
    """
    by_num = {s["step"]: s for s in steps}
    visited: set = set()
    in_progress: set = set()
    ordered = []

    def visit(step):
        num = step["step"]
        if num in visited:
            return
        in_progress.add(num)
        dep = step.get("depends_on")
        if dep in in_progress:
            step["depends_on"] = None  # break the cycle
        elif dep and dep in by_num and dep not in visited:
            visit(by_num[dep])
        in_progress.discard(num)
        visited.add(num)
        ordered.append(step)

    for s in steps:
        visit(s)

    return ordered
