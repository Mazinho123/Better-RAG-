"""
Stage 2 — Retrieval Planner (Mechanism-aware).

Creates an ordered retrieval plan for ANY query (not just complex ones).
Each step carries mechanism hints so the retriever knows whether to lean
on vector search, keyword search, or both.
"""
import logging

from layer2_retrieval.filters import validate_filter
from layer3_agentic.llm_client import llm_json_call

logger = logging.getLogger(__name__)

PLANNER_SYSTEM_PROMPT = """You are a retrieval planner for a RAG system. Given a user question, its reasoning pattern, and extracted entities, create a retrieval plan.

Return a JSON object:
{
    "steps": [
        {
            "step": 1,
            "description": "What to find",
            "search_query": "optimized search query",
            "mechanism": "balanced" | "vector_heavy" | "keyword_heavy",
            "depends_on": null or step number,
            "metadata_filter": null or {"key": "value"}
        }
    ],
    "synthesis_instruction": "How to combine results from all steps to build the answer"
}

MECHANISM selection:
- "vector_heavy": Use when the query is conceptual, semantic, or needs paraphrasing. Weight: 80% vector, 20% BM25.
- "keyword_heavy": Use when looking for specific terms, names, identifiers, or exact phrases. Weight: 20% vector, 80% BM25.
- "balanced": Default. Weight: 60% vector, 40% BM25.

DEPENDS_ON: Set to a step number if this step requires information retrieved in a previous step. For example, if step 2 needs to find details about an entity discovered in step 1.

Rules:
- For "direct_lookup" reasoning: 1 step is usually enough
- For "comparison": 1 step per item being compared
- For "multi_hop_chain": steps in dependency order
- For "synthesis" or "aggregation": multiple independent steps
- Keep plans concise: 1-4 steps maximum
- Make search queries specific and searchable
"""


def create_retrieval_plan(
    query: str,
    reasoning_pattern: str,
    entities: list[str],
    search_queries: list[str],
) -> dict:
    """
    Create a mechanism-aware retrieval plan.

    Args:
        query: Original user query
        reasoning_pattern: From Stage 1 (direct_lookup, comparison, etc.)
        entities: Key entities from Stage 1
        search_queries: Pre-generated search queries from Stage 1

    Returns:
        {
            "steps": [{step, description, search_query, mechanism, depends_on, metadata_filter}],
            "synthesis_instruction": str
        }
    """
    try:
        user_msg = (
            f"User question: {query}\n"
            f"Reasoning pattern: {reasoning_pattern}\n"
            f"Entities: {entities}\n"
            f"Pre-generated search queries: {search_queries}\n"
        )

        result = llm_json_call(
            system_prompt=PLANNER_SYSTEM_PROMPT,
            user_prompt=user_msg,
            temperature=0.0,
            stage="planner",
        )

        # ── Validate steps ──────────────────────────────────
        if "steps" not in result or not result["steps"]:
            result["steps"] = _default_steps(search_queries)

        for step in result["steps"]:
            # Ensure mechanism is valid
            if step.get("mechanism") not in ("balanced", "vector_heavy", "keyword_heavy"):
                step["mechanism"] = "balanced"
            # Ensure depends_on is valid
            if not isinstance(step.get("depends_on"), int):
                step["depends_on"] = None
            # Ensure search_query exists
            if not step.get("search_query"):
                step["search_query"] = query
            # Planner-invented filters are untrusted: keep only whitelisted keys
            step["metadata_filter"] = validate_filter(step.get("metadata_filter"))

        # Steps must have unique integer ids for dependency ordering
        for i, step in enumerate(result["steps"]):
            if not isinstance(step.get("step"), int):
                step["step"] = i + 1
        result["steps"] = result["steps"][:4]

        if "synthesis_instruction" not in result:
            result["synthesis_instruction"] = (
                "Synthesize the findings from all steps into a comprehensive answer."
            )

        logger.info(
            f"Retrieval plan: {len(result['steps'])} steps for "
            f"pattern={reasoning_pattern}"
        )
        return result

    except Exception as e:
        logger.warning(f"Retrieval planner failed, using defaults: {e}")
        return {
            "steps": _default_steps(search_queries),
            "synthesis_instruction": "Answer directly from the retrieved context.",
        }


def _default_steps(search_queries: list[str]) -> list[dict]:
    """Build a default plan from the pre-generated search queries."""
    return [
        {
            "step": i + 1,
            "description": f"Search for: {q}",
            "search_query": q,
            "mechanism": "balanced",
            "depends_on": None,
            "metadata_filter": None,
        }
        for i, q in enumerate(search_queries)
    ]
