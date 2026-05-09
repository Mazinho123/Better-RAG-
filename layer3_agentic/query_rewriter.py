"""
Query rewriter — rewrites failed queries to improve retrieval.
"""
import logging
from layer3_agentic.llm_client import llm_json_call

logger = logging.getLogger(__name__)

REWRITER_SYSTEM_PROMPT = """You are a query rewriter for a RAG system. The initial search didn't find sufficient information. Your job is to rewrite the query to improve retrieval.

Given the original query, judge feedback, and the current search query, generate improved search queries.

Return a JSON object:
{
    "rewritten_queries": ["improved query 1", "improved query 2"],
    "strategy": "Description of what you changed and why"
}

Rewriting strategies:
1. Expand acronyms and abbreviations
2. Add synonyms or related terms
3. Make implicit questions explicit
4. Break compound questions into simpler parts
5. Use more specific or more general terms
6. Try different phrasings

Generate 1-3 rewritten queries.
"""


def rewrite_query(
    original_query: str,
    judge_feedback: dict,
    previous_queries: list[str] | None = None,
) -> dict:
    """
    Rewrite a query to improve retrieval based on judge feedback.

    Returns:
        {
            "rewritten_queries": list[str],
            "strategy": str
        }
    """
    try:
        context = f"Original query: {original_query}\n"
        context += f"Judge verdict: {judge_feedback.get('verdict', 'unknown')}\n"
        context += f"Missing info: {judge_feedback.get('missing_info', 'unknown')}\n"

        if judge_feedback.get("suggested_rewrite"):
            context += f"Judge suggested rewrite: {judge_feedback['suggested_rewrite']}\n"

        if previous_queries:
            context += f"Previous failed queries: {', '.join(previous_queries)}\n"
            context += "Do NOT repeat these queries. Try a different approach.\n"

        result = llm_json_call(
            system_prompt=REWRITER_SYSTEM_PROMPT,
            user_prompt=context,
            temperature=0.3,  # Slightly creative for diverse rewrites
        )

        if "rewritten_queries" not in result or not result["rewritten_queries"]:
            # Use judge's suggestion or original query
            result["rewritten_queries"] = [
                judge_feedback.get("suggested_rewrite", original_query)
            ]

        logger.info(
            f"Rewriter: generated {len(result['rewritten_queries'])} rewrites. "
            f"Strategy: {result.get('strategy', 'N/A')[:80]}"
        )
        return result

    except Exception as e:
        logger.warning(f"Rewriter failed: {e}")
        return {
            "rewritten_queries": [original_query],
            "strategy": f"Rewriter failed ({e}), using original query",
        }
