"""
Stage 1 — Query Decomposition & Reasoning Type Identification.

Single LLM call that:
  1. Classifies route (simple / complex / multi_hop / out_of_scope)
  2. Detects intent (definition, comparison, how-to, list, causal, etc.)
  3. Identifies reasoning pattern (direct_lookup, comparison, causal, aggregation, temporal, multi_hop_chain, synthesis)
  4. Extracts entities and constraints
  5. Generates optimized search queries
"""
import logging

from layer3_agentic.llm_client import llm_json_call

logger = logging.getLogger(__name__)

ROUTER_SYSTEM_PROMPT = """You are a query analyser for a RAG system. Given a user question, perform a thorough decomposition.

Return a JSON object with ALL of these fields:
{
    "route": "simple" | "complex" | "multi_hop" | "out_of_scope",
    "intent": "definition" | "comparison" | "how_to" | "list" | "causal" | "temporal" | "factual" | "exploratory",
    "reasoning_pattern": "direct_lookup" | "comparison" | "causal" | "aggregation" | "temporal" | "multi_hop_chain" | "synthesis",
    "entities": ["entity1", "entity2"],
    "constraints": {
        "temporal": "any time constraint mentioned or null",
        "scope": "any scope limitation or null",
        "domain": "specific domain or null"
    },
    "reasoning": "brief explanation of your analysis",
    "search_queries": ["optimized search query 1", "..."]
}

ROUTE classification:
- "simple": Direct factual question answerable from a single section. Generate 1 search query.
- "complex": Requires synthesis from multiple sections/documents. Generate 2-3 search queries.
- "multi_hop": Requires multi-step reasoning (find X → use X to find Y). Generate 2-4 search queries.
- "out_of_scope": Greeting, chitchat, or clearly unrelated to documents. Generate 0 search queries.

INTENT — what kind of answer the user expects:
- "definition": Asking what something is
- "comparison": Asking to compare/contrast items
- "how_to": Asking for steps or procedures
- "list": Asking for a list of items
- "causal": Asking why something happens
- "temporal": Asking about when/timeline
- "factual": Asking for a specific fact
- "exploratory": Open-ended exploration

REASONING PATTERN — the logical pattern required:
- "direct_lookup": Answer is directly stated in a single chunk
- "comparison": Need to retrieve info about multiple items and compare
- "causal": Need to find cause-effect relationships
- "aggregation": Need to collect and aggregate information from many chunks
- "temporal": Need to reason about time-ordered events
- "multi_hop_chain": Step-by-step reasoning where each step depends on the previous
- "synthesis": Combine information from different sources into a coherent whole

Always rewrite the user's query into optimized search queries for both vector and keyword search.
"""


def analyse_query(query: str) -> dict:
    """
    Decompose a user query and identify its reasoning type.

    Returns:
        {
            "route": str,
            "intent": str,
            "reasoning_pattern": str,
            "entities": list[str],
            "constraints": dict,
            "reasoning": str,
            "search_queries": list[str]
        }
    """
    try:
        result = llm_json_call(
            system_prompt=ROUTER_SYSTEM_PROMPT,
            user_prompt=f"User query: {query}",
            temperature=0.0,
            stage="router",
        )

        # ── Validate route ──────────────────────────────────
        valid_routes = {"simple", "complex", "multi_hop", "out_of_scope"}
        if result.get("route") not in valid_routes:
            result["route"] = "simple"

        # ── Validate intent ─────────────────────────────────
        valid_intents = {"definition", "comparison", "how_to", "list", "causal", "temporal", "factual", "exploratory"}
        if result.get("intent") not in valid_intents:
            result["intent"] = "factual"

        # ── Validate reasoning pattern ──────────────────────
        valid_patterns = {
            "direct_lookup", "comparison", "causal", "aggregation",
            "temporal", "multi_hop_chain", "synthesis",
        }
        if result.get("reasoning_pattern") not in valid_patterns:
            result["reasoning_pattern"] = "direct_lookup"

        # ── Ensure entities and constraints exist ───────────
        if not isinstance(result.get("entities"), list):
            result["entities"] = []
        if not isinstance(result.get("constraints"), dict):
            result["constraints"] = {}

        # ── Ensure search_queries exist ─────────────────────
        if not result.get("search_queries"):
            result["search_queries"] = [query]

        logger.info(
            f"Query analysis: route={result['route']}, intent={result['intent']}, "
            f"pattern={result['reasoning_pattern']}, "
            f"entities={result['entities']}, queries={len(result['search_queries'])}"
        )
        return result

    except Exception as e:
        logger.warning(f"Query analysis failed, using defaults: {e}")
        return {
            "route": "simple",
            "intent": "factual",
            "reasoning_pattern": "direct_lookup",
            "entities": [],
            "constraints": {},
            "reasoning": f"Analysis failed ({e}), using defaults",
            "search_queries": [query],
        }
