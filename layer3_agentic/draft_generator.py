"""
Draft Generator — generates a hypothetical answer before retrieval (HyDE pattern).
The draft helps create better search queries by expressing what a good answer might look like.
"""
import logging
from layer3_agentic.llm_client import llm_call, llm_json_call

logger = logging.getLogger(__name__)

DRAFT_SYSTEM_PROMPT = """You are a document assistant. Given a user's question, write a SHORT hypothetical answer (2-4 sentences) that guesses what the answer might look like based on the question alone.

This draft will be used to improve search queries, NOT shown to the user. So:
- Write as if you found the answer in a document
- Use specific language and terms that would appear in a real document
- Don't hedge or say "I don't know" — just guess plausibly
- Keep it concise (2-4 sentences maximum)
"""

REFINE_SYSTEM_PROMPT = """You are a search query optimizer. Given a user's question, a hypothetical draft answer, and optionally conversation history, generate optimized search queries.

Return a JSON object:
{
    "refined_queries": ["query1", "query2", "query3"],
    "key_concepts": ["concept1", "concept2"],
    "reasoning": "Why these queries will find the right information"
}

Rules:
- Generate 2-4 search queries optimized for both semantic and keyword search
- Extract key concepts/entities from both the question and the draft
- If conversation history is provided, resolve pronouns ("it", "that", "they") to their actual referents
- Make queries specific and searchable
"""


def generate_draft(query: str, conversation_history: str = "") -> str:
    """
    Generate a hypothetical draft answer (HyDE pattern).
    This draft is used to improve retrieval, not shown to the user.

    Args:
        query: User's question
        conversation_history: Recent conversation context

    Returns:
        A hypothetical short answer
    """
    user_msg = ""
    if conversation_history:
        user_msg += f"Conversation so far:\n{conversation_history}\n\n"
    user_msg += f"User's question: {query}"

    try:
        draft = llm_call(
            system_prompt=DRAFT_SYSTEM_PROMPT,
            user_prompt=user_msg,
            temperature=0.3,
            max_tokens=200,
        )
        logger.info(f"Draft generated: {draft[:100]}...")
        return draft

    except Exception as e:
        logger.warning(f"Draft generation failed: {e}")
        return ""


def refine_queries_from_draft(
    query: str,
    draft: str,
    conversation_history: str = "",
) -> dict:
    """
    Use the draft answer to generate refined, more specific search queries.

    Args:
        query: Original user question
        draft: Hypothetical draft answer
        conversation_history: Recent conversation for context

    Returns:
        {
            "refined_queries": list[str],
            "key_concepts": list[str],
            "reasoning": str
        }
    """
    user_msg = ""
    if conversation_history:
        user_msg += f"Conversation history:\n{conversation_history}\n\n"
    user_msg += f"User question: {query}\n\n"
    user_msg += f"Hypothetical draft answer: {draft}\n"

    try:
        result = llm_json_call(
            system_prompt=REFINE_SYSTEM_PROMPT,
            user_prompt=user_msg,
            temperature=0.1,
        )

        if "refined_queries" not in result or not result["refined_queries"]:
            result["refined_queries"] = [query]

        logger.info(
            f"Refined {len(result['refined_queries'])} queries from draft. "
            f"Concepts: {result.get('key_concepts', [])}"
        )
        return result

    except Exception as e:
        logger.warning(f"Query refinement failed: {e}")
        return {
            "refined_queries": [query],
            "key_concepts": [],
            "reasoning": f"Refinement failed: {e}",
        }
