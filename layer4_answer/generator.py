"""
Generator — polishes the draft answer from the reasoning pass into
a final, presentation-quality response.

If a draft is provided, the generator refines it.
If no draft is available, it generates from scratch (fallback).
"""
import logging

from layer3_agentic.llm_client import llm_call

logger = logging.getLogger(__name__)

POLISH_SYSTEM_PROMPT = """You are a precise, knowledgeable assistant. You are given a draft answer (produced by an internal reasoning step) and the source evidence. Your job is to polish the draft into a clear, well-structured final answer.

CRITICAL RULES:
1. Keep ALL factual claims from the draft — do not invent new information.
2. Preserve ALL [Source N] citation markers from the draft.
3. Improve clarity, structure, and readability.
4. If the draft flagged uncertainties, keep those caveats.
5. Format the answer appropriately for the intent type.
6. Do NOT add information that isn't in the draft or context.

FORMAT GUIDELINES by intent:
- "definition": Clear, concise definition followed by elaboration
- "comparison": Use a structured comparison (bullet points or table)
- "how_to": Numbered steps
- "list": Bullet-pointed list with brief descriptions
- "causal": Clear cause → effect narrative
- "temporal": Chronological narrative
- "factual": Direct, concise answer
- "exploratory": Well-structured overview with sections
"""

GENERATOR_SYSTEM_PROMPT = """You are a precise, knowledgeable assistant that answers questions strictly based on the provided source documents.

CRITICAL RULES:
1. Answer ONLY using information from the provided context. Do NOT use your training knowledge.
2. Use inline citations with [Source N] markers to reference the specific source for each claim.
3. If the context does not contain enough information to answer the question, say: "I don't have enough information in the provided documents to fully answer this question."
4. If only partial information is available, answer what you can and clearly state what is missing.
5. Be precise and factual. Do not speculate or extrapolate beyond the provided context.
6. Structure your answer clearly with paragraphs. Use bullet points for lists.
7. When citing a source, use the exact [Source N] marker format.
"""

PARTIAL_SYSTEM_PROMPT = """You are a precise assistant. The retrieval system found only partial information. Be extra careful.

CRITICAL RULES:
1. Answer ONLY using information from the provided context.
2. Clearly state the limitations of your answer.
3. Use [Source N] citations for every claim.
4. Flag any uncertainty explicitly.
5. Start your answer with a caveat about the limited information available.
"""

ABSTAIN_SENTENCE = "I cannot answer this from the provided documents."

GROUNDED_SYSTEM_PROMPT = f"""You answer questions using ONLY the numbered sources provided.

RULES:
1. Every factual sentence must end with the [Source N] marker(s) that support it.
2. Use only facts stated in the sources. Never use outside knowledge, even if you are sure.
3. If the sources do not contain the answer, reply with exactly: "{ABSTAIN_SENTENCE}"
   Do not guess, and do not answer a related-but-different question.
4. Start with a direct answer in the first sentence, then add at most a few supporting sentences.
"""

OUT_OF_SCOPE_RESPONSE = (
    "I'm a document-based assistant. I can only answer questions about the documents "
    "that have been uploaded to the system. Please ask a question related to your documents, "
    "or upload new documents for me to reference."
)


def generate_answer(
    query: str,
    context: str,
    draft_answer: str = "",
    is_partial: bool = False,
    route: str = "simple",
    reasoning_pattern: str = "direct_lookup",
    intent: str = "factual",
    synthesis_instruction: str = "",
) -> str:
    """
    Generate the final polished answer.

    If a draft_answer is provided (from the reasoning pass), polish it.
    Otherwise, generate from scratch using the context.

    Args:
        query: Original user query
        context: Evidence chain / packed context
        draft_answer: Draft from reasoning pass (Stage 5)
        is_partial: If True, the retrieval was incomplete
        route: Router classification
        reasoning_pattern: From Stage 1
        intent: From Stage 1
        synthesis_instruction: How to combine evidence

    Returns:
        Final answer text with inline citations
    """
    # Handle out-of-scope
    if route == "out_of_scope":
        return OUT_OF_SCOPE_RESPONSE

    # Handle empty context
    if not context.strip():
        return (
            "I couldn't find any relevant information in the uploaded documents "
            "to answer your question. Please make sure relevant documents have been "
            "uploaded, or try rephrasing your question."
        )

    # ── Polish mode: refine the draft ───────────────────────
    if draft_answer and draft_answer.strip():
        return _polish_draft(
            query=query,
            context=context,
            draft_answer=draft_answer,
            reasoning_pattern=reasoning_pattern,
            intent=intent,
            is_partial=is_partial,
        )

    # ── Fallback: generate from scratch ─────────────────────
    return _generate_from_scratch(
        query=query,
        context=context,
        is_partial=is_partial,
        synthesis_instruction=synthesis_instruction,
    )


def generate_grounded(query: str, context: str, stage: str = "generator") -> str:
    """Single-call grounded answer used by the fast path."""
    if not context.strip():
        return ABSTAIN_SENTENCE
    return llm_call(
        system_prompt=GROUNDED_SYSTEM_PROMPT,
        user_prompt=f"Sources:\n{context}\n\nQuestion: {query}",
        temperature=0.0,
        max_tokens=512,
        stage=stage,
    )


def _polish_draft(
    query: str,
    context: str,
    draft_answer: str,
    reasoning_pattern: str,
    intent: str,
    is_partial: bool,
) -> str:
    """Polish a draft answer into a final presentation-quality response."""
    user_message = (
        f"Question: {query}\n"
        f"Intent type: {intent}\n"
        f"Reasoning pattern: {reasoning_pattern}\n\n"
        f"Draft answer to polish:\n{draft_answer}\n\n"
        f"Source evidence:\n{context}"
    )

    if is_partial:
        user_message = (
            "NOTE: The retrieval was incomplete. Preserve any caveats "
            "from the draft and add a disclaimer.\n\n" + user_message
        )

    answer = llm_call(
        system_prompt=POLISH_SYSTEM_PROMPT,
        user_prompt=user_message,
        temperature=0.1,
        stage="generator",
    )

    logger.info(
        f"Polished answer: {len(answer)} chars "
        f"(pattern={reasoning_pattern}, intent={intent})"
    )
    return answer


def _generate_from_scratch(
    query: str,
    context: str,
    is_partial: bool,
    synthesis_instruction: str,
) -> str:
    """Fallback: generate answer from context without a draft."""
    system_prompt = PARTIAL_SYSTEM_PROMPT if is_partial else GENERATOR_SYSTEM_PROMPT

    user_message = f"Question: {query}\n\n"
    if synthesis_instruction:
        user_message += f"Synthesis instruction: {synthesis_instruction}\n\n"
    user_message += f"Context:\n{context}"

    answer = llm_call(
        system_prompt=system_prompt,
        user_prompt=user_message,
        temperature=0.1,
        stage="generator",
    )

    logger.info(f"Generated answer from scratch: {len(answer)} chars, partial={is_partial}")
    return answer
