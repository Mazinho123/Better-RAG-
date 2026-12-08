"""
Stage 4 — Evidence Chain Builder.

Takes per-step retrieval results and the reasoning pattern,
then restructures chunks into a logical evidence chain grouped
by sub-question / claim rather than raw relevance score.
"""
import logging
import os

from config import CONTEXT_TOKEN_BUDGET
from layer2_retrieval.context_packer import count_tokens, pack_context

logger = logging.getLogger(__name__)


def build_evidence_chain(
    step_results: list[dict],
    reasoning_pattern: str,
    synthesis_instruction: str = "",
    token_budget: int = CONTEXT_TOKEN_BUDGET,
) -> dict:
    """
    Organise retrieval results into a structured evidence chain.

    Args:
        step_results: Output from retrieve_stepwise()
            [{step, query, mechanism, chunks, context}]
        reasoning_pattern: From Stage 1 (direct_lookup, comparison, etc.)
        synthesis_instruction: How to combine the evidence
        token_budget: Max tokens for the final context

    Returns:
        {
            "evidence_chain": str,       # formatted context for the LLM
            "chain_steps": [             # structured metadata
                {
                    "step": int,
                    "query": str,
                    "chunk_count": int,
                    "chunks": list[dict]
                }
            ],
            "all_chunks": list[dict],    # flat list with citation_num assigned
            "total_chunks": int,
            "pattern": str
        }
    """
    if not step_results:
        return _empty_chain(reasoning_pattern)

    # ── Strategy depends on reasoning pattern ───────────────
    if reasoning_pattern in ("comparison",):
        return _build_grouped_chain(step_results, reasoning_pattern, token_budget)
    elif reasoning_pattern in ("multi_hop_chain", "temporal"):
        return _build_sequential_chain(step_results, reasoning_pattern, token_budget)
    else:
        return _build_relevance_chain(step_results, reasoning_pattern, token_budget)


# ── Chain strategies ────────────────────────────────────────


def _build_grouped_chain(
    step_results: list[dict],
    reasoning_pattern: str,
    token_budget: int,
) -> dict:
    """
    Group evidence by retrieval step (good for comparison queries).
    Each step's chunks are kept together under a group header.
    """
    chain_parts = []
    all_chunks = []
    citation_counter = 0
    total_tokens = 0
    seen: set[str] = set()  # a chunk found by several steps is cited once
    # Every step gets a fair share of the budget, so step 1 cannot crowd out
    # the evidence for later steps (e.g. the second entity in a comparison).
    per_step_budget = _per_step_budget(step_results, token_budget)

    for sr in step_results:
        if not sr["chunks"]:
            continue
        step_tokens = 0

        group_header = f"═══ Evidence Group {sr['step']}: {sr['query'][:80]} ═══\n"
        header_tokens = count_tokens(group_header)

        if total_tokens + header_tokens > token_budget:
            break

        chain_parts.append(group_header)
        total_tokens += header_tokens

        for chunk in sr["chunks"]:
            if chunk["id"] in seen:
                continue
            formatted = _format_chunk(chunk, citation_counter + 1)
            chunk_tokens = count_tokens(formatted)

            if (total_tokens + chunk_tokens > token_budget
                    or step_tokens + chunk_tokens > per_step_budget):
                break
            step_tokens += chunk_tokens
            seen.add(chunk["id"])
            citation_counter += 1

            chain_parts.append(formatted)
            all_chunks.append({**chunk, "citation_num": citation_counter})
            total_tokens += chunk_tokens

    return _assemble_result(chain_parts, step_results, all_chunks, reasoning_pattern)


def _build_sequential_chain(
    step_results: list[dict],
    reasoning_pattern: str,
    token_budget: int,
) -> dict:
    """
    Chain evidence sequentially (good for multi-hop and temporal).
    Steps are presented in order with explicit link markers.
    """
    chain_parts = []
    all_chunks = []
    citation_counter = 0
    total_tokens = 0
    seen: set[str] = set()  # a chunk found by several steps is cited once
    # Every step gets a fair share of the budget, so step 1 cannot crowd out
    # the evidence for later steps (e.g. the second entity in a comparison).
    per_step_budget = _per_step_budget(step_results, token_budget)

    for i, sr in enumerate(step_results):
        if not sr["chunks"]:
            continue
        step_tokens = 0

        if i > 0:
            link = "\n→ Building on the above, next step:\n"
            chain_parts.append(link)
            total_tokens += count_tokens(link)

        step_header = f"── Step {sr['step']}: {sr['query'][:80]} ──\n"
        chain_parts.append(step_header)
        total_tokens += count_tokens(step_header)

        for chunk in sr["chunks"]:
            if chunk["id"] in seen:
                continue
            formatted = _format_chunk(chunk, citation_counter + 1)
            chunk_tokens = count_tokens(formatted)

            if (total_tokens + chunk_tokens > token_budget
                    or step_tokens + chunk_tokens > per_step_budget):
                break
            step_tokens += chunk_tokens
            seen.add(chunk["id"])
            citation_counter += 1

            chain_parts.append(formatted)
            all_chunks.append({**chunk, "citation_num": citation_counter})
            total_tokens += chunk_tokens

    return _assemble_result(chain_parts, step_results, all_chunks, reasoning_pattern)


def _build_relevance_chain(
    step_results: list[dict],
    reasoning_pattern: str,
    token_budget: int,
) -> dict:
    """
    Default: merge all chunks by relevance score and pack.
    Best for direct_lookup, synthesis, aggregation, causal.
    """
    # Collect all chunks, deduplicate
    all_raw = []
    seen = set()
    for sr in step_results:
        for chunk in sr["chunks"]:
            if chunk["id"] not in seen:
                seen.add(chunk["id"])
                all_raw.append(chunk)

    # Sort by rerank score
    all_raw.sort(key=lambda c: c.get("rerank_score", c.get("score", 0)), reverse=True)

    # Use existing context packer
    context, included = pack_context(all_raw, token_budget)

    chain_steps = [
        {
            "step": sr["step"],
            "query": sr["query"],
            "chunk_count": len(sr["chunks"]),
        }
        for sr in step_results
    ]

    return {
        "evidence_chain": context,
        "chain_steps": chain_steps,
        "all_chunks": included,
        "total_chunks": len(included),
        "pattern": reasoning_pattern,
    }


# ── Helpers ─────────────────────────────────────────────────


def _per_step_budget(step_results: list[dict], token_budget: int) -> int:
    non_empty = sum(1 for sr in step_results if sr["chunks"])
    return token_budget // max(1, non_empty)


def _format_chunk(chunk: dict, citation_num: int) -> str:
    """Format a single chunk with a citation marker."""
    source = chunk.get("metadata", {}).get("source", "unknown")
    page = chunk.get("metadata", {}).get("page_num", "")
    title = chunk.get("metadata", {}).get("title", "")

    header_parts = [f"[Source {citation_num}]"]
    if title:
        header_parts.append(f"Title: {title}")
    if source:
        header_parts.append(f"File: {os.path.basename(source)}")
    if page:
        header_parts.append(f"Page: {page}")

    header = " | ".join(header_parts)
    return f"{header}\n{chunk['text']}\n\n"


def _assemble_result(
    chain_parts: list[str],
    step_results: list[dict],
    all_chunks: list[dict],
    reasoning_pattern: str,
) -> dict:
    """Assemble the final evidence chain result dict."""
    chain_steps = [
        {
            "step": sr["step"],
            "query": sr["query"],
            "chunk_count": len(sr["chunks"]),
        }
        for sr in step_results
    ]

    return {
        "evidence_chain": "".join(chain_parts),
        "chain_steps": chain_steps,
        "all_chunks": all_chunks,
        "total_chunks": len(all_chunks),
        "pattern": reasoning_pattern,
    }


def _empty_chain(reasoning_pattern: str) -> dict:
    return {
        "evidence_chain": "",
        "chain_steps": [],
        "all_chunks": [],
        "total_chunks": 0,
        "pattern": reasoning_pattern,
    }
