"""
Citation extractor — maps [Source N] markers in the answer to source chunks.
"""
import logging
import os
import re

logger = logging.getLogger(__name__)

# Models cite in many styles: 【Source 1】 (gpt-oss), (Source 2), [Sources 1, 3],
# [Source 1, Source 4], [source 2], ［Source 5］ ...
_CITE_GROUP_RE = re.compile(
    r"[\[【［(（]\s*sources?\s*(\d+(?:\s*(?:,|and|&|;)\s*(?:sources?\s*)?\d+)*)\s*[\]】］)）]",
    re.IGNORECASE,
)


def normalize_citations(text: str) -> str:
    """Rewrite every citation style to canonical ``[Source N]`` markers."""
    def repl(m: re.Match) -> str:
        return "".join(f"[Source {n}]" for n in re.findall(r"\d+", m.group(1)))

    # Some models append line ranges even though the prompt identifies sources by number.
    text = re.sub(r"【(\d+)†L\d+(?:[-–]L?\d+)?】", r"[Source \1]", text or "")
    return _CITE_GROUP_RE.sub(repl, text)


def extract_citations(answer: str, included_chunks: list[dict]) -> list[dict]:
    """
    Parse [Source N] markers from the generated answer and map them
    to the corresponding source chunks.

    Args:
        answer: Generated answer with [Source N] markers
        included_chunks: Chunks used in context, each with citation_num

    Returns:
        List of citation objects:
        [{
            "marker": "[Source 1]",
            "citation_num": 1,
            "source_file": str,
            "page": str/int,
            "title": str,
            "text_preview": str (first 200 chars of chunk)
        }]
    """
    # Find all [Source N] markers in the answer
    markers = set(re.findall(r'\[Source (\d+)\]', answer))

    if not markers:
        logger.debug("No citation markers found in answer")
        return []

    # Build a lookup from citation_num to chunk
    chunk_lookup = {}
    for chunk in included_chunks:
        cnum = chunk.get("citation_num")
        if cnum is not None:
            chunk_lookup[cnum] = chunk

    citations = []
    for marker_num_str in sorted(markers, key=int):
        marker_num = int(marker_num_str)
        chunk = chunk_lookup.get(marker_num)

        if chunk:
            metadata = chunk.get("metadata", {})
            source = metadata.get("source", "unknown")
            citations.append({
                "marker": f"[Source {marker_num}]",
                "citation_num": marker_num,
                "source_file": os.path.basename(source),
                "source_path": source,
                "page": metadata.get("page_num", ""),
                "title": metadata.get("title", ""),
                "text_preview": chunk.get("text", "")[:200].strip(),
            })
        else:
            logger.warning(f"Citation marker [Source {marker_num}] has no matching chunk")
            citations.append({
                "marker": f"[Source {marker_num}]",
                "citation_num": marker_num,
                "source_file": "unknown",
                "source_path": "",
                "page": "",
                "title": "",
                "text_preview": "(Source not found)",
            })

    logger.info(f"Extracted {len(citations)} citations from answer")
    return citations
