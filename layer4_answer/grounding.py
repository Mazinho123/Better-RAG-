"""
Claim-level grounding — checks every answer sentence against the evidence it
cites using a local NLI (natural language inference) cross-encoder.

Why NLI instead of asking the LLM "is this supported?":
  * it costs zero API calls and runs in tens of milliseconds;
  * it scores each claim against the specific chunk it cites, rather than
    producing one self-reported ratio for the whole answer;
  * its output is a probability, which makes a usable calibration feature.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

import numpy as np

from config import NLI_MODEL, NLI_SUPPORT_THRESHOLD

logger = logging.getLogger(__name__)

_nli = None
_label_idx: dict[str, int] = {}

CITATION_RE = re.compile(r"\[Source\s+(\d+)\]", re.IGNORECASE)

# Phrases that mark an answer (or sentence) as an explicit refusal to answer
ABSTENTION_PATTERNS = [
    r"cannot answer this from the provided documents",
    r"(?:do not|don't|does not|doesn't) (?:have|contain|provide|include|mention|specify|state)"
    r"[^.]{0,80}(?:information|details|enough|context|answer)",
    r"(?:not|no) enough (?:information|context|evidence)",
    r"insufficient (?:information|context|evidence)",
    r"(?:unable|not able) to (?:answer|determine|find)",
    r"(?:no|not any) (?:relevant )?information (?:about|on|regarding)",
    r"(?:is|are) not (?:mentioned|stated|provided|specified) in the (?:provided |given )?"
    r"(?:documents|context|sources)",
    r"i couldn't find any relevant information",
]
_ABSTENTION_RE = re.compile("|".join(ABSTENTION_PATTERNS), re.IGNORECASE)


def is_abstention(text: str) -> bool:
    """True if the text explicitly declines to answer for lack of evidence."""
    return bool(_ABSTENTION_RE.search(text or ""))


def _get_nli():
    global _nli
    if _nli is None:
        from sentence_transformers import CrossEncoder

        _nli = CrossEncoder(NLI_MODEL)
        id2label = _nli.model.config.id2label
        for idx, label in id2label.items():
            _label_idx[label.lower()] = int(idx)
        if "entailment" not in _label_idx:
            raise ValueError(f"NLI model {NLI_MODEL} has no 'entailment' label: {id2label}")
    return _nli


@dataclass
class ClaimCheck:
    claim: str
    cited: list[int]
    entailment: float
    contradiction: float

    @property
    def supported(self) -> bool:
        return self.entailment >= NLI_SUPPORT_THRESHOLD


@dataclass
class GroundingReport:
    claims: list[ClaimCheck] = field(default_factory=list)
    abstained: bool = False

    @property
    def n_claims(self) -> int:
        return len(self.claims)

    @property
    def support_rate(self) -> float:
        if not self.claims:
            return 0.0
        return sum(c.supported for c in self.claims) / len(self.claims)

    @property
    def min_support(self) -> float:
        return min((c.entailment for c in self.claims), default=0.0)

    @property
    def mean_support(self) -> float:
        return float(np.mean([c.entailment for c in self.claims])) if self.claims else 0.0

    @property
    def max_contradiction(self) -> float:
        return max((c.contradiction for c in self.claims), default=0.0)

    @property
    def citation_coverage(self) -> float:
        if not self.claims:
            return 0.0
        return sum(bool(c.cited) for c in self.claims) / len(self.claims)

    def summary(self) -> dict:
        return {
            "n_claims": self.n_claims,
            "support_rate": round(self.support_rate, 4),
            "min_support": round(self.min_support, 4),
            "mean_support": round(self.mean_support, 4),
            "max_contradiction": round(self.max_contradiction, 4),
            "citation_coverage": round(self.citation_coverage, 4),
            "abstained": self.abstained,
            "claims": [
                {
                    "claim": c.claim,
                    "cited_sources": c.cited,
                    "entailment": round(c.entailment, 4),
                    "contradiction": round(c.contradiction, 4),
                    "supported": c.supported,
                }
                for c in self.claims
            ],
        }


def split_claims(answer: str) -> list[tuple[str, list[int]]]:
    """
    Split an answer into checkable claims (sentences / bullet items), each paired
    with the citation numbers it carries. Refusal sentences and headings are skipped.
    """
    text = re.sub(r"[*_#`>|]+", " ", answer or "")
    pieces: list[str] = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-•]|\d+[.)])\s+", "", line).strip()
        if line:
            pieces.extend(re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[])", line))

    claims: list[tuple[str, list[int]]] = []
    for piece in pieces:
        cited = sorted({int(n) for n in CITATION_RE.findall(piece)})
        clean = re.sub(r"\s+", " ", CITATION_RE.sub("", piece)).strip(" .;:,")
        if len(clean.split()) < 3 or clean.endswith(":") or is_abstention(clean):
            continue
        # "He was born in Dijon" is uncheckable alone: carry the previous claim
        # (and its citations) along so the pronoun can be resolved.
        if claims and _PRONOUN_START.match(clean):
            prev, prev_cited = claims[-1]
            clean = f"{prev}. {clean}"
            cited = sorted(set(cited) | set(prev_cited))
        claims.append((clean, cited))
    return claims


_PRONOUN_START = re.compile(
    r"^(?:he|she|it|they|his|her|its|their|this|these|those|that)\b", re.IGNORECASE
)


def check_grounding(answer: str, included_chunks: list[dict], max_premises: int = 6) -> GroundingReport:
    """
    Score each claim in ``answer`` against its cited chunks (or, if it cites
    nothing valid, against the top retrieved chunks). A claim's score is its
    best entailment probability over its candidate premises.
    """
    report = GroundingReport(abstained=is_abstention(answer))
    claims = split_claims(answer)
    if not claims or not included_chunks:
        return report

    by_num = {c.get("citation_num"): c for c in included_chunks if c.get("citation_num") is not None}
    fallback = included_chunks[:max_premises]

    # Multi-hop claims combine facts from several chunks ("X, who designed Y,
    # was born in Z"), so besides each chunk alone we also test joined premises:
    # all cited chunks together, and the top retrieved chunks together.
    joined_top = "\n".join(c["text"] for c in included_chunks[:3])

    pairs, owners = [], []
    for ci, (claim, cited) in enumerate(claims):
        cited_chunks = [by_num[n] for n in cited if n in by_num]
        premises = [c["text"] for c in (cited_chunks or fallback)[:max_premises]]
        if len(cited_chunks) > 1:
            premises.append("\n".join(c["text"] for c in cited_chunks))
        premises.append(joined_top)
        for premise in dict.fromkeys(premises):  # dedupe, keep order
            pairs.append((premise, claim))
            owners.append(ci)

    model = _get_nli()
    logits = np.asarray(model.predict(pairs, show_progress_bar=False, batch_size=32))
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    ent_i, con_i = _label_idx["entailment"], _label_idx.get("contradiction")

    best_ent = np.zeros(len(claims))
    best_con = np.zeros(len(claims))
    for row, ci in zip(probs, owners):
        best_ent[ci] = max(best_ent[ci], row[ent_i])
        if con_i is not None:
            best_con[ci] = max(best_con[ci], row[con_i])

    valid = set(by_num)
    report.claims = [
        ClaimCheck(claim=claim, cited=[n for n in cited if n in valid],
                   entailment=float(best_ent[i]), contradiction=float(best_con[i]))
        for i, (claim, cited) in enumerate(claims)
    ]
    return report
