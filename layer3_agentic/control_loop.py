"""
Control Loop — orchestrates the full 8-stage pipeline.

  User Query
      ↓
  1. Query + Reasoning Type   (router.analyse_query)
      ↓
  2. Retrieval Planner        (planner.create_retrieval_plan)
      ↓
  3. Step-wise Retrieval      (retriever_agent.retrieve_stepwise)
      ↓
  4. Evidence Chain Builder   (evidence_chain.build_evidence_chain)
      ↓
  5. LLM Reasoning            (reasoning_pass.run_reasoning_pass)
      ↓
  6. Gap Detection            (judge.detect_gaps)
      ↓                ↺ loop back to 2 on gap
  7. → Final Answer (handled by response_builder)
"""
import logging
from dataclasses import dataclass, field

from config import MAX_RETRIES
from layer3_agentic.router import analyse_query
from layer3_agentic.planner import create_retrieval_plan
from layer3_agentic.retriever_agent import retrieve_stepwise
from layer3_agentic.evidence_chain import build_evidence_chain
from layer3_agentic.reasoning_pass import run_reasoning_pass
from layer3_agentic.judge import detect_gaps

logger = logging.getLogger(__name__)


@dataclass
class ControlState:
    """Tracks the state of the full pipeline across all stages."""

    # ── Input ───────────────────────────────────────────────
    original_query: str

    # ── Stage 1: Query Analysis ─────────────────────────────
    route: str = "simple"
    route_reasoning: str = ""
    intent: str = "factual"
    reasoning_pattern: str = "direct_lookup"
    entities: list[str] = field(default_factory=list)
    constraints: dict = field(default_factory=dict)

    # ── Stage 2: Retrieval Plan ─────────────────────────────
    plan_steps: list[dict] = field(default_factory=list)
    synthesis_instruction: str = ""

    # ── Stage 3: Step-wise Retrieval ────────────────────────
    step_results: list[dict] = field(default_factory=list)

    # ── Stage 4: Evidence Chain ─────────────────────────────
    evidence_chain: str = ""
    chain_steps: list[dict] = field(default_factory=list)
    included_chunks: list[dict] = field(default_factory=list)

    # ── Stage 5: LLM Reasoning ─────────────────────────────
    draft_answer: str = ""
    reasoning_trace: list[dict] = field(default_factory=list)
    key_claims: list[str] = field(default_factory=list)
    confidence_notes: str = ""

    # ── Stage 6: Gap Detection ──────────────────────────────
    gap_verdict: str = ""
    gap_confidence: float = 0.0
    reasoning_gaps: list[dict] = field(default_factory=list)
    gap_reasoning: str = ""

    # ── Control ─────────────────────────────────────────────
    retries: int = 0
    all_queries_tried: list[str] = field(default_factory=list)
    is_partial: bool = False

    # ── Backward compat aliases ─────────────────────────────
    @property
    def context(self) -> str:
        return self.evidence_chain

    @property
    def judge_verdict(self) -> str:
        return self.gap_verdict

    @property
    def judge_confidence(self) -> float:
        return self.gap_confidence

    @property
    def judge_reasoning(self) -> str:
        return self.gap_reasoning


def run_control_loop(query: str) -> ControlState:
    """
    Execute the full 8-stage pipeline with gap-detection retry loop.

    Returns:
        ControlState with all stage outputs populated.
    """
    state = ControlState(original_query=query)

    # ══════════════════════════════════════════════════════════
    # Stage 1 — Query + Reasoning Type
    # ══════════════════════════════════════════════════════════
    logger.info(f"═══ Stage 1: Query Analysis ═══  '{query[:60]}...'")
    analysis = analyse_query(query)

    state.route = analysis["route"]
    state.route_reasoning = analysis.get("reasoning", "")
    state.intent = analysis["intent"]
    state.reasoning_pattern = analysis["reasoning_pattern"]
    state.entities = analysis.get("entities", [])
    state.constraints = analysis.get("constraints", {})
    search_queries = analysis.get("search_queries", [query])
    state.all_queries_tried.extend(search_queries)

    # Short-circuit for out-of-scope
    if state.route == "out_of_scope":
        state.gap_verdict = "out_of_scope"
        return state

    # ══════════════════════════════════════════════════════════
    # Stages 2–6 with retry loop
    # ══════════════════════════════════════════════════════════
    _run_pipeline_stages(state, search_queries)

    # ── Retry loop on gap detection ─────────────────────────
    while (
        state.gap_verdict in ("has_gaps", "insufficient")
        and state.retries < MAX_RETRIES
    ):
        state.retries += 1
        logger.info(
            f"═══ Retry {state.retries}/{MAX_RETRIES} ═══  "
            f"verdict={state.gap_verdict}, gaps={len(state.reasoning_gaps)}"
        )

        # Get refined queries from gap detection
        retry_rec = _extract_retry_queries(state)
        if retry_rec:
            state.all_queries_tried.extend(retry_rec)
            search_queries = retry_rec
        else:
            # Fallback: use original query
            search_queries = [query]

        # Re-run stages 2–6 with refined queries
        _run_pipeline_stages(state, search_queries)

        if state.gap_verdict == "sufficient":
            break

    # ── Mark partial if retries exhausted ───────────────────
    if state.gap_verdict != "sufficient" and state.retries >= MAX_RETRIES:
        state.is_partial = True
        logger.warning(
            f"Pipeline exhausted {MAX_RETRIES} retries. "
            f"Final verdict: {state.gap_verdict}"
        )

    logger.info(
        f"═══ Pipeline complete ═══  "
        f"verdict={state.gap_verdict}, chunks={len(state.included_chunks)}, "
        f"retries={state.retries}"
    )
    return state


def _run_pipeline_stages(state: ControlState, search_queries: list[str]):
    """Execute stages 2–6 of the pipeline."""

    # ══════════════════════════════════════════════════════════
    # Stage 2 — Retrieval Planner
    # ══════════════════════════════════════════════════════════
    logger.info("═══ Stage 2: Retrieval Planning ═══")
    plan = create_retrieval_plan(
        query=state.original_query,
        reasoning_pattern=state.reasoning_pattern,
        entities=state.entities,
        search_queries=search_queries,
    )
    state.plan_steps = plan.get("steps", [])
    state.synthesis_instruction = plan.get("synthesis_instruction", "")

    # ══════════════════════════════════════════════════════════
    # Stage 3 — Step-wise Retrieval
    # ══════════════════════════════════════════════════════════
    logger.info("═══ Stage 3: Step-wise Retrieval ═══")
    state.step_results = retrieve_stepwise(state.plan_steps)

    # Merge new chunks with existing (on retries)
    if state.retries > 0 and state.included_chunks:
        _merge_step_results(state)

    # ══════════════════════════════════════════════════════════
    # Stage 4 — Evidence Chain Builder
    # ══════════════════════════════════════════════════════════
    logger.info("═══ Stage 4: Evidence Chain Builder ═══")
    chain_result = build_evidence_chain(
        step_results=state.step_results,
        reasoning_pattern=state.reasoning_pattern,
        synthesis_instruction=state.synthesis_instruction,
    )
    state.evidence_chain = chain_result["evidence_chain"]
    state.chain_steps = chain_result["chain_steps"]
    state.included_chunks = chain_result["all_chunks"]

    # ══════════════════════════════════════════════════════════
    # Stage 5 — LLM Reasoning Pass
    # ══════════════════════════════════════════════════════════
    logger.info("═══ Stage 5: LLM Reasoning Pass ═══")
    reasoning = run_reasoning_pass(
        query=state.original_query,
        evidence_chain=state.evidence_chain,
        reasoning_pattern=state.reasoning_pattern,
        intent=state.intent,
        synthesis_instruction=state.synthesis_instruction,
    )
    state.draft_answer = reasoning["draft_answer"]
    state.reasoning_trace = reasoning["reasoning_trace"]
    state.key_claims = reasoning["key_claims"]
    state.confidence_notes = reasoning["confidence_notes"]

    # ══════════════════════════════════════════════════════════
    # Stage 6 — Gap Detection
    # ══════════════════════════════════════════════════════════
    logger.info("═══ Stage 6: Gap Detection ═══")
    gap_result = detect_gaps(
        query=state.original_query,
        evidence_chain=state.evidence_chain,
        draft_answer=state.draft_answer,
        reasoning_trace=state.reasoning_trace,
        key_claims=state.key_claims,
    )
    state.gap_verdict = gap_result["verdict"]
    state.gap_confidence = gap_result["confidence"]
    state.reasoning_gaps = gap_result.get("reasoning_gaps", [])
    state.gap_reasoning = gap_result.get("overall_reasoning", "")


def _extract_retry_queries(state: ControlState) -> list[str]:
    """Extract refined queries from gap detection results for retry."""
    queries = []

    # From gap detection retry recommendation
    for gap in state.reasoning_gaps:
        q = gap.get("suggested_query")
        if q and q not in state.all_queries_tried:
            queries.append(q)

    return queries[:3]  # Cap at 3 retry queries


def _merge_step_results(state: ControlState):
    """On retries, merge new step results with previous chunks."""
    existing_ids = {c["id"] for c in state.included_chunks}
    for sr in state.step_results:
        for chunk in sr["chunks"]:
            if chunk["id"] not in existing_ids:
                existing_ids.add(chunk["id"])
                # Will be re-packed by evidence chain builder
