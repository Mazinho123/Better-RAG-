"""
Answer-correctness judging for the benchmark.

Exact containment of the gold string is too strict for long-form answers:
"Thorgan Hazard" is a correct answer to a question whose HotpotQA gold label is
"Thorgan Ganael Francis Hazard". So correctness is decided in two stages:

1. Rules (no LLM): abstentions are never correct; answers to unanswerable
   questions are never correct; an answer containing the normalised gold string
   (or the right yes/no polarity) is correct.
2. Only the remaining ambiguous answers to *answerable* questions go to an LLM
   judge, batched one call per question across all systems. The judge model is
   deliberately different from the generator (no self-grading) and has its own
   rate-limit bucket.

Usage:
    python -m benchmark.judge            # judge all run files in place
"""
from __future__ import annotations

import argparse
import json
import os

from benchmark.paths import use_benchmark_storage

use_benchmark_storage()

from benchmark.calibrate import load_runs  # noqa: E402
from benchmark.metrics import is_correct, normalize  # noqa: E402
from benchmark.paths import RUNS_DIR  # noqa: E402

JUDGE_MODEL = os.getenv("JUDGE_MODEL", "openai/gpt-oss-20b")

JUDGE_PROMPT = """You grade answers to a question against the gold answer.

An answer is CORRECT if its main answer refers to the same entity, value or yes/no
as the gold answer. Accept aliases, shorter or longer forms of a name, and
equivalent dates or numbers. It is INCORRECT if it gives a different answer,
hedges between several candidates, or does not answer.

Return JSON: {"verdicts": [{"id": "<answer id>", "correct": true|false}]}"""


def rule_verdict(answer: str, gold: str, answerable: bool, abstained: bool) -> bool | None:
    """True/False when rules decide, None when the LLM judge is needed."""
    if abstained or not answerable:
        return False
    if is_correct(answer, gold):
        return True
    if normalize(gold) in ("yes", "no"):
        return False  # polarity check is authoritative for yes/no questions
    return None


def judge_batch(question: str, gold: str, answers: dict[str, str]) -> dict[str, bool]:
    """One LLM call grading several systems' answers to the same question."""
    import config
    from layer3_agentic.llm_client import llm_json_call

    listing = "\n\n".join(f"[{aid}]\n{text[:1200]}" for aid, text in answers.items())
    previous = config.GROQ_MODEL
    config.GROQ_MODEL = JUDGE_MODEL
    try:
        result = llm_json_call(
            JUDGE_PROMPT,
            f"Question: {question}\nGold answer: {gold}\n\nAnswers:\n{listing}",
            temperature=0.0, max_tokens=1024, stage="judge_correctness",
        )
    finally:
        config.GROQ_MODEL = previous
    verdicts = {}
    for v in result.get("verdicts", []):
        if isinstance(v, dict) and v.get("id") in answers:
            verdicts[v["id"]] = bool(v.get("correct"))
    return verdicts


def _answers_needing_judge(runs: dict, questions: dict) -> dict[str, dict[str, str]]:
    """{question_id: {"system" or "system:legacy": answer}} for rule-undecided answers."""
    todo: dict[str, dict[str, str]] = {}
    for system, recs in runs.items():
        for qid, r in recs.items():
            candidates = [(system, r)]
            if "legacy" in r:
                candidates.append((f"{system}:legacy", r["legacy"]))
            for aid, rr in candidates:
                if rr.get("judged") is not None:
                    continue
                verdict = rule_verdict(rr["answer"], r["gold"], r["answerable"], rr["self_abstained"])
                if verdict is None:
                    todo.setdefault(qid, {})[aid] = rr["answer"]
    return todo


def apply_judgements(runs: dict, questions: dict, call=judge_batch) -> int:
    """Fill ``correct`` / ``judged`` on every record; returns the number of LLM calls made."""
    todo = _answers_needing_judge(runs, questions)
    llm_verdicts: dict[tuple[str, str], bool] = {}
    for qid, answers in todo.items():
        q = questions[qid]
        verdicts = call(q["question"], q["answer"], answers)
        for aid in answers:
            llm_verdicts[(qid, aid)] = verdicts.get(aid, False)

    for system, recs in runs.items():
        for qid, r in recs.items():
            for aid, rr in [(system, r)] + ([(f"{system}:legacy", r["legacy"])] if "legacy" in r else []):
                if rr.get("judged") is not None:
                    continue
                rule = rule_verdict(rr["answer"], r["gold"], r["answerable"], rr["self_abstained"])
                if rule is not None:
                    rr["correct"], rr["judged"] = rule, "rule"
                else:
                    rr["correct"], rr["judged"] = llm_verdicts[(qid, aid)], "llm"
    return len(todo)


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    from benchmark.build_dataset import load_dataset

    questions = {q["id"]: q for q in load_dataset()[0]}
    slug, runs = load_runs()
    n_calls = apply_judgements(runs, questions)
    for system, recs in runs.items():
        path = RUNS_DIR / slug / f"{system}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in recs.values()), encoding="utf-8")
    print(f"Judged {slug}: {n_calls} LLM judge calls ({JUDGE_MODEL}); rule-based for the rest")


if __name__ == "__main__":
    main()
