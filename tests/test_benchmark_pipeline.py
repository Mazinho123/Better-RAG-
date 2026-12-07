"""
End-to-end test of the offline benchmark pipeline (judge → calibrate → report)
on synthetic run logs, so a real (quota-limited) run never hits a code bug.
"""
import json
import sys

import numpy as np
import pytest

import config
from benchmark import calibrate, judge, report


def test_paired_comparison_reuses_first_pass_and_counts_extra_calls(monkeypatch):
    from types import SimpleNamespace

    from benchmark import paired

    q = {"id": "q", "question": "Who?", "answer": "Ada", "answerable": True}
    first = SimpleNamespace(answer="Unable to answer", confidence={"status": "abstained"}, path="fast")
    second = SimpleNamespace(answer="Ada [Source 1].", confidence={"status": "confident"}, path="fast→agentic")

    def measure(fn, *args):
        if fn is paired.sys_naive:
            return {"answer": "Alan."}, 1, 1.0
        if fn is paired.run_fast:
            return first, 1, 2.0
        assert fn is paired.escalate_if_needed and args == ("Who?", None, first)
        return second, 3, 7.0

    monkeypatch.setattr(paired, "measure", measure)
    row = paired.evaluate(q)
    assert row["escalated"] and not row["fast"]["shown"] and row["adaptive"]["correct"]
    assert row["adaptive"]["calls"] == 4 and row["adaptive"]["seconds"] == 9.0
    assert paired.summarize([row], "fast")["declined"] == 1


def _features(good: bool, rng) -> dict:
    noise = rng.normal(0, 0.15)
    return {
        "rr_top1": (5.0 if good else -2.0) + rng.normal(0, 2),
        "rr_gap": 1.0, "rr_mean3": 1.0, "retriever_agreement": 0.5,
        "nli_support_rate": float(np.clip((0.9 if good else 0.3) + noise, 0, 1)),
        "nli_min": 0.5, "nli_mean": 0.5, "citation_coverage": 1.0,
        "self_abstained": 0.0, "log_claims": 1.0,
    }


def _record(qid, split, answerable, correct, rng, calls=1, gold="Dijon"):
    answer = f"He was born in {gold} [Source 1]." if correct else "He was born in Lyon [Source 1]."
    return {
        "id": qid, "split": split, "answerable": answerable, "type": "bridge", "gold": gold,
        "answer": answer, "self_abstained": False, "correct": correct, "f1": 0.0,
        "features": _features(correct, rng), "grounding": {},
        "usage": {"calls": calls, "total_tokens": 1000 * calls}, "latency_s": float(calls),
    }


@pytest.fixture
def synthetic_runs(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    runs_dir, results_dir = tmp_path / "runs", tmp_path / "results"
    slug_dir = runs_dir / "fake-model"
    slug_dir.mkdir(parents=True)
    monkeypatch.setattr(calibrate, "RUNS_DIR", runs_dir)
    monkeypatch.setattr(report, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(config, "CALIBRATOR_PATH", tmp_path / "calibrator.json")

    systems = {k: {} for k in ("naive", "naive_idk", "fast", "agentic")}
    questions = {}
    for i in range(120):
        qid, split = f"q{i}", ("dev" if i % 2 else "test")
        answerable = i % 3 != 0
        questions[qid] = {"id": qid, "question": "Where was he born?", "answer": "Dijon"}
        p_fast = 0.55 if answerable else 0.0
        fast_ok = bool(rng.random() < p_fast)
        agentic_ok = fast_ok or bool(answerable and rng.random() < 0.4)  # agentic fixes some misses
        systems["naive"][qid] = _record(qid, split, answerable, fast_ok, rng)
        systems["naive_idk"][qid] = _record(qid, split, answerable, fast_ok, rng)
        systems["fast"][qid] = _record(qid, split, answerable, fast_ok, rng)
        rec = _record(qid, split, answerable, agentic_ok, rng, calls=5)
        rec["meta"] = {"route": "complex", "judge_confidence": 0.7 if agentic_ok else 0.4}
        rec["legacy"] = {"answer": rec["answer"], "self_abstained": False, "correct": agentic_ok,
                         "verification_ratio": 0.8, "confidence": 0.6,
                         "extra_usage": {"calls": 2, "total_tokens": 2000}}
        systems["agentic"][qid] = rec
    for name, recs in systems.items():
        (slug_dir / f"{name}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in recs.values()), encoding="utf-8")
    return systems, questions, results_dir


def test_judge_rules_and_llm_fallback():
    assert judge.rule_verdict("Born in Dijon.", "Dijon", True, False) is True
    assert judge.rule_verdict("Born in Dijon.", "Dijon", False, False) is False  # unanswerable
    assert judge.rule_verdict("I cannot answer.", "Dijon", True, True) is False
    assert judge.rule_verdict("Thorgan Hazard", "Thorgan Ganael Francis Hazard", True, False) is None

    runs = {"fast": {"q": {"id": "q", "gold": "Thorgan Ganael Francis Hazard", "answerable": True,
                           "answer": "Thorgan Hazard [Source 1].", "self_abstained": False,
                           "correct": False}}}
    questions = {"q": {"question": "Who?", "answer": "Thorgan Ganael Francis Hazard"}}
    calls = []

    def fake_call(question, gold, answers):
        calls.append(answers)
        return {aid: True for aid in answers}

    assert judge.apply_judgements(runs, questions, call=fake_call) == 1
    assert runs["fast"]["q"]["correct"] is True and runs["fast"]["q"]["judged"] == "llm"
    # already-judged records are not sent again
    assert judge.apply_judgements(runs, questions, call=fake_call) == 0


def test_calibrate_and_report_end_to_end(synthetic_runs, monkeypatch):
    _, _, results_dir = synthetic_runs
    monkeypatch.setattr(sys, "argv", ["calibrate"])
    calibrate.main()

    cal = json.loads(config.CALIBRATOR_PATH.read_text())
    assert set(cal["thresholds"]) == {"abstain", "confident", "escalation"}
    assert cal["coef"][cal["features"].index("nli_support_rate")] > 0

    report.main()
    summary = json.loads((results_dir / "summary.json").read_text())
    s = summary["systems"]
    assert s["fast"]["hallucination_rate"] < s["fast_uncal"]["hallucination_rate"]
    assert s["adaptive"]["llm_calls"] <= s["agentic"]["llm_calls"]
    assert 0.5 < s["fast"]["auroc"] <= 1.0
    assert (results_dir / "RESULTS.md").exists()
    assert (results_dir / "risk_coverage.png").stat().st_size > 10_000
    assert (results_dir / "escalation_sweep.png").stat().st_size > 10_000
