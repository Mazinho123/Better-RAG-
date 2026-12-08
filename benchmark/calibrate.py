"""
Fit the confidence calibrator on the benchmark's dev split.

* Model: standardised logistic regression on the cheap features in
  ``layer4_answer.confidence_scorer.FEATURES`` predicting "this answer is correct".
* Training rows: fast-path and agentic answers to dev questions (the deployed
  calibrator scores both kinds of candidate).
* Thresholds, all chosen on dev only:
    - ``abstain``: lowest score whose shown answers reach TARGET_PRECISION;
    - ``confident``: lowest score reaching 95% precision;
    - ``escalation``: fast-path score below which the adaptive mode runs the
      agentic loop, picked to maximise (correct - wrong) answers with ties broken
      by fewer LLM calls.

Writes ``layer4_answer/calibrator.json``, which the server loads automatically.

Usage:
    python -m benchmark.calibrate [--target-precision 0.9]
"""
from __future__ import annotations

import argparse
import json
from datetime import date

import numpy as np

from benchmark.paths import RUNS_DIR, use_benchmark_storage

use_benchmark_storage()

import config  # noqa: E402
from benchmark.metrics import threshold_for_precision  # noqa: E402
from layer4_answer.confidence_scorer import FEATURES, predict_correctness  # noqa: E402


def load_runs(slug: str | None = None) -> tuple[str, dict[str, dict[str, dict]]]:
    """Return (model slug, {system: {question_id: record}}) for the newest run directory."""
    dirs = sorted((d for d in RUNS_DIR.glob("*") if d.is_dir()), key=lambda d: d.stat().st_mtime)
    if slug:
        dirs = [d for d in dirs if d.name == slug]
    if not dirs:
        raise SystemExit("No benchmark runs found: run `python -m benchmark.run` first")
    d = dirs[-1]
    runs = {}
    for f in d.glob("*.jsonl"):
        recs = {}
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if "error" not in r:
                    recs[r["id"]] = r
        runs[f.stem] = recs
    return d.name, runs


def fit_logistic(X: np.ndarray, y: np.ndarray, C: float = 1.0) -> dict:
    from sklearn.linear_model import LogisticRegression

    mean, std = X.mean(axis=0), X.std(axis=0)
    std[std == 0] = 1.0
    model = LogisticRegression(C=C, max_iter=2000).fit((X - mean) / std, y)
    return {"coef": model.coef_[0].tolist(), "intercept": float(model.intercept_[0]),
            "mean": mean.tolist(), "std": std.tolist()}


def matrix(recs: list[dict], features: list[str]) -> tuple[np.ndarray, np.ndarray]:
    X = np.array([[r["features"][f] for f in features] for r in recs], float)
    y = np.array([r["correct"] for r in recs], int)
    return X, y


def adaptive_choice(fast: dict, agentic: dict | None, cal: dict, tau: float) -> tuple[dict, float, bool]:
    """Exact mirror of response_builder.answer_query for one question."""
    pf, _ = predict_correctness(fast["features"], cal)
    if pf >= tau or agentic is None:
        return fast, pf, False
    pa, _ = predict_correctness(agentic["features"], cal)
    return (agentic, pa, True) if pa >= pf else (fast, pf, True)


def choose_escalation(fast: dict, agentic: dict, ids: list[str], cal: dict, abstain: float) -> float:
    best = None
    for tau in np.round(np.arange(0.0, 1.01, 0.05), 2):
        correct = wrong = calls = 0
        for qid in ids:
            rec, p, escalated = adaptive_choice(fast[qid], agentic.get(qid), cal, tau)
            calls += fast[qid]["usage"]["calls"] + (agentic[qid]["usage"]["calls"] if escalated else 0)
            if p >= abstain:
                correct += rec["correct"]
                wrong += not rec["correct"]
        key = (correct - wrong, -calls)
        if best is None or key > best[0]:
            best = (key, float(tau))
    return best[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-precision", type=float, default=0.9)
    ap.add_argument("--model", default=None, help="run directory (model slug); default newest")
    args = ap.parse_args()

    slug, runs = load_runs(args.model)
    fast, agentic = runs.get("fast", {}), runs.get("agentic", {})
    dev_ids = [qid for qid, r in fast.items() if r["split"] == "dev"]
    rows = [fast[q] for q in dev_ids] + [agentic[q] for q in dev_ids if q in agentic]
    if len(rows) < 30:
        raise SystemExit(f"Only {len(rows)} dev rows; run more of the benchmark first")

    X, y = matrix(rows, FEATURES)
    cal = {"features": FEATURES, **fit_logistic(X, y)}
    scores = np.array([predict_correctness(r["features"], cal)[0] for r in rows])

    abstain = threshold_for_precision(scores, y, args.target_precision)
    if not np.isfinite(abstain):
        abstain = config.CONFIDENCE_LOW
        print(f"warning: {args.target_precision:.0%} precision unreachable on dev; using {abstain}")
    confident = threshold_for_precision(scores, y, 0.95)
    confident = max(abstain, confident if np.isfinite(confident) else config.CONFIDENCE_HIGH)
    escalation = choose_escalation(fast, agentic, dev_ids, cal, abstain) if agentic else 0.0

    cal["thresholds"] = {"abstain": round(float(abstain), 4), "confident": round(float(confident), 4),
                         "escalation": escalation}
    cal["fitted_on"] = {"benchmark": "HotpotQA reliability (dev split)", "llm": slug,
                        "rows": len(rows), "positives": int(y.sum()),
                        "target_precision": args.target_precision, "date": date.today().isoformat()}
    config.CALIBRATOR_PATH.write_text(json.dumps(cal, indent=2), encoding="utf-8")

    print(f"Calibrator fitted on {len(rows)} dev answers ({int(y.sum())} correct) -> {config.CALIBRATOR_PATH}")
    print(f"  thresholds: abstain<{abstain:.3f}  confident>={confident:.3f}  escalate<{escalation:.2f}")
    for name, coef in sorted(zip(FEATURES, cal["coef"]), key=lambda t: -abs(t[1])):
        print(f"  {name:22} {coef:+.3f}")


if __name__ == "__main__":
    main()
