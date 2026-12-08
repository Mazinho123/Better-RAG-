"""
Build the benchmark report (test split only) from run logs + the fitted calibrator.

Outputs (committed to the repo):
    benchmark/results/summary.json
    benchmark/results/RESULTS.md
    benchmark/results/risk_coverage.png
    benchmark/results/escalation_sweep.png

Usage:
    python -m benchmark.report
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from benchmark.paths import RESULTS_DIR, use_benchmark_storage

use_benchmark_storage()

import config  # noqa: E402
from benchmark.calibrate import adaptive_choice, fit_logistic, load_runs, matrix  # noqa: E402
from benchmark.metrics import aurc, auroc, bootstrap_ci, ece, risk_coverage  # noqa: E402
from layer4_answer.confidence_scorer import FEATURES, predict_correctness  # noqa: E402

# Validated categorical order (dataviz reference palette, light mode)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


@dataclass
class Outcome:
    shown: bool           # the system displayed an answer (did not abstain)
    correct: bool         # shown AND correct
    raw_correct: bool     # the answer text is correct, regardless of the abstain threshold
    confidence: float | None
    calls: int
    tokens: int
    latency: float
    answerable: bool


def _o(rec, shown, correct, conf, calls, tokens, latency, answerable) -> Outcome:
    return Outcome(bool(shown), bool(correct and shown), bool(correct), conf,
                   calls, tokens, latency, answerable)


def build_systems(runs: dict, cal: dict, ids: list[str]) -> dict[str, list[Outcome]]:
    naive, idk, fast, agentic = (runs[k] for k in ("naive", "naive_idk", "fast", "agentic"))
    t_abstain = cal["thresholds"]["abstain"]
    tau = cal["thresholds"]["escalation"]
    out: dict[str, list[Outcome]] = {k: [] for k in (
        "naive", "naive_idk", "legacy", "fast_uncal", "fast", "agentic", "adaptive")}

    for qid in ids:
        n, i, f, a = naive[qid], idk[qid], fast[qid], agentic[qid]
        ans = f["answerable"]
        u = lambda r: (r["usage"]["calls"], r["usage"]["total_tokens"], r["latency_s"])  # noqa: E731

        out["naive"].append(_o(n, not n["self_abstained"], n["correct"], None, *u(n), ans))
        out["naive_idk"].append(_o(i, not i["self_abstained"], i["correct"], None, *u(i), ans))

        lg = a["legacy"]
        lc, lt, ll = u(a)
        out["legacy"].append(_o(  # v1 never hid answers: low confidence only added a warning
            lg, not lg["self_abstained"], lg["correct"], lg["confidence"],
            lc + lg["extra_usage"]["calls"], lt + lg["extra_usage"]["total_tokens"], ll, ans))

        pf = predict_correctness(f["features"], cal)[0]
        out["fast_uncal"].append(_o(f, not f["self_abstained"], f["correct"], pf, *u(f), ans))
        out["fast"].append(_o(f, pf >= t_abstain, f["correct"], pf, *u(f), ans))

        pa = predict_correctness(a["features"], cal)[0]
        oos = a.get("meta", {}).get("route") == "out_of_scope"
        out["agentic"].append(_o(a, pa >= t_abstain and not oos, a["correct"], pa, *u(a), ans))

        rec, p, esc = adaptive_choice(f, a, cal, tau)
        shown = p >= t_abstain and not (esc and oos and rec is a)
        calls = f["usage"]["calls"] + (a["usage"]["calls"] if esc else 0)
        tokens = f["usage"]["total_tokens"] + (a["usage"]["total_tokens"] if esc else 0)
        lat = f["latency_s"] + (a["latency_s"] if esc else 0.0)
        out["adaptive"].append(_o(rec, shown, rec["correct"], p, calls, tokens, lat, ans))
    return out


LABELS = {
    "naive": "Naive RAG (vector top-5, plain prompt)",
    "naive_idk": "Naive RAG + \"say I don't know\" prompt",
    "legacy": "v1 agentic pipeline (original design)",
    "fast_uncal": "Fast path, no abstention",
    "fast": "Fast path + calibrated abstention",
    "agentic": "Agentic loop + calibrated abstention",
    "adaptive": "**Adaptive (v2 default)**",
}


def summarize(outs: list[Outcome]) -> dict:
    ans = [o for o in outs if o.answerable]
    una = [o for o in outs if not o.answerable]
    shown = [o for o in outs if o.shown]
    acc = [float(o.correct) for o in ans]
    hal = [float(o.shown) for o in una]
    prec = [float(o.correct) for o in shown]
    s = {
        "n": len(outs),
        "answer_accuracy": float(np.mean(acc)), "answer_accuracy_ci": bootstrap_ci(acc),
        "hallucination_rate": float(np.mean(hal)), "hallucination_rate_ci": bootstrap_ci(hal),
        "precision": float(np.mean(prec)) if prec else float("nan"),
        "precision_ci": bootstrap_ci(prec),
        "coverage": len(shown) / len(outs),
        "llm_calls": float(np.mean([o.calls for o in outs])),
        "tokens": float(np.mean([o.tokens for o in outs])),
        "latency_s": float(np.mean([o.latency for o in outs])),
    }
    if outs[0].confidence is not None:
        # Threshold-free: does the score rank correct answers above incorrect ones?
        conf = np.array([o.confidence for o in outs])
        y = np.array([o.raw_correct for o in outs])
        s.update(auroc=auroc(conf, y), aurc=aurc(conf, y), ece=ece(np.clip(conf, 0, 1), y))
    return s


def signal_table(runs, ids) -> dict:
    """AUROC of individual confidence signals for 'the answer is correct' (test split)."""
    f = [runs["fast"][q] for q in ids]
    a = [runs["agentic"][q] for q in ids]
    yf = np.array([r["correct"] for r in f])
    ya = np.array([r["correct"] for r in a])
    yl = np.array([r["legacy"]["correct"] for r in a])
    return {
        "Retrieval: top cross-encoder score (fast path)": auroc([r["features"]["rr_top1"] for r in f], yf),
        "NLI: share of claims entailed (fast path)": auroc([r["features"]["nli_support_rate"] for r in f], yf),
        "NLI: mean claim entailment (fast path)": auroc([r["features"]["nli_mean"] for r in f], yf),
        "LLM judge self-reported confidence (agentic)": auroc([r["meta"]["judge_confidence"] or 0 for r in a], ya),
        "LLM verifier supported-ratio (v1)": auroc([r["legacy"]["verification_ratio"] for r in a], yl),
        "v1 hand-weighted confidence": auroc([r["legacy"]["confidence"] for r in a], yl),
    }


def feature_ablation(runs, dev_ids, test_ids) -> dict:
    """Refit the calibrator on dev with feature subsets; report test AUROC on fast-path answers."""
    groups = {
        "retrieval only": ["rr_top1", "rr_gap", "rr_mean3", "retriever_agreement"],
        "grounding (NLI) only": ["nli_support_rate", "nli_min", "nli_mean", "citation_coverage",
                                 "self_abstained", "log_claims"],
        "all features": FEATURES,
    }
    fast, agentic = runs["fast"], runs["agentic"]
    dev = [fast[q] for q in dev_ids] + [agentic[q] for q in dev_ids if q in agentic]
    test = [fast[q] for q in test_ids]
    out = {}
    for name, feats in groups.items():
        X, y = matrix(dev, feats)
        cal = {"features": feats, **fit_logistic(X, y)}
        scores = [predict_correctness(r["features"], cal)[0] for r in test]
        out[name] = auroc(scores, [r["correct"] for r in test])
    return out


def escalation_sweep(runs, cal, ids) -> list[dict]:
    fast, agentic = runs["fast"], runs["agentic"]
    t = cal["thresholds"]["abstain"]
    rows = []
    for tau in np.round(np.arange(0.0, 1.01, 0.05), 2):
        correct = halluc = calls = 0
        n_ans = sum(fast[q]["answerable"] for q in ids)
        for q in ids:
            rec, p, esc = adaptive_choice(fast[q], agentic[q], cal, tau)
            calls += fast[q]["usage"]["calls"] + (agentic[q]["usage"]["calls"] if esc else 0)
            if p >= t:
                correct += rec["correct"]
                halluc += not fast[q]["answerable"]
        rows.append({"tau": float(tau), "answer_accuracy": correct / n_ans,
                     "hallucination_rate": halluc / (len(ids) - n_ans), "llm_calls": calls / len(ids)})
    return rows


# ─── Plots ──────────────────────────────────────────────────


def _style(ax, plt):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_risk_coverage(systems, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    show = [("legacy", "v1 agentic (hand-weighted confidence)"),
            ("fast_uncal", "Fast path (calibrated score)"),
            ("agentic", "Agentic loop (calibrated score)"),
            ("adaptive", "Adaptive v2 (calibrated score)")]
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=160)
    _style(ax, plt)
    ends = []
    for color, (key, label) in zip(SERIES, show):
        outs = systems[key]
        cov, risk = risk_coverage([o.confidence for o in outs], [o.raw_correct for o in outs])
        ax.plot(cov * 100, risk * 100, color=color, linewidth=2, label=label)
        ends.append([risk[-1] * 100, label.split(" (")[0]])

    # Direct labels at the line ends, dodged vertically so they never overlap
    ends.sort()
    min_gap = 4.0
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + min_gap)
    for y, text in ends:
        ax.annotate(text, (100, y), xytext=(6, 0), textcoords="offset points",
                    color=TEXT, fontsize=8, va="center")
    ax.set_xlabel("Coverage: % of questions answered (most confident first)", color=TEXT, fontsize=9)
    ax.set_ylabel("Risk: % of shown answers that are wrong", color=TEXT, fontsize=9)
    ax.set_title("Risk–coverage on the test split (lower is better)", color=TEXT, fontsize=11, loc="left")
    ax.set_xlim(0, 118)
    ax.set_ylim(0, None)
    leg = ax.legend(frameon=False, fontsize=8, loc="upper left")
    for t in leg.get_texts():
        t.set_color(TEXT)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def plot_escalation(rows, chosen_tau, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Two measures with different units -> two stacked panels, never a dual axis
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 5.0), dpi=160, sharex=True)
    taus = [r["tau"] for r in rows]
    for ax in (ax1, ax2):
        _style(ax, plt)
        ax.axvline(chosen_tau, color=TEXT_2, linewidth=1, linestyle="--")
    ax1.plot(taus, [r["answer_accuracy"] * 100 for r in rows], color=SERIES[0], linewidth=2,
             label="Answer accuracy (answerable)")
    ax1.plot(taus, [r["hallucination_rate"] * 100 for r in rows], color=SERIES[1], linewidth=2,
             label="Hallucination rate (unanswerable)")
    ax1.set_ylabel("%", color=TEXT, fontsize=9)
    leg = ax1.legend(frameon=False, fontsize=8)
    for t in leg.get_texts():
        t.set_color(TEXT)
    ax1.set_title("Adaptive escalation threshold (test split)", color=TEXT, fontsize=11, loc="left")
    ax2.plot(taus, [r["llm_calls"] for r in rows], color=SERIES[2], linewidth=2)
    ax2.set_ylabel("LLM calls / question", color=TEXT, fontsize=9)
    ax2.set_xlabel("Escalate to the agentic loop when fast-path confidence is below τ "
                   f"(dashed: τ = {chosen_tau} chosen on dev)", color=TEXT, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


# ─── Markdown ───────────────────────────────────────────────


def _pct(x, ci=None):
    if x != x:  # nan
        return "—"
    s = f"{x * 100:.1f}%"
    if ci and ci[0] == ci[0]:
        s += f" <sub>[{ci[0] * 100:.0f}–{ci[1] * 100:.0f}]</sub>"
    return s


def _num(x, fmt="{:.2f}"):
    return "—" if x is None or x != x else fmt.format(x)


def write_markdown(summary: dict, path) -> None:
    m = summary["meta"]
    lines = [
        "# Benchmark results",
        "",
        f"LLM: `{summary['llm']}` · Test split: {m['n_test']} questions "
        f"({m['n_test_answerable']} answerable, {m['n_test_unanswerable']} unanswerable) · "
        f"Corpus: {m['n_paragraphs']} paragraphs · Calibrator and thresholds fitted on the "
        f"{m['n_dev']}-question dev split only. Brackets are bootstrap 95% CIs.",
        "",
        "## End-to-end reliability",
        "",
        "| System | Answer accuracy ↑ | Hallucination rate ↓ | Precision of shown answers ↑ | Coverage | AUROC ↑ | AURC ↓ | LLM calls / q | Tokens / q | Latency / q |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, s in summary["systems"].items():
        lines.append(
            f"| {LABELS[key]} | {_pct(s['answer_accuracy'], s['answer_accuracy_ci'])} | "
            f"{_pct(s['hallucination_rate'], s['hallucination_rate_ci'])} | "
            f"{_pct(s['precision'], s['precision_ci'])} | {_pct(s['coverage'])} | "
            f"{_num(s.get('auroc'))} | {_num(s.get('aurc'), '{:.3f}')} | {s['llm_calls']:.1f} | "
            f"{s['tokens']:,.0f} | {s['latency_s']:.1f}s |"
        )
    lines += [
        "",
        "*Answer accuracy*: share of answerable questions answered correctly (abstaining counts as not correct). "
        "*Hallucination rate*: share of unanswerable questions that got an answer anyway. "
        "*AUROC/AURC*: how well the confidence score separates correct from incorrect answers "
        "(threshold-free); only for systems that output a score.",
        "",
        "## Which signal predicts a correct answer?",
        "",
        "| Confidence signal | AUROC ↑ |",
        "|---|---|",
    ]
    for name, v in summary["signals"].items():
        lines.append(f"| {name} | {_num(v)} |")
    lines += ["", "## Calibrator feature ablation (fit on dev, AUROC on test fast-path answers)", "",
              "| Features | AUROC ↑ |", "|---|---|"]
    for name, v in summary["feature_ablation"].items():
        lines.append(f"| {name} | {_num(v)} |")
    if summary.get("retrieval"):
        lines += ["", "## Retrieval (answerable questions, test split, no LLM)", "",
                  "| Configuration | Recall@5 | Both gold paragraphs in top 5 | MRR | nDCG@10 |",
                  "|---|---|---|---|---|"]
        for name, r in summary["retrieval"].items():
            t = r["test"]
            lines.append(f"| {name} | {t['recall@5']:.3f} | {t['full@5']:.3f} | {t['mrr']:.3f} | {t['ndcg@10']:.3f} |")
    lines += ["", "![Risk–coverage](risk_coverage.png)", "", "![Escalation sweep](escalation_sweep.png)", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    slug, runs = load_runs()
    for need in ("naive", "naive_idk", "fast", "agentic"):
        if need not in runs:
            raise SystemExit(f"Missing run for system '{need}'")
    cal = json.loads(config.CALIBRATOR_PATH.read_text(encoding="utf-8"))

    common = set.intersection(*(set(r) for r in runs.values()))
    test_ids = sorted(q for q in common if runs["fast"][q]["split"] == "test")
    dev_ids = sorted(q for q in common if runs["fast"][q]["split"] == "dev")

    systems = build_systems(runs, cal, test_ids)

    retrieval_path = RESULTS_DIR / "retrieval.json"
    retrieval = json.loads(retrieval_path.read_text())["results"] if retrieval_path.exists() else None
    n_ans = sum(runs["fast"][q]["answerable"] for q in test_ids)
    sweep = escalation_sweep(runs, cal, test_ids)
    summary = {
        "llm": slug,
        "meta": {"n_test": len(test_ids), "n_test_answerable": n_ans,
                 "n_test_unanswerable": len(test_ids) - n_ans, "n_dev": len(dev_ids),
                 "n_paragraphs": json.loads((RESULTS_DIR / "retrieval.json").read_text())["meta"]["n_paragraphs"]
                 if retrieval_path.exists() else None},
        "calibrator": {"thresholds": cal["thresholds"], "fitted_on": cal.get("fitted_on")},
        "systems": {k: summarize(v) for k, v in systems.items()},
        "signals": signal_table(runs, test_ids),
        "feature_ablation": feature_ablation(runs, dev_ids, test_ids),
        "escalation_sweep": sweep,
        "escalation_rate": float(np.mean([
            adaptive_choice(runs["fast"][q], runs["agentic"][q], cal, cal["thresholds"]["escalation"])[2]
            for q in test_ids])),
        "retrieval": retrieval,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    write_markdown(summary, RESULTS_DIR / "RESULTS.md")
    plot_risk_coverage(systems, RESULTS_DIR / "risk_coverage.png")
    plot_escalation(sweep, cal["thresholds"]["escalation"], RESULTS_DIR / "escalation_sweep.png")
    print((RESULTS_DIR / "RESULTS.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
