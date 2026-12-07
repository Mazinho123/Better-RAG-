"""
Reliability benchmark for the RAG pipeline.

Measures not only whether answers are right, but whether the system knows when
it *cannot* answer: a corpus built from HotpotQA where some questions have had
their supporting paragraphs removed (MuSiQue-style unanswerable questions).

Entry points:
    python -m benchmark.build_dataset     # build questions + corpus
    python -m benchmark.retrieval_eval    # LLM-free retrieval ablation
    python -m benchmark.run               # end-to-end systems (needs GROQ_API_KEY)
    python -m benchmark.calibrate         # fit confidence calibrator on the dev split
    python -m benchmark.report            # tables + plots for the README
"""
