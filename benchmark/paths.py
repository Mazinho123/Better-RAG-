"""Shared benchmark locations. Import this before any project module that reads config."""
import os
import sys
from pathlib import Path

# Windows consoles default to cp1252; never crash on a non-ASCII log line
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / ".data"            # downloaded raw datasets (gitignored)
CACHE_DIR = ROOT / ".cache"          # isolated index, LLM cache, raw run logs (gitignored)
BUILT_DIR = CACHE_DIR / "dataset"    # built questions + corpus
RUNS_DIR = CACHE_DIR / "runs"        # per-system JSONL outputs
RESULTS_DIR = ROOT / "results"       # committed summaries, tables and plots

HOTPOT_URL = (
    "https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/1908d6afbbead072334abe2965f91bd2709910ab/"
    "distractor/validation-00000-of-00001.parquet"
)
HOTPOT_PATH = DATA_DIR / "hotpot_distractor_validation.parquet"


def use_benchmark_storage() -> None:
    """Point the RAG system at an isolated index so user documents are never touched."""
    os.environ.setdefault("RAG_STORAGE_DIR", str(CACHE_DIR / "index"))
    os.environ.setdefault("LLM_CACHE_PATH", str(CACHE_DIR / "llm_cache.sqlite"))
    os.environ.setdefault("LLM_CACHE_ENABLED", "1")
    # Never silently mix in a different model mid-benchmark
    os.environ.setdefault("LLM_FALLBACK_TO_OLLAMA", "0")
