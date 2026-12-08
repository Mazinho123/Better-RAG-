"""
Test configuration. Runs before any project import so that config.py points at
throwaway storage and the LLM cache / Ollama fallback are disabled.
"""
import os
import sys
import tempfile
from pathlib import Path

_tmp = Path(tempfile.mkdtemp(prefix="rag-tests-"))
os.environ["RAG_STORAGE_DIR"] = str(_tmp / "storage")
os.environ["RAG_DATA_DIR"] = str(_tmp / "data")
os.environ["CALIBRATOR_PATH"] = str(_tmp / "calibrator.json")
os.environ["LLM_CACHE_ENABLED"] = "0"
os.environ["LLM_FALLBACK_TO_OLLAMA"] = "0"
os.environ["GROQ_API_KEY"] = "test-key-not-real"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
