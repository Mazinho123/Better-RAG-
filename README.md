# Document QA with adaptive retrieval

Ask a question about a document and inspect the passage behind the answer. The system starts with one retrieval and generation pass. If its evidence score is low, it can search again for missing facts, compare the two attempts, and withhold an answer.

In a ten-question pilot, escalation recovered two correct answers the fast path withheld. It also introduced one answer when the gold evidence was missing and raised average model calls from 1 to 7.9. [Results and examples](#evaluation)

![Three recorded queries in the handbook demo](frontend/demo/walkthrough.gif)

**Try the demo without a key.** Download the repository and open `frontend/demo/index.html` in a browser. Three recorded API responses use a two-page PDF that summarizes MIT Registrar policies. Select the GPA question for a single-page citation, the fall grading question for evidence across two pages, or the transcript fee question to see the system decline. The demo links each passage to its PDF page. [Sample PDF](frontend/demo/mit-grading-notes.pdf) · [Recorded responses](frontend/demo/responses.js)

## Run it on your documents

Use Python 3.12 and a Groq API key for live generation. The first run downloads the embedding, reranking, and claim-verification models. The app defaults to a single local server process.

```sh
git clone https://github.com/Mazinho123/Better-RAG-.git
cd Better-RAG-
python -m venv .venv
# macOS or Linux
source .venv/bin/activate
# On Windows PowerShell use .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -c "from shutil import copyfile; copyfile('.env.example', '.env')"
```

Set `GROQ_API_KEY` in the new `.env`, then run:

```sh
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open [the app](http://127.0.0.1:8000), upload a PDF, DOCX, TXT, Markdown, or HTML file, then ask a question. To repeat the recorded demo live, upload the sample PDF to a fresh index. For URL ingestion, document management, metadata filters, and the three query modes, use the [interactive API reference](http://127.0.0.1:8000/docs). Docker users can start the same app with `docker compose up --build` after configuring `.env`.

## How an answer is produced

1. **Index.** Parse the upload, preserve PDF page numbers, and create overlapping text chunks. Store BGE-small embeddings in ChromaDB and build a BM25 keyword index. Replacement uploads stage new contents and restore the previous index if publication fails.
2. **Retrieve.** Combine semantic and keyword rankings with reciprocal rank fusion. A MiniLM cross-encoder reranks the candidate passages before the model sees them.
3. **Decide.** Generate a cited answer and run local natural language inference on its claims. Adaptive mode can decompose a low-confidence question, resolve dependencies between searches, and retry when evidence is missing. The final decision uses the higher-scoring attempt and can withhold its draft.
4. **Inspect.** The API returns source passages, page numbers when available, claim checks, the execution path, and model usage. A fresh install uses a heuristic confidence score. A fitted calibrator is optional. A displayed score is not a guarantee of correctness.

## Evaluation

See the [retrieval measurements](benchmark/results/retrieval.json) for BM25, dense retrieval, rank fusion, and reranking. The dataset is built from HotpotQA distractor validation with seed 13. It contains 120 answerable questions and 80 with supporting paragraphs removed, sharing a corpus of 1,831 paragraphs. Half of each group is held out for testing. Retrieval metrics use the 60 answerable test questions. The retrieval experiment uses exact vector search in memory, while the app queries ChromaDB.

For the answer comparison, the baseline prompts the same model with five dense hits. The fast path runs hybrid search, reranking, generation and grounding. Adaptive mode reuses that exact fast answer before deciding whether to spend more calls. The paired evaluator records the displayed output, answerability, exact normalized gold-answer inclusion, declines, model calls and elapsed time. Its unsupported-answer count means a response shown after the gold evidence was removed. Other passages can contain indirect evidence, and automatic matching can miss valid paraphrases.

### What did another retrieval pass buy?

Ten held-out questions shared the same corpus and generation model (`openai/gpt-oss-120b`). Six had supporting evidence. Four had their gold passages removed. The table uses the automatic scorer and the default heuristic confidence thresholds.

| Path | Correct answers delivered / 6 | Answered with gold evidence removed / 4 | Declines / 10 | Mean model calls | Median latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense top-5 baseline | 4 | 4 | 0 | 1.0 | 3.9 s |
| Fast | 1 | 0 | 8 | 1.0 | 16.5 s |
| Adaptive | 3 | 1 | 5 | 7.9 | 114.5 s |

Adaptive mode escalated 9 of 10 questions. It recovered the answers about Handel’s *Messiah* and civilian service at two airports. On the Kilby Awards question, the fast path correctly answered “integrated circuit” in one call. Adaptive mode spent five calls and returned the same answer. On the Cox Point question, escalation turned a refusal into a wrong answer.

Reading all ten rows exposed two scoring errors. All three paths gave the valid plural “Jersey barriers” for the singular gold answer, and the baseline expressed a refusal that the detector missed. Counting those by hand gives **5, 2 and 4 correct answers** for baseline, fast and adaptive, respectively, and **one baseline decline**. The raw report preserves the automatic scores. Timing includes local CPU inference and provider rate-limit waits. The pilot began before the demo’s citation-format fix. [Question-level outputs](benchmark/results/paired-10.json) · [Run environment](benchmark/results/environment.json)

### Which retriever found both supporting passages?

| Retriever | All gold titles in top 5 / 60 | All gold titles in top 10 / 60 |
| --- | ---: | ---: |
| BM25 | 29 | 46 |
| BGE-small dense | 45 | 49 |
| BGE-base dense | 48 | 53 |
| BGE-small + BM25 + MiniLM-L6 reranking | 44 | 53 |

BGE-base alone found all supporting titles most often in the top five. At ten titles, the smaller hybrid configuration with reranking caught up. These counts measure retrieval before answer generation. [All eight retrieval configurations](benchmark/results/retrieval.json)

### Reproduce

```sh
python -m pip install -r requirements-dev.txt
python -m benchmark.build_dataset --seed 13
python -m benchmark.retrieval_eval --include-bge-base
```

The timed comparison uses an isolated index and defaults to an uncached, single-provider run. These commands make live provider requests:

```sh
python -m benchmark.paired --size 10
python -m benchmark.capture_demo
```

Use `--size 100` to compare the serving paths on the entire test split. A timed run resumes completed question pairs after interruption. Pass a fresh `--run-name` after changing code, prompts or settings. For the separate calibration experiment, run `python -m benchmark.run`, `python -m benchmark.judge`, `python -m benchmark.calibrate`, then `python -m benchmark.report`. Fit thresholds on the development split only.

The question text and gold answers come from Yang et al.'s 2018 HotpotQA dataset. This benchmark samples its validation split, combines paragraphs across questions, and removes selected supporting passages. The adapted dataset and corresponding question text in the results use the same license. [HotpotQA](https://hotpotqa.github.io/) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

## Development

```sh
python -m pip install -r requirements-dev.txt
python -m ruff check .
python -m pytest
```

Tests exercise retrieval and scoring logic, ingestion rollback, API contracts and the offline benchmark pipeline. Tests substitute the model calls. The recorded demo exercises real generation.

[API](api) · [Ingestion](layer1_data) · [Retrieval](layer2_retrieval) · [Adaptive control](layer3_agentic) · [Answer verification](layer4_answer) · [MIT license](LICENSE)
