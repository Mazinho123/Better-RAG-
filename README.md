# 🧠 Agentic RAG Pipeline

> A production-grade, multi-layer **Retrieval-Augmented Generation (RAG)** system with an agentic control loop, hybrid search, and self-correcting answer synthesis — designed to solve the hard problems that naive RAG cannot.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi)](https://fastapi.tiangolo.com/)
[![LLM](https://img.shields.io/badge/LLM-Groq%20%7C%20Ollama-orange)](https://groq.com/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## 📋 Table of Contents

1. [Overview](#overview)
2. [Features](#features)
3. [Architecture: Normal RAG vs. This Agentic RAG](#architecture-normal-rag-vs-this-agentic-rag)
4. [System Architecture Deep Dive](#system-architecture-deep-dive)
5. [Project Structure](#project-structure)
6. [Getting Started](#getting-started)
7. [Configuration](#configuration)
8. [API Reference](#api-reference)
9. [Key Design Decisions](#key-design-decisions)
10. [Contributing](#contributing)
11. [License](#license)

---

## Overview

Standard RAG systems are fragile. They split documents blindly, retrieve by embedding similarity alone, and ask an LLM to generate an answer with whatever context they found — with no ability to detect when that context is wrong, incomplete, or irrelevant.

This system takes a fundamentally different approach. Instead of a linear pipeline, it implements a **four-layer agentic architecture** that:

- Chunks documents **semantically**, not by character count
- Retrieves using **hybrid search** (dense vectors + sparse BM25) fused with RRF
- **Reranks** candidates with a Cross-Encoder for precision
- Uses an **Agentic Planner** to decompose complex queries into ordered retrieval sub-steps
- Runs an **iterative control loop** that detects reasoning gaps and retries
- **Verifies** the final answer against extracted evidence before responding
- Gracefully **abstains** when confidence is too low rather than hallucinating

---

## Features

| Category | Capability |
| :--- | :--- |
| 📄 **Document Ingestion** | PDF, DOCX, HTML, plain text via pluggable parsers |
| ✂️ **Semantic Chunking** | Paragraph → sentence → word boundary splitting with context prefix injection |
| 🔍 **Hybrid Search** | Vector (ChromaDB) + BM25 with configurable weights |
| 🔀 **Rank Fusion** | Reciprocal Rank Fusion (RRF) to merge retrieval result lists |
| 🎯 **Reranking** | Cross-Encoder (`ms-marco-MiniLM-L-6-v2`) for precise re-scoring |
| 🤖 **Agentic Planning** | Multi-step query decomposition with topological dependency ordering |
| 🔗 **Evidence Chains** | Step-wise retrieval that accumulates evidence before answering |
| 🕵️ **Gap Detection** | LLM-as-Judge to evaluate sufficiency; triggers query refinement and retry |
| 📝 **Staged Synthesis** | Draft → Citation Extraction → Verification → Confidence Scoring |
| 🛡️ **Safe Abstention** | Automatically refuses to answer below a configurable confidence threshold |
| 💬 **LLM Backends** | Groq (primary, `llama-3.3-70b-versatile`) + Ollama (local fallback) |
| 🌐 **REST API** | FastAPI-based API for ingestion and querying |

---

## Architecture: Normal RAG vs. This Agentic RAG

### Normal RAG — Linear & Brittle

A typical RAG system follows a simple, single-pass pipeline. It has no ability to reason about whether it found the right information or to correct itself.

```mermaid
graph LR
    A([User Query]) --> B[Embed Query]
    B --> C[(Vector DB)]
    C --> D[Retrieve Top-K Chunks]
    D --> E[Stuff into Prompt]
    A --> E
    E --> F[LLM Generate]
    F --> G([Final Answer])

    style A fill:#6366f1,color:#fff,stroke:none
    style G fill:#10b981,color:#fff,stroke:none
    style F fill:#f59e0b,color:#fff,stroke:none
    style C fill:#3b82f6,color:#fff,stroke:none
```

**Failure Modes:**
- 🔴 Splits documents mid-sentence → destroys context
- 🔴 Vector-only retrieval misses exact keyword matches
- 🔴 No reranking → irrelevant chunks reach the LLM
- 🔴 No reasoning → cannot answer multi-hop questions
- 🔴 Hallucinates confidently when context is missing
- 🔴 No self-correction or retry mechanism

---

### This Agentic RAG — Iterative & Robust

This system replaces the linear pipeline with an **intelligent control loop** across four specialized layers.

```mermaid
graph TD
    Q([User Query]) --> R[Layer 3: Router]
    R -->|Complex| PL[Planner — Decompose into Sub-steps]
    R -->|Simple| RA[Retriever Agent]

    subgraph "🗄️ Layer 1: Data"
        direction LR
        PA[Parsers] --> CH[Semantic Chunker]
        CH --> EM[Embedder]
        EM --> IDX[Indexer]
    end

    subgraph "🔍 Layer 2: Retrieval"
        direction TB
        RA --> VS[Vector Search]
        RA --> BM[BM25 Search]
        VS --> RRF[RRF Fusion]
        BM --> RRF
        RRF --> CR[Cross-Encoder Reranker]
        CR --> CP[Context Packer]
    end

    subgraph "🤖 Layer 3: Agentic Control Loop"
        direction TB
        PL --> RA
        CP --> EC[Evidence Chain Builder]
        EC --> JD{Judge: Info Sufficient?}
        JD -->|No — Gap Detected| QR[Query Rewriter]
        QR -.->|Retry| RA
        JD -->|Max Retries Reached| AB([⚠️ Safe Abstention])
    end

    subgraph "✍️ Layer 4: Answer"
        direction TB
        JD -->|Yes| DG[Draft Generator]
        DG --> CE[Citation Extractor]
        CE --> VF[Verifier]
        VF --> CS[Confidence Scorer]
        CS -->|Score ≥ 0.7| FA([✅ Verified Final Answer])
        CS -->|Score < 0.4| AB
    end

    style Q fill:#6366f1,color:#fff,stroke:none
    style FA fill:#10b981,color:#fff,stroke:none
    style AB fill:#ef4444,color:#fff,stroke:none
    style JD fill:#f59e0b,color:#fff,stroke:none
```

---

### Feature Comparison

| Feature | Normal RAG | This Agentic RAG |
| :--- | :---: | :---: |
| **Chunking** | Fixed character/token limits | ✅ Semantic (paragraph → sentence → word) |
| **Context Metadata** | None | ✅ Title prefix injected into every chunk |
| **Retrieval** | Vector-only | ✅ Hybrid: Vector + BM25 |
| **Result Fusion** | N/A | ✅ Reciprocal Rank Fusion (RRF) |
| **Reranking** | None | ✅ Cross-Encoder reranker |
| **Query Decomposition** | Single-shot | ✅ Agentic multi-step planner |
| **Evidence Building** | Single retrieval pass | ✅ Iterative evidence chain |
| **Self-Correction** | None | ✅ Gap detection + query rewriting |
| **Answer Verification** | None | ✅ LLM-as-Judge verification pass |
| **Confidence Scoring** | None | ✅ Numeric confidence score |
| **Safe Abstention** | Hallucinates | ✅ Abstains when score < threshold |
| **Multi-hop Reasoning** | Cannot handle | ✅ Dependency-ordered sub-queries |

---

## Problems Normal RAG Cannot Solve (And How This System Does)

Normal RAG fails in predictable, well-documented ways. Each failure mode below is a real-world limitation — and each has a specific, targeted solution built into this architecture.

---

### ❌ Problem 1: Context Destruction via Naive Chunking

**What normal RAG does:**
Splits documents by a fixed character or token count (e.g., every 512 characters), completely ignoring sentence or paragraph boundaries.

**The consequence:**
```
Original text:
"The quarterly revenue grew by 23%. This growth was primarily driven
by the expansion into Southeast Asian markets."

Normal RAG chunk boundary falls here ↓
Chunk A: "...The quarterly revenue grew by 23%. This growth was primarily"
Chunk B: "driven by the expansion into Southeast Asian markets..."
```
Chunk A is now a sentence fragment. Chunk B has lost its subject. Both chunks, if retrieved in isolation, are misleading or incomplete.

**What this system does:**
The semantic chunker respects paragraph → sentence → word boundaries, **never splits mid-sentence**, and injects the document title as a context prefix into every chunk. Every chunk is self-contained and meaningful in isolation.

---

### ❌ Problem 2: The "Lost in the Middle" Retrieval Problem

**What normal RAG does:**
Retrieves solely based on vector embedding similarity (cosine distance). This works for paraphrased queries but completely fails for:
- Exact product names, codes, or IDs (e.g., "SKU-4892-B")
- Rare technical terms not well-represented in the embedding model's training data
- Named entities (person names, company names, location names)

**The consequence:**
A user queries `"What is the warranty policy for model XR-200?"`. The embedding for `XR-200` is generic. The vector search returns semantically *similar* (but wrong) warranty documents for different models because embedding similarity treats all model numbers roughly the same.

**What this system does:**
Fires **BM25 search in parallel** — a keyword-based search that gives direct, exact weight to the token `XR-200`. RRF then fuses this with the vector results. The correct document rises to the top because it scores high in *both* systems.

---

### ❌ Problem 3: Multi-Hop Reasoning Failure

**What normal RAG does:**
A single retrieval pass. One query → retrieve top-K chunks → generate. There is no concept of "I need to find A first, then use A to find B."

**The consequence:**
```
Query: "Which product line had the fastest growth, and who leads that team?"

Normal RAG: Retrieves generic chunks about growth and team structure,
but never makes the connection: growth data → identify product line →
find team lead for that specific product line.

Result: A hallucinated or generic non-answer.
```

**What this system does:**
The **Agentic Planner** decomposes this into dependency-ordered sub-steps:
```
Sub-step 1: Retrieve product line growth data   → finds: "Cloud Services, +47%"
Sub-step 2: Retrieve team lead for Cloud Services → finds: "Sarah Chen, VP Cloud"
Sub-step 3: Synthesize → "Cloud Services had the fastest growth at 47%, led by Sarah Chen"
```
Each sub-step's result informs the next. This is multi-hop reasoning — impossible in a single-pass system.

---

### ❌ Problem 4: Hallucination with False Confidence

**What normal RAG does:**
The LLM receives whatever chunks were retrieved and generates an answer. If the context is incomplete, contradictory, or irrelevant, the LLM will **still produce a fluent, confident-sounding answer** — because that is what LLMs are trained to do.

**The consequence:**
A system that sounds authoritative while being factually wrong. Users have no way to know the answer was fabricated.

**What this system does:**
Three independent anti-hallucination mechanisms:

| Mechanism | Where | What It Does |
| :--- | :--- | :--- |
| **LLM-as-Judge** | Before generation | Refuses to generate if evidence is insufficient (score < 0.6) |
| **Claim Verifier** | After generation | Checks each claim against retrieved evidence; computes `supported_ratio` |
| **Confidence Scorer** | After verification | Produces a 0–1 score; triggers abstention if score < 0.4 |

The system can say **"I don't know"** — and it does so automatically when the evidence doesn't support a confident answer.

---

### ❌ Problem 5: Silent Failure with No Retry

**What normal RAG does:**
One retrieval pass. If the retrieved context is wrong or insufficient, there is no mechanism to detect this or try again. The system fails silently.

**The consequence:**
The user gets a bad answer with no indication that the system struggled. There is no feedback loop.

**What this system does:**
The **Gap Detection & Retry** loop:
1. Judge scores the evidence chain after each retrieval step
2. If score < 0.6, a gap is detected
3. `query_rewriter.py` generates a **new, targeted query** addressing the specific gap (not just re-running the original)
4. A fresh retrieval step is executed
5. This repeats up to `MAX_RETRIES = 3` times
6. If still insufficient after 3 retries → **Safe Abstention** (explicit "I'm not confident enough to answer")

At every point, the failure is explicit, auditable, and controlled.

---

### ❌ Problem 6: Irrelevant Chunks Reaching the LLM

**What normal RAG does:**
After embedding-based retrieval, all top-K chunks are passed directly to the LLM, ranked by cosine similarity alone. Cosine similarity is a crude measure — a chunk can share topical similarity but be entirely irrelevant to the specific question.

**The consequence:**
The LLM's context window is polluted with irrelevant content, which:
- Reduces the quality of the generated answer
- Wastes the context token budget on noise
- Can actively mislead the LLM ("lost in the middle" effect)

**What this system does:**
The **Cross-Encoder Reranker** processes each query-chunk pair **together** in a single forward pass. Unlike bi-encoders (used for embedding), a cross-encoder has full attention over both the query and the chunk simultaneously, making it dramatically more precise at distinguishing truly relevant chunks from superficially similar ones. Only the top-20 highest-scored chunks after reranking are passed forward.

---

### Summary: Failure Mode Coverage

| Failure Mode | Normal RAG | This Agentic RAG |
| :--- | :---: | :---: |
| Mid-sentence context splits | ❌ Always | ✅ Never — semantic boundary chunking |
| Missing exact keyword matches | ❌ Frequent | ✅ Covered by BM25 hybrid search |
| Multi-hop / comparative queries | ❌ Cannot handle | ✅ Agentic planner + evidence chain |
| Hallucination on missing context | ❌ Common | ✅ Judge + Verifier + Confidence scorer |
| Silent failure with no retry | ❌ Always | ✅ Gap detection + query rewrite + retry |
| Irrelevant context polluting LLM | ❌ Common | ✅ Cross-Encoder reranking |
| No answer traceability | ❌ None | ✅ Citation extraction + claim verification |

---

## System Architecture Deep Dive

The pipeline is organized into four distinct, independently maintainable layers.

### Layer 1 — Data (`layer1_data/`)

Responsible for transforming raw documents into indexed, searchable chunks.

```
layer1_data/
├── parsers.py       # Pluggable parsers: PDF (pypdf), DOCX (python-docx), HTML (bs4), TXT
├── chunker.py       # Semantic chunker: paragraph → sentence → word boundaries + context prefix
├── embedder.py      # Sentence-Transformers embedding (all-MiniLM-L6-v2, dim=384)
└── indexer.py       # Dual indexer: ChromaDB (vector) + rank-bm25 (sparse), persists to disk
```

#### `parsers.py` — Document Ingestion
A pluggable parser layer that normalizes all input formats into plain text:
- **PDF** → `pypdf` extracts text page-by-page, preserving pagination metadata
- **DOCX** → `python-docx` reads paragraphs and table cells
- **HTML** → `beautifulsoup4` strips tags and extracts readable text
- **TXT** → read directly

Each parser returns a unified `Document` object with `text`, `source`, and `metadata` fields.

#### `chunker.py` — Semantic Chunking
This is where this system fundamentally differs from naive RAG. Instead of blindly slicing by character count, the chunker walks a **hierarchy of natural boundaries**:

```
Paragraph boundaries → Sentence boundaries → Word boundaries
```

It attempts to fill each chunk up to `CHUNK_SIZE` (512 tokens) while never crossing a paragraph boundary if it can help it. If a paragraph itself exceeds the limit, it falls back to sentence boundaries; if a sentence is too long, it falls back to word splits.

Every chunk is then prefixed with the document title:
```
Context: <Document Title> | <chunk text here...>
```
This guarantees that even a chunk retrieved in complete isolation still carries its origin context — a critical property for accurate citation and verification.

#### `embedder.py` — Embedding
Uses `sentence-transformers` (`all-MiniLM-L6-v2`, 384-dimensional output) to convert each chunk into a dense vector. This model is chosen for its balance of quality and speed — small enough to run locally, accurate enough for precise retrieval.

#### `indexer.py` — Dual Indexing
Persists chunks into **two parallel indexes** simultaneously:
- **ChromaDB** (vector store) → stores embeddings on disk at `storage/chroma/`
- **BM25 index** (`rank-bm25`) → serialized as a pickle at `storage/bm25_index.pkl`

Both indexes are built from the same set of chunks, ensuring consistency between vector and keyword retrieval.

---

### Layer 2 — Retrieval (`layer2_retrieval/`)

Retrieves the most relevant chunks using two complementary search strategies, then fuses and reranks them.

```
layer2_retrieval/
├── vector_search.py    # Dense embedding similarity search via ChromaDB (top-K=30)
├── bm25_search.py      # Sparse keyword search via rank-bm25 (top-K=30)
├── hybrid_fusion.py    # Reciprocal Rank Fusion: merges two ranked lists (RRF k=60)
├── reranker.py         # Cross-Encoder reranking (ms-marco-MiniLM-L-6-v2, top-N=20)
└── context_packer.py   # Packs top chunks into a token-budgeted context window (4000 tokens)
```

#### Step 1: Dual Parallel Search

For every incoming query, the Retriever Agent fires **two searches simultaneously**:

**`vector_search.py` — Dense Semantic Search**
Converts the query into a 384-dim embedding and finds the top-30 most *semantically similar* chunks in ChromaDB using cosine similarity. This search understands paraphrased intent — a query about "cars" will correctly match chunks about "automobiles" and "vehicles". It captures *meaning*.

**`bm25_search.py` — Sparse Keyword Search**
Runs a classic BM25 (Best Matching 25) frequency-weighted keyword search against the BM25 index. This search finds the top-30 chunks with the best exact word overlap. It excels at finding specific names, product codes, acronyms, or technical terms that embedding similarity might miss because they are rare in the training corpus. It captures *exactness*.

> Neither search is sufficient alone — vector misses exact matches, BM25 misses paraphrased intent. Both are necessary.

#### Step 2: Reciprocal Rank Fusion (`hybrid_fusion.py`)

Both result lists (each ranked 1–30) are merged into a single unified ranking using **Reciprocal Rank Fusion**:

```
score(chunk) = 1 / (k + rank_vector) + 1 / (k + rank_bm25)
```

where `k = 60` (configured in `config.py` as `RRF_K`). A chunk that ranks high in **both** lists gets a very high fused score. A chunk only found by one system gets a lower score.

The key advantage of RRF: it works purely on **rank positions**, not raw scores — so it doesn't require normalizing scores between two completely different scoring systems (cosine similarity vs. BM25 term frequency). Robust, simple, and empirically effective.

#### Step 3: Cross-Encoder Reranking (`reranker.py`)

The top fused candidates (top-20, configured as `RERANK_TOP_N`) are passed to the **Cross-Encoder Reranker** (`cross-encoder/ms-marco-MiniLM-L-6-v2`).

Unlike bi-encoder embeddings that encode the query and chunk *independently*, a Cross-Encoder reads them **together** in a single forward pass — giving it full token-level attention across the query-chunk pair. This allows it to detect nuanced relevance that embedding cosine similarity cannot (e.g., a chunk that shares keywords but answers a completely different question will score low). It is far more accurate, but slower — which is acceptable since it runs on only 20 candidates, not the entire index.

#### Step 4: Context Packing (`context_packer.py`)

The reranked chunks are passed to the **Context Packer**, which greedily selects chunks from highest-ranked downward, using `tiktoken` to count tokens precisely, until the **4,000-token budget** (`CONTEXT_TOKEN_BUDGET`) is filled. This ensures the LLM always receives the richest possible context without exceeding its context window.

**Full retrieval flow in plain English:**
```
Query → [Vector Search ∥ BM25 Search] → Merge with RRF → Rerank top-20 → Pack into 4k-token context
```

---

### Layer 3 — Agentic Control (`layer3_agentic/`)

The brain of the system. Manages reasoning, planning, and iterative self-correction.

```
layer3_agentic/
├── control_loop.py      # Orchestrates the full agentic loop (up to MAX_RETRIES=3)
├── router.py            # Classifies query complexity → simple retrieval or full planning
├── planner.py           # Decomposes complex queries into dependency-ordered sub-steps
├── retriever_agent.py   # Executes a single retrieval step against Layer 2
├── evidence_chain.py    # Accumulates and manages the growing evidence chain
├── judge.py             # LLM-as-Judge: scores sufficiency of evidence (threshold=0.6)
├── query_rewriter.py    # Rewrites failed queries to fill detected gaps
├── reasoning_pass.py    # Optional structured reasoning step before draft generation
├── memory.py            # Short-term conversation memory across turns
├── draft_generator.py   # Generates a candidate answer from the evidence chain
└── llm_client.py        # Unified LLM client: Groq primary, Ollama fallback
```

#### `router.py` — Query Complexity Classifier
The first thing the system does with any query is **classify its complexity**. Simple factual lookups ("What is X?") are routed directly to the Retriever Agent for a single-pass retrieval. Complex queries ("Compare X and Y", "How does A affect B given C?") are routed to the Planner for decomposition. This avoids the overhead of full agentic planning for trivial queries.

#### `planner.py` — Multi-Step Retrieval Planner
For complex queries, the Planner uses an LLM to decompose the query into a sequence of **atomic retrieval sub-steps**, each of which can be answered independently. Dependencies between sub-steps are resolved using a **topological sort**, ensuring that a sub-step which depends on the result of a previous one is always executed after it. For example:

```
Query: "Compare the revenue of Company A and Company B and explain the difference"
  → Sub-step 1: Retrieve revenue data for Company A
  → Sub-step 2: Retrieve revenue data for Company B  
  → Sub-step 3: Retrieve analysis of factors driving revenue differences (depends on 1+2)
```

#### `retriever_agent.py` — Single-Step Retriever
Executes one retrieval sub-step by calling the full Layer 2 pipeline (vector + BM25 + RRF + rerank + pack) for its assigned sub-query. Returns the packed context to be added to the Evidence Chain.

#### `evidence_chain.py` — Evidence Accumulator
Maintains a **growing chain of evidence** across all retrieval sub-steps. Rather than replacing the context on each retry, it accumulates all retrieved chunks across iterations, deduplicating by chunk ID. This ensures that evidence from earlier sub-steps is not lost when later sub-steps are executed.

#### `judge.py` — LLM-as-Judge Sufficiency Check
After each retrieval step, the Judge evaluates whether the current evidence chain is sufficient to answer the original query. It uses the LLM itself to score sufficiency on a 0–1 scale. If the score is **≥ 0.6** (`JUDGE_SUFFICIENCY_THRESHOLD`), the loop proceeds to answer generation. If not, a gap is detected and the loop retries.

This prevents spending expensive LLM tokens on answer generation when the context is clearly insufficient.

#### `query_rewriter.py` — Gap-Aware Query Refinement
When the Judge detects a gap, the Query Rewriter analyzes what evidence *was* found vs. what is *still missing* and generates a refined query targeting the specific gap. This is fundamentally more targeted than simply re-running the original query.

#### `control_loop.py` — The Orchestrator
Binds all the above components into the full agentic loop:
```
Route → Plan → [Retrieve → Build Evidence → Judge] → (retry up to MAX_RETRIES=3) → Reason → Draft
```
If `MAX_RETRIES` is exhausted without sufficient evidence, the loop triggers **Safe Abstention** rather than proceeding to a low-quality answer.

#### `llm_client.py` — Unified LLM Interface
Provides a single client interface for all LLM calls in Layer 3. Uses **Groq** (`llama-3.3-70b-versatile`) as the primary provider. If Groq is unavailable or the API key is missing, it **automatically falls back to a local Ollama instance**, ensuring the system can operate fully offline.

---

### Layer 4 — Answer (`layer4_answer/`)

Transforms the draft into a verified, cited, and confidence-scored final response.

```
layer4_answer/
├── generator.py           # Full answer generation with system prompt and evidence context
├── citation_extractor.py  # Extracts source citations from the draft
├── verifier.py            # Verifies each claim in the draft against the evidence chain
├── confidence_scorer.py   # Calculates an overall confidence score (0.0–1.0)
└── response_builder.py    # Assembles the final response object (answer + citations + score)
```

#### `generator.py` — Draft Answer Generation
Once the Judge confirms sufficient evidence, the generator constructs a full LLM prompt containing the original query, the packed evidence context from the Evidence Chain, and a system prompt instructing the LLM to answer strictly from the provided context. The result is a **draft answer** — not yet verified or scored.

#### `citation_extractor.py` — Source Attribution
Parses the draft answer to identify and extract all source references. Each citation is mapped back to the specific chunk ID it was derived from, enabling traceable, auditable answers. The output is a structured list of `(claim, source_chunk_id)` pairs.

#### `verifier.py` — Claim Verification
This is the anti-hallucination layer. For each claim in the draft answer, the verifier checks whether it can be **directly traced back to the retrieved evidence chunks**. It computes an `overall_supported_ratio`:

```
overall_supported_ratio = verified_claims / total_claims
```

A claim is considered verified if it is semantically entailed by at least one chunk in the Evidence Chain. Claims that cannot be grounded in evidence are flagged.

#### `confidence_scorer.py` — Confidence Scoring
Combines the `overall_supported_ratio` from the verifier with other signals (evidence coverage, retrieval scores) into a single **confidence score from 0.0 to 1.0**. The score is then evaluated against two thresholds:

| Score | Action |
| :---: | :--- |
| `≥ 0.7` (`CONFIDENCE_HIGH`) | Answer is delivered with full confidence |
| `0.4 – 0.7` | Answer is delivered with a low-confidence caveat |
| `< 0.4` (`CONFIDENCE_LOW`) | System **abstains** — refuses to answer |

#### `response_builder.py` — Final Response Assembly
Assembles the final response object returned by the API:
```json
{
  "answer": "Based on the retrieved evidence...",
  "citations": ["doc_1_chunk_3", "doc_2_chunk_7"],
  "confidence_score": 0.84,
  "abstained": false,
  "retries_used": 1
}
```

**Full answer flow in plain English:**
```
Evidence Chain → Draft Generation → Citation Extraction → Claim Verification
  → Confidence Scoring → [Abstain | Low-confidence answer | Confident answer]
```

---

## Project Structure

```
Halp/
├── config.py                  # ⚙️ Central configuration for all tuneable parameters
├── requirements.txt           # 📦 Python dependencies
├── .env                       # 🔑 Environment variables (API keys — not committed)
│
├── layer1_data/               # 🗄️ Data ingestion, chunking & indexing
│   ├── parsers.py
│   ├── chunker.py
│   ├── embedder.py
│   └── indexer.py
│
├── layer2_retrieval/          # 🔍 Hybrid search, fusion & reranking
│   ├── vector_search.py
│   ├── bm25_search.py
│   ├── hybrid_fusion.py
│   ├── reranker.py
│   └── context_packer.py
│
├── layer3_agentic/            # 🤖 Agentic planning, control loop & reasoning
│   ├── control_loop.py
│   ├── router.py
│   ├── planner.py
│   ├── retriever_agent.py
│   ├── evidence_chain.py
│   ├── judge.py
│   ├── query_rewriter.py
│   ├── reasoning_pass.py
│   ├── memory.py
│   ├── draft_generator.py
│   └── llm_client.py
│
├── layer4_answer/             # ✍️ Answer generation, verification & confidence scoring
│   ├── generator.py
│   ├── citation_extractor.py
│   ├── verifier.py
│   ├── confidence_scorer.py
│   └── response_builder.py
│
├── api/                       # 🌐 FastAPI REST endpoints
├── frontend/                  # 🖥️ Frontend UI
├── data/                      # 📂 Raw documents to ingest
└── storage/                   # 💾 Persisted indexes (ChromaDB + BM25 pickle)
    ├── chroma/
    └── bm25_index.pkl
```

---

## Getting Started

### Prerequisites

- Python 3.10+
- A [Groq API key](https://console.groq.com/) (free tier available) **or** a local [Ollama](https://ollama.com/) instance

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/agentic-rag-pipeline.git
cd agentic-rag-pipeline
```

### 2. Create a Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
# Required: Groq API Key (primary LLM provider)
GROQ_API_KEY=your_groq_api_key_here

# Optional: Ollama fallback (if running locally)
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2
```

### 5. Ingest Documents

Drop your documents (PDF, DOCX, HTML, TXT) into the `data/` folder, then run:

```bash
python -m layer1_data.indexer
```

This will parse, chunk, embed, and index all documents into both ChromaDB and the BM25 index.

### 6. Start the API Server

```bash
uvicorn api.main:app --reload --port 8000
```

The API will be available at `http://localhost:8000`. Visit `http://localhost:8000/docs` for the interactive Swagger UI.

---

## Configuration

All tuneable parameters are centralized in `config.py`. No need to hunt through multiple files.

| Parameter | Default | Description |
| :--- | :---: | :--- |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Primary LLM model via Groq |
| `GROQ_TEMPERATURE` | `0.1` | LLM temperature (low = more deterministic) |
| `GROQ_MAX_TOKENS` | `4096` | Max tokens per LLM response |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-Transformers embedding model |
| `EMBEDDING_DIMENSION` | `384` | Output embedding dimension |
| `CHUNK_SIZE` | `512` | Max tokens per chunk |
| `CHUNK_OVERLAP` | `64` | Overlap tokens between adjacent chunks |
| `MIN_CHUNK_SIZE` | `50` | Minimum tokens to keep a chunk |
| `VECTOR_TOP_K` | `30` | Candidates retrieved from vector search |
| `BM25_TOP_K` | `30` | Candidates retrieved from BM25 search |
| `RRF_K` | `60` | RRF fusion constant |
| `VECTOR_WEIGHT` | `0.6` | Fusion weight for vector results |
| `BM25_WEIGHT` | `0.4` | Fusion weight for BM25 results |
| `RERANK_TOP_N` | `20` | Top candidates sent to Cross-Encoder |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-Encoder model |
| `CONTEXT_TOKEN_BUDGET` | `4000` | Max tokens packed into the LLM context |
| `MAX_RETRIES` | `3` | Agentic loop retry budget |
| `JUDGE_SUFFICIENCY_THRESHOLD` | `0.6` | Evidence sufficiency score to proceed |
| `CONFIDENCE_HIGH` | `0.7` | Score above which answer is delivered confidently |
| `CONFIDENCE_LOW` | `0.4` | Score below which system abstains |

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/ingest` | Upload and index a new document |
| `POST` | `/query` | Submit a query and receive a verified answer |
| `GET` | `/health` | Health check |
| `GET` | `/docs` | Interactive Swagger UI |

### Example: Query Request

```json
POST /query
{
  "query": "What are the main differences between X and Y?",
  "top_k": 10
}
```

### Example: Query Response

```json
{
  "answer": "Based on the retrieved evidence, X differs from Y in three key ways...",
  "citations": ["doc_1_chunk_3", "doc_2_chunk_7"],
  "confidence_score": 0.84,
  "abstained": false,
  "retries_used": 1
}
```

---

## Key Design Decisions

### Why Hybrid Search instead of Vector-only?
Vector search is great at semantic similarity but misses exact keyword matches (e.g., product codes, names, technical terms). BM25 is excellent at exact matches but misses paraphrased queries. Combining both covers both failure modes. RRF fusion does not require score normalization, making it robust to distributional differences between the two systems.

### Why a Cross-Encoder Reranker?
Bi-encoder embeddings (used by vector search) encode the query and document independently. Cross-Encoders process the query and document *together*, enabling full token-level interaction. This makes reranking far more accurate, at the cost of speed — which is acceptable since it only runs on a small shortlist (top 20).

### Why an Agentic Loop instead of a single prompt?
Complex queries (e.g., "Compare the revenue trends of company A and company B over the last 3 years") require information from multiple, potentially disparate documents. A single retrieval pass cannot reliably gather all necessary context. The planner decomposes this into atomic sub-queries that can be retrieved independently and then combined.

### Why Safe Abstention?
A system that confidently provides wrong information is more dangerous than one that says "I don't know." The verifier and confidence scorer ensure the system is calibrated — it only answers with high confidence when evidence actually supports the claims.

---

## Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Make your changes and add tests if applicable
4. Commit your changes (`git commit -m 'feat: add your feature'`)
5. Push to the branch (`git push origin feature/your-feature`)
6. Open a Pull Request

Please ensure your code follows the existing style and all existing functionality remains intact.

---

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
