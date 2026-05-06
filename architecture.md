# Catalyst Research — Architecture Guide

> An agentic Retrieval-Augmented Generation (RAG) engine for scientific literature discovery, retrieval, and hallucination-free synthesis.

---

## Table of Contents

1. [Project Structure](#project-structure)
2. [Pipeline Overview](#pipeline-overview)
3. [Detailed Component Reference](#detailed-component-reference)
4. [Data Flow](#data-flow)
5. [Configuration](#configuration)
6. [Running the Project](#running-the-project)
7. [Testing](#testing)
8. [Evaluation Suite](#evaluation-suite)

---

## Project Structure

```
Catalyst-Research/
│
├── app/                          # Core application (pipeline + API + UI)
│   ├── __init__.py
│   ├── config.py                 # Central configuration — all env vars
│   ├── main.py                   # FastAPI entrypoint
│   │
│   ├── api/                      # REST API endpoints
│   │   ├── search.py             #   POST /api/search — full pipeline execution
│   │   └── chat.py               #   POST /api/chat  — single-paper conversational Q&A
│   │
│   ├── frontend/                 # Streamlit web UI
│   │   └── streamlit_app.py      #   Interactive dark-themed research interface
│   │
│   ├── graph/                    # LangGraph orchestration
│   │   ├── graph.py              #   StateGraph definition, node wiring, compilation
│   │   ├── state.py              #   TypedDict state schema (ResearchState)
│   │   ├── routing.py            #   Conditional edge functions (stance vs synthesis)
│   │   └── nodes/                #   Individual pipeline nodes
│   │       ├── retriever.py      #     Node 1: Hybrid search + OpenAlex + PDF download
│   │       ├── reranker.py       #     Node 2: Citation/recency quality re-ranking
│   │       ├── analyst.py        #     Node 3: Structured JSON analysis + claim mapping
│   │       ├── stance.py         #     Node 4: Adversarial stance detection (COLA)
│   │       ├── synthesis.py      #     Node 5: Markdown report with inline citations
│   │       ├── verification.py   #     Node 6: NLI-based citation fact-checking
│   │       └── editor.py         #     Node 7: Rewrite/remove unsupported claims
│   │
│   ├── ingestion/                # Data ingestion pipeline
│   │   ├── openalex.py           #   OpenAlex REST client + abstract reconstruction
│   │   ├── pdf_parser.py         #   PDF download + parsing (curl_cffi + PyPDF)
│   │   ├── ingest.py             #   Batch ingestion: OpenAlex → ChromaDB
│   │   └── schema.py             #   Pydantic data models (PaperChunk, PaperMetadata)
│   │
│   ├── retrieval/                # Search and retrieval layer
│   │   ├── vectorstore.py        #   ChromaDB client, collection, upsert, filter builder
│   │   ├── embeddings.py         #   Embedding model factory (Gemini, Nomic, HuggingFace)
│   │   ├── hybrid_search.py      #   Dense + BM25 fusion with dynamic alpha tuning
│   │   ├── ensemble.py           #   Custom EnsembleRetriever with RRF implementation
│   │   └── chunking.py           #   Text splitters (abstract, fulltext, precision)
│   │
│   └── models/                   # ML model wrappers
│       ├── llm_factory.py        #   LLM factory (Google Gemini via LangChain)
│       └── nli_model.py          #   NLI entailment classifier (DeBERTa)
│
├── evaluation/                   # Evaluation & benchmarking suite
│   ├── metrics.py                #   Pure metric functions (P, R, F1, P@K, PR curve)
│   ├── plot_results.py           #   Publication-quality matplotlib charts
│   ├── run_evaluation.py         #   Automated LLM-as-Judge evaluation runner
│   ├── run_pipeline_evaluation.py #  End-to-end pipeline evaluation
│   ├── test_entity_extraction.py #   Entity extraction comparison (LLM vs NLP)
│   └── results/                  #   Generated plots and JSON results
│
├── tests/                        # PyTest unit tests (32 tests)
│   ├── test_graph.py             #   Graph compilation, routing, reranker
│   ├── test_retrieval.py         #   Chunking, schema, filters, alpha tuning
│   └── test_verification.py      #   Citation parsing, NLI, editor pass-through
│
├── etc/                          # Non-core assets
│   ├── report/                   #   LaTeX thesis report + images
│   ├── scripts/                  #   Utility scripts
│   ├── reset_db.py               #   Clear ChromaDB collection
│   └── screenshot.py             #   Selenium UI screenshot capture
│
├── chroma_db/                    # Persisted ChromaDB vector database
├── .env                          # Environment variables (API keys, model config)
├── pyproject.toml                # Python project configuration
└── README.md                     # Project readme
```

---

## Pipeline Overview

The system is orchestrated by **LangGraph** as a 7-node directed graph. Each node is a self-contained async function that reads from and writes to a shared typed state (`ResearchState`).

```
User Query
    │
    ▼
┌──────────────┐
│  RETRIEVER   │  Entity extraction → OpenAlex search → PDF download → Hybrid search
└──────┬───────┘
       │
       ▼
┌──────────────┐
│  RERANKER    │  Group chunks by paper → rank by citations + recency → top-K
└──────┬───────┘
       │
       ▼
┌──────────────┐
│   ANALYST    │  Extract findings, statistics, limitations → JSON claim map
└──────┬───────┘
       │
       ├── Binary question? ──► STANCE DETECTION (adversarial debate)
       │                              │
       │                              ▼
       └── Non-binary ──────────► SYNTHESIS (markdown report + citations)
                                      │
                                      ▼
                                 VERIFICATION (NLI entailment check)
                                      │
                                      ├── Flags found? ──► EDITOR (rewrite claims)
                                      │                        │
                                      └── Clean ───────────────┴──► END
```

---

## Detailed Component Reference

### 1. Entity Extraction (Query Analysis)

**File:** [`app/graph/nodes/retriever.py`](app/graph/nodes/retriever.py) — lines within `retriever_node()`, Step 0

The retriever node begins by calling the LLM (Gemini) with a zero-shot prompt that extracts 2–4 core scientific keywords from the user's natural language query. This replaces traditional NLP approaches (SpaCy/NLTK) which fail on domain-specific jargon.

**Prompt location:** Inline in `retriever_node()` — the `prompt` variable starting with `"You are an expert scientific data engineer..."`.

**Why LLM-based extraction:** Evaluated in [`evaluation/test_entity_extraction.py`](evaluation/test_entity_extraction.py). LLM extraction outperforms regex and SpaCy NER on complex scientific queries by understanding semantic intent rather than relying on predefined entity categories.

---

### 2. Data Ingestion (OpenAlex + PDF Parsing)

**OpenAlex API Client:** [`app/ingestion/openalex.py`](app/ingestion/openalex.py)
- `search_works()` — Single-page search with filters (year, type, citations)
- `search_works_paginated()` — Multi-page pagination for large result sets
- `reconstruct_abstract()` — Rebuilds plaintext from OpenAlex inverted index format

**PDF Parser:** [`app/ingestion/pdf_parser.py`](app/ingestion/pdf_parser.py)
- `fetch_and_parse_pdf()` — Downloads PDFs using `curl_cffi` with Chrome 120 TLS impersonation to bypass publisher bot detection (Cloudflare, MDPI, Wiley). Falls back to HTML scraping via BeautifulSoup if the response is HTML instead of PDF.

**Batch Ingestion:** [`app/ingestion/ingest.py`](app/ingestion/ingest.py)
- `ingest_from_query()` — Parallel ingestion using `ThreadPoolExecutor` (max 8 workers). Each worker downloads + chunks a paper independently; results are batch-upserted to ChromaDB once to avoid write race conditions.

**Data Schema:** [`app/ingestion/schema.py`](app/ingestion/schema.py)
- `PaperChunk` (Pydantic) — Validated paper chunk with `from_openalex_work()` factory
- `PaperMetadata` (Pydantic) — ChromaDB metadata schema
- `_normalize_study_type()` — Heuristic study classification from title keywords

---

### 3. BM25 Sparse Search

**File:** [`app/retrieval/hybrid_search.py`](app/retrieval/hybrid_search.py)

- `get_bm25_retriever()` — Builds a LangChain `BM25Retriever` from all documents in ChromaDB. Uses module-level caching (`_bm25_cache`) to avoid rebuilding the inverted index on every query. Cache is invalidated via `invalidate_bm25_cache()` whenever new documents are added.
- `_get_all_documents_for_bm25()` — Fetches all documents from ChromaDB in batches of 5000 to build the BM25 corpus.

---

### 4. Dense Semantic Search (RAG / Vector Search)

**Embedding Factory:** [`app/retrieval/embeddings.py`](app/retrieval/embeddings.py)
- Supports 4 providers: `google` (Gemini Embedding-001, 3072-dim), `nomic`, `qwen3`, `huggingface`
- Default: Google Gemini embeddings via `EMBEDDING_PROVIDER` env var

**Vector Store:** [`app/retrieval/vectorstore.py`](app/retrieval/vectorstore.py)
- `get_vectorstore()` — LangChain Chroma wrapper (singleton)
- `add_documents()` — Embeds text in batches of 16 with retry logic (handles Gemini rate limits), then upserts to ChromaDB
- `build_chroma_where()` — Converts user filters (year, citations, study type) into ChromaDB `$and`/`$gte`/`$in` syntax
- `get_dense_retriever()` — Returns a ChromaDB cosine similarity retriever

---

### 5. Hybrid Search (BM25 + Dense Fusion via RRF)

**File:** [`app/retrieval/hybrid_search.py`](app/retrieval/hybrid_search.py)

- `get_hybrid_retriever()` — Builds an `EnsembleRetriever` combining dense (Chroma cosine) + sparse (BM25) retrievers
- `_auto_tune_alpha()` — Dynamically adjusts dense vs sparse weight based on query heuristics:
  - Acronyms/uppercase terms (BRCA1, mTOR) → favor BM25 (α = 0.3)
  - Broad conceptual queries → favor dense (α = 0.7)
  - Mixed → balanced (α = 0.5)

**RRF Implementation:** [`app/retrieval/ensemble.py`](app/retrieval/ensemble.py)
- Custom `EnsembleRetriever` (extends LangChain `BaseRetriever`)
- Implements Reciprocal Rank Fusion: `score = weight / (rank + c)` where `c = 60`
- Deduplicates by `(page_content, metadata_id)` tuple

---

### 6. Text Chunking

**File:** [`app/retrieval/chunking.py`](app/retrieval/chunking.py)

| Function | Chunk Size | Overlap | Use Case |
|----------|-----------|---------|----------|
| `chunk_abstract()` | Whole text | None | Abstracts (preserves narrative arc) |
| `chunk_fulltext()` | 768 chars | 100 chars | Full PDF text (scientific prose) |
| `chunk_for_precision()` | 256 chars | 30 chars | Precise factual lookups |

Splitters use `RecursiveCharacterTextSplitter` with scientific-aware separators: `\n\n`, `\n`, `. `, `; `, `, `.

---

### 7. Graph Nodes (Pipeline Stages)

#### Node 1: Retriever ([`app/graph/nodes/retriever.py`](app/graph/nodes/retriever.py))
- **Step 0:** LLM-based entity extraction (zero-shot keyword prompt)
- **Step 1:** Live OpenAlex query with relevance guard (≥50% keyword match)
- **Step 1b:** Parallel PDF download + parse + chunk (semaphore-limited to 8 concurrent)
- **Step 2:** Hybrid BM25 + dense search on ChromaDB, filtered to active paper IDs

#### Node 2: Reranker ([`app/graph/nodes/reranker.py`](app/graph/nodes/reranker.py))
- Groups all chunks by `paper_id` → concatenates into mega-strings per paper
- Ranks unique papers by: `quality_score = citations + recency_tiebreaker`
- Returns top-K papers (default: 20, configurable via `RERANKED_TOP_K`)

#### Node 3: Analyst ([`app/graph/nodes/analyst.py`](app/graph/nodes/analyst.py))
- **Prompt:** Extracts primary finding, methodology, key statistics, limitations per paper
- **Output:** Structured JSON with `papers_analyzed[]`, `patterns{}`, `claim_to_paper_map[]`
- Dynamic context budget: ~120K chars divided equally across papers

#### Node 4: Stance Detection ([`app/graph/nodes/stance.py`](app/graph/nodes/stance.py))
- Only runs for binary/polarized questions (routed by [`app/graph/routing.py`](app/graph/routing.py))
- **COLA framework:** For each paper, runs Yes advocate + No advocate in parallel, then a Decision Maker
- **Output:** Per-paper stance (`yes`/`no`/`possibly`/`mixed`) with confidence scores
- Aggregates into consensus percentages

#### Node 5: Synthesis ([`app/graph/nodes/synthesis.py`](app/graph/nodes/synthesis.py))
- **Prompt:** Generates a thematically organized markdown report with `[paper_id]` inline citations
- Sections: Executive Summary, Background, Key Findings, Consensus & Contradictions, Limitations, Conclusion
- Integrates consensus data from stance detection if available

#### Node 6: Verification ([`app/graph/nodes/verification.py`](app/graph/nodes/verification.py))
- Parses `[paper_id]` citations from the synthesis text
- For each cited sentence, runs NLI classification (DeBERTa) against source chunks
- Flags: `CONTRADICTION`, `WEAK_SUPPORT`, `MISSING_SOURCE`

#### Node 7: Editor ([`app/graph/nodes/editor.py`](app/graph/nodes/editor.py))
- Only runs if verification flags exist (routed by `route_verification()`)
- Rewrites unsupported claims with hedging language or removes them
- Appends verification warnings to the final output

---

### 8. LLM Prompts

All system prompts are defined as `ChatPromptTemplate` constants at the top of their respective node files:

| Prompt | File | Variable |
|--------|------|----------|
| Entity extraction | `nodes/retriever.py` | Inline in `retriever_node()` |
| Keyword expansion (retry) | `nodes/retriever.py` | Inline `expand_prompt` |
| Structured analysis | `nodes/analyst.py` | `ANALYST_PROMPT` |
| Yes advocate (stance) | `nodes/stance.py` | `DEBATE_PROMPT_YES` |
| No advocate (stance) | `nodes/stance.py` | `DEBATE_PROMPT_NO` |
| Decision maker (stance) | `nodes/stance.py` | `DECISION_MAKER_PROMPT` |
| Report synthesis | `nodes/synthesis.py` | `SYNTHESIS_PROMPT` |
| Claim editor | `nodes/editor.py` | `EDITOR_PROMPT` |
| Single-paper chat | `api/chat.py` | `CHAT_PROMPT` |

---

### 9. NLI Verification Model

**File:** [`app/models/nli_model.py`](app/models/nli_model.py)

- Model: `cross-encoder/nli-deberta-v3-base` (HuggingFace)
- Singleton pattern: loaded once, cached globally
- `classify_entailment(premise, hypothesis)` → `{label, score}` or `None` if model unavailable
- Classifies: `ENTAILMENT` / `CONTRADICTION` / `NEUTRAL`

---

### 10. Conditional Routing

**File:** [`app/graph/routing.py`](app/graph/routing.py)

| Function | Decision | Trigger |
|----------|----------|---------|
| `route_stance_or_synthesis()` | After analyst → stance or synthesis | Binary indicators in query ("does", "is", "effective", etc.) |
| `route_verification()` | After verification → editor or END | Presence of verification flags |

---

## Data Flow

```
ResearchState (TypedDict) — shared across all nodes
────────────────────────────────────────────────────
user_query: str                  ← Set at pipeline start
metadata_filters: dict           ← Set at pipeline start

retrieved_chunks: [PaperChunkState]   ← Written by retriever
top_papers: [PaperChunkState]         ← Written by reranker

structured_analysis: str              ← Written by analyst (JSON)
paper_stance_map: dict                ← Written by stance_detection
consensus_data: dict                  ← Written by stance_detection

raw_synthesis: str                    ← Written by synthesis (markdown)
verification_flags: [str]             ← Written by verification
verified_synthesis: str               ← Written by verification or editor

error: Optional[str]                  ← Written by any node on failure
```

---

## Configuration

All settings are loaded from `.env` via [`app/config.py`](app/config.py):

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_PROVIDER` | `gemini` | LLM backend |
| `GOOGLE_API_KEY` | — | Gemini API key |
| `GOOGLE_MODEL` | `gemini-3.1-flash-lite-preview` | Gemini model variant |
| `EMBEDDING_PROVIDER` | `google` | Embedding model (google/nomic/qwen3/huggingface) |
| `CHROMA_PERSIST_DIR` | `chroma_db` | ChromaDB storage path |
| `CHROMA_COLLECTION_NAME` | `scientific_papers` | Collection name |
| `OPENALEX_EMAIL` | — | Email for OpenAlex polite pool |
| `NLI_MODEL` | `cross-encoder/nli-deberta-v3-base` | NLI verification model |
| `NLI_DEVICE` | `-1` | Device for NLI (-1 = CPU) |
| `HYBRID_ALPHA` | `0.6` | Default dense weight (0 = pure BM25, 1 = pure dense) |
| `RETRIEVAL_TOP_K` | `100` | Documents per retriever |
| `RERANKED_TOP_K` | `20` | Papers after re-ranking |
| `CHUNK_SIZE` | `768` | Full-text chunk size (chars) |
| `CHUNK_OVERLAP` | `100` | Chunk overlap (chars) |

---

## Running the Project

### FastAPI Backend
```bash
uvicorn app.main:app --reload
```

### Streamlit Frontend
```bash
streamlit run app/frontend/streamlit_app.py
```

### API Endpoints
| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/search` | Execute full research pipeline |
| `POST` | `/api/chat` | Chat with a specific paper |
| `POST` | `/api/ingest` | Ingest papers from OpenAlex |
| `GET` | `/api/stats` | ChromaDB collection statistics |
| `GET` | `/health` | Health check |

---

## Testing

```bash
python -m pytest tests/ -v
```

**32 unit tests** covering:
- `test_graph.py` — State creation, conditional routing, reranker logic, graph compilation
- `test_retrieval.py` — Chunking strategies, schema validation, filter building, alpha tuning
- `test_verification.py` — Citation parsing, NLI model, editor pass-through

---

## Evaluation Suite

Located in [`evaluation/`](evaluation/):

| File | Purpose |
|------|---------|
| `metrics.py` | Pure metric functions: precision, recall, F1, accuracy, P@K, 11-point interpolated PR curve |
| `run_evaluation.py` | Automated LLM-as-Judge evaluation across 5 scientific domains |
| `run_pipeline_evaluation.py` | End-to-end pipeline evaluation with ground truth |
| `plot_results.py` | Generates publication-quality bar charts and PR curves |
| `test_entity_extraction.py` | Compares LLM vs traditional NLP entity extraction |
| `results/` | Generated JSON results and plot images |
