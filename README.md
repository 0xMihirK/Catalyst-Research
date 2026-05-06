<p align="center">
  <img src="docs/images/ui_search.png" alt="Catalyst Research — Search Interface" width="100%"/>
</p>

<h1 align="center">🔬 Catalyst Research</h1>
<p align="center">
  <strong>AI-Powered Scientific Research Engine — Search 450M+ papers with hallucination-free synthesis</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.11+-blue?logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/LangGraph-Orchestration-667eea?logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCI+PC9zdmc+" alt="LangGraph"/>
  <img src="https://img.shields.io/badge/ChromaDB-Vector_Store-48bb78" alt="ChromaDB"/>
  <img src="https://img.shields.io/badge/Gemini-Embeddings_3072d-ed8936" alt="Gemini"/>
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT License"/>
</p>

---

## Overview

Catalyst Research is an agentic **Retrieval-Augmented Generation (RAG)** engine that automates the discovery, retrieval, and synthesis of scholarly research. It combines **BM25 sparse search** with **dense semantic search** (3072-dimensional Gemini embeddings), fused via **Reciprocal Rank Fusion (RRF)**, and orchestrated through a 7-node **LangGraph** pipeline.

Every generated claim is verified against source papers using **NLI-based fact-checking** (DeBERTa-v3), ensuring hallucination-free scientific summaries with inline citations.

### Key Capabilities
- 🔍 **Hybrid Search** — BM25 + dense vector fusion with dynamic alpha tuning
- 📡 **Live Data** — Real-time querying of 450M+ papers via OpenAlex API
- 🛡️ **Anti-Hallucination** — NLI verification flags unsupported claims
- 🕵️ **Bot Bypass** — TLS fingerprint impersonation (Chrome 120) for PDF harvesting
- ⚖️ **Stance Detection** — Adversarial debate framework for binary research questions
- 📊 **Interactive UI** — Dark-themed Streamlit frontend with citation-linked evidence

---

## Architecture

<p align="center">
  <img src="docs/images/architecture.png" alt="Pipeline Architecture" width="90%"/>
</p>

The system operates as a **7-node directed graph** managed by LangGraph:

```
User Query → Entity Extraction → OpenAlex Search → Relevance Guard
    → PDF Download & Chunking → Hybrid BM25+Dense Search (RRF)
    → Reranker → Analyst → Stance Detection (binary queries)
    → Synthesis → NLI Verification → Editor → Final Report
```

| Node | Purpose |
|------|---------|
| **Retriever** | LLM entity extraction → OpenAlex query → parallel PDF download → hybrid search |
| **Reranker** | Groups chunks by paper, ranks by citations + recency, returns top-20 |
| **Analyst** | Extracts findings, statistics, limitations per paper as structured JSON |
| **Stance** | Adversarial yes/no debate per paper (binary questions only) |
| **Synthesis** | Generates markdown report with `[paper_id]` inline citations |
| **Verification** | NLI entailment check on every cited claim |
| **Editor** | Rewrites or removes unsupported claims |

---

## Demo

<p align="center">
  <img src="docs/images/ui_synthesis.png" alt="Synthesis Output" width="100%"/>
</p>

---

## Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/0xMihirK/Catalyst-Research.git
cd Catalyst-Research
pip install -e .
```

### 2. Configure Environment

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_gemini_api_key
GOOGLE_MODEL=gemini-3.1-flash-lite-preview
EMBEDDING_PROVIDER=google
OPENALEX_EMAIL=your_email@example.com
```

### 3. Run

**Streamlit Frontend (Recommended):**
```bash
streamlit run app/frontend/streamlit_app.py
```

**FastAPI Backend:**
```bash
uvicorn app.main:app --reload --port 8000
```

**API Endpoints:**
| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/search` | Execute full research pipeline |
| `POST` | `/api/chat` | Chat with a specific paper |
| `GET` | `/api/stats` | ChromaDB collection statistics |
| `GET` | `/health` | Health check |

---

## Project Structure

```
Catalyst-Research/
├── app/
│   ├── config.py                 # Central configuration (all env vars)
│   ├── main.py                   # FastAPI entrypoint
│   ├── api/                      # REST endpoints (search, chat)
│   ├── frontend/                 # Streamlit dark-themed UI
│   ├── graph/                    # LangGraph orchestration
│   │   ├── graph.py              #   StateGraph definition & compilation
│   │   ├── state.py              #   TypedDict state schema
│   │   ├── routing.py            #   Conditional edge functions
│   │   └── nodes/                #   7 pipeline nodes
│   │       ├── retriever.py      #     Hybrid search + OpenAlex + PDF
│   │       ├── reranker.py       #     Citation/recency ranking
│   │       ├── analyst.py        #     Structured analysis
│   │       ├── stance.py         #     Adversarial stance detection
│   │       ├── synthesis.py      #     Markdown report generation
│   │       ├── verification.py   #     NLI fact-checking
│   │       └── editor.py         #     Claim rewriting
│   ├── ingestion/                # Data pipeline
│   │   ├── openalex.py           #   OpenAlex REST client
│   │   ├── pdf_parser.py         #   PDF download (curl_cffi + PyPDF)
│   │   ├── ingest.py             #   Batch ingestion to ChromaDB
│   │   └── schema.py             #   Pydantic data models
│   ├── retrieval/                # Search layer
│   │   ├── vectorstore.py        #   ChromaDB operations
│   │   ├── embeddings.py         #   Embedding model factory
│   │   ├── hybrid_search.py      #   Dense + BM25 fusion
│   │   ├── ensemble.py           #   Custom RRF implementation
│   │   └── chunking.py           #   Text splitters
│   └── models/                   # ML models
│       ├── llm_factory.py        #   LLM factory (Gemini)
│       └── nli_model.py          #   DeBERTa NLI classifier
├── evaluation/                   # Evaluation suite
│   ├── metrics.py                #   P, R, F1, P@K, PR curve
│   ├── plot_results.py           #   Publication-quality charts
│   ├── run_evaluation.py         #   LLM-as-Judge evaluation
│   └── test_entity_extraction.py #   LLM vs NLP comparison
├── docs/images/                  # Screenshots & diagrams
├── pyproject.toml                # Project configuration
└── architecture.md               # Detailed architecture guide
```

---

## Technical Specifications

| Category | Detail |
|----------|--------|
| **Orchestration** | LangGraph — 7-node StateGraph |
| **LLM** | Google Gemini 3.1 Flash Lite |
| **Embeddings** | Gemini Embedding-001 (3072 dimensions) |
| **Sparse Search** | BM25 via LangChain Community |
| **Dense Search** | ChromaDB cosine similarity |
| **Fusion** | Reciprocal Rank Fusion (RRF, c=60) |
| **Verification** | DeBERTa-v3 Cross-Encoder (NLI) |
| **Bot Bypass** | curl_cffi — Chrome 120 TLS impersonation |
| **Data Source** | OpenAlex (450M+ scholarly works) |
| **Frontend** | Streamlit (dark theme, interactive citations) |

---

## Evaluation Results

Evaluated across 5 scientific domains using an automated LLM-as-Judge framework:

| Metric | Score |
|--------|-------|
| **Precision** | 86.8% |
| **Recall** | 66.8% |
| **F1-Score** | 75.2% |
| **Accuracy** | 76.0% |

| Domain | Precision | Recall | F1 |
|--------|-----------|--------|----|
| Neuroscience (Gut Microbiome & Alzheimer's) | 100% | 63.0% | 77.3% |
| Psychiatry (TMS for Treatment-Resistant Depression) | 100% | 72.7% | 84.2% |
| Genetics (CRISPR for Sickle Cell Disease) | 81.3% | 65.0% | 72.2% |
| Environmental Toxicology (Microplastics) | 80.0% | 66.7% | 72.7% |
| Metabolic Medicine (Intermittent Fasting) | 72.7% | 66.7% | 69.6% |

---

## Core Algorithms

**BM25 Scoring:**

$$\text{score}(D, Q) = \sum_{i=1}^{n} \text{IDF}(q_i) \cdot \frac{f(q_i, D) \cdot (k_1 + 1)}{f(q_i, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$

**Reciprocal Rank Fusion:**

$$RRF(d) = \sum_{r \in R} \frac{w_r}{k + \text{rank}_r(d)}, \quad k = 60$$

**Dynamic Alpha Tuning:**
- Acronyms/uppercase terms → favor BM25 (α = 0.3)
- Broad conceptual queries → favor dense (α = 0.7)
- Mixed queries → balanced (α = 0.5)

---

## License

MIT License — Open source and built for academic discovery.
