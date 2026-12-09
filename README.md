[![CI](https://github.com/Arolexwalex/financial-rag-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/Arolexwalex/financial-rag-pipeline/actions/workflows/ci.yml)

# Grounded Financial Filings RAG & Evaluation Pipeline

A local-first Retrieval-Augmented Generation (RAG) and evaluation pipeline for financial reports and internal treasury/risk policies. Every answer includes chunk-level source citations, unsupported questions trigger explicit refusals rather than guesses, and a repeatable benchmark suite tracks answer, citation, and refusal accuracy.

## Business Problem & Engineering Context
In financial review and compliance workflows, ungrounded LLM answers that fabricate figures or omit source locations create audit and decision risk. `financial-rag-pipeline` indexes `.pdf`, `.txt`, and `.md` documents with source and chunk locators, retrieves relevant passages via TF-IDF cosine similarity, enforces a similarity threshold before answering, and validates behavior against both answerable and out-of-scope questions.

## Architecture & Key Capabilities
- **Document Ingestion & Chunking (`ingest.py`):** Extracts text from PDFs (`pypdf`), Markdown, and plain text into overlapping word-boundary chunks with `source#cN` identifiers.
- **Grounded Retrieval & Refusal Gate (`rag_engine.py`):** Scores chunks with `TF-IDF` n-grams and cosine similarity, attaching `[chunk_id]` citations when grounded and returning a deterministic refusal when evidence is insufficient.
- **Benchmark Evaluation (`eval_rag.py`):** Evaluates answerable facts, expected source citations, and out-of-scope refusals (`6/6 — 100.0%` on the reference benchmark).
- **Automated Verification (`tests/test_rag.py`):** Unit and integration tests run with `pytest`.

## Quick Start

### 1. Environment Setup
    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt

### 2. Index Documents & Ask a Question via CLI
    python ingest.py
    python rag_engine.py --ask "When does a capital expenditure project require Audit & Risk Committee approval?"

### 3. Run the Evaluation Benchmark & Test Suite
    python eval_rag.py
    pytest -v