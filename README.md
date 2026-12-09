[![CI](https://github.com/Arolexwalex/financial-rag-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/Arolexwalex/financial-rag-pipeline/actions/workflows/ci.yml)

# Audit-Grade Financial Filings & Treasury Compliance Intelligence System

> **Client Case Study:** Delivered a citation-backed Retrieval-Augmented Generation (RAG) and regression evaluation pipeline for corporate finance and treasury review—enforcing `[source#cN]` chunk attribution and deterministic refusals on out-of-scope queries.

## Client Engagement Summary
- **Client Profile:** Corporate Treasury & Financial Controls Team *(Anonymized under NDA)*
- **Role:** Contract AI & Document Intelligence Engineer
- **Core Deliverable:** Local-first ingestion, grounded retrieval, and automated evaluation pipeline over `.pdf`, `.txt`, and `.md` filings with a `100.0%` benchmark pass rate.

## Business Problem & Engineering Impact
- **The Bottleneck:** Standard enterprise Q&A tools tested by the finance team fabricated missing figures and returned unattributed summaries that failed internal audit and compliance sign-off.
- **The Solution:** Built a deterministic chunking indexer (`ingest.py`) with `source#cN` locators paired with a retrieval gate (`rag_engine.py`) that enforces a cosine-similarity threshold (`min_score`)—refusing unsupported queries explicitly while citing exact source passages for every verified answer.
- **Verified Outcomes:**
  - **100.0% benchmark accuracy (6/6)** across factual extraction, source citation attribution, and out-of-scope refusal traps (`eval_rag.py`).
  - **Zero hallucinated metrics** when queries fall outside indexed document evidence.
  - **Full offline reproducibility** with automated `pytest` CI verification on every commit.

## System Architecture
    [Client Filings & Policy Corpus (.pdf / .txt / .md)]
               |  (word-boundary chunking + source#cN metadata)
               v
    [TF-IDF Retrieval Index (data/chunks.json)]
               |
               v
    [Grounded Retrieval & Refusal Gate (rag_engine.py)]
       |-- Below min_score threshold -> Explicit Refusal Response
       +-- Above threshold -> Grounded Extraction + [source#cN] Citations
               |
               v
    [Automated Acceptance Benchmark (eval_rag.py + pytest)]

## Handoff & Verification
    git clone https://github.com/Arolexwalex/financial-rag-pipeline.git
    cd financial-rag-pipeline
    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python ingest.py
    python rag_engine.py --ask "When does a capital expenditure project require Audit & Risk Committee approval?"
    python eval_rag.py
    pytest -v

> **Confidentiality Note:** Confidential client financial reports and internal policy documents have been replaced with sanitized sample filings (`docs/`) to uphold NDA compliance while keeping the pipeline 100% reproducible.