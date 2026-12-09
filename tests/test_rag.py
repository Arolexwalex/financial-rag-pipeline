from eval_rag import run_evaluation
from ingest import build_chunks_from_directory, chunk_text
from rag_engine import GroundedFinancialRAG, REFUSAL_MESSAGE


def test_chunk_text_splits_with_overlap():
    sample = " ".join([f"word{i}" for i in range(120)])
    parts = chunk_text(sample, chunk_size=150, overlap=30)
    assert len(parts) > 2
    assert all(len(p) <= 150 for p in parts)


def test_rag_answers_with_citations_and_refuses_unknown(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "report.txt").write_text(
        "Revenue in Q3 2026 was $412.5 million with an operating margin of 15.0%.",
        encoding="utf-8",
    )

    chunks = build_chunks_from_directory(str(docs))
    rag = GroundedFinancialRAG(chunks)

    good = rag.answer("What was Q3 2026 revenue?")
    assert good.answered is True
    assert "$412.5 million" in good.answer
    assert good.citations == ["report.txt#c1"]

    unknown = rag.answer("What is the secret launch date for Project Orion?")
    assert unknown.answered is False
    assert unknown.citations == []
    assert unknown.answer == REFUSAL_MESSAGE


def test_benchmark_eval_suite_passes_100_percent(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "apex_q3_2026_summary.txt").write_text(
        "Q3 2026 total revenue reached $412.5 million. Operating income came in at $61.9 million (15.0% operating margin).",
        encoding="utf-8",
    )
    (docs / "apex_treasury_policy.md").write_text(
        "Minimum operating cash reserve: $120.0 million across Tier-1 depository banks. Single non-recurring capital expenditure projects above $25.0 million require Audit & Risk Committee approval.",
        encoding="utf-8",
    )

    chunks = build_chunks_from_directory(str(docs))
    rag = GroundedFinancialRAG(chunks)
    summary = run_evaluation(rag)

    assert summary["accuracy_pct"] == 100.0
