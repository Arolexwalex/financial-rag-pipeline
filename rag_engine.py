from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from ingest import DocumentChunk


REFUSAL_MESSAGE = (
    "I do not have enough grounded evidence in the indexed documents to answer that question."
)


@dataclass
class RetrievedChunk:
    chunk: DocumentChunk
    score: float


@dataclass
class AnswerResponse:
    question: str
    answered: bool
    answer: str
    citations: list[str] = field(default_factory=list)
    retrieved: list[RetrievedChunk] = field(default_factory=list)


def load_chunks_json(chunks_file: str = "data/chunks.json") -> list[DocumentChunk]:
    path = Path(chunks_file)
    if not path.exists():
        raise FileNotFoundError(f"Chunks file not found: {chunks_file}. Run ingest.py first.")
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        DocumentChunk(
            chunk_id=item["chunk_id"],
            source=item["source"],
            page_or_section=item["page_or_section"],
            text=item["text"],
        )
        for item in raw
    ]


class GroundedFinancialRAG:
    def __init__(self, chunks: list[DocumentChunk], min_score: float = 0.16) -> None:
        if not chunks:
            raise ValueError("Cannot initialize GroundedFinancialRAG with an empty chunk list.")
        self.chunks = chunks
        self.min_score = min_score
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            lowercase=True,
        )
        self.doc_matrix = self.vectorizer.fit_transform([c.text for c in chunks])

    def retrieve(self, question: str, top_k: int = 3) -> list[RetrievedChunk]:
        cleaned = question.strip()
        if not cleaned:
            return []
        query_vec = self.vectorizer.transform([cleaned])
        scores = cosine_similarity(query_vec, self.doc_matrix).ravel()
        ranked_indices = scores.argsort()[::-1][:top_k]

        results: list[RetrievedChunk] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score >= self.min_score:
                results.append(RetrievedChunk(chunk=self.chunks[int(idx)], score=round(score, 4)))
        return results

    def answer(self, question: str, top_k: int = 3) -> AnswerResponse:
        hits = self.retrieve(question, top_k=top_k)
        if not hits:
            return AnswerResponse(
                question=question,
                answered=False,
                answer=REFUSAL_MESSAGE,
                citations=[],
                retrieved=[],
            )

        q_tokens = set(re.findall(r"[a-z0-9]+", question.lower())) - {
            "what", "was", "were", "the", "is", "are", "for", "and", "of", "in", "to", "a", "an", "how", "much", "when", "does"
        }

        evidence_lines: list[str] = []
        citations: list[str] = []

        for hit in hits:
            citations.append(hit.chunk.chunk_id)
            sentences = [
                s.strip()
                for s in re.split(r"(?<=[.!?])\s+|\s+-\s+", hit.chunk.text)
                if len(s.strip()) >= 12
            ]
            if not sentences:
                evidence_lines.append(f"{hit.chunk.text} [{hit.chunk.chunk_id}]")
                continue

            scored_sentences = []
            for idx, sent in enumerate(sentences):
                s_tokens = set(re.findall(r"[a-z0-9]+", sent.lower()))
                overlap = len(q_tokens & s_tokens)
                scored_sentences.append((overlap, -idx, sent))

            scored_sentences.sort(reverse=True)
            selected = [s for ov, _, s in scored_sentences if ov > 0][:3]
            if not selected:
                selected = [scored_sentences[0][2]]

            for sent in selected:
                evidence_lines.append(f"{sent} [{hit.chunk.chunk_id}]")

        combined_answer = " ".join(evidence_lines)
        return AnswerResponse(
            question=question,
            answered=True,
            answer=combined_answer,
            citations=citations,
            retrieved=hits,
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Query the grounded financial filings RAG engine.")
    parser.add_argument(
        "--ask",
        type=str,
        default=None,
        help="Ask a single question against indexed financial documents",
    )
    parser.add_argument(
        "--chunks",
        type=str,
        default="data/chunks.json",
        help="Path to indexed chunks JSON file (default: data/chunks.json)",
    )
    args = parser.parse_args()

    chunks = load_chunks_json(args.chunks)
    rag = GroundedFinancialRAG(chunks)

    questions = (
        [args.ask]
        if args.ask
        else [
            "What was Q3 2026 total revenue and operating margin?",
            "What is the minimum operating cash reserve policy?",
            "What is the CEO's home address and personal phone number?",
        ]
    )

    for q in questions:
        res = rag.answer(q)
        print(f"Q: {q}")
        print(f"Answered: {res.answered} | Citations: {res.citations}")
        print(f"A: {res.answer}\n")