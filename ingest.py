from dataclasses import dataclass
from pathlib import Path
import json
from pypdf import PdfReader


@dataclass
class DocumentChunk:
    chunk_id: str
    source: str
    page_or_section: str
    text: str


def _extract_text_units(file_path: Path) -> list[tuple[str, str]]:
    """Return list of (locator, text) pairs from .pdf, .txt, or .md files."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        units: list[tuple[str, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            content = (page.extract_text() or "").strip()
            if content:
                units.append((f"page {idx}", content))
        return units

    if suffix in {".txt", ".md"}:
        content = file_path.read_text(encoding="utf-8").strip()
        return [("full document", content)] if content else []

    return []


def chunk_text(text: str, chunk_size: int = 420, overlap: int = 80) -> list[str]:
    """Split text into overlapping character chunks on clean word boundaries when possible."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        if end < len(cleaned):
            space_idx = cleaned.rfind(" ", start + step // 2, end)
            if space_idx != -1:
                end = space_idx
        part = cleaned[start:end].strip()
        if part:
            chunks.append(part)
        if end >= len(cleaned):
            break
        start = max(start + 1, end - overlap)
    return chunks


def build_chunks_from_directory(
    docs_dir: str = "docs",
    chunk_size: int = 420,
    overlap: int = 80,
) -> list[DocumentChunk]:
    """Load supported documents from a directory and produce indexed chunks."""
    root = Path(docs_dir)
    if not root.exists():
        raise FileNotFoundError(f"Documents folder not found: {docs_dir}")

    files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".pdf", ".txt", ".md"}
    )
    all_chunks: list[DocumentChunk] = []

    for file_path in files:
        rel_source = file_path.relative_to(root).as_posix()
        units = _extract_text_units(file_path)
        doc_counter = 0
        for locator, unit_text in units:
            for part in chunk_text(unit_text, chunk_size=chunk_size, overlap=overlap):
                doc_counter += 1
                chunk_id = f"{rel_source}#c{doc_counter}"
                all_chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        source=rel_source,
                        page_or_section=locator,
                        text=part,
                    )
                )

    return all_chunks


def save_chunks_json(chunks: list[DocumentChunk], out_file: str = "data/chunks.json") -> Path:
    path = Path(out_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "chunk_id": c.chunk_id,
            "source": c.source,
            "page_or_section": c.page_or_section,
            "text": c.text,
        }
        for c in chunks
    ]
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


if __name__ == "__main__":
    chunks = build_chunks_from_directory("docs")
    saved = save_chunks_json(chunks, "data/chunks.json")
    print(f"Indexed {len(chunks)} chunks into {saved}")
    for c in chunks[:3]:
        print(f"- [{c.chunk_id}] {c.text[:90]}...")
