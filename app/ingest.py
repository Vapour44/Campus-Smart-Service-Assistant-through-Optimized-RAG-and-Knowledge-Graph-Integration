"""Offline PDF ingestion. Run with python -m app.ingest --manifest data/sources.json."""

import argparse
import hashlib
import re
from collections import Counter
from pathlib import Path
from uuid import uuid4

from .config import CHUNK_OVERLAP, CHUNK_TARGET, CHUNK_TOKENS, CORPUS_ID, DATA_DIR, MAX_FILE_SIZE, MODEL_ID, MODEL_REVISION
from .embeddings import embed, get_model
from .schemas import CorpusManifest, SourceDocument
from .storage import chroma_client, collection_name, publish


def remove_repeated_margins(pages: list[str]) -> list[str]:
    """Remove exact recurring first/last lines while keeping body and tables."""
    lines = [page.strip().splitlines() for page in pages]
    counts = Counter()
    for page in lines:
        nonempty = [line.strip() for line in page if line.strip()]
        if len(nonempty) >= 3:
            counts.update(set((nonempty[0], nonempty[-1])))
    repeated = {line for line, count in counts.items()
                if count >= max(2, (len(lines) + 1) // 2) and "|" not in line and not line.startswith("#")}
    cleaned = []
    for page in lines:
        while page and (not page[0].strip() or page[0].strip() in repeated):
            page.pop(0)
        while page and (not page[-1].strip() or page[-1].strip() in repeated):
            page.pop()
        cleaned.append("\n".join(page))
    return cleaned


def chunk_page(text: str, tokenizer):
    """Split on Markdown headings first, then prefer line/paragraph boundaries.

    Token offsets preserve original text, including Markdown tables and course codes.
    Short sections and page-ending chunks are kept with their original provenance.
    """
    sections = re.split(r"(?m)(?=^#{1,6}\s+\S)", text)
    heading_path: list[str] = []
    for section in sections:
        section = section.strip()
        if not section:
            continue
        heading = re.match(r"^(#{1,6})\s+(.+)", section)
        if heading:
            level = len(heading[1])
            heading_path = heading_path[:level - 1] + [heading[2].strip()]
        # Exclude special tokens when measuring D4's passage length.
        tokens = tokenizer(section, add_special_tokens=False, return_offsets_mapping=True)
        offsets = tokens["offset_mapping"]
        start = 0
        while start < len(offsets):
            end = min(start + CHUNK_TOKENS, len(offsets))
            if end < len(offsets):
                # Prefer a complete line (including complete table rows) between 400 and 512 tokens.
                for i in range(end, start + CHUNK_TARGET - 1, -1):
                    if "\n" in section[offsets[i - 1][1]:offsets[i][0]]:
                        end = i
                        break
            passage = section[offsets[start][0]:offsets[end - 1][1]].strip()
            if passage:
                yield passage, " / ".join(heading_path), end - start
            if end == len(offsets):
                break
            start = end - CHUNK_OVERLAP


def extract_pdf(path: Path, source: SourceDocument, tokenizer) -> list[dict]:
    import pymupdf
    import pymupdf4llm

    if not path.is_file() or path.suffix.lower() != ".pdf":
        raise ValueError(f"{source.source_id}: expected an existing PDF file")
    if path.stat().st_size > MAX_FILE_SIZE:
        raise ValueError(f"{source.source_id}: file exceeds 25 MB limit")
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    with pymupdf.open(path) as document:
        if not document.is_pdf or document.needs_pass:
            raise ValueError(f"{source.source_id}: unsupported or encrypted PDF")
        if any(page > len(document) for page in source.printed_pages):
            raise ValueError(f"{source.source_id}: printed page mapping exceeds PDF page count")
        if not any(page.get_text().strip() for page in document):
            raise ValueError(f"{source.source_id}: image-only or empty PDF; OCR is outside D5 scope")
        # Markdown extraction preserves heading and table structure where detectable.
        extracted = pymupdf4llm.to_markdown(document, page_chunks=True, show_progress=False)
        pages = remove_repeated_margins([item["text"] for item in extracted])
        chunks = []
        seen = set()
        for index, text in enumerate(pages):
            pdf_page = index + 1
            if not text.strip():
                print(f"{source.source_id}: no extracted text on PDF page {pdf_page}")
            printed_page = source.printed_pages.get(pdf_page) or document[index].get_label() or ""
            for passage, heading, count in chunk_page(text, tokenizer):
                if (pdf_page, passage) in seen:
                    continue
                seen.add((pdf_page, passage))
                location = f"{'Derived PDF' if source.converted_from_html else 'PDF'} p. {pdf_page}"
                if heading:
                    location += f" / {heading}"
                metadata = {
                    "source_id": source.source_id, "corpus_id": CORPUS_ID,
                    "title": source.title, "url": str(source.source_url),
                    "pdf_page": pdf_page, "printed_page": printed_page,
                    "location": location,
                    "heading_path": heading, "token_count": count, "source_type": "pdf",
                    "academic_session": source.academic_session or "", "language": source.language,
                    "licence": source.licence, "version": source.version,
                    "collected_at": source.collected_at.isoformat(), "rights_verified": source.rights_verified,
                    "llm_allowed": source.llm_allowed, "converted_from_html": source.converted_from_html,
                    "checksum": checksum, "embedding_model": MODEL_ID, "model_revision": MODEL_REVISION,
                }
                chunk_id = hashlib.sha256(f"{source.source_id}:{checksum}:{pdf_page}:{passage}".encode()).hexdigest()
                chunks.append({"id": chunk_id, "text": passage, "metadata": metadata})
    if not chunks:
        raise ValueError(f"{source.source_id}: no searchable text extracted")
    return chunks


def ingest(manifest_path: Path, data_dir: Path = DATA_DIR) -> tuple[str, int]:
    manifest = CorpusManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    source_ids = [source.source_id for source in manifest.sources]
    if len(set(source_ids)) != len(source_ids):
        raise ValueError("Duplicate source_id in manifest")
    prepared = []
    source_rows = []
    checksums = set()
    for source in manifest.sources:
        path = (manifest_path.parent / source.file).resolve()
        if not path.is_relative_to(manifest_path.parent.resolve()):
            raise ValueError("PDF paths must be within the manifest directory")
        chunks = extract_pdf(path, source, get_model().tokenizer)
        checksum = chunks[0]["metadata"]["checksum"]
        if checksum in checksums:
            raise ValueError(f"{source.source_id}: duplicate PDF content")
        checksums.add(checksum)
        source_rows.append(source.model_dump(mode="json") | {"checksum": checksum})
        prepared.extend(chunks)
        print(f"{source.source_id}: {len(chunks)} chunks extracted")

    client = chroma_client(data_dir)
    version = uuid4().hex
    name = collection_name(version)
    collection = client.create_collection(name, configuration={"hnsw": {"space": "cosine"}},
                                          embedding_function=None)
    try:
        for start in range(0, len(prepared), 32):
            batch = prepared[start:start + 32]
            texts = [chunk["text"] for chunk in batch]
            collection.add(ids=[chunk["id"] for chunk in batch], documents=texts,
                           embeddings=embed(texts), metadatas=[chunk["metadata"] for chunk in batch])
        if collection.count() != len(prepared):
            raise RuntimeError("Staged collection count does not match extracted chunks")
        publish(version, source_rows, data_dir)
    except Exception:
        client.delete_collection(name)
        raise
    return version, len(prepared)


def main():
    parser = argparse.ArgumentParser(description="Build a complete approved UKM PDF index snapshot.")
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    version, count = ingest(args.manifest.resolve())
    print(f"Published Configuration A index {version} with {count} chunks.")


if __name__ == "__main__":
    main()
