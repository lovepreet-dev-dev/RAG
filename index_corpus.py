"""Index the plant disease corpus using the RAG project's own ingestion pipeline.

Reuses existing code from rag/rag/app/ingestion/ — does NOT write a new
indexing pipeline. Persists FAISS index to disk so it isn't rebuilt every run.

Usage:
    cd rag/rag && python index_corpus.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# Ensure RAG project root is on sys.path
RAG_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(RAG_ROOT))

from app.config.settings import get_settings
from app.embeddings.factory import get_embeddings_model
from app.ingestion.pipeline import ingest_files, reset_duplicate_cache
from app.vectorstore.factory import get_vector_store


# Path to the raw documents (the actual .txt files we want to index)
CORPUS_RAW_DOCS = (
    RAG_ROOT.parent.parent / "data" / "output" / "raw_docs"
)


def main() -> None:
    """Ingest all .txt files from data/output/raw_docs/ into FAISS."""
    settings = get_settings()

    print("=" * 60)
    print("  CORPUS INDEXING — RAG Project's Own Pipeline")
    print("=" * 60)
    print(f"  Embedding model: {settings.embedding_model.value}")
    print(f"  Vector store:    {settings.vector_store.value}")
    print(f"  FAISS index dir: {settings.faiss_index_dir}")
    print(f"  Chunk size:      {settings.chunk_size}")
    print(f"  Chunk overlap:   {settings.chunk_overlap}")
    print(f"  Source directory: {CORPUS_RAW_DOCS}")

    # ── Discover files ───────────────────────────────────────────────────
    if not CORPUS_RAW_DOCS.exists():
        print(f"\nERROR: Source directory not found: {CORPUS_RAW_DOCS}")
        sys.exit(1)

    # Discover every supported document type the RAG loaders can parse.
    # PDFs (text or, with OCR installed, scanned), plus the original .txt
    # corpus and other office formats. Just drop new files into raw_docs/.
    SUPPORTED_EXTS = ("*.txt", "*.pdf", "*.docx", "*.html", "*.csv", "*.json")
    txt_files = sorted(
        f for ext in SUPPORTED_EXTS for f in CORPUS_RAW_DOCS.glob(ext)
    )
    if not txt_files:
        print(f"\nERROR: No supported documents found in {CORPUS_RAW_DOCS}")
        print(f"       Supported: {', '.join(SUPPORTED_EXTS)}")
        sys.exit(1)

    # Count by extension so it's obvious the PDFs were picked up.
    from collections import Counter
    ext_counts = Counter(f.suffix.lower() for f in txt_files)
    print(f"\nFound {len(txt_files)} documents to index "
          f"({', '.join(f'{n} {e}' for e, n in sorted(ext_counts.items()))}):")
    for f in txt_files[:10]:
        print(f"  - {f.name}")
    if len(txt_files) > 10:
        print(f"  ... ({len(txt_files) - 10} more)")

    # ── Reset any existing state ─────────────────────────────────────────
    reset_duplicate_cache()

    # ── Create embeddings + vector store ─────────────────────────────────
    print("\nLoading embedding model (BGE-small)...")
    embed_start = time.time()
    embeddings = get_embeddings_model(settings)
    print(f"  Embeddings loaded in {time.time() - embed_start:.1f}s")

    print("Creating FAISS vector store...")
    vector_store = get_vector_store(embeddings, settings)

    existing_count = vector_store.get_document_count()
    if existing_count > 0:
        print(f"  WARNING: Index already has {existing_count} chunks.")
        print(f"  Resetting index for fresh ingestion...")
        vector_store.reset()

    # ── Ingest ───────────────────────────────────────────────────────────
    file_paths = [str(f) for f in txt_files]
    print(f"\nIngesting {len(file_paths)} files...")
    ingest_start = time.time()

    results = ingest_files(file_paths, vector_store, settings)

    ingest_elapsed = time.time() - ingest_start
    total_chunks = sum(r.total_chunks for r in results)
    successful = sum(1 for r in results if r.total_chunks > 0)

    print(f"\nIngestion complete in {ingest_elapsed:.1f}s")
    print(f"  Successful: {successful}/{len(results)}")
    print(f"  Total chunks: {total_chunks}")

    # ── Per-file summary ─────────────────────────────────────────────────
    print("\nPer-file breakdown:")
    for r in results:
        status = "OK" if r.total_chunks > 0 else "EMPTY"
        print(f"  [{status}] {r.filename:50s} chunks={r.total_chunks:4d}  pages={r.total_pages}")

    # ── Persist index ────────────────────────────────────────────────────
    print("\nSaving FAISS index to disk...")
    save_start = time.time()
    vector_store.save()
    print(f"  Saved in {time.time() - save_start:.1f}s to: {settings.faiss_index_dir}")

    # ── Verify ───────────────────────────────────────────────────────────
    final_count = vector_store.get_document_count()
    print(f"\nFinal document count in store: {final_count}")

    doc_list = vector_store.list_documents()
    print(f"Unique source documents: {len(doc_list)}")

    print("\n" + "=" * 60)
    print("  INDEXING COMPLETE")
    print("=" * 60)
    print(f"  Index location: {settings.faiss_index_dir}")
    print(f"  Ready for retrieval queries.")


if __name__ == "__main__":
    main()
