import hashlib
import logging
import os
import re
import shutil
import threading
import uuid

import chromadb
from sentence_transformers import SentenceTransformer
from werkzeug.utils import secure_filename

import database
from config import Config
from pdf_processor import PDFError, extract_pdf_content, get_extractor_capabilities, validate_pdf_file
import web_crawler

logger = logging.getLogger(__name__)

CHROMA_UPSERT_BATCH = 32

_model_lock = threading.Lock()
_chroma_lock = threading.Lock()
_embedder = None
_chroma_client = None
_chroma_collection = None


def _get_embedder():
    """Lazy-load the multilingual sentence-transformer model (prefers local HF snapshot)."""
    global _embedder
    if _embedder is not None:
        return _embedder
    with _model_lock:
        if _embedder is None:
            model_name = Config.EMBEDDING_MODEL
            logger.info("Loading embedding model: %s", model_name)
            try:
                from huggingface_hub import snapshot_download

                local_path = snapshot_download(repo_id=model_name, local_files_only=True)
                _embedder = SentenceTransformer(local_path, local_files_only=True)
            except Exception:
                logger.info("Model not in local cache; loading %s", model_name)
                _embedder = SentenceTransformer(model_name)
    return _embedder


def _get_collection():
    """Lazy-load the persistent ChromaDB collection."""
    global _chroma_client, _chroma_collection
    if _chroma_collection is not None:
        return _chroma_collection
    with _chroma_lock:
        if _chroma_collection is None:
            os.makedirs(Config.CHROMA_DIR, exist_ok=True)
            _chroma_client = chromadb.PersistentClient(path=Config.CHROMA_DIR)
            _chroma_collection = _chroma_client.get_or_create_collection(
                name=Config.CHROMA_COLLECTION,
                metadata={"hnsw:space": "cosine"},
            )
    return _chroma_collection


def reset_vector_client():
    """Reset cached ChromaDB client/collection handles (useful in tests)."""
    global _chroma_client, _chroma_collection
    with _chroma_lock:
        _chroma_client = None
        _chroma_collection = None


def warmup():
    """Pre-load the embedding model and ChromaDB collection so the first query is fast."""
    try:
        _get_embedder()
        _get_collection()
    except Exception as exc:
        logger.warning("RAG warmup skipped: %s", exc)


def embed_texts(texts):
    """Return dense float list embeddings for a list of strings."""
    if not texts:
        return []
    model = _get_embedder()
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return vectors.tolist()


def _split_long_block(text, chunk_size, overlap):
    """Split a single text block into overlapping sentence-aware chunks."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    total_len = len(text)

    while start < total_len:
        end = min(total_len, start + chunk_size)
        if end < total_len:
            window = text[start:end]
            # Prefer splitting on paragraph, newline, or sentence endings
            cut = -1
            for sep in ("\n\n", "\n", ". ", "। ", "? ", "! ", "; ", ", ", " "):
                pos = window.rfind(sep)
                if pos > chunk_size // 3:
                    cut = start + pos + len(sep)
                    break
            if cut > start:
                end = cut

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= total_len:
            break
        next_start = max(start + 1, end - overlap)
        start = next_start

    return chunks


def chunk_pages(pages, doc_id, filename, file_hash="", chunk_size=None, overlap=None):
    """Turn extracted pages into overlapping chunks preserving page numbers and extraction metadata."""
    chunk_size = chunk_size or Config.RAG_CHUNK_SIZE
    overlap = overlap or Config.RAG_CHUNK_OVERLAP

    chunks = []
    chunk_idx = 0

    def _append_piece(piece_text, page_num, sources):
        nonlocal chunk_idx
        chunks.append({
            "id": f"doc_{doc_id}_p{page_num}_c{chunk_idx}",
            "text": piece_text,
            "metadata": {
                "doc_id": int(doc_id),
                "filename": filename,
                "file_hash": file_hash,
                "page": int(page_num),
                "page_label": f"Page {int(page_num)}",
                "chunk_index": chunk_idx,
                "sources": sources,
            },
        })
        chunk_idx += 1

    for page_obj in pages:
        page_num = page_obj["page"]
        page_text = (page_obj.get("text") or "").strip()
        sources = ",".join(page_obj.get("sources") or ["pymupdf"])
        if not page_text:
            continue

        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", page_text) if p.strip()]
        buffer = ""
        for para in paragraphs:
            candidate = f"{buffer}\n\n{para}".strip() if buffer else para
            if len(candidate) <= chunk_size:
                buffer = candidate
            else:
                if buffer:
                    for piece in _split_long_block(buffer, chunk_size, overlap):
                        _append_piece(piece, page_num, sources)
                    buffer = ""

                if len(para) <= chunk_size:
                    buffer = para
                else:
                    for piece in _split_long_block(para, chunk_size, overlap):
                        _append_piece(piece, page_num, sources)

        if buffer:
            for piece in _split_long_block(buffer, chunk_size, overlap):
                _append_piece(piece, page_num, sources)

    return chunks


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def _sanitize_pdf_filename(raw_name):
    cleaned = secure_filename(os.path.basename(raw_name or ""))
    if not cleaned:
        cleaned = "company_document.pdf"
    if not cleaned.lower().endswith(".pdf"):
        cleaned = f"{cleaned}.pdf"
    return cleaned


def _doc_has_vectors(collection, doc_id):
    """Verify ChromaDB actually holds vectors for doc_id."""
    try:
        res = collection.get(where={"doc_id": int(doc_id)}, limit=1, include=[])
        return bool(res and res.get("ids"))
    except Exception:
        return False


def _upsert_chunks_batched(collection, doc_id, chunks, progress_callback=None):
    """Clear any previous vectors for doc_id and upsert chunks in batches to prevent duplicates."""
    try:
        collection.delete(where={"doc_id": int(doc_id)})
    except Exception as exc:
        logger.warning("Failed clearing old vectors for doc_id=%s: %s", doc_id, exc)

    total = len(chunks)
    for start in range(0, total, CHROMA_UPSERT_BATCH):
        batch = chunks[start:start + CHROMA_UPSERT_BATCH]
        if progress_callback:
            pct = 82 + int(((start + len(batch)) / float(total)) * 16)
            progress_callback({
                "stage": "indexing",
                "percent": min(98, pct),
                "message": f"Indexing chunks {start + 1}–{start + len(batch)} of {total} into ChromaDB…",
            })
        embeddings = embed_texts([c["text"] for c in batch])
        collection.upsert(
            ids=[c["id"] for c in batch],
            embeddings=embeddings,
            documents=[c["text"] for c in batch],
            metadatas=[c["metadata"] for c in batch],
        )


def cleanup_orphan_temp_pdfs():
    """Remove leftover temporary PDF files from interrupted uploads on startup."""
    if not os.path.isdir(Config.KB_UPLOAD_FOLDER):
        return 0
    removed = 0
    for name in os.listdir(Config.KB_UPLOAD_FOLDER):
        if name.startswith("tmp_") and name.endswith(".pdf"):
            try:
                os.remove(os.path.join(Config.KB_UPLOAD_FOLDER, name))
                removed += 1
            except OSError:
                pass
    return removed


def ingest_pdf_from_file(
    file_storage_or_path,
    original_filename,
    replace_doc_id=None,
    replace_same_name=True,
    progress_callback=None,
):
    """
    Validate, deduplicate, extract page-by-page, chunk, embed, and persistently store a company PDF.
    Supports uploading new PDFs and replacing existing ones cleanly without duplicate vectors.
    """
    os.makedirs(Config.KB_UPLOAD_FOLDER, exist_ok=True)
    display_name = _sanitize_pdf_filename(original_filename)

    existing_doc = None
    if replace_doc_id is not None:
        existing_doc = database.get_kb_document(replace_doc_id)
        if existing_doc is None:
            raise PDFError("The document to replace could not be found.", "not_found")
    elif replace_same_name:
        existing_doc = database.get_kb_document_by_filename(display_name)

    temp_path = os.path.join(Config.KB_UPLOAD_FOLDER, f"tmp_{uuid.uuid4().hex}.pdf")
    permanent_path = os.path.join(Config.KB_UPLOAD_FOLDER, f"{uuid.uuid4().hex}_{display_name}")

    def _cleanup_paths():
        for p in (temp_path, permanent_path):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass

    try:
        if progress_callback:
            progress_callback({"stage": "validating", "percent": 5, "message": "Validating PDF file…"})

        if isinstance(file_storage_or_path, (str, os.PathLike)):
            shutil.copyfile(file_storage_or_path, temp_path)
        else:
            file_storage_or_path.save(temp_path)

        validate_pdf_file(temp_path)
        file_size = os.path.getsize(temp_path)
        file_hash = _sha256_file(temp_path)

        collection = _get_collection()

        # Deduplication check before expensive OCR/Vision extraction
        if existing_doc is not None and existing_doc.get("file_hash") == file_hash and _doc_has_vectors(collection, existing_doc["id"]):
            _cleanup_paths()
            if progress_callback:
                progress_callback({"stage": "completed", "percent": 100, "message": "Document is already up to date."})
            return {"document": existing_doc, "replaced": False, "duplicate": True, "warnings": []}

        if existing_doc is None:
            existing_by_hash = database.get_kb_document_by_hash(file_hash)
            if existing_by_hash is not None and _doc_has_vectors(collection, existing_by_hash["id"]):
                _cleanup_paths()
                if progress_callback:
                    progress_callback({"stage": "completed", "percent": 100, "message": "Identical PDF already indexed."})
                return {
                    "document": existing_by_hash,
                    "replaced": False,
                    "duplicate": True,
                    "warnings": [f'Identical content is already indexed under "{existing_by_hash["filename"]}".'],
                }

        extracted = extract_pdf_content(temp_path, progress_callback=progress_callback)
        os.replace(temp_path, permanent_path)
    except Exception:
        _cleanup_paths()
        raise

    replaced = existing_doc is not None
    if replaced:
        doc_id = existing_doc["id"]
        old_path = existing_doc.get("stored_path")
        chunks = chunk_pages(extracted["pages"], doc_id, display_name, file_hash=file_hash)
        if not chunks:
            _cleanup_paths()
            raise PDFError("No searchable chunks could be created from this PDF.", "empty_pdf")

        try:
            _upsert_chunks_batched(collection, doc_id, chunks, progress_callback=progress_callback)
        except Exception:
            _cleanup_paths()
            raise

        doc_record = database.update_kb_document(
            doc_id=doc_id,
            filename=display_name,
            stored_path=permanent_path,
            file_hash=file_hash,
            file_size=file_size,
            page_count=extracted["page_count"],
            chunk_count=len(chunks),
            extraction_methods=extracted["methods_used"],
        )
        if old_path and old_path != permanent_path and os.path.isfile(old_path):
            try:
                os.remove(old_path)
            except OSError:
                logger.warning("Could not remove replaced PDF %s", old_path)
    else:
        doc_record = database.create_kb_document(
            filename=display_name,
            stored_path=permanent_path,
            file_hash=file_hash,
            file_size=file_size,
            page_count=extracted["page_count"],
            chunk_count=0,
            extraction_methods=extracted["methods_used"],
        )
        doc_id = doc_record["id"]
        chunks = chunk_pages(extracted["pages"], doc_id, display_name, file_hash=file_hash)
        if not chunks:
            database.delete_kb_document(doc_id)
            _cleanup_paths()
            raise PDFError("No searchable chunks could be created from this PDF.", "empty_pdf")

        try:
            _upsert_chunks_batched(collection, doc_id, chunks, progress_callback=progress_callback)
            doc_record = database.update_kb_document(
                doc_id=doc_id,
                filename=display_name,
                stored_path=permanent_path,
                file_hash=file_hash,
                file_size=file_size,
                page_count=extracted["page_count"],
                chunk_count=len(chunks),
                extraction_methods=extracted["methods_used"],
            )
        except Exception:
            database.delete_kb_document(doc_id)
            _cleanup_paths()
            raise

    if progress_callback:
        progress_callback({
            "stage": "completed",
            "percent": 100,
            "methods_used": extracted["methods_used"],
            "message": f"Indexed {len(chunks)} chunks across {extracted['page_count']} pages.",
        })

    return {
        "document": doc_record,
        "replaced": replaced,
        "duplicate": False,
        "warnings": extracted.get("warnings") or [],
    }


def ingest_website_url(
    raw_url,
    replace_doc_id=None,
    replace_same_url=True,
    max_pages=None,
    progress_callback=None,
):
    """
    Crawl a website URL, extract clean multi-page text, deduplicate, chunk,
    embed, and persistently store it in ChromaDB + kb_documents.
    """
    os.makedirs(Config.KB_UPLOAD_FOLDER, exist_ok=True)
    extracted = web_crawler.crawl_website(
        raw_url,
        max_pages=max_pages,
        progress_callback=progress_callback,
    )
    display_name = extracted["url"]
    crawl_stats = extracted.get("stats") or {
        "discovered": extracted["page_count"],
        "crawled": extracted["page_count"],
        "failed": 0,
        "skipped": 0,
    }

    existing_doc = None
    if replace_doc_id is not None:
        existing_doc = database.get_kb_document(replace_doc_id)
        if existing_doc is None:
            raise PDFError("The website entry to update could not be found.", "not_found")
    elif replace_same_url:
        existing_doc = database.get_kb_document_by_filename(display_name)

    snapshot_text = "\n\n" + ("=" * 60 + "\n\n").join(p["text"] for p in extracted["pages"])
    snapshot_bytes = snapshot_text.encode("utf-8")
    file_size = len(snapshot_bytes)
    file_hash = hashlib.sha256(snapshot_bytes).hexdigest()

    collection = _get_collection()

    if existing_doc is not None and existing_doc.get("file_hash") == file_hash and _doc_has_vectors(collection, existing_doc["id"]):
        if existing_doc.get("crawl_stats") != crawl_stats:
            existing_doc = database.update_kb_document(
                doc_id=existing_doc["id"],
                filename=existing_doc["filename"],
                stored_path=existing_doc["stored_path"],
                file_hash=existing_doc["file_hash"],
                file_size=existing_doc["file_size"],
                page_count=existing_doc["page_count"],
                chunk_count=existing_doc["chunk_count"],
                extraction_methods=existing_doc["extraction_methods"],
                crawl_stats=crawl_stats,
            ) or existing_doc
        if progress_callback:
            progress_callback({"stage": "completed", "percent": 100, "stats": crawl_stats, "message": "Website information is already up to date."})
        return {
            "document": existing_doc,
            "replaced": False,
            "duplicate": True,
            "warnings": [],
            "crawled_urls": extracted.get("urls") or [],
            "stats": crawl_stats,
        }

    if existing_doc is None:
        existing_by_hash = database.get_kb_document_by_hash(file_hash)
        if existing_by_hash is not None and _doc_has_vectors(collection, existing_by_hash["id"]):
            if progress_callback:
                progress_callback({"stage": "completed", "percent": 100, "stats": crawl_stats, "message": "Identical website content already indexed."})
            return {
                "document": existing_by_hash,
                "replaced": False,
                "duplicate": True,
                "warnings": [f'Identical content is already indexed under "{existing_by_hash["filename"]}".'],
                "crawled_urls": extracted.get("urls") or [],
                "stats": crawl_stats,
            }

    permanent_path = os.path.join(Config.KB_UPLOAD_FOLDER, f"{uuid.uuid4().hex}_website.txt")
    with open(permanent_path, "wb") as f:
        f.write(snapshot_bytes)

    def _cleanup_snapshot():
        if os.path.isfile(permanent_path):
            try:
                os.remove(permanent_path)
            except OSError:
                pass

    replaced = existing_doc is not None
    if replaced:
        doc_id = existing_doc["id"]
        old_path = existing_doc.get("stored_path")
        chunks = chunk_pages(extracted["pages"], doc_id, display_name, file_hash=file_hash)
        if not chunks:
            _cleanup_snapshot()
            raise PDFError("No searchable chunks could be created from this website.", "empty_website")
        try:
            _upsert_chunks_batched(collection, doc_id, chunks, progress_callback=progress_callback)
        except Exception:
            _cleanup_snapshot()
            raise

        doc_record = database.update_kb_document(
            doc_id=doc_id,
            filename=display_name,
            stored_path=permanent_path,
            file_hash=file_hash,
            file_size=file_size,
            page_count=extracted["page_count"],
            chunk_count=len(chunks),
            extraction_methods=extracted["methods_used"],
            crawl_stats=crawl_stats,
        )
        if old_path and old_path != permanent_path and os.path.isfile(old_path):
            try:
                os.remove(old_path)
            except OSError:
                pass
    else:
        doc_record = database.create_kb_document(
            filename=display_name,
            stored_path=permanent_path,
            file_hash=file_hash,
            file_size=file_size,
            page_count=extracted["page_count"],
            chunk_count=0,
            extraction_methods=extracted["methods_used"],
            crawl_stats=crawl_stats,
        )
        doc_id = doc_record["id"]
        chunks = chunk_pages(extracted["pages"], doc_id, display_name, file_hash=file_hash)
        if not chunks:
            database.delete_kb_document(doc_id)
            _cleanup_snapshot()
            raise PDFError("No searchable chunks could be created from this website.", "empty_website")
        try:
            _upsert_chunks_batched(collection, doc_id, chunks, progress_callback=progress_callback)
            doc_record = database.update_kb_document(
                doc_id=doc_id,
                filename=display_name,
                stored_path=permanent_path,
                file_hash=file_hash,
                file_size=file_size,
                page_count=extracted["page_count"],
                chunk_count=len(chunks),
                extraction_methods=extracted["methods_used"],
                crawl_stats=crawl_stats,
            )
        except Exception:
            database.delete_kb_document(doc_id)
            _cleanup_snapshot()
            raise

    if progress_callback:
        progress_callback({
            "stage": "completed",
            "percent": 100,
            "methods_used": extracted["methods_used"],
            "stats": crawl_stats,
            "message": f"Website crawled properly: {len(chunks)} chunks across {extracted['page_count']} page(s).",
        })

    return {
        "document": doc_record,
        "replaced": replaced,
        "duplicate": False,
        "warnings": extracted.get("warnings") or [],
        "crawled_urls": extracted.get("urls") or [],
        "stats": crawl_stats,
    }


def delete_document(doc_id):
    """Remove a PDF's vectors from ChromaDB, its file from disk, and its SQLite metadata."""
    doc = database.delete_kb_document(doc_id)
    if doc is None:
        return None

    collection = _get_collection()
    try:
        collection.delete(where={"doc_id": int(doc_id)})
    except Exception as exc:
        logger.warning("Failed deleting vectors for doc_id=%s: %s", doc_id, exc)

    stored_path = doc.get("stored_path")
    if stored_path and os.path.isfile(stored_path):
        try:
            os.remove(stored_path)
        except OSError:
            logger.warning("Could not remove PDF file %s", stored_path)
    return doc


def retrieve_context(query, top_k=None, max_distance=None):
    """
    Search ChromaDB for the most relevant company knowledge chunks.
    Returns a list of dicts sorted by highest relevance.
    """
    query = (query or "").strip()
    if not query:
        return []

    collection = _get_collection()
    count = collection.count()
    if count == 0:
        return []

    top_k = min(top_k or Config.RAG_TOP_K, count)
    max_distance = Config.RAG_MAX_DISTANCE if max_distance is None else max_distance

    query_embedding = embed_texts([query])
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    docs = (results.get("documents") or [[]])[0]
    metas = (results.get("metadatas") or [[]])[0]
    dists = (results.get("distances") or [[]])[0]

    matches = []
    for text, meta, dist in zip(docs, metas, dists):
        if dist is not None and dist > max_distance:
            continue
        meta = meta or {}
        matches.append({
            "text": text,
            "doc_id": meta.get("doc_id"),
            "filename": meta.get("filename", "company_document.pdf"),
            "page": meta.get("page", 1),
            "sources": meta.get("sources", "pymupdf"),
            "distance": round(float(dist), 4) if dist is not None else None,
            "similarity": round(max(0.0, 1.0 - float(dist)), 4) if dist is not None else None,
        })
    return matches


def get_kb_overview():
    """Return all documents, aggregate stats, vector count, and extractor capabilities."""
    collection = _get_collection()
    return {
        "documents": database.list_kb_documents(),
        "stats": database.get_kb_stats(),
        "vector_count": collection.count(),
        "capabilities": get_extractor_capabilities(),
    }


# ---------- Self-test: python rag_store.py ----------
if __name__ == "__main__":
    import sys
    import tempfile
    import pymupdf as fitz

    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO)

    tmp_dir = tempfile.mkdtemp(prefix="voicemate_kb_test_")
    Config.DATABASE_PATH = os.path.join(tmp_dir, "test.db")
    Config.KB_UPLOAD_FOLDER = os.path.join(tmp_dir, "kb_uploads")
    Config.CHROMA_DIR = os.path.join(tmp_dir, "chroma_db")
    database.init_db()
    reset_vector_client()

    pdf_v1 = os.path.join(tmp_dir, "acme_faq.pdf")
    with fitz.open() as d:
        p1 = d.new_page()
        p1.insert_text((72, 72), "Acme Cloud Pricing & Support Policy\n\nStarter plan costs $19 per month. Pro plan costs $49 per month with 24/7 phone support.")
        p2 = d.new_page()
        p2.insert_text((72, 72), "Refund Policy\n\nCustomers can request a full refund within 14 days of purchase by emailing billing@acme.example.")
        d.save(pdf_v1)

    res1 = ingest_pdf_from_file(pdf_v1, "acme_faq.pdf")
    assert res1["replaced"] is False
    doc_id = res1["document"]["id"]
    print("1. Uploaded PDF:", res1["document"]["filename"], "| pages:", res1["document"]["page_count"], "| chunks:", res1["document"]["chunk_count"])

    hits = retrieve_context("How much does the Pro plan cost?")
    assert hits and "$49 per month" in hits[0]["text"], hits
    print("2. Retrieved English query:", hits[0]["similarity"], "|", hits[0]["text"][:80])

    # Cross-lingual retrieval test (Hindi query -> English PDF)
    hits_hi = retrieve_context("रिफंड पॉलिसी कितने दिन की है?")
    print("3. Cross-lingual Hindi query hits:", len(hits_hi), "| top distance:", hits_hi[0]["distance"] if hits_hi else None)

    # Simulate server restart (reset ChromaDB client handle, keep disk directory)
    reset_vector_client()
    overview = get_kb_overview()
    assert len(overview["documents"]) == 1 and overview["vector_count"] >= 2
    print("4. Persistence across client reset OK: vectors =", overview["vector_count"])

    # Replace document with updated pricing
    pdf_v2 = os.path.join(tmp_dir, "acme_faq_v2.pdf")
    with fitz.open() as d:
        p1 = d.new_page()
        p1.insert_text((72, 72), "Acme Cloud Updated Pricing\n\nPro plan now costs $59 per month and includes unlimited AI calls.")
        d.save(pdf_v2)

    res2 = ingest_pdf_from_file(pdf_v2, "acme_faq.pdf", replace_doc_id=doc_id)
    assert res2["replaced"] is True and res2["document"]["id"] == doc_id
    hits2 = retrieve_context("What is the Pro plan price?")
    assert hits2 and "$59 per month" in hits2[0]["text"] and "$49" not in hits2[0]["text"], hits2
    print("5. Replaced PDF cleanly: new text =", hits2[0]["text"])

    # Delete document
    deleted = delete_document(doc_id)
    assert deleted is not None and get_kb_overview()["vector_count"] == 0
    print("6. Deleted PDF and cleared ChromaDB vectors OK")

    reset_vector_client()
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print("\nALL RAG STORE TESTS PASSED")
