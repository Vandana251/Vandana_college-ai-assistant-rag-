from datetime import datetime, timezone
from pathlib import Path
from fastapi import APIRouter, HTTPException, Query

from app.config import UPLOAD_DIR, VECTOR_STORE_DIR, CHUNK_SIZE, CHUNK_OVERLAP
from app.services import vector_service
from app.services.llm_service import get_active_model

router = APIRouter()


def _display_name_from_stored(stored_name: str) -> str:
    stem = Path(stored_name).stem
    parts = stem.rsplit("_", 1)
    if len(parts) == 2 and len(parts[1]) == 32:
        return f"{parts[0]}.pdf"
    return stored_name


@router.get("/")
async def list_documents():
    stats = vector_service.get_vector_store_stats()
    chunks = vector_service.stored_chunks

    chunk_counts = {}
    page_sets = {}
    source_names = {}
    for chunk in chunks:
        stored = chunk.get("stored_filename")
        if stored:
            chunk_counts[stored] = chunk_counts.get(stored, 0) + 1
            page_sets.setdefault(stored, set()).add(chunk.get("page"))
            if chunk.get("source"):
                source_names[stored] = chunk["source"]

    documents = []
    for file_path in sorted(UPLOAD_DIR.glob("*.pdf"), key=lambda p: p.stat().st_mtime, reverse=True):
        stat = file_path.stat()
        stored_name = file_path.name
        documents.append({
            "stored_filename": stored_name,
            "name": source_names.get(stored_name, _display_name_from_stored(stored_name)),
            "size_bytes": stat.st_size,
            "uploaded_at": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
            "chunks": chunk_counts.get(stored_name, 0),
            "pages": len(page_sets.get(stored_name, set())),
        })

    return {
        "documents": documents,
        "stats": {
            **stats,
            "total_documents": len(documents),
            "llm_model": get_active_model(),
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
        }
    }


@router.get("/chunks")
async def list_chunks(
    q: str = Query("", description="Optional substring filter"),
    limit: int = Query(100, ge=1, le=500)
):
    vector_service.get_vector_store_stats()
    chunks = vector_service.stored_chunks
    query = q.strip().lower()

    filtered = []
    for idx, chunk in enumerate(chunks):
        text = chunk.get("text", "")
        source = chunk.get("source", "")
        if query and query not in text.lower() and query not in source.lower():
            continue
        filtered.append({
            "id": idx,
            "text": text,
            "page": chunk.get("page"),
            "source": source or _display_name_from_stored(chunk.get("stored_filename", "Uploaded PDF")),
            "stored_filename": chunk.get("stored_filename"),
        })
        if len(filtered) >= limit:
            break

    return {
        "total": len(chunks),
        "returned": len(filtered),
        "chunks": filtered
    }


@router.delete("/file/{stored_filename}")
async def delete_single_document(stored_filename: str):
    if Path(stored_filename).name != stored_filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    target_path = UPLOAD_DIR / stored_filename
    if not target_path.exists():
        raise HTTPException(status_code=404, detail="Document not found.")

    target_path.unlink()
    remaining_chunks = vector_service.remove_document_chunks(stored_filename)

    return {
        "message": "Document deleted successfully.",
        "deleted": stored_filename,
        "remaining_chunks": remaining_chunks
    }


@router.delete("/clear")
async def clear_documents():
    global_files_deleted = 0

    # Delete uploaded PDFs
    for file_path in UPLOAD_DIR.glob("*.pdf"):
        file_path.unlink()
        global_files_deleted += 1

    # Delete FAISS files
    index_path = VECTOR_STORE_DIR / "index.faiss"
    chunks_path = VECTOR_STORE_DIR / "chunks.json"

    if index_path.exists():
        index_path.unlink()

    if chunks_path.exists():
        chunks_path.unlink()

    # Reset in-memory vector store
    vector_service.index = None
    vector_service.stored_chunks = []

    return {
        "message": "Documents and vector store cleared successfully.",
        "files_deleted": global_files_deleted
    }