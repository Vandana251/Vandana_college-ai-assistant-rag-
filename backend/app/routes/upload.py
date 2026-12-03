from fastapi import APIRouter, UploadFile, File, HTTPException
from pathlib import Path
import shutil
import uuid

from app.services.pdf_service import extract_text_from_pdf, chunk_text
from app.services.vector_service import add_chunks_to_vector_store
from app.config import UPLOAD_DIR

router = APIRouter()

@router.post("/")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")
    # Ensure unique filename to avoid overwriting
    unique_name = f"{Path(file.filename).stem}_{uuid.uuid4().hex}.pdf"
    dest_path = UPLOAD_DIR / unique_name
    with dest_path.open('wb') as buffer:
        shutil.copyfileobj(file.file, buffer)
    # Extract and chunk
    documents = extract_text_from_pdf(str(dest_path))
    if not documents:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="PDF contains no extractable text.")
    chunks = chunk_text(
        documents,
        source_name=Path(file.filename).name,
        stored_filename=unique_name
    )
    # Append to vector store
    try:
        total_chunks = add_chunks_to_vector_store(chunks)
    except Exception as e:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Failed to build vector store: {e}")
    return {
        "filename": unique_name,
        "original_filename": Path(file.filename).name,
        "pages": len(documents),
        "chunks": len(chunks),
        "total_chunks": total_chunks
    }
