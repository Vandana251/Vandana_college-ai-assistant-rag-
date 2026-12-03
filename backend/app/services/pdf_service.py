
import fitz  # PyMuPDF

from app.config import CHUNK_SIZE, CHUNK_OVERLAP


def extract_text_from_pdf(pdf_path):
    reader = fitz.open(pdf_path)
    documents = []

    for page_number, page in enumerate(reader, start=1):
        text = page.get_text("text") or ""

        if text.strip():
            documents.append({
                "text": text,
                "page": page_number
            })

    reader.close()
    return documents


def chunk_text(documents, source_name=None, stored_filename=None):
    chunks = []

    for document in documents:
        text = document["text"]
        page_number = document["page"]

        start = 0

        while start < len(text):
            end = start + CHUNK_SIZE
            chunk = text[start:end]

            if chunk.strip():
                item = {
                    "text": chunk,
                    "page": page_number
                }
                if source_name:
                    item["source"] = source_name
                if stored_filename:
                    item["stored_filename"] = stored_filename
                chunks.append(item)

            if end >= len(text):
                break

            start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks
