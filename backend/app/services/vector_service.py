import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import VECTOR_STORE_DIR, EMBEDDING_MODEL


model = SentenceTransformer(EMBEDDING_MODEL)

index = None
stored_chunks = []


def create_embeddings(chunks):
    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        convert_to_numpy=True
    )

    embeddings = embeddings.astype("float32")
    faiss.normalize_L2(embeddings)

    return embeddings


def build_vector_store(chunks):
    global index, stored_chunks

    if not chunks:
        raise ValueError("No text chunks available.")

    embeddings = create_embeddings(chunks)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    stored_chunks = chunks

    save_vector_store()

    return len(chunks)


def add_chunks_to_vector_store(new_chunks):
    global index, stored_chunks

    if not new_chunks:
        raise ValueError("No text chunks available.")

    if index is None:
        load_vector_store()

    combined_chunks = list(stored_chunks) + list(new_chunks)
    return build_vector_store(combined_chunks)


def remove_document_chunks(stored_filename):
    global index, stored_chunks

    if index is None:
        load_vector_store()

    remaining_chunks = [
        chunk for chunk in stored_chunks
        if chunk.get("stored_filename") != stored_filename
    ]

    if not remaining_chunks:
        index = None
        stored_chunks = []
        index_path = VECTOR_STORE_DIR / "index.faiss"
        chunks_path = VECTOR_STORE_DIR / "chunks.json"
        if index_path.exists():
            index_path.unlink()
        if chunks_path.exists():
            chunks_path.unlink()
        return 0

    return build_vector_store(remaining_chunks)


def get_vector_store_stats():
    if index is None:
        load_vector_store()

    vector_dim = int(index.d) if index is not None else 384
    return {
        "index_ready": index is not None and len(stored_chunks) > 0,
        "total_chunks": len(stored_chunks),
        "vector_dim": vector_dim,
        "embedding_model": EMBEDDING_MODEL,
    }


def save_vector_store():
    if index is None:
        return

    VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)

    faiss.write_index(
        index,
        str(VECTOR_STORE_DIR / "index.faiss")
    )

    with open(
        VECTOR_STORE_DIR / "chunks.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(stored_chunks, file, ensure_ascii=False, indent=2)


def load_vector_store():
    global index, stored_chunks

    index_path = VECTOR_STORE_DIR / "index.faiss"
    chunks_path = VECTOR_STORE_DIR / "chunks.json"

    if not index_path.exists() or not chunks_path.exists():
        return False

    index = faiss.read_index(str(index_path))

    with open(chunks_path, "r", encoding="utf-8") as file:
        stored_chunks = json.load(file)

    return True


def search_chunks(query, top_k=3):
    if index is None:
        if not load_vector_store():
            return []

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True
    ).astype("float32")

    faiss.normalize_L2(query_embedding)

    scores, indices = index.search(query_embedding, top_k)

    results = []

    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue

        results.append({
            **stored_chunks[idx],
            "score": float(score)
        })

    return results