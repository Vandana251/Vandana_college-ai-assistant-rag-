
from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

UPLOAD_DIR = BASE_DIR / "data" / "uploads"
VECTOR_STORE_DIR = BASE_DIR / "data" / "vector_store"

# Embedding model
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Text chunking settings
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Create directories automatically
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
