---
title: College AI Assistant
emoji: 🎓
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# College AI Assistant (RAG)

A full-stack **Retrieval-Augmented Generation (RAG)** web application that turns college PDFs (syllabi, handbooks, circulars, and study materials) into an interactive, citation-backed Q&A dashboard.

## Features

- **Multi-PDF Knowledge Base:** Drag-and-drop PDF upload with additive indexing, per-document chunk/page stats, single-file deletion, and index reset.
- **Grounded RAG Q&A:** Retrieves the most relevant passages via FAISS cosine similarity and generates strict context-only answers with clickable `[Page X]` citations.
- **Evidence & Citations Inspector:** Inspect ranked source chunks with cosine similarity percentage bars and query keyword highlighting.
- **Live RAG Controls:** Tune retrieval depth (`Top-K` 1–8), sampling temperature (`0.1` / `0.4` / `0.7`), and export chat sessions as Markdown.
- **Vector Explorer & Pipeline Telemetry:** Search indexed chunks directly and monitor the 5-stage RAG pipeline + FastAPI Swagger docs (`/docs`).

## Tech Stack

- **Backend:** Python, FastAPI, Uvicorn, PyMuPDF (`fitz`), Pydantic
- **Embeddings & Vector Store:** `sentence-transformers/all-MiniLM-L6-v2` (384-d) + FAISS (`IndexFlatIP`)
- **LLM Inference:** Groq API (`openai/gpt-oss-120b`)
- **Frontend:** React, Vite, Tailwind CSS, Lucide Icons

## Quick Start

### 1. Backend Setup
```bash
cd backend
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Create `backend/.env` from `backend/.env.example` and add your Groq API key from [console.groq.com](https://console.groq.com/keys):
```env
GROQ_API_KEY=gsk_your_real_key_here
GROQ_MODEL=openai/gpt-oss-120b
```

### 2. Frontend Build
```bash
cd frontend
npm install
npm run build
```

### 3. Run the App
```bash
cd backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8080
```
Open **`http://127.0.0.1:8080/`** for the dashboard (or **`http://127.0.0.1:8080/docs`** for FastAPI Swagger UI).
