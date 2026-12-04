import html
import os
import re
import time
from pathlib import Path

import faiss
import fitz  # PyMuPDF
import httpx
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Page & Environment Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="College AI Assistant — RAG Knowledge Engine",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

BACKEND_ENV_PATH = Path(__file__).resolve().parent / "backend" / ".env"
if BACKEND_ENV_PATH.exists():
    load_dotenv(BACKEND_ENV_PATH, override=False)

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

SAMPLE_COLLEGE_PAGES = [
    {
        "page": 1,
        "text": (
            "ACADEMIC REGULATIONS & ATTENDANCE POLICY (2026-2027)\n"
            "1. Minimum Attendance Requirement: Every student must maintain a minimum of 75% attendance "
            "in each semester across lectures and laboratory sessions to be eligible for end-semester examinations. "
            "Students with 65% to 74% attendance may apply for medical condonation with valid hospital certificates "
            "and a condonation fee of INR 1,500 submitted to the Dean of Academics.\n"
            "2. Internal Assessment Weightage: Continuous internal evaluation accounts for 40 marks "
            "(two mid-term exams of 15 marks each, 5 marks for assignments, and 5 marks for lab/seminar participation), "
            "while the end-semester examination carries 60 marks."
        ),
    },
    {
        "page": 2,
        "text": (
            "EXAMINATION SCHEDULE, FEES & LIBRARY GUIDELINES\n"
            "1. Semester Exam Schedule: Odd Semester Mid-Term I exams begin on October 12; Mid-Term II exams begin "
            "on November 18; End-Semester Theory Examinations start on December 10.\n"
            "2. Fee Structure & Scholarships: Annual tuition fee for B.Tech / MCA programs is INR 85,000, payable in "
            "two installments before August 15 and January 15. Merit scholarships covering 50% of tuition fees are "
            "awarded to students maintaining a CGPA of 9.0 or higher with zero backlogs.\n"
            "3. Central Library Hours: Open Monday to Saturday from 8:00 AM to 9:00 PM (extended to 11:00 PM during exams). "
            "Students may borrow up to 5 books for 14 days using their digital Student ID."
        ),
    },
]

SAMPLE_PROMPTS = [
    "What is the minimum attendance requirement and medical condonation rule?",
    "When do the Mid-Term and End-Semester exams start?",
    "Explain the tuition fee structure and merit scholarship criteria.",
    "What are the Central Library timings and book borrowing limits?",
]


def get_groq_config() -> tuple[str, str]:
    """Resolve Groq API key and model from Streamlit secrets or environment."""
    api_key = ""
    model_name = DEFAULT_GROQ_MODEL
    try:
        if "GROQ_API_KEY" in st.secrets:
            api_key = str(st.secrets["GROQ_API_KEY"]).strip()
        if "GROQ_MODEL" in st.secrets:
            model_name = str(st.secrets["GROQ_MODEL"]).strip()
    except Exception:
        pass

    if not api_key:
        api_key = (os.getenv("GROQ_API_KEY") or "").strip()
    if os.getenv("GROQ_MODEL"):
        model_name = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip()

    if api_key == "your_actual_groq_api_key":
        api_key = ""
    return api_key, model_name


# ---------------------------------------------------------------------------
# Custom Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .stApp {
        background-image:
            radial-gradient(at 15% 8%, rgba(99, 102, 241, 0.14) 0px, transparent 48%),
            radial-gradient(at 88% 12%, rgba(6, 182, 212, 0.10) 0px, transparent 42%);
    }

    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
        max-width: 1460px;
    }

    .kpi-card {
        background: #0d1424;
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 14px;
        padding: 14px 16px;
        transition: border-color 0.2s ease;
    }
    .kpi-card:hover {
        border-color: rgba(99, 102, 241, 0.45);
    }
    .kpi-label {
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #64748b;
        margin: 0;
    }
    .kpi-value {
        font-size: 20px;
        font-weight: 700;
        color: #f1f5f9;
        margin: 4px 0 2px 0;
        font-variant-numeric: tabular-nums;
    }
    .kpi-sub {
        font-size: 12px;
        color: #94a3b8;
        margin: 0;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }

    .evidence-card {
        background: #111a2e;
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 12px;
        padding: 13px 14px;
        margin-bottom: 10px;
    }
    .evidence-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        margin-bottom: 8px;
    }
    .page-badge {
        font-family: 'JetBrains Mono', monospace;
        font-size: 11px;
        font-weight: 600;
        padding: 2px 8px;
        border-radius: 6px;
        background: rgba(99, 102, 241, 0.18);
        color: #a5b4fc;
        border: 1px solid rgba(99, 102, 241, 0.35);
    }
    .source-name {
        font-size: 11px;
        color: #94a3b8;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
    }
    .score-row {
        display: flex;
        justify-content: space-between;
        font-family: 'JetBrains Mono', monospace;
        font-size: 11px;
        color: #94a3b8;
        margin-bottom: 4px;
    }
    .score-track {
        width: 100%;
        height: 6px;
        background: rgba(148, 163, 184, 0.15);
        border-radius: 999px;
        overflow: hidden;
        margin-bottom: 10px;
    }
    .score-fill {
        height: 100%;
        border-radius: 999px;
    }
    .chunk-body {
        font-size: 12.5px;
        line-height: 1.55;
        color: #cbd5e1;
        white-space: pre-wrap;
        word-break: break-word;
    }
    mark.kw-hit {
        background: rgba(99, 102, 241, 0.32);
        color: #e0e7ff;
        padding: 0 3px;
        border-radius: 4px;
    }

    .pipeline-card {
        background: #0d1424;
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 12px;
        padding: 14px;
        height: 100%;
    }
    .stage-tag {
        font-family: 'JetBrains Mono', monospace;
        font-size: 10px;
        color: #818cf8;
        letter-spacing: 0.06em;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-size: 11px;
        font-weight: 600;
        padding: 4px 10px;
        border-radius: 999px;
        border: 1px solid rgba(16, 185, 129, 0.35);
        background: rgba(16, 185, 129, 0.12);
        color: #34d399;
    }
    .status-pill.warn {
        border-color: rgba(244, 63, 94, 0.35);
        background: rgba(244, 63, 94, 0.12);
        color: #fda4af;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Model & RAG Helpers
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading sentence-transformers embedding model...")
def load_embedding_model() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL)


def extract_pdf_bytes(pdf_bytes: bytes) -> list[dict]:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages = []
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text") or ""
        if text.strip():
            pages.append({"text": text, "page": page_num})
    doc.close()
    return pages


def chunk_pages(pages: list[dict], source_name: str, doc_id: str) -> list[dict]:
    chunks = []
    for page_item in pages:
        text = page_item["text"]
        page_num = page_item["page"]
        start = 0
        while start < len(text):
            end = start + CHUNK_SIZE
            chunk = text[start:end]
            if chunk.strip():
                chunks.append(
                    {
                        "text": chunk,
                        "page": page_num,
                        "source": source_name,
                        "doc_id": doc_id,
                    }
                )
            if end >= len(text):
                break
            start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def rebuild_session_index() -> None:
    chunks = st.session_state.chunks
    if not chunks:
        st.session_state.faiss_index = None
        return

    model = load_embedding_model()
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(embeddings)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    st.session_state.faiss_index = index


def search_session_chunks(query: str, top_k: int = 3) -> list[dict]:
    index = st.session_state.faiss_index
    chunks = st.session_state.chunks
    if index is None or not chunks:
        return []

    model = load_embedding_model()
    q_emb = model.encode([query], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(q_emb)

    k = min(top_k, len(chunks))
    scores, indices = index.search(q_emb, k)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        results.append({**chunks[idx], "score": float(score)})
    return results


def generate_grounded_answer(
    context_chunks: list[dict],
    question: str,
    api_key: str,
    model_name: str,
    temperature: float = 0.4,
) -> str:
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not configured. Add it in Streamlit Secrets or backend/.env."
        )

    context_parts = []
    for chunk in context_chunks:
        text = chunk.get("text", "").strip().replace("\n", " ")
        page = chunk.get("page")
        source = chunk.get("source", "PDF")
        if text:
            context_parts.append(f"[{source} | Page {page}] {text}")
    context = "\n".join(context_parts)

    system_prompt = (
        "You are a helpful College AI Assistant. "
        "Answer student questions using only the provided context "
        "from uploaded college PDF documents. "
        "Reference source page numbers using [Page X]. "
        "If the answer is not available in the context, say: "
        "'I could not find relevant information in the uploaded documents.' "
        "Do not invent college rules, dates, fees, or information."
    )
    user_prompt = f"Context:\n{context}\n\nQuestion: {question}"

    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": 2048,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    response = httpx.post(GROQ_API_URL, json=payload, headers=headers, timeout=60.0)
    if not response.is_success:
        detail = response.text
        try:
            detail = response.json().get("error", {}).get("message", detail)
        except Exception:
            pass
        raise RuntimeError(f"Groq API error ({response.status_code}): {detail}")

    data = response.json()
    answer = (data["choices"][0]["message"].get("content") or "").strip()
    if not answer:
        raise RuntimeError("Groq returned an empty response. Please try again.")
    return answer


def highlight_keywords_html(raw_text: str, query: str) -> str:
    escaped_text = html.escape(raw_text)
    words = sorted(
        {w for w in re.split(r"\s+", query.strip()) if len(w) > 3},
        key=len,
        reverse=True,
    )[:6]
    if not words:
        return escaped_text
    pattern = re.compile(
        "(" + "|".join(re.escape(html.escape(w)) for w in words) + ")",
        re.IGNORECASE,
    )
    return pattern.sub(r'<mark class="kw-hit">\1</mark>', escaped_text)


def format_bytes(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / (1024 * 1024):.1f} MB"


def init_session_state() -> None:
    defaults = {
        "documents": [],
        "chunks": [],
        "faiss_index": None,
        "messages": [],
        "active_sources": [],
        "active_query": "",
        "last_latency_ms": None,
        "pending_prompt": None,
        "processed_file_keys": set(),
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


init_session_state()
groq_key, groq_model = get_groq_config()


# ---------------------------------------------------------------------------
# Sidebar — Knowledge Base & RAG Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🎓 College AI Assistant")
    st.caption("RAG Knowledge Engine • FAISS + Groq")

    if groq_key:
        st.markdown('<span class="status-pill">● Groq LLM Connected</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-pill warn">● GROQ_API_KEY Missing</span>', unsafe_allow_html=True)

    st.divider()
    st.markdown("**Upload College PDFs**")
    uploaded_files = st.file_uploader(
        "Drag & drop PDFs (multi-PDF supported)",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if uploaded_files:
        added_any = False
        for uf in uploaded_files:
            file_key = f"{uf.name}:{uf.size}"
            if file_key in st.session_state.processed_file_keys:
                continue
            pdf_bytes = uf.getvalue()
            pages = extract_pdf_bytes(pdf_bytes)
            if not pages:
                st.warning(f"'{uf.name}' contains no extractable text.")
                st.session_state.processed_file_keys.add(file_key)
                continue
            new_chunks = chunk_pages(pages, source_name=uf.name, doc_id=file_key)
            st.session_state.chunks.extend(new_chunks)
            st.session_state.documents.append(
                {
                    "doc_id": file_key,
                    "name": uf.name,
                    "pages": len(pages),
                    "chunks": len(new_chunks),
                    "size_bytes": len(pdf_bytes),
                }
            )
            st.session_state.processed_file_keys.add(file_key)
            added_any = True
        if added_any:
            with st.spinner("Generating MiniLM embeddings & updating FAISS index..."):
                rebuild_session_index()
            st.success("PDFs indexed successfully!")

    # One-click sample handbook for instant visitor demo
    if st.button("📘 Load Sample College Handbook", use_container_width=True):
        sample_id = "sample:college_handbook_2026.pdf"
        if sample_id not in st.session_state.processed_file_keys:
            sample_chunks = chunk_pages(
                SAMPLE_COLLEGE_PAGES,
                source_name="College_Handbook_2026.pdf",
                doc_id=sample_id,
            )
            st.session_state.chunks.extend(sample_chunks)
            st.session_state.documents.append(
                {
                    "doc_id": sample_id,
                    "name": "College_Handbook_2026.pdf",
                    "pages": len(SAMPLE_COLLEGE_PAGES),
                    "chunks": len(sample_chunks),
                    "size_bytes": sum(len(p["text"].encode("utf-8")) for p in SAMPLE_COLLEGE_PAGES),
                }
            )
            st.session_state.processed_file_keys.add(sample_id)
            with st.spinner("Indexing sample handbook..."):
                rebuild_session_index()
            st.rerun()

    st.divider()
    st.markdown(f"**Knowledge Base ({len(st.session_state.documents)})**")
    if not st.session_state.documents:
        st.info("Upload a PDF or click **Load Sample College Handbook** above to start.")
    else:
        for doc in list(st.session_state.documents):
            col_info, col_del = st.columns([5, 1])
            with col_info:
                st.markdown(
                    f"**{doc['name']}**  \n"
                    f"<span style='font-size:11px;color:#94a3b8;font-family:JetBrains Mono,monospace;'>"
                    f"{doc['pages']}p • {doc['chunks']} chunks • {format_bytes(doc['size_bytes'])}</span>",
                    unsafe_allow_html=True,
                )
            with col_del:
                if st.button("✕", key=f"del_{doc['doc_id']}", help="Remove document"):
                    st.session_state.documents = [
                        d for d in st.session_state.documents if d["doc_id"] != doc["doc_id"]
                    ]
                    st.session_state.chunks = [
                        c for c in st.session_state.chunks if c["doc_id"] != doc["doc_id"]
                    ]
                    st.session_state.processed_file_keys.discard(doc["doc_id"])
                    rebuild_session_index()
                    st.rerun()

        if st.button("🗑️ Clear Knowledge Base", use_container_width=True):
            st.session_state.documents = []
            st.session_state.chunks = []
            st.session_state.faiss_index = None
            st.session_state.active_sources = []
            st.session_state.processed_file_keys = set()
            st.rerun()

    st.divider()
    st.markdown("**RAG Controls**")
    top_k = st.slider("Retrieval Depth (Top-K)", min_value=1, max_value=8, value=3)
    temp_label = st.radio(
        "Response Temperature",
        options=["Strict (0.1)", "Balanced (0.4)", "Detailed (0.7)"],
        index=1,
        horizontal=True,
    )
    temperature = {"Strict (0.1)": 0.1, "Balanced (0.4)": 0.4, "Detailed (0.7)": 0.7}[temp_label]

    st.divider()
    st.markdown("**Quick Prompts**")
    for i, prompt in enumerate(SAMPLE_PROMPTS):
        if st.button(prompt, key=f"qp_{i}", use_container_width=True):
            st.session_state.pending_prompt = prompt


# ---------------------------------------------------------------------------
# Top KPI Telemetry Bar
# ---------------------------------------------------------------------------
total_docs = len(st.session_state.documents)
total_pages = sum(d["pages"] for d in st.session_state.documents)
total_bytes = sum(d["size_bytes"] for d in st.session_state.documents)
total_chunks = len(st.session_state.chunks)
vector_dim = int(st.session_state.faiss_index.d) if st.session_state.faiss_index is not None else 384
model_display = groq_model.replace("openai/", "").upper()
telemetry_val = (
    f"{st.session_state.last_latency_ms} ms"
    if st.session_state.last_latency_ms is not None
    else f"Top-{top_k}"
)
telemetry_sub = (
    f"Top-{top_k} cosine search + LLM"
    if st.session_state.last_latency_ms is not None
    else "Cosine similarity (IndexFlatIP)"
)

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f"""<div class="kpi-card">
            <p class="kpi-label">Indexed Documents</p>
            <p class="kpi-value">{total_docs}</p>
            <p class="kpi-sub">{total_pages} pages • {format_bytes(total_bytes)}</p>
        </div>""",
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""<div class="kpi-card">
            <p class="kpi-label">FAISS Vector Chunks</p>
            <p class="kpi-value">{total_chunks}</p>
            <p class="kpi-sub">{vector_dim}-dim • {EMBEDDING_MODEL}</p>
        </div>""",
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""<div class="kpi-card">
            <p class="kpi-label">Active LLM Engine</p>
            <p class="kpi-value">{html.escape(model_display)}</p>
            <p class="kpi-sub">Groq LPU Inference • Grounded RAG</p>
        </div>""",
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f"""<div class="kpi-card">
            <p class="kpi-label">Retrieval Telemetry</p>
            <p class="kpi-value">{telemetry_val}</p>
            <p class="kpi-sub">{telemetry_sub}</p>
        </div>""",
        unsafe_allow_html=True,
    )

st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Main Workspace Tabs
# ---------------------------------------------------------------------------
tab_chat, tab_vectors, tab_pipeline = st.tabs(
    ["💬 AI Chat Workspace", "🧩 Vector Explorer", "⚙️ System & Pipeline"]
)


def handle_user_question(question_text: str) -> None:
    q = question_text.strip()
    if not q:
        return
    st.session_state.messages.append({"role": "user", "content": q})

    if not st.session_state.chunks:
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": "No PDFs indexed yet. Upload a PDF or click **Load Sample College Handbook** in the sidebar first.",
                "sources": [],
                "latency_ms": None,
            }
        )
        return

    t0 = time.perf_counter()
    sources = search_session_chunks(q, top_k=top_k)
    try:
        answer = generate_grounded_answer(
            sources, q, api_key=groq_key, model_name=groq_model, temperature=temperature
        )
        latency_ms = int((time.perf_counter() - t0) * 1000)
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "sources": sources,
                "latency_ms": latency_ms,
                "query": q,
            }
        )
        st.session_state.active_sources = sources
        st.session_state.active_query = q
        st.session_state.last_latency_ms = latency_ms
    except Exception as exc:
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": f"⚠️ {exc}",
                "sources": sources,
                "latency_ms": None,
            }
        )


with tab_chat:
    col_chat, col_evidence = st.columns([1.65, 1.0], gap="large")

    with col_chat:
        hdr_left, hdr_right = st.columns([3, 1.5])
        with hdr_left:
            st.markdown("#### Grounded Q&A Session")
        with hdr_right:
            btn_c1, btn_c2 = st.columns(2)
            with btn_c1:
                if st.session_state.messages:
                    md_export = "\n\n---\n\n".join(
                        f"### {'Student Question' if m['role']=='user' else 'College AI Assistant Answer'}\n\n{m['content']}"
                        for m in st.session_state.messages
                    )
                    st.download_button(
                        "⬇ Export",
                        data=md_export,
                        file_name="college-ai-chat.md",
                        mime="text/markdown",
                        use_container_width=True,
                    )
            with btn_c2:
                if st.button("↺ Clear", use_container_width=True):
                    st.session_state.messages = []
                    st.session_state.active_sources = []
                    st.session_state.last_latency_ms = None
                    st.rerun()

        chat_box = st.container(height=460, border=True)
        with chat_box:
            if not st.session_state.messages:
                st.markdown(
                    """
                    <div style="text-align:center; padding: 64px 20px;">
                        <div style="font-size:36px; margin-bottom:10px;">🎓</div>
                        <h3 style="margin:0; color:#f1f5f9;">Ask Your College Knowledge Base</h3>
                        <p style="color:#94a3b8; font-size:13.5px; max-width:460px; margin:10px auto 0;">
                            Upload college PDFs in the sidebar (or click <b>Load Sample College Handbook</b>)
                            and ask questions to get grounded answers with <code>[Page X]</code> citations
                            and FAISS cosine similarity scores.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                for idx, msg in enumerate(st.session_state.messages):
                    with st.chat_message(msg["role"]):
                        st.markdown(msg["content"])
                        if msg["role"] == "assistant" and msg.get("sources"):
                            meta_c1, meta_c2 = st.columns([2, 1])
                            with meta_c1:
                                if msg.get("latency_ms") is not None:
                                    st.caption(f"⚡ {msg['latency_ms']} ms • {len(msg['sources'])} chunks retrieved")
                            with meta_c2:
                                if st.button("🔍 Inspect Sources", key=f"insp_{idx}"):
                                    st.session_state.active_sources = msg["sources"]
                                    st.session_state.active_query = msg.get("query", "")
                                    st.rerun()

        prompt_input = st.chat_input("Ask anything about your uploaded college PDFs...")
        if st.session_state.pending_prompt:
            queued = st.session_state.pending_prompt
            st.session_state.pending_prompt = None
            handle_user_question(queued)
            st.rerun()
        elif prompt_input:
            handle_user_question(prompt_input)
            st.rerun()

    with col_evidence:
        st.markdown("#### 📖 Evidence & Citations")
        evidence_box = st.container(height=532, border=True)
        with evidence_box:
            sources = st.session_state.active_sources
            if not sources:
                st.markdown(
                    """
                    <div style="text-align:center; padding: 80px 16px; color:#64748b;">
                        <p style="font-size:13px; color:#94a3b8; font-weight:600;">No active citations yet</p>
                        <p style="font-size:12px;">
                            Ask a question to inspect the exact retrieved PDF chunks and FAISS similarity scores here.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                for rank, src in enumerate(sources, start=1):
                    score = float(src.get("score", 0.0))
                    pct = max(0, min(100, round(score * 100)))
                    bar_color = (
                        "#10b981" if pct >= 65 else "#6366f1" if pct >= 45 else "#f59e0b"
                    )
                    highlighted = highlight_keywords_html(
                        src.get("text", ""), st.session_state.active_query
                    )
                    st.markdown(
                        f"""
                        <div class="evidence-card">
                            <div class="evidence-header">
                                <span class="page-badge">Page {src.get('page')}</span>
                                <span class="source-name">{html.escape(src.get('source', 'PDF'))}</span>
                            </div>
                            <div class="score-row">
                                <span>Rank #{rank} Relevance</span>
                                <span style="color:{bar_color}; font-weight:600;">{pct}% ({score:.3f})</span>
                            </div>
                            <div class="score-track">
                                <div class="score-fill" style="width:{max(8, pct)}%; background:{bar_color};"></div>
                            </div>
                            <div class="chunk-body">{highlighted}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

with tab_vectors:
    st.markdown("#### Vector Store Chunk Explorer")
    filter_q = st.text_input(
        "Filter indexed chunks by keyword or document name",
        placeholder="e.g., attendance, scholarship, Python, Federated...",
    )
    chunks = st.session_state.chunks
    q_low = filter_q.strip().lower()
    matched = [
        (i, c)
        for i, c in enumerate(chunks, start=1)
        if not q_low or q_low in c["text"].lower() or q_low in c["source"].lower()
    ]
    st.caption(f"Showing {len(matched[:60])} of {len(chunks)} indexed chunks")

    if not matched:
        st.info("No chunks match your filter. Upload a PDF or clear the search filter.")
    else:
        cols = st.columns(2)
        for idx_pos, (chunk_num, chunk) in enumerate(matched[:60]):
            with cols[idx_pos % 2]:
                st.markdown(
                    f"""
                    <div class="evidence-card">
                        <div class="evidence-header">
                            <div>
                                <span class="page-badge">#{chunk_num}</span>
                                <span class="page-badge" style="margin-left:4px;">Page {chunk['page']}</span>
                            </div>
                            <span class="source-name">{html.escape(chunk['source'])} • {len(chunk['text'])} chars</span>
                        </div>
                        <div class="chunk-body">{html.escape(chunk['text'][:420])}{'...' if len(chunk['text']) > 420 else ''}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

with tab_pipeline:
    st.markdown("#### 5-Stage RAG Architecture & Telemetry")
    stages = [
        ("STAGE 01", "PDF Ingestion", "PyMuPDF (fitz)", "Extracts text page-by-page while preserving page indices for citation attribution."),
        ("STAGE 02", "Sliding Chunking", f"{CHUNK_SIZE} chars / {CHUNK_OVERLAP} overlap", "Overlapping windows prevent context breaks across paragraphs."),
        ("STAGE 03", "Dense Embeddings", EMBEDDING_MODEL, f"Generates {vector_dim}-d L2-normalized semantic vectors."),
        ("STAGE 04", "FAISS Vector Index", "IndexFlatIP (Cosine)", f"Fast in-memory similarity search ({total_chunks} vectors indexed)."),
        ("STAGE 05", "Grounded LLM", groq_model, "Groq LPU inference answers strictly from retrieved chunks with [Page X] proof."),
    ]
    p_cols = st.columns(5)
    for col, (tag, title, tool, desc) in zip(p_cols, stages):
        with col:
            st.markdown(
                f"""
                <div class="pipeline-card">
                    <div class="stage-tag">{tag}</div>
                    <h4 style="margin:6px 0 4px 0; color:#f1f5f9; font-size:14px;">{title}</h4>
                    <p style="font-family:JetBrains Mono,monospace; font-size:11px; color:#38bdf8; margin:0 0 8px 0;">{html.escape(tool)}</p>
                    <p style="font-size:12px; color:#94a3b8; margin:0; line-height:1.45;">{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
