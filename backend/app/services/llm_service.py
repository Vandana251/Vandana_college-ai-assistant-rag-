
import os
from dotenv import load_dotenv
from typing import List, Dict
import httpx
from pydantic import BaseModel, Field

# Load environment variables from .env
load_dotenv()

# Groq API configuration
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)


def get_active_model() -> str:
    load_dotenv(override=True)
    return (os.getenv("GROQ_MODEL") or DEFAULT_GROQ_MODEL).strip()

if not GROQ_API_KEY:
    raise RuntimeError(
        "GROQ_API_KEY not set in environment. "
        "Create a .env file and load it."
    )


class Message(BaseModel):
    role: str = Field(
        ...,
        description="Role of the message: system, user, or assistant"
    )
    content: str


class ChatRequest(BaseModel):
    model: str = Field(default_factory=get_active_model)
    messages: List[Message]
    temperature: float = 0.7
    max_tokens: int = 2048


def generate_answer(context_chunks: List[Dict], question: str, temperature: float = 0.4) -> str:
    """
    Generate an answer using retrieved PDF context and Groq LLM.

    Each context chunk contains text and page number.
    Answers reference source pages using [Page X].
    """

    # Prepare retrieved context
    context_parts = []

    for chunk in context_chunks:
        text = chunk.get("text", "").strip().replace("\n", " ")
        page = chunk.get("page")
        source = chunk.get("source")

        if text:
            prefix = f"[{source} | Page {page}]" if source else f"[Page {page}]"
            context_parts.append(f"{prefix} {text}")

    context = "\n".join(context_parts)

    # System prompt
    system_prompt = (
        "You are a helpful College AI Assistant. "
        "Answer student questions using only the provided context "
        "from uploaded college PDF documents. "
        "Reference source page numbers using [Page X]. "
        "If the answer is not available in the context, say: "
        "'I could not find relevant information in the uploaded documents.' "
        "Do not invent college rules, dates, fees, or information."
    )

    # User prompt
    user_prompt = (
        f"Context:\n{context}\n\nQuestion: {question}"
    )

    # Reload .env so API key & model updates take effect immediately
    load_dotenv(override=True)
    api_key = (os.getenv("GROQ_API_KEY") or "").strip()
    model_name = get_active_model()

    if not api_key or api_key == "your_actual_groq_api_key":
        raise RuntimeError(
            "GROQ_API_KEY is still set to placeholder in backend/.env. "
            "Please add your real Groq API key (starts with gsk_...)."
        )

    # Prepare API request
    payload = ChatRequest(
        model=model_name,
        messages=[
            Message(role="system", content=system_prompt),
            Message(role="user", content=user_prompt)
        ],
        temperature=temperature
    ).model_dump()

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    # Call Groq API
    try:
        response = httpx.post(
            GROQ_API_URL,
            json=payload,
            headers=headers,
            timeout=60.0
        )

        if not response.is_success:
            detail = response.text
            try:
                err_json = response.json()
                detail = err_json.get("error", {}).get("message", detail)
            except Exception:
                pass
            raise RuntimeError(f"Groq API error ({response.status_code}): {detail}")

        data = response.json()
        message = data["choices"][0]["message"]
        answer = (message.get("content") or "").strip()
        if not answer:
            raise RuntimeError("Groq returned an empty response. Try again or increase max_tokens.")

        return answer

    except RuntimeError:
        raise
    except Exception as e:
        raise RuntimeError(f"Groq API error: {e}")
