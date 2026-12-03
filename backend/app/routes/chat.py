import time
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import List, Dict

from app.services.vector_service import search_chunks
from app.services.llm_service import generate_answer

router = APIRouter()

class QuestionRequest(BaseModel):
    question: str = Field(..., description="User question about the uploaded PDFs")
    top_k: int = Field(3, ge=1, le=10, description="Number of most similar chunks to retrieve")
    temperature: float = Field(0.4, ge=0.0, le=1.0, description="Sampling temperature for LLM generation")

class AnswerResponse(BaseModel):
    answer: str
    sources: List[Dict] = Field(..., description="List of source chunks with page numbers and scores")
    latency_ms: int = Field(..., description="Total retrieval + generation time in milliseconds")

@router.post("/", response_model=AnswerResponse)
async def ask_question(request: QuestionRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    start_time = time.perf_counter()
    # Retrieve relevant chunks
    chunks = search_chunks(request.question, top_k=request.top_k)
    if not chunks:
        raise HTTPException(status_code=404, detail="No relevant context found. Upload PDFs first.")
    # Generate answer using LLM
    try:
        answer = generate_answer(chunks, request.question, temperature=request.temperature)
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e))
    latency_ms = int((time.perf_counter() - start_time) * 1000)
    # Return answer, source information (text, page, score), and latency
    return AnswerResponse(answer=answer, sources=chunks, latency_ms=latency_ms)
