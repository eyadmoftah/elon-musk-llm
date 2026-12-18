import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from huggingface_hub import hf_hub_download
from llama_cpp import Llama
from pydantic import BaseModel, Field, field_validator

from app.config import (
    BASE_MODEL,
    GGUF_FILENAME,
    HF_REPO_ID,
    QUANTIZATION,
    SYSTEM_PROMPT,
)


model: Optional[Llama] = None
model_lock = threading.Lock()


def load_model() -> Llama:
    if "<" in HF_REPO_ID or "<" in GGUF_FILENAME:
        raise RuntimeError(
            "Update HF_REPO_ID and GGUF_FILENAME in app/config.py with your "
            "public Hugging Face repository ID and Q4_K_M GGUF filename."
        )

    model_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=GGUF_FILENAME,
        repo_type="model",
    )
    return Llama(
        model_path=model_path,
        n_ctx=2048,
        n_threads=os.cpu_count() or 2,
        n_gpu_layers=0,
        verbose=False,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    model = load_model()
    yield
    model = None


app = FastAPI(
    title="Talk Like Elon API",
    description="CPU FastAPI service serving the quantized Qwen3-4B Elon Musk style model.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class HealthResponse(BaseModel):
    status: str
    model: str
    base_model: str
    quantization: str


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    max_new_tokens: int = Field(default=256, ge=1, le=512)
    temperature: float = Field(default=0.7, ge=0.0, le=1.5)
    seed: Optional[int] = None

    @field_validator("question")
    @classmethod
    def validate_non_empty_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be empty")
        return value.strip()


class ChatResponse(BaseModel):
    answer: str
    latency_ms: int


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model=HF_REPO_ID,
        base_model=BASE_MODEL,
        quantization=QUANTIZATION,
    )


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": request.question},
    ]
    options = {
        "messages": messages,
        "max_tokens": request.max_new_tokens,
        "temperature": request.temperature,
        "top_p": 0.8,
    }
    if request.seed is not None:
        options["seed"] = request.seed

    start = time.perf_counter()
    with model_lock:
        result = model.create_chat_completion(**options)
    latency_ms = int((time.perf_counter() - start) * 1000)

    answer = result["choices"][0]["message"]["content"].strip()
    return ChatResponse(answer=answer, latency_ms=latency_ms)
