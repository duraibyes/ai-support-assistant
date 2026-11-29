"""FastAPI entry point."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.config import get_settings
from app.llm.gateway import build_gateway
from app.llm.types import AllProvidersFailed, Message, ProviderError


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.llm = build_gateway(get_settings())
    yield


app = FastAPI(title="AI Support Assistant API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origin_list,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {"status": "ok", "llm_providers": app.state.llm.status()}


class LLMTestRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)


@app.post("/api/llm/test")
async def llm_test(body: LLMTestRequest):
    """Quick check that your keys and the fallback order work."""
    try:
        result = await app.state.llm.generate([Message(role="user", content=body.prompt)])
    except ProviderError as e:  # bad request
        raise HTTPException(status_code=400, detail=str(e)) from e
    except AllProvidersFailed as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    return {
        "text": result.text,
        "provider": result.provider,
        "model": result.model,
        "fallbacks": result.fallbacks,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
    }
