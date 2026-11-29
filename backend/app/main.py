"""FastAPI entry point."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.api import documents, orgs
from app.config import get_settings
from app.db.pool import open_pool
from app.embeddings import build_embedder
from app.ingest.service import IngestionService
from app.llm.gateway import build_gateway
from app.llm.types import AllProvidersFailed, Message, ProviderError

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.llm = build_gateway(settings)
    app.state.embedder = build_embedder(settings)
    app.state.db = None
    if settings.database_url:
        app.state.db = await open_pool(settings.database_url)
        app.state.ingestion = IngestionService(
            app.state.db,
            app.state.embedder,
            chunk_max_chars=settings.chunk_max_chars,
            chunk_overlap_chars=settings.chunk_overlap_chars,
        )
    else:
        log.warning("DATABASE_URL not set: document endpoints are disabled.")
    yield
    if app.state.db is not None:
        await app.state.db.close()


app = FastAPI(title="AI Support Assistant API", version="0.2.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origin_list,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(orgs.router)
app.include_router(documents.router)


@app.get("/health")
async def health():
    embedder = app.state.embedder
    return {
        "status": "ok",
        "database": app.state.db is not None,
        "embeddings": {"model": embedder.model, "dimensions": embedder.dimensions} if embedder else None,
        "llm_providers": app.state.llm.status(),
    }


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
