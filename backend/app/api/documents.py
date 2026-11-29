"""Upload, list and delete knowledge-base documents. Processing (parse, chunk, embed)
runs in the background; poll GET /api/documents/{id} until status is ready or failed."""

from typing import Literal
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from app.api.deps import get_ingestion, get_org_id
from app.config import get_settings
from app.ingest.parse import UnsupportedFile, source_type_for
from app.ingest.service import IngestionService

router = APIRouter(prefix="/api/documents", tags=["documents"])


@router.post("", status_code=202)
async def upload_document(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    title: str | None = Form(default=None, max_length=300),
    org_id: UUID = Depends(get_org_id),
    ingestion: IngestionService = Depends(get_ingestion),
):
    filename = file.filename or "upload"
    try:
        source_type = source_type_for(filename)
    except UnsupportedFile as e:
        raise HTTPException(415, str(e)) from e

    max_bytes = get_settings().max_upload_mb * 1024 * 1024
    data = await file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(413, f"File is larger than {get_settings().max_upload_mb} MB.")
    if not data:
        raise HTTPException(400, "The file is empty.")

    doc_title = (title or "").strip() or filename.rsplit(".", 1)[0]
    doc = await ingestion.create_document(org_id, doc_title, source_type, filename)
    background.add_task(ingestion.process, org_id, doc["id"], doc_title, filename=filename, data=data)
    return doc


class TextDocument(BaseModel):
    title: str = Field(min_length=1, max_length=300)
    content: str = Field(min_length=1, max_length=500_000)
    source_type: Literal["text", "faq"] = "text"


@router.post("/text", status_code=202)
async def add_text_document(
    body: TextDocument,
    background: BackgroundTasks,
    org_id: UUID = Depends(get_org_id),
    ingestion: IngestionService = Depends(get_ingestion),
):
    """Paste text or an FAQ directly instead of uploading a file."""
    doc = await ingestion.create_document(org_id, body.title, body.source_type, None)
    background.add_task(ingestion.process, org_id, doc["id"], body.title, text=body.content)
    return doc


@router.get("")
async def list_documents(
    org_id: UUID = Depends(get_org_id), ingestion: IngestionService = Depends(get_ingestion)
):
    return await ingestion.list_documents(org_id)


@router.get("/{document_id}")
async def get_document(
    document_id: UUID,
    org_id: UUID = Depends(get_org_id),
    ingestion: IngestionService = Depends(get_ingestion),
):
    doc = await ingestion.get_document(org_id, document_id)
    if doc is None:
        raise HTTPException(404, "Document not found.")
    return doc


@router.delete("/{document_id}", status_code=204)
async def delete_document(
    document_id: UUID,
    org_id: UUID = Depends(get_org_id),
    ingestion: IngestionService = Depends(get_ingestion),
):
    if not await ingestion.delete_document(org_id, document_id):
        raise HTTPException(404, "Document not found.")
