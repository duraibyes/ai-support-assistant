"""Shared request dependencies."""

from uuid import UUID

from fastapi import Header, HTTPException, Request
from psycopg_pool import AsyncConnectionPool

from app.ingest.service import IngestionService


def get_pool(request: Request) -> AsyncConnectionPool:
    pool = getattr(request.app.state, "db", None)
    if pool is None:
        raise HTTPException(503, "Database not configured: set DATABASE_URL.")
    return pool


def get_ingestion(request: Request) -> IngestionService:
    get_pool(request)
    return request.app.state.ingestion


async def get_org_id(request: Request, x_org_id: UUID = Header(...)) -> UUID:
    """Temporary tenant selection via the X-Org-Id header. Replaced by login-based
    auth when the admin dashboard is added."""
    pool = get_pool(request)
    async with pool.connection() as conn:
        cur = await conn.execute("SELECT 1 FROM organizations WHERE id = %s", (x_org_id,))
        if await cur.fetchone() is None:
            raise HTTPException(404, "Organization not found.")
    return x_org_id
