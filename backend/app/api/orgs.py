"""Organizations. Creating one is open for now (local development); it moves behind
sign-up when auth is added."""

import secrets

from fastapi import APIRouter, Depends
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, Field

from app.api.deps import get_pool

router = APIRouter(prefix="/api/orgs", tags=["organizations"])


class OrgCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)


@router.post("", status_code=201)
async def create_org(body: OrgCreate, pool: AsyncConnectionPool = Depends(get_pool)):
    async with pool.connection() as conn:
        cur = await conn.cursor(row_factory=dict_row).execute(
            "INSERT INTO organizations (name, widget_key) VALUES (%s, %s) "
            "RETURNING id, name, widget_key, created_at",
            (body.name, "wk_" + secrets.token_urlsafe(24)),
        )
        return await cur.fetchone()
