"""Async Postgres connection pool with pgvector support."""

from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector_async
from psycopg_pool import AsyncConnectionPool

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


async def _configure(conn: psycopg.AsyncConnection) -> None:
    await register_vector_async(conn)


async def open_pool(database_url: str) -> AsyncConnectionPool:
    pool = AsyncConnectionPool(
        database_url,
        min_size=1,
        max_size=5,
        open=False,
        configure=_configure,
        kwargs={"autocommit": True},
    )
    await pool.open()
    return pool


async def apply_schema(database_url: str) -> None:
    """Create the extensions, tables and indexes. Safe to run more than once."""
    async with await psycopg.AsyncConnection.connect(database_url, autocommit=True) as conn:
        await conn.execute(SCHEMA_PATH.read_text())
