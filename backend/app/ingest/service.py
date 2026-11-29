"""Document ingestion: parse -> chunk -> embed -> store, with status tracking."""

import logging
import time
from uuid import UUID

import numpy as np
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.embeddings import Embedder
from app.ingest.chunk import chunk_pages
from app.ingest.parse import EmptyDocument, Page, parse_file, parse_text

log = logging.getLogger(__name__)

DOCUMENT_COLUMNS = (
    "id, title, source_type, source_ref, status, error, page_count, chunk_count, created_at, updated_at"
)


class IngestionService:
    def __init__(
        self,
        pool: AsyncConnectionPool,
        embedder: Embedder | None,
        chunk_max_chars: int = 1200,
        chunk_overlap_chars: int = 200,
    ):
        self.pool = pool
        self.embedder = embedder
        self.chunk_max_chars = chunk_max_chars
        self.chunk_overlap_chars = chunk_overlap_chars

    # --- documents -------------------------------------------------------------------

    async def create_document(
        self, org_id: UUID, title: str, source_type: str, source_ref: str | None
    ) -> dict:
        async with self.pool.connection() as conn:
            cur = await conn.cursor(row_factory=dict_row).execute(
                f"INSERT INTO documents (org_id, title, source_type, source_ref) "
                f"VALUES (%s, %s, %s, %s) RETURNING {DOCUMENT_COLUMNS}",
                (org_id, title, source_type, source_ref),
            )
            return await cur.fetchone()

    async def list_documents(self, org_id: UUID) -> list[dict]:
        async with self.pool.connection() as conn:
            cur = await conn.cursor(row_factory=dict_row).execute(
                f"SELECT {DOCUMENT_COLUMNS} FROM documents WHERE org_id = %s ORDER BY created_at DESC",
                (org_id,),
            )
            return await cur.fetchall()

    async def get_document(self, org_id: UUID, document_id: UUID) -> dict | None:
        async with self.pool.connection() as conn:
            cur = await conn.cursor(row_factory=dict_row).execute(
                f"SELECT {DOCUMENT_COLUMNS} FROM documents WHERE org_id = %s AND id = %s",
                (org_id, document_id),
            )
            return await cur.fetchone()

    async def delete_document(self, org_id: UUID, document_id: UUID) -> bool:
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "DELETE FROM documents WHERE org_id = %s AND id = %s", (org_id, document_id)
            )
            return cur.rowcount > 0

    # --- processing --------------------------------------------------------------------

    async def process(
        self,
        org_id: UUID,
        document_id: UUID,
        title: str,
        *,
        filename: str | None = None,
        data: bytes | None = None,
        text: str | None = None,
    ) -> None:
        """Runs in the background after upload. Never raises: failures are saved on the document."""
        started = time.perf_counter()
        await self._set_status(document_id, "processing")
        try:
            if self.embedder is None:
                raise RuntimeError("No embedding provider configured: set GEMINI_API_KEY.")
            pages: list[Page] = parse_file(filename, data) if data is not None else parse_text(text or "")
            chunks = chunk_pages(pages, self.chunk_max_chars, self.chunk_overlap_chars)
            if not chunks:
                raise EmptyDocument("No text to index.")
            vectors = await self.embedder.embed_documents([(title, c.text) for c in chunks])

            async with self.pool.connection() as conn, conn.transaction():
                await conn.execute("DELETE FROM chunks WHERE document_id = %s", (document_id,))
                async with conn.cursor() as cur:
                    await cur.executemany(
                        "INSERT INTO chunks (org_id, document_id, chunk_index, content, page, embedding) "
                        "VALUES (%s, %s, %s, %s, %s, %s)",
                        [
                            (org_id, document_id, c.index, c.text, c.page, np.asarray(v, dtype=np.float32))
                            for c, v in zip(chunks, vectors, strict=True)
                        ],
                    )
                page_numbers = {p.number for p in pages if p.number is not None}
                await conn.execute(
                    "UPDATE documents SET status = 'ready', error = NULL, page_count = %s, "
                    "chunk_count = %s, updated_at = now() WHERE id = %s",
                    (len(page_numbers) or None, len(chunks), document_id),
                )
            log.info(
                "Indexed document %s: %d chunks in %.1fs",
                document_id, len(chunks), time.perf_counter() - started,
            )
        except Exception as e:
            log.exception("Ingestion failed for document %s", document_id)
            await self._set_status(document_id, "failed", error=str(e)[:500])

    async def _set_status(self, document_id: UUID, status: str, error: str | None = None) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                "UPDATE documents SET status = %s, error = %s, updated_at = now() WHERE id = %s",
                (status, error, document_id),
            )
