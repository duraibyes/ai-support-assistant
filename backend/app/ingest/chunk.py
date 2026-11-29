"""Split pages into overlapping chunks for embedding.

Chunks never cross a page boundary, so every answer can cite an exact page. Text is
split on paragraphs first, then sentences, then words, so chunks end at natural breaks.
"""

import re
from dataclasses import dataclass

from app.ingest.parse import Page

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    index: int
    text: str
    page: int | None


def chunk_pages(pages: list[Page], max_chars: int = 1200, overlap_chars: int = 200) -> list[Chunk]:
    if overlap_chars >= max_chars:
        raise ValueError("overlap_chars must be smaller than max_chars")
    chunks: list[Chunk] = []
    for page in pages:
        for text in _chunk_text(page.text, max_chars, overlap_chars):
            chunks.append(Chunk(index=len(chunks), text=text, page=page.number))
    return chunks


def _chunk_text(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    pieces = _split_into_pieces(text, max_chars)
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current}\n{piece}" if current else piece
        if len(candidate) <= max_chars:
            current = candidate
            continue
        chunks.append(current)
        overlap = _tail(current, overlap_chars)
        current = f"{overlap}\n{piece}" if overlap and len(overlap) + 1 + len(piece) <= max_chars else piece
    if current:
        chunks.append(current)
    return [c.strip() for c in chunks if c.strip()]


def _split_into_pieces(text: str, max_chars: int) -> list[str]:
    """Paragraphs, with any paragraph longer than max_chars split into sentences, and any
    sentence longer than max_chars split on words."""
    pieces: list[str] = []
    for paragraph in (p.strip() for p in text.split("\n\n")):
        if not paragraph:
            continue
        if len(paragraph) <= max_chars:
            pieces.append(paragraph)
            continue
        for sentence in _SENTENCE_END.split(paragraph):
            if len(sentence) <= max_chars:
                pieces.append(sentence)
            else:
                pieces.extend(_split_words(sentence, max_chars))
    return pieces


def _split_words(text: str, max_chars: int) -> list[str]:
    parts: list[str] = []
    current = ""
    for word in text.split():
        while len(word) > max_chars:  # a single enormous "word" (e.g. a URL or table row)
            if current:
                parts.append(current)
                current = ""
            parts.append(word[:max_chars])
            word = word[max_chars:]
        candidate = f"{current} {word}" if current else word
        if len(candidate) <= max_chars:
            current = candidate
        else:
            parts.append(current)
            current = word
    if current:
        parts.append(current)
    return parts


def _tail(text: str, max_chars: int) -> str:
    """The last max_chars of text, starting at a word boundary."""
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    tail = text[-max_chars:]
    space = tail.find(" ")
    return tail[space + 1 :] if space != -1 else tail
