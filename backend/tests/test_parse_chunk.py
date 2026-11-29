import io

import pytest
from reportlab.pdfgen import canvas

from app.ingest.chunk import chunk_pages
from app.ingest.parse import (
    EmptyDocument,
    Page,
    UnsupportedFile,
    clean_text,
    parse_file,
    source_type_for,
)


def make_pdf(pages: list[str | None]) -> bytes:
    buf = io.BytesIO()
    pdf = canvas.Canvas(buf)
    for text in pages:
        if text:
            y = 800
            for line in text.split("\n"):
                pdf.drawString(50, y, line)
                y -= 15
        pdf.showPage()
    pdf.save()
    return buf.getvalue()


def test_pdf_pages_keep_their_numbers():
    data = make_pdf(["Refund policy\nRefunds within 30 days.", None, "Shipping takes 5 days."])
    pages = parse_file("policy.pdf", data)
    assert [p.number for p in pages] == [1, 3]  # blank page 2 skipped
    assert "Refunds within 30 days." in pages[0].text
    assert "Shipping" in pages[1].text


def test_blank_pdf_is_reported_as_empty():
    with pytest.raises(EmptyDocument):
        parse_file("scan.pdf", make_pdf([None]))


def test_broken_pdf_is_rejected():
    with pytest.raises(UnsupportedFile):
        parse_file("bad.pdf", b"not a pdf")


def test_text_file():
    pages = parse_file("faq.md", "Q: Hours?\r\nA: 9 to 5.\n\n\n\nQ: Phone?".encode())
    assert pages == [Page(number=None, text="Q: Hours?\nA: 9 to 5.\n\nQ: Phone?")]


def test_unsupported_extension():
    with pytest.raises(UnsupportedFile):
        source_type_for("sheet.xlsx")


def test_clean_text_joins_hyphenated_words():
    assert clean_text("custo-\nmer   service") == "customer service"


def test_short_text_is_one_chunk():
    chunks = chunk_pages([Page(1, "Short paragraph.")], max_chars=100, overlap_chars=20)
    assert len(chunks) == 1 and chunks[0].page == 1 and chunks[0].index == 0


def test_chunks_respect_max_size_and_overlap():
    sentences = " ".join(f"Sentence number {i} is about refunds." for i in range(60))
    chunks = chunk_pages([Page(2, sentences)], max_chars=300, overlap_chars=60)
    assert len(chunks) > 3
    assert all(len(c.text) <= 300 for c in chunks)
    assert all(c.page == 2 for c in chunks)
    # consecutive chunks share some text (overlap keeps context across the boundary)
    for prev, nxt in zip(chunks, chunks[1:]):
        assert prev.text[-20:].split()[-1] in nxt.text


def test_chunks_never_cross_pages_and_indexes_are_sequential():
    pages = [Page(1, "A " * 400), Page(2, "B " * 400)]
    chunks = chunk_pages(pages, max_chars=200, overlap_chars=40)
    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert all(("A" in c.text) != ("B" in c.text) for c in chunks)


def test_very_long_word_is_split():
    chunks = chunk_pages([Page(None, "x" * 950)], max_chars=300, overlap_chars=50)
    assert all(len(c.text) <= 300 for c in chunks)
    assert "".join(c.text for c in chunks).count("x") >= 950


def test_overlap_must_be_smaller_than_max():
    with pytest.raises(ValueError):
        chunk_pages([Page(1, "text")], max_chars=100, overlap_chars=100)
