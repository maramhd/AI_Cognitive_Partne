"""PDF extraction, chunking, and section-ordering regression tests.

Covers the reported defect where a two-page PDF was displayed as
Page 1 -> Page 2 -> Page 1: ``get_chunks_for_document`` used to sort by
``chunk_index`` alone, but the PDF extractor restarts ``chunk_index`` at 0
for every page, so pages interleaved.

Also covers the chunk-splitting content-loss defect found during the same
inspection: a boundary-truncated window used to jump past unemitted
characters and silently drop them.

All storage is isolated under ``tmp_path``; no production database, FAISS
index, or course material is touched.
"""

from pathlib import Path

import numpy as np
import pymupdf
import pytest

from src.document_processing.doc_processor import DocumentChunk, DocumentProcessor
from src.vector_database.faiss_vector_db import FAISSVectorStore


PAGE_ONE_TEXT = (
    "PAGE_ONE_START " + ("Alpha content for page one. " * 90) + "PAGE_ONE_END"
)
PAGE_TWO_TEXT = "PAGE_TWO_START Short content for page two. PAGE_TWO_END"


def _build_two_page_pdf(path: Path) -> None:
    """Create a 2-page PDF: page 1 long (several chunks), page 2 short.

    ``insert_text`` clips a single long line at the page margin, so the text
    is placed with ``insert_textbox`` (wraps and stores the full string).
    """
    doc = pymupdf.open()
    page1 = doc.new_page(width=595, height=842)
    placed = page1.insert_textbox(
        pymupdf.Rect(50, 50, 545, 800), PAGE_ONE_TEXT, fontsize=10
    )
    assert placed >= 0, "page 1 text must fit the textbox"
    page2 = doc.new_page(width=595, height=842)
    placed = page2.insert_textbox(
        pymupdf.Rect(50, 50, 545, 800), PAGE_TWO_TEXT, fontsize=10
    )
    assert placed >= 0, "page 2 text must fit the textbox"
    doc.save(str(path))
    doc.close()


@pytest.fixture()
def two_page_chunks(tmp_path):
    pdf_path = tmp_path / "two_page.pdf"
    _build_two_page_pdf(pdf_path)
    processor = DocumentProcessor(chunk_size=1000, chunk_overlap=200)
    chunks = processor.process_document(str(pdf_path))
    return pdf_path, chunks


def _store_chunks(tmp_path, pdf_path, chunks, embedding_dim=8, total_pages=2):
    """Insert the extracted chunks into an isolated FAISS/SQLite pair."""
    store = FAISSVectorStore(
        index_path=str(tmp_path / "faiss.index"),
        meta_db_path=str(tmp_path / "meta.db"),
        embedding_dim=embedding_dim,
    )
    store.ensure_course("course-pdf-test", title="PDF Test Course")
    doc_id = store.register_document(
        filename=pdf_path.name,
        file_hash="b" * 64,
        file_size=pdf_path.stat().st_size,
        source_type="pdf",
        total_pages=total_pages,
        course_id="course-pdf-test",
        status="ready",
    )
    embedded = [
        _embedded_chunk(chunk, embedding_dim) for chunk in chunks
    ]
    store.insert_embeddings(
        embedded,
        doc_id=doc_id,
        source_file=pdf_path.name,
        source_type="pdf",
        embedding_model="test-model",
        course_id="course-pdf-test",
    )
    return store, doc_id


def _embedded_chunk(chunk: DocumentChunk, dim: int):
    """Deterministic per-page embedding: page 1 and page 2 get distinct
    directions so a query can target one page unambiguously."""
    from src.embeddings.embedding_generator import EmbeddedChunk

    vector = np.zeros(dim, dtype=np.float32)
    if chunk.page_number == 2:
        vector[-1] = 1.0
    else:
        vector[0] = 1.0
    return EmbeddedChunk(
        chunk=chunk, embedding=vector, embedding_model="test-model"
    )


# ---------------------------------------------------------------------------
# 1. Extraction: every page included, original page numbers preserved
# ---------------------------------------------------------------------------

def test_two_page_pdf_extracts_every_page_with_original_page_numbers(
    two_page_chunks,
):
    _, chunks = two_page_chunks

    # Both pages extracted, nothing skipped.
    assert sorted({chunk.page_number for chunk in chunks}) == [1, 2]

    # Page numbers are the ORIGINAL PDF page numbers (1-based).
    for chunk in chunks:
        assert chunk.page_number in (1, 2)

    # Text is attributed to the page it actually came from.
    page_one_chunks = [c for c in chunks if c.page_number == 1]
    page_two_chunks = [c for c in chunks if c.page_number == 2]
    assert page_one_chunks and page_two_chunks
    assert any("PAGE_ONE_START" in c.content for c in page_one_chunks)
    assert any("PAGE_ONE_END" in c.content for c in page_one_chunks)
    assert any("PAGE_TWO_START" in c.content for c in page_two_chunks)
    assert any("PAGE_TWO_END" in c.content for c in page_two_chunks)

    # Section numbering within each page is sequential from 0.
    assert [c.chunk_index for c in page_one_chunks] == list(
        range(len(page_one_chunks))
    )
    assert [c.chunk_index for c in page_two_chunks] == list(
        range(len(page_two_chunks))
    )


def test_extraction_covers_every_character_of_each_page(two_page_chunks):
    """Chunk windows of a page must cover the full page text (no gaps)."""
    pdf_path, chunks = two_page_chunks
    # Compare against the text PyMuPDF actually returns for each page
    # (textbox wrapping may add line breaks the source string lacks).
    with pymupdf.open(str(pdf_path)) as doc:
        page_texts = {index + 1: doc.load_page(index).get_text()
                      for index in range(len(doc))}
    for page_number, page_text in page_texts.items():
        windows = sorted(
            (
                (c.start_char, c.end_char)
                for c in chunks
                if c.page_number == page_number
            ),
        )
        assert windows, f"page {page_number} produced no chunks"
        assert windows[0][0] == 0, f"page {page_number} does not start at 0"
        assert windows[-1][1] == len(page_text) - 1, (
            f"page {page_number} does not reach its last character "
            f"({windows[-1][1]} vs {len(page_text) - 1})"
        )
        for (_, previous_end), (next_start, _) in zip(windows, windows[1:]):
            assert next_start <= previous_end + 1, (
                f"page {page_number} has a coverage gap between "
                f"{previous_end} and {next_start}"
            )


# ---------------------------------------------------------------------------
# 2. Section ordering: original document order, no duplicates/omissions
# ---------------------------------------------------------------------------

def test_review_sections_are_in_document_order(two_page_chunks, tmp_path):
    """get_chunks_for_document must return page 1 ... page 2 (the defect:
    page 1, page 2, page 1)."""
    pdf_path, chunks = two_page_chunks
    store, doc_id = _store_chunks(tmp_path, pdf_path, chunks)
    try:
        readback = store.get_chunks_for_document(doc_id)
    finally:
        store._db.close()

    # No chunk duplicated or omitted.
    assert len(readback) == len(chunks)
    assert len({chunk["id"] for chunk in readback}) == len(readback)

    displayed_pages = [chunk["page_number"] for chunk in readback]
    expected_pages = [chunk.page_number for chunk in chunks]
    assert displayed_pages == expected_pages

    # The review UI numbers sections sequentially by position (Section 1..N);
    # verify the position -> page mapping never regresses to an earlier page.
    section_pages = [
        (position, chunk["page_number"])
        for position, chunk in enumerate(readback, start=1)
    ]
    assert [page for _, page in section_pages] == displayed_pages
    assert displayed_pages == sorted(displayed_pages), (
        f"pages out of order: {displayed_pages}"
    )

    # Page 2 content comes strictly after every page 1 section.
    last_page_one = max(
        i for i, page in enumerate(displayed_pages) if page == 1
    )
    first_page_two = displayed_pages.index(2)
    assert last_page_one < first_page_two


def test_review_location_labels_follow_document_order(two_page_chunks, tmp_path):
    """The teacher review UI labels each section 'Page N'; labels must not
    jump back to an earlier page."""
    from ui.pages.course_management import _chunk_review_location

    pdf_path, chunks = two_page_chunks
    store, doc_id = _store_chunks(tmp_path, pdf_path, chunks)
    try:
        readback = store.get_chunks_for_document(doc_id)
    finally:
        store._db.close()

    labels = [_chunk_review_location(chunk) for chunk in readback]
    page_labels = [
        int(label.split()[1]) for label in labels if label.startswith("Page ")
    ]
    assert page_labels == sorted(page_labels)
    assert page_labels[0] == 1 and page_labels[-1] == 2
    # Every label is a page reference (never the chunk_index fallback,
    # which would number per-page indices as Section 1, Section 1, ...).
    assert all(label.startswith("Page ") for label in labels)


# ---------------------------------------------------------------------------
# 3. Retrieval keeps accurate page citations
# ---------------------------------------------------------------------------

def test_retrieved_chunks_carry_their_original_page_reference(
    two_page_chunks, tmp_path
):
    pdf_path, chunks = two_page_chunks
    store, doc_id = _store_chunks(tmp_path, pdf_path, chunks)
    try:
        query = np.zeros(8, dtype=np.float32)
        query[-1] = 1.0  # matches the page-2 embedding
        results = store.search(query, course_id="course-pdf-test")
        assert results, "retrieval returned nothing"
        top = results[0]
        assert "PAGE_TWO" in top["content"]
        assert top["citation"]["page_number"] == 2

        query_page_one = np.zeros(8, dtype=np.float32)
        query_page_one[0] = 1.0  # matches the page-1 embedding direction
        results_one = store.search(query_page_one, course_id="course-pdf-test")
        assert results_one
        # All page-1 chunks share the direction; the top hit must be one of
        # them (never a page-2 chunk).
        assert results_one[0]["citation"]["page_number"] == 1
    finally:
        store._db.close()


# ---------------------------------------------------------------------------
# 4. Chunk splitting must not drop text (boundary-window regression)
# ---------------------------------------------------------------------------

def test_boundary_truncated_window_does_not_drop_text():
    """A sentence boundary inside (start+500, start+800) used to make the
    splitter jump past unemitted characters and lose them (400 chars lost
    in the 1900-char reference case)."""
    processor = DocumentProcessor(chunk_size=1000, chunk_overlap=200)
    text = "A" * 599 + "." + "B" * 799 + "." + "C" * 500
    chunks = processor._create_chunks_from_text(
        text, "x.pdf", "pdf", page_number=1
    )
    assert chunks

    covered = set()
    for chunk in chunks:
        covered.update(range(chunk.start_char, chunk.end_char + 1))
    missing = [i for i in range(len(text)) if i not in covered]
    assert missing == [], f"lost {len(missing)} characters: {missing[:10]}"


def test_typical_prose_and_code_text_are_fully_covered():
    processor = DocumentProcessor(chunk_size=1000, chunk_overlap=200)
    samples = [
        "The quick brown fox jumps over the lazy dog. " * 60,
        "def solve():\n    total = 0\n" + "    total += i  # accumulate\n" * 40,
        # Table-style rows: long lines without periods.
        "|".join(f"cell-{i:04d}-value" for i in range(120)),
    ]
    for text in samples:
        chunks = processor._create_chunks_from_text(
            text, "x.pdf", "pdf", page_number=1
        )
        covered = set()
        for chunk in chunks:
            covered.update(range(chunk.start_char, chunk.end_char + 1))
        missing = [i for i in range(len(text)) if i not in covered]
        assert missing == [], (
            f"lost {len(missing)} characters in sample of {len(text)}"
        )


def test_text_file_chunking_still_sequential():
    """Page-less sources keep global sequential chunk indices and order."""
    processor = DocumentProcessor(chunk_size=1000, chunk_overlap=200)
    text = ("Section body with enough words to force several windows. " * 80)
    chunks = processor._create_chunks_from_text(
        text, "notes.txt", "txt", page_number=None
    )
    assert len(chunks) >= 3
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(c.page_number is None for c in chunks)


# ---------------------------------------------------------------------------
# 5. Identical text on different pages must not collide
# ---------------------------------------------------------------------------

def test_identical_text_on_two_pages_gets_distinct_chunk_ids(tmp_path):
    """Boilerplate repeated on every page (headers, footers, instructions)
    used to produce the same chunk_id on both pages (chunk_index restarts
    at 0 and the ID ignored page_number), which made the whole insert batch
    fail with 'duplicate chunk IDs' and dropped the document entirely."""
    pdf_path = tmp_path / "boilerplate.pdf"
    doc = pymupdf.open()
    for _ in range(2):
        page = doc.new_page(width=595, height=842)
        text = "Identical instructions for every page. " * 30
        placed = page.insert_textbox(
            pymupdf.Rect(50, 50, 545, 800), text, fontsize=10
        )
        assert placed >= 0
    doc.save(str(pdf_path))
    doc.close()

    chunks = DocumentProcessor(
        chunk_size=1000, chunk_overlap=200
    ).process_document(str(pdf_path))
    assert len(chunks) >= 2

    ids = [chunk.chunk_id for chunk in chunks]
    assert len(ids) == len(set(ids)), (
        f"chunk IDs collide across pages: {ids}"
    )
    # Both pages are still present and attributed correctly.
    assert sorted({chunk.page_number for chunk in chunks}) == [1, 2]

    # The full insert must succeed (it used to raise ValueError).
    store, doc_id = _store_chunks(tmp_path, pdf_path, chunks)
    try:
        readback = store.get_chunks_for_document(doc_id)
        assert len(readback) == len(chunks)
        assert sorted({c["page_number"] for c in readback}) == [1, 2]
    finally:
        store._db.close()


def test_blank_middle_page_does_not_shift_page_numbers(tmp_path):
    """A page with no extractable text produces no chunks, but the pages
    after it must keep their ORIGINAL page numbers (page 3 stays 3, not 2)
    and the display order must remain 1 -> 3."""
    pdf_path = tmp_path / "blank_middle.pdf"
    doc = pymupdf.open()
    page1 = doc.new_page(width=595, height=842)
    assert page1.insert_textbox(
        pymupdf.Rect(50, 50, 545, 800),
        "FIRST_PAGE marker content for page one.",
        fontsize=10,
    ) >= 0
    doc.new_page(width=595, height=842)  # page 2: intentionally blank
    page3 = doc.new_page(width=595, height=842)
    assert page3.insert_textbox(
        pymupdf.Rect(50, 50, 545, 800),
        "THIRD_PAGE marker content for page three.",
        fontsize=10,
    ) >= 0
    doc.save(str(pdf_path))
    doc.close()

    chunks = DocumentProcessor(
        chunk_size=1000, chunk_overlap=200
    ).process_document(str(pdf_path))

    pages = sorted({chunk.page_number for chunk in chunks})
    assert pages == [1, 3], f"page numbers shifted or missing: {pages}"
    assert any("FIRST_PAGE" in c.content for c in chunks)
    assert any("THIRD_PAGE" in c.content for c in chunks)

    store, doc_id = _store_chunks(
        tmp_path, pdf_path, chunks, total_pages=3
    )
    try:
        readback = store.get_chunks_for_document(doc_id)
        displayed = [c["page_number"] for c in readback]
        assert displayed == sorted(displayed) == [1, 3]
        # The review UI labels: page 3 must be labelled "Page 3".
        from ui.pages.course_management import _chunk_review_location
        labels = [_chunk_review_location(c) for c in readback]
        assert "Page 3" in labels
    finally:
        store._db.close()
