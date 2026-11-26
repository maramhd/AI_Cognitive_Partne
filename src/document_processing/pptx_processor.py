"""PPTX document processor for AI Cognitive Partner V2."""

import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

from pptx import Presentation
from pptx.util import Inches

from src.document_processing.doc_processor import DocumentChunk

logger = logging.getLogger(__name__)


class PPTXProcessor:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def process_document(self, file_path: str) -> List[DocumentChunk]:
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        logger.info(f"Processing PPTX: {file_path.name}")
        prs = Presentation(str(file_path))
        chunks = []
        chunk_index = 0

        for slide_num, slide in enumerate(prs.slides, 1):
            slide_text = []

            # Extract title
            title = ""
            if slide.shapes.title:
                title = slide.shapes.title.text.strip()
                if title:
                    slide_text.append(f"[Slide {slide_num} Title: {title}]")

            # Extract text from all shapes
            for shape in slide.shapes:
                if shape.has_text_frame:
                    for paragraph in shape.text_frame.paragraphs:
                        text = paragraph.text.strip()
                        if text and text != title:
                            slide_text.append(text)

                # Extract tables
                if shape.has_table:
                    table = shape.table
                    rows = []
                    for row in table.rows:
                        cells = [cell.text.strip() for cell in row.cells]
                        rows.append(" | ".join(cells))
                    if rows:
                        slide_text.append("[Table]\n" + "\n".join(rows))

            # Extract notes
            if slide.has_notes_slide:
                notes_frame = slide.notes_slide.notes_text_frame
                notes_text = notes_frame.text.strip()
                if notes_text:
                    slide_text.append(f"[Speaker Notes: {notes_text}]")

            # Create chunk for this slide
            full_text = "\n".join(slide_text)
            if full_text.strip():
                # If slide text is too long, split it
                if len(full_text) > self.chunk_size:
                    sub_chunks = self._split_text(full_text, self.chunk_size, self.chunk_overlap)
                    for i, sub in enumerate(sub_chunks):
                        chunk = DocumentChunk(
                            content=sub,
                            source_file=file_path.name,
                            source_type="pptx",
                            page_number=slide_num,
                            chunk_index=chunk_index,
                            metadata={
                                "slide_number": slide_num,
                                "slide_title": title,
                                "source_type_detail": "pptx",
                                "evidence_origin": "slide_text",
                            },
                        )
                        chunks.append(chunk)
                        chunk_index += 1
                else:
                    chunk = DocumentChunk(
                        content=full_text,
                        source_file=file_path.name,
                        source_type="pptx",
                        page_number=slide_num,
                        chunk_index=chunk_index,
                        metadata={
                            "slide_number": slide_num,
                            "slide_title": title,
                            "source_type_detail": "pptx",
                        },
                    )
                    chunks.append(chunk)
                    chunk_index += 1

        logger.info(f"Processed PPTX: {len(chunks)} chunks from {len(prs.slides)} slides")
        return chunks

    def _split_text(self, text: str, chunk_size: int, overlap: int) -> List[str]:
        parts = []
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            parts.append(text[start:end].strip())
            start = max(start + chunk_size - overlap, end)
            if start >= len(text):
                break
        return [p for p in parts if p]