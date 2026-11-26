"""DOCX document processor for AI Cognitive Partner V2."""

import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph
from docx.oxml.ns import qn

from src.document_processing.doc_processor import DocumentChunk

logger = logging.getLogger(__name__)


class DOCXProcessor:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def process_document(self, file_path: str) -> List[DocumentChunk]:
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        logger.info(f"Processing DOCX: {file_path.name}")
        doc = Document(str(file_path))
        chunks = []

        # Process paragraphs with heading tracking
        current_heading = None
        current_text = ""
        chunk_index = 0
        current_para_start = None
        current_para_end = None
        para_counter = 0

        for block in self._iter_block_items(doc):
            if isinstance(block, Paragraph):
                text = block.text.strip()
                if not text:
                    continue

                style = block.style.name if block.style else ""
                if style.startswith("Heading"):
                    # Save previous accumulated text
                    if current_text.strip():
                        para_range = None
                        if current_para_start is not None:
                            para_range = f"{current_para_start}-{current_para_end}"
                        chunks.extend(self._create_chunks(
                            current_text, file_path.name, "docx",
                            heading=current_heading, chunk_index_start=chunk_index,
                            paragraph_range=para_range,
                        ))
                        chunk_index += 1
                    current_heading = text
                    current_text = f"[Heading: {text}]\n"
                    current_para_start = None
                    current_para_end = None
                else:
                    if current_para_start is None:
                        current_para_start = para_counter
                    current_para_end = para_counter
                    current_text += text + "\n"

                para_counter += 1

            elif isinstance(block, Table):
                table_text = self._extract_table(block)
                if table_text:
                    current_text += table_text + "\n"

        # Process remaining text
        if current_text.strip():
            para_range = None
            if current_para_start is not None:
                para_range = f"{current_para_start}-{current_para_end}"
            new_chunks = self._create_chunks(
                current_text, file_path.name, "docx",
                heading=current_heading, chunk_index_start=chunk_index,
                paragraph_range=para_range,
            )
            chunks.extend(new_chunks)

        # If no chunks were created (empty doc), return empty
        if not chunks and current_text.strip():
            chunks = self._create_chunks(current_text, file_path.name, "docx", heading=current_heading)

        logger.info(f"Processed DOCX: {len(chunks)} chunks")
        return chunks

    def _iter_block_items(self, doc):
        """Iterate over paragraphs and tables in document order."""
        from docx.oxml.table import CT_Tbl
        from docx.oxml.text.paragraph import CT_P

        body = doc.element.body
        for child in body.iterchildren():
            if child.tag == qn('w:p'):
                yield Paragraph(child, doc)
            elif child.tag == qn('w:tbl'):
                yield Table(child, doc)

    def _extract_table(self, table: Table) -> str:
        """Extract table content as text."""
        rows = []
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            rows.append(" | ".join(cells))
        return "\n".join(rows)

    def _create_chunks(self, text: str, source_file: str, source_type: str,
                       heading: Optional[str] = None, chunk_index_start: int = 0,
                       paragraph_range: Optional[str] = None) -> List[DocumentChunk]:
        if not text.strip():
            return []

        chunks = []
        start = 0
        idx = chunk_index_start
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            if end < len(text):
                # Try to break at sentence boundary
                for sep in ['\n', '. ', '! ', '? ']:
                    pos = text.rfind(sep, start, end)
                    if pos > start + self.chunk_size * 0.5:
                        end = pos + len(sep)
                        break

            chunk_text = text[start:end].strip()
            if chunk_text:
                metadata = {}
                if heading:
                    metadata["heading"] = heading
                if paragraph_range:
                    metadata["paragraph_range"] = paragraph_range
                metadata["source_type_detail"] = "docx"

                chunk = DocumentChunk(
                    content=chunk_text,
                    source_file=source_file,
                    source_type=source_type,
                    page_number=None,
                    chunk_index=idx,
                    start_char=start,
                    end_char=end - 1,
                    metadata=metadata,
                )
                chunks.append(chunk)
                idx += 1

            start = max(start + self.chunk_size - self.chunk_overlap, end)
            if start >= len(text):
                break

        return chunks