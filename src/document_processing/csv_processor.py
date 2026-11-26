"""CSV document processor for AI Cognitive Partner V2.

Extracts tabular data from CSV files, preserving column names and row
relationships. Each chunk carries sheet-like metadata (treated as a single
"sheet"), the header row, and the row range so students can trace answers
back to the original file.
"""

import csv
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

from src.document_processing.doc_processor import DocumentChunk

logger = logging.getLogger(__name__)


class CSVProcessor:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200,
                 max_rows_per_chunk: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_rows_per_chunk = max_rows_per_chunk

    def process_document(self, file_path: str) -> List[DocumentChunk]:
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        logger.info(f"Processing CSV: {file_path.name}")
        chunks: List[DocumentChunk] = []
        chunk_index = 0

        try:
            with file_path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.reader(f)
                rows = list(reader)
        except UnicodeDecodeError:
            # Fall back to a tolerant encoding for legacy CSV exports.
            with file_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
                reader = csv.reader(f)
                rows = list(reader)

        if not rows:
            logger.warning(f"CSV file is empty: {file_path.name}")
            return chunks

        headers = rows[0]
        data_rows = rows[1:]

        # Header chunk (column names)
        header_text = "[Sheet: Sheet1] Columns: " + ", ".join(headers)
        header_chunk = DocumentChunk(
            content=header_text,
            source_file=file_path.name,
            source_type="csv",
            page_number=None,
            chunk_index=chunk_index,
            metadata={
                "sheet_name": "Sheet1",
                "row_range": "header",
                "cell_range": f"A1:{self._col_letter(len(headers))}1",
                "headers": headers,
                "source_type_detail": "csv",
                "evidence_origin": "table_header",
            },
        )
        chunks.append(header_chunk)
        chunk_index += 1

        # Data rows, batched
        batch: List[str] = []
        batch_start = 2  # row 1 is header (1-indexed)
        for i, row in enumerate(data_rows, start=2):
            if not any(cell.strip() for cell in row):
                continue
            row_text = " | ".join(
                f"{headers[j] if j < len(headers) else f'Col{j+1}'}: {cell}"
                for j, cell in enumerate(row)
            )
            batch.append(f"Row {i}: " + row_text)
            if len(batch) >= self.max_rows_per_chunk:
                chunks.append(self._make_csv_chunk(
                    file_path.name, "Sheet1", batch, batch_start, i,
                    headers, chunk_index))
                chunk_index += 1
                batch = []
                batch_start = i + 1

        if batch:
            chunks.append(self._make_csv_chunk(
                file_path.name, "Sheet1", batch, batch_start, batch_start + len(batch) - 1,
                headers, chunk_index))

        # Summary chunk
        summary_text = (
            f"[Sheet: Sheet1] Columns: {', '.join(headers)}. "
            f"Total data rows: {len(data_rows)}."
        )
        chunks.append(DocumentChunk(
            content=summary_text,
            source_file=file_path.name,
            source_type="csv",
            page_number=None,
            chunk_index=chunk_index,
            metadata={
                "sheet_name": "Sheet1",
                "row_range": "summary",
                "cell_range": f"A1:{self._col_letter(len(headers))}{len(rows)}",
                "headers": headers,
                "source_type_detail": "csv",
                "evidence_origin": "table_summary",
            },
        ))

        logger.info(f"Processed CSV: {len(chunks)} chunks from {len(data_rows)} data rows")
        return chunks

    @staticmethod
    def _make_csv_chunk(source_file, sheet_name, batch, start_row, end_row,
                        headers, chunk_index):
        chunk_text = f"[Sheet: {sheet_name}]\n" + "\n".join(batch)
        return DocumentChunk(
            content=chunk_text,
            source_file=source_file,
            source_type="csv",
            page_number=None,
            chunk_index=chunk_index,
            metadata={
                "sheet_name": sheet_name,
                "row_range": f"{start_row}-{end_row}",
                "cell_range": f"A{start_row}:{CSVProcessor._col_letter(len(headers))}{end_row}",
                "headers": headers,
                "source_type_detail": "csv",
                "evidence_origin": "table_rows",
            },
        )

    @staticmethod
    def _col_letter(n: int) -> str:
        """Convert a 1-based column index to an Excel-style letter (A, B, ... Z, AA...)."""
        letters = []
        while n > 0:
            n, rem = divmod(n - 1, 26)
            letters.append(chr(65 + rem))
        return "".join(reversed(letters))
