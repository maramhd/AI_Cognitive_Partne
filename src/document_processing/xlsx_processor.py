"""XLSX document processor for AI Cognitive Partner V2."""

import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

import openpyxl

from src.document_processing.doc_processor import DocumentChunk

logger = logging.getLogger(__name__)


class XLSXProcessor:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200,
                 max_rows_per_chunk: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_rows_per_chunk = max_rows_per_chunk

    def process_document(self, file_path: str) -> List[DocumentChunk]:
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        logger.info(f"Processing XLSX: {file_path.name}")
        wb = openpyxl.load_workbook(str(file_path), data_only=True)
        chunks = []
        chunk_index = 0

        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            if ws.max_row == 0 or ws.max_column == 0:
                continue

            # Extract header
            headers = []
            for col in range(1, ws.max_column + 1):
                val = ws.cell(row=1, column=col).value
                headers.append(str(val) if val is not None else f"Col{col}")

            # Process rows in batches
            rows_batch = []
            start_row = 2  # Skip header

            for row_idx in range(start_row, ws.max_row + 1):
                row_values = []
                for col in range(1, ws.max_column + 1):
                    val = ws.cell(row=row_idx, column=col).value
                    row_values.append(str(val) if val is not None else "")

                if all(v == "" for v in row_values):
                    continue

                row_text = " | ".join(
                    f"{headers[i]}: {row_values[i]}" for i in range(len(headers))
                )
                rows_batch.append((row_idx, row_text))

                if len(rows_batch) >= self.max_rows_per_chunk:
                    chunk_text = f"[Sheet: {sheet_name}]\n" + "\n".join(
                        r[1] for r in rows_batch
                    )
                    if chunk_text.strip():
                        chunk = DocumentChunk(
                            content=chunk_text,
                            source_file=file_path.name,
                            source_type="xlsx",
                            page_number=None,
                            chunk_index=chunk_index,
                            metadata={
                                "sheet_name": sheet_name,
                                "row_range": f"{rows_batch[0][0]}-{rows_batch[-1][0]}",
                                "cell_range": f"A{rows_batch[0][0]}:{openpyxl.utils.get_column_letter(ws.max_column)}{rows_batch[-1][0]}",
                                "headers": headers,
                                "source_type_detail": "xlsx",
                            },
                        )
                        chunks.append(chunk)
                        chunk_index += 1
                    rows_batch = []

            # Process remaining rows
            if rows_batch:
                chunk_text = f"[Sheet: {sheet_name}]\n" + "\n".join(
                    r[1] for r in rows_batch
                )
                if chunk_text.strip():
                    chunk = DocumentChunk(
                        content=chunk_text,
                        source_file=file_path.name,
                        source_type="xlsx",
                        page_number=None,
                        chunk_index=chunk_index,
                        metadata={
                            "sheet_name": sheet_name,
                            "row_range": f"{rows_batch[0][0]}-{rows_batch[-1][0]}",
                            "cell_range": f"A{rows_batch[0][0]}:{openpyxl.utils.get_column_letter(ws.max_column)}{rows_batch[-1][0]}",
                            "headers": headers,
                            "source_type_detail": "xlsx",
                        },
                    )
                    chunks.append(chunk)
                    chunk_index += 1

            # Also create a summary chunk for the sheet
            summary = f"[Sheet: {sheet_name}] Columns: {', '.join(headers)}. Total rows: {ws.max_row - 1}."
            chunk = DocumentChunk(
                content=summary,
                source_file=file_path.name,
                source_type="xlsx",
                page_number=None,
                chunk_index=chunk_index,
                metadata={
                    "sheet_name": sheet_name,
                    "row_range": "summary",
                    "cell_range": f"A1:{openpyxl.utils.get_column_letter(ws.max_column)}{ws.max_row}",
                    "headers": headers,
                    "source_type_detail": "xlsx",
                },
            )
            chunks.append(chunk)
            chunk_index += 1

        wb.close()
        logger.info(f"Processed XLSX: {len(chunks)} chunks from {len(wb.sheetnames)} sheets")
        return chunks