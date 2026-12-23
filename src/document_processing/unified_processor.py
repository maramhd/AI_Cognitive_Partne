"""Unified document processor for AI Cognitive Partner V2.

Routes files to the appropriate processor based on extension.
"""

import logging
from pathlib import Path
from typing import List

from src.document_processing.doc_processor import DocumentProcessor as BaseProcessor, DocumentChunk
from src.document_processing.notebook_processor import NotebookDocumentProcessor

logger = logging.getLogger(__name__)


class UnifiedDocumentProcessor:
    """Routes documents to the appropriate processor."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.base_processor = BaseProcessor(chunk_size, chunk_overlap)

    def process_document(self, file_path: str) -> List[DocumentChunk]:
        file_path = Path(file_path)
        ext = file_path.suffix.lower()

        if ext in {".pdf", ".txt", ".md"}:
            return self.base_processor.process_document(str(file_path))
        elif ext == ".ipynb":
            from src.document_processing.notebook_processor import NotebookDocumentProcessor
            return NotebookDocumentProcessor(self.chunk_size).process_document(str(file_path))
        elif ext == ".docx":
            from src.document_processing.docx_processor import DOCXProcessor
            return DOCXProcessor(self.chunk_size, self.chunk_overlap).process_document(str(file_path))
        elif ext == ".pptx":
            from src.document_processing.pptx_processor import PPTXProcessor
            return PPTXProcessor(self.chunk_size, self.chunk_overlap).process_document(str(file_path))
        elif ext == ".xlsx":
            from src.document_processing.xlsx_processor import XLSXProcessor
            return XLSXProcessor(self.chunk_size, self.chunk_overlap).process_document(str(file_path))
        elif ext == ".csv":
            from src.document_processing.csv_processor import CSVProcessor
            return CSVProcessor(self.chunk_size, self.chunk_overlap).process_document(str(file_path))
        elif ext in {".png", ".jpg", ".jpeg", ".webp", ".tiff", ".bmp"}:
            from src.image_processing.ocr_processor import OCRProcessor
            return OCRProcessor().process_image(str(file_path))
        elif ext in {".mp4", ".m4v", ".mov", ".avi", ".mkv", ".mpeg", ".mpg"}:
            from src.video_processing.video_processor import VideoProcessor
            return VideoProcessor().process_video(str(file_path))
        elif ext in {
            ".mp3", ".wav", ".m4a", ".ogg", ".aac", ".webm",
            ".flac", ".opus", ".wma",
        }:
            from src.audio_processing.audio_processor import AudioProcessor
            return AudioProcessor().process_audio(str(file_path))
        else:
            raise ValueError(f"Unsupported file format: {ext}")

    def get_supported_formats(self) -> set:
        return {".pdf", ".txt", ".md", ".docx", ".pptx", ".xlsx", ".csv",
                ".ipynb",
                ".png", ".jpg", ".jpeg", ".webp", ".tiff", ".bmp",
                ".mp4", ".m4v", ".mov", ".avi", ".mkv", ".mpeg", ".mpg",
                ".mp3", ".wav", ".m4a", ".ogg", ".aac", ".webm",
                ".flac", ".opus", ".wma"}