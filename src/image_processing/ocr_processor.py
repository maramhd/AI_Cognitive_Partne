"""Image OCR and processing for AI Cognitive Partner V2."""

import logging
import os
from pathlib import Path
from typing import List, Dict, Any, Optional

from PIL import Image
import pytesseract

from src.document_processing.doc_processor import DocumentChunk

logger = logging.getLogger(__name__)


class OCRProcessor:
    def __init__(self):
        self.supported_formats = {".png", ".jpg", ".jpeg", ".webp", ".tiff", ".bmp"}

    def _ocr_with_rapidocr(self, img) -> str:
        """Run OCR with the self-contained RapidOCR engine (fallback)."""
        try:
            import numpy as np
            from rapidocr_onnxruntime import RapidOCR
            arr = np.array(img.convert("RGB"))
            result, _ = RapidOCR()(arr)
            if not result:
                return ""
            return "\n".join(str(item[1]) for item in result)
        except Exception as e:
            logger.warning(f"RapidOCR failed: {e}")
            return ""

    def process_image(self, file_path: str) -> List[DocumentChunk]:
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        ext = file_path.suffix.lower()
        if ext not in self.supported_formats:
            raise ValueError(f"Unsupported image format: {ext}")

        logger.info(f"Processing image: {file_path.name}")
        chunks = []

        try:
            img = Image.open(str(file_path))

            # Get image metadata
            width, height = img.size
            mode = img.mode

            # OCR extraction: prefer Tesseract when installed, otherwise use
            # the bundled RapidOCR engine (no external binary required).
            ocr_engine = "tesseract"
            try:
                text = pytesseract.image_to_string(img)
            except Exception as e:
                logger.warning(f"Tesseract unavailable/failed: {e}")
                text = ""
            if not text.strip():
                text = self._ocr_with_rapidocr(img)
                if text.strip():
                    ocr_engine = "rapidocr"

            # Create content
            content_parts = [f"[Image: {file_path.name}]"]
            content_parts.append(f"Dimensions: {width}x{height}, Mode: {mode}")

            if text.strip():
                content_parts.append(f"OCR Text:\n{text.strip()}")
            else:
                content_parts.append("No text detected via OCR.")

            content = "\n".join(content_parts)

            chunk = DocumentChunk(
                content=content,
                source_file=file_path.name,
                source_type="image",
                page_number=None,
                chunk_index=0,
                metadata={
                    "image_width": width,
                    "image_height": height,
                    "image_mode": mode,
                    "ocr_text": text.strip() if text.strip() else None,
                    "source_type_detail": "image",
                    "analysis_type": "ocr_only",
                    "ocr_engine": ocr_engine,
                    "visual_analysis_available": False,
                    "evidence_origin": "ocr_text",
                },
            )
            chunks.append(chunk)

        except Exception as e:
            logger.error(f"Error processing image {file_path.name}: {e}")
            raise

        logger.info(f"Processed image: {len(chunks)} chunks")
        return chunks

    def is_ocr_available(self) -> bool:
        try:
            pytesseract.get_tesseract_version()
            return True
        except Exception:
            return False