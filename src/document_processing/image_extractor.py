"""Image extraction from educational documents.

Extracts embedded images from PDF, DOCX, and PPTX files and produces
image metadata records plus OCR-based text chunks so images are indexed
and retrievable.

All extracted images are written to the local filesystem under the
course's material directory; only metadata and file references are stored
in SQLite (see FAISSVectorStore.register_image).

OCR is performed locally with Tesseract or RapidOCR. Visual descriptions
are added when a compatible local vision-language model is available.
"""

import hashlib
import io
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

from PIL import Image

try:
    import pytesseract
except Exception:  # pragma: no cover - OCR optional at import time
    pytesseract = None

from src.document_processing.doc_processor import DocumentChunk

logger = logging.getLogger(__name__)

SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}

# Vision availability is checked once per process — avoids an HTTP round-trip
# to Ollama for every image in a document.
_VISION_CHECKED = False
_VISION_AVAILABLE = False
# Short timeout for vision calls during document processing (seconds).
# The default OLLAMA_REQUEST_TIMEOUT of 120 s per image would stall
# ingestion for many minutes on image-heavy documents.
_VISION_TIMEOUT_SECONDS = 15


@dataclass
class ExtractedImage:
    """Describes a single image extracted from a document."""

    image_id: str
    source_file: str          # original document filename
    page_number: Optional[int] = None   # PDF page (1-based)
    slide_number: Optional[int] = None  # PPTX slide (1-based)
    image_index: Optional[int] = None   # sequence index on the page/slide
    pil_image: Optional[Image.Image] = None
    stored_path: Optional[str] = None   # relative path where the image was saved
    width: Optional[int] = None
    height: Optional[int] = None
    mode: Optional[str] = None
    ocr_text: Optional[str] = None
    visual_description: Optional[str] = None  # Vision AI description (when available)
    caption: Optional[str] = None
    surrounding_text: Optional[str] = None
    content_chunk: Optional[DocumentChunk] = None  # OCR-based text chunk for indexing


def _stable_image_id(source_file: str, page: Optional[int],
                     slide: Optional[int], index: int,
                     content_hash: str) -> str:
    base = f"{source_file}|{page}|{slide}|{index}|{content_hash}"
    return hashlib.sha256(base.encode("utf-8")).hexdigest()[:32]


def _ocr_text(image: Image.Image) -> str:
    if pytesseract is not None:
        try:
            text = pytesseract.image_to_string(image).strip()
            if text:
                return text
        except Exception as e:
            logger.info("Tesseract OCR unavailable for embedded image: %s", e)
    try:
        import numpy as np
        from rapidocr_onnxruntime import RapidOCR

        result, _ = RapidOCR()(np.array(image.convert("RGB")))
        if result:
            return "\n".join(str(item[1]) for item in result).strip()
    except Exception as e:
        logger.warning("RapidOCR failed for embedded image: %s", e)
    return ""


def _generate_vision_description(image: Image.Image, image_path: Optional[Path] = None) -> str:
    """Generate a visual description of an image using a vision model.

    Uses the LocalLLM vision API (moondream, llava, etc.) to describe
    the image content. Falls back to empty string if no vision model is
    available or the description fails.

    Args:
        image: PIL Image to describe.
        image_path: Optional path to save the image temporarily for the
            vision model. If not provided, a temp file is created.

    Returns:
        Visual description string, or empty string on failure.
    """
    import tempfile
    import os

    # Check vision availability once and cache it — avoids an HTTP round-trip
    # to Ollama for every single image in a document.
    global _VISION_CHECKED, _VISION_AVAILABLE
    if not _VISION_CHECKED:
        try:
            from src.llm.local_llm import LocalLLM
            _llm_probe = LocalLLM()
            _VISION_AVAILABLE = _llm_probe.is_vision_available()
        except Exception:
            _VISION_AVAILABLE = False
        _VISION_CHECKED = True

    if not _VISION_AVAILABLE:
        return ""

    try:
        from src.llm.local_llm import LocalLLM
        llm = LocalLLM()
        # Use a short timeout for vision during document processing — the
        # default 120 s per image would stall ingestion for minutes.
        original_timeout = llm.ollama.timeout
        llm.ollama.timeout = _VISION_TIMEOUT_SECONDS
        try:
            if image_path is None:
                try:
                    fd, temp_path = tempfile.mkstemp(suffix=".png")
                    os.close(fd)
                    image.save(temp_path, format="PNG")
                    image_path = Path(temp_path)
                except Exception as e:
                    logger.warning(f"Could not save temp image for vision: {e}")
                    return ""
            try:
                response = llm.generate_with_image(
                    prompt="Describe this image in detail. What does it show? What text, charts, diagrams, or visual elements are present?",
                    image_path=str(image_path),
                    max_tokens=256,
                    temperature=0.1,
                )
                if response.success:
                    return response.content.strip()
                return ""
            except Exception as e:
                logger.warning(f"Vision description failed: {e}")
                return ""
            finally:
                if temp_path and os.path.exists(temp_path):
                    try:
                        os.unlink(temp_path)
                    except Exception:
                        pass
        finally:
            llm.ollama.timeout = original_timeout
    except Exception:
        return ""


def _save_image(image: Image.Image, destination: Path) -> str:
    """Save a PIL image to destination, returning the relative POSIX path."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    fmt = destination.suffix.lower().lstrip(".")
    if fmt not in {"png", "jpg", "jpeg", "webp", "bmp", "tiff"}:
        fmt = "png"
    save_path = destination.with_suffix(f".{fmt}")
    try:
        image.save(save_path, format=fmt.upper() if fmt != "jpg" else "JPEG")
    except Exception:
        # Fallback: save as PNG
        save_path = destination.with_suffix(".png")
        image.save(save_path, format="PNG")
    return save_path.as_posix()


def extract_images_from_pdf(file_path: Path, source_file: str) -> List[ExtractedImage]:
    """Extract embedded images from a PDF, one record per image per page."""
    import pymupdf

    images: List[ExtractedImage] = []
    try:
        doc = pymupdf.open(str(file_path))
    except Exception as e:
        logger.error(f"Could not open PDF {file_path} for image extraction: {e}")
        return images

    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        page_index = page_num + 1
        try:
            img_infos = page.get_images(full=True)
        except Exception:
            img_infos = []
        for img_idx, img_info in enumerate(img_infos):
            xref = img_info[0]
            try:
                pix = pymupdf.Pixmap(doc, xref)
                if pix.n - pix.alpha > 3:
                    pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
                pil_img = Image.open(io.BytesIO(pix.tobytes("png")))
            except Exception as e:
                logger.warning(f"Could not extract image xref={xref} page={page_index}: {e}")
                continue

            ocr = _ocr_text(pil_img)
            # Generate visual description if a vision model is available.
            visual_desc = _generate_vision_description(pil_img)
            has_visual = bool(visual_desc)
            has_text = bool(ocr) or has_visual
            content = f"[Image: page {page_index}]\n"
            if ocr:
                content += f"OCR Text:\n{ocr}\n"
            if visual_desc:
                content += f"Visual Description:\n{visual_desc}\n"
            content += "Image content is available as an extracted image file."

            chunk = None
            if has_text:
                chunk = DocumentChunk(
                    content=content,
                    source_file=source_file,
                    source_type="image",
                    page_number=page_index,
                    chunk_index=img_idx,
                    metadata={
                        "image_on_page": page_index,
                        "source_type_detail": "image",
                        "analysis_type": "vision" if has_visual else "ocr_only",
                        "visual_analysis_available": has_visual,
                        "evidence_origin": "vision" if has_visual else "ocr_text",
                        "ocr_text": ocr,
                        "visual_description": visual_desc or None,
                    },
                )

            images.append(ExtractedImage(
                image_id=_stable_image_id(source_file, page_index, None, img_idx, (ocr or "") + (visual_desc or "") or pix.tobytes()[:16].hex()),
                source_file=source_file,
                page_number=page_index,
                image_index=img_idx,
                pil_image=pil_img,
                width=pil_img.width,
                height=pil_img.height,
                mode=pil_img.mode,
                ocr_text=ocr or None,
                visual_description=visual_desc or None,
                surrounding_text=None,
                content_chunk=chunk,
            ))
    doc.close()
    logger.info(f"Extracted {len(images)} images from PDF {source_file}")
    return images


def extract_images_from_docx(file_path: Path, source_file: str) -> List[ExtractedImage]:
    """Extract embedded images from a DOCX file."""
    from docx import Document
    from docx.opc.packuri import PackURI
    from docx.opc.part import Part

    images: List[ExtractedImage] = []
    try:
        doc = Document(str(file_path))
    except Exception as e:
        logger.error(f"Could not open DOCX {file_path} for image extraction: {e}")
        return images

    img_idx = 0
    for rel in doc.part.rels.values():
        if "image" not in (rel.reltype or ""):
            continue
        try:
            part = rel.target_part
            image_bytes = part.blob
            pil_img = Image.open(io.BytesIO(image_bytes))
        except Exception as e:
            logger.warning(f"Could not extract embedded DOCX image: {e}")
            continue

        ocr = _ocr_text(pil_img)
        visual_desc = _generate_vision_description(pil_img)
        has_visual = bool(visual_desc)
        has_text = bool(ocr) or has_visual
        content = f"[Image: embedded in DOCX]\n"
        if ocr:
            content += f"OCR Text:\n{ocr}\n"
        if visual_desc:
            content += f"Visual Description:\n{visual_desc}\n"
        content += "Image content is available as an extracted image file."

        chunk = None
        if has_text:
            chunk = DocumentChunk(
                content=content,
                source_file=source_file,
                source_type="image",
                page_number=None,
                chunk_index=img_idx,
                metadata={
                    "source_type_detail": "image",
                    "analysis_type": "vision" if has_visual else "ocr_only",
                    "visual_analysis_available": has_visual,
                    "evidence_origin": "vision" if has_visual else "ocr_text",
                    "ocr_text": ocr,
                    "visual_description": visual_desc or None,
                },
            )

        images.append(ExtractedImage(
            image_id=_stable_image_id(source_file, None, None, img_idx, (ocr or "") + (visual_desc or "") or image_bytes[:16].hex()),
            source_file=source_file,
            image_index=img_idx,
            pil_image=pil_img,
            width=pil_img.width,
            height=pil_img.height,
            mode=pil_img.mode,
            ocr_text=ocr or None,
            visual_description=visual_desc or None,
            content_chunk=chunk,
        ))
        img_idx += 1

    logger.info(f"Extracted {len(images)} images from DOCX {source_file}")
    return images


def extract_images_from_pptx(file_path: Path, source_file: str) -> List[ExtractedImage]:
    """Extract embedded images from a PPTX file, one record per image per slide."""
    from pptx import Presentation

    images: List[ExtractedImage] = []
    try:
        prs = Presentation(str(file_path))
    except Exception as e:
        logger.error(f"Could not open PPTX {file_path} for image extraction: {e}")
        return images

    for slide_num, slide in enumerate(prs.slides, 1):
        img_idx = 0
        for shape in slide.shapes:
            if shape.shape_type is None:
                continue
            try:
                is_image = (
                    shape.shape_type.name == "PICTURE"
                    if hasattr(shape.shape_type, "name")
                    else False
                )
            except Exception:
                is_image = False
            if not is_image:
                continue
            try:
                image_bytes = shape.image.blob
                pil_img = Image.open(io.BytesIO(image_bytes))
            except Exception as e:
                logger.warning(f"Could not extract PPTX image slide={slide_num}: {e}")
                continue

            ocr = _ocr_text(pil_img)
            visual_desc = _generate_vision_description(pil_img)
            has_visual = bool(visual_desc)
            has_text = bool(ocr) or has_visual
            content = f"[Image: slide {slide_num}]\n"
            if ocr:
                content += f"OCR Text:\n{ocr}\n"
            if visual_desc:
                content += f"Visual Description:\n{visual_desc}\n"
            content += "Image content is available as an extracted image file."

            chunk = None
            if has_text:
                chunk = DocumentChunk(
                    content=content,
                    source_file=source_file,
                    source_type="image",
                    page_number=slide_num,
                    chunk_index=img_idx,
                    metadata={
                        "slide_number": slide_num,
                        "source_type_detail": "image",
                        "analysis_type": "vision" if has_visual else "ocr_only",
                        "visual_analysis_available": has_visual,
                        "evidence_origin": "vision" if has_visual else "ocr_text",
                        "ocr_text": ocr,
                        "visual_description": visual_desc or None,
                    },
                )

            images.append(ExtractedImage(
                image_id=_stable_image_id(source_file, None, slide_num, img_idx, (ocr or "") + (visual_desc or "") or image_bytes[:16].hex()),
                source_file=source_file,
                slide_number=slide_num,
                image_index=img_idx,
                pil_image=pil_img,
                width=pil_img.width,
                height=pil_img.height,
                mode=pil_img.mode,
                ocr_text=ocr or None,
                visual_description=visual_desc or None,
                surrounding_text=None,
                content_chunk=chunk,
            ))
            img_idx += 1

    logger.info(f"Extracted {len(images)} images from PPTX {source_file}")
    return images


def extract_images(file_path: str, source_file: str) -> List[ExtractedImage]:
    """Dispatch image extraction by file extension."""
    path = Path(file_path)
    ext = path.suffix.lower()
    if ext == ".pdf":
        return extract_images_from_pdf(path, source_file)
    if ext == ".docx":
        return extract_images_from_docx(path, source_file)
    if ext == ".pptx":
        return extract_images_from_pptx(path, source_file)
    return []
