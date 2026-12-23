"""Image OCR and processing for AI Cognitive Partner V2."""

import logging
import math
import os
import re
import csv
import io
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Dict, Any, Optional

from PIL import Image, ImageEnhance, ImageOps

_BUNDLED_TESSERACT = (
    Path(__file__).resolve().parents[2] / "bin" / "tesseract"
)
_TESSERACT_COMMAND = next(
    (
        str(candidate)
        for candidate in (
            _BUNDLED_TESSERACT / "tesseract.exe",
            _BUNDLED_TESSERACT / "tesseract",
        )
        if candidate.exists()
    ),
    shutil.which("tesseract"),
)

try:
    import pytesseract
    # Prefer the bundled Tesseract binary in bin/tesseract/ so OCR works
    # without requiring Tesseract to be installed system-wide.
    if _TESSERACT_COMMAND:
        pytesseract.pytesseract.tesseract_cmd = _TESSERACT_COMMAND
except ImportError:  # Optional until image OCR is requested.
    pytesseract = None

from src.document_processing.doc_processor import DocumentChunk
from src.image_processing.diagram_analysis import (
    build_vision_prompt,
    combine_image_analysis,
    format_academic_image_report,
    format_structured_description,
    parse_vision_response,
)
from src.image_processing.image_analysis import (
    analyze_diagram_geometry,
    analyze_image_layout,
    classify_image,
    detect_diagram_panels,
    ocr_strategy_for_category,
    segment_ocr_regions,
)

logger = logging.getLogger(__name__)

_OCR_LANGUAGE = "eng"
_LOW_CONFIDENCE = 60.0
_MIN_DISPLAY_CONFIDENCE = 65.0
_MIN_CROP_CONFIDENCE = 65.0
_MAX_LOW_CONFIDENCE_CROPS = 6
_VISION_MAX_TOKENS = 512


def _rgb_image(image: Image.Image) -> Image.Image:
    if image.mode == "RGBA":
        background = Image.new("RGB", image.size, "white")
        background.paste(image, mask=image.getchannel("A"))
        return background
    return image.convert("RGB")


def _preprocess_ocr_image(
    image: Image.Image, upscale: float = 1.0, threshold: bool = False
) -> Image.Image:
    processed = ImageOps.autocontrast(ImageOps.grayscale(image))
    processed = ImageEnhance.Contrast(processed).enhance(1.35)
    if threshold:
        processed = processed.point(lambda value: 255 if value >= 175 else 0)
    if upscale > 1:
        resampling = getattr(Image, "Resampling", Image).LANCZOS
        processed = processed.resize(
            (max(1, round(processed.width * upscale)),
             max(1, round(processed.height * upscale))),
            resampling,
        )
    return processed


def _parse_ocr_data(
    data: Dict[str, Any],
    psm: int,
    origin: tuple[int, int] = (0, 0),
    scale: float = 1.0,
) -> List[Dict[str, Any]]:
    words = []
    texts = data.get("text", [])
    for index, raw_text in enumerate(texts):
        text = str(raw_text).strip()
        if not text:
            continue
        try:
            confidence = float(data.get("conf", [])[index])
            if confidence < 0:
                continue
            left = int(data.get("left", [])[index])
            top = int(data.get("top", [])[index])
            width = int(data.get("width", [])[index])
            height = int(data.get("height", [])[index])
        except (IndexError, TypeError, ValueError):
            continue
        words.append({
            "text": text,
            "confidence": round(confidence, 1),
            "x": round(origin[0] + left / scale),
            "y": round(origin[1] + top / scale),
            "width": max(1, round(width / scale)),
            "height": max(1, round(height / scale)),
            "psm": psm,
            "line_key": (
                data.get("block_num", [0] * len(texts))[index],
                data.get("par_num", [0] * len(texts))[index],
                data.get("line_num", [0] * len(texts))[index],
            ),
        })
    return words


def _tesseract_cli_data(
    image: Image.Image, psm: int, origin: tuple[int, int], scale: float
) -> List[Dict[str, Any]]:
    if not _TESSERACT_COMMAND:
        raise RuntimeError("Tesseract is not installed or bundled")
    with tempfile.TemporaryDirectory(prefix="acp_tesseract_") as temp_dir:
        image_path = Path(temp_dir) / "ocr-input.png"
        image.save(image_path, format="PNG")
        command = [
            _TESSERACT_COMMAND,
            str(image_path),
            "stdout",
            "-l",
            _OCR_LANGUAGE,
            "--psm",
            str(psm),
            "tsv",
        ]
        process = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )
        if process.returncode:
            raise RuntimeError(
                f"Tesseract CLI failed (exit {process.returncode}): "
                f"{process.stderr.strip()[-500:]}"
            )
        rows = csv.DictReader(io.StringIO(process.stdout), delimiter="\t")
        data: Dict[str, List[Any]] = {
            key: [] for key in (
                "text", "conf", "left", "top", "width", "height",
                "block_num", "par_num", "line_num",
            )
        }
        for row in rows:
            if row.get("level") != "5":
                continue
            for key in data:
                data[key].append(row.get(key, ""))
    return _parse_ocr_data(data, psm, origin, scale)


def _words_to_text(words: List[Dict[str, Any]]) -> str:
    if not words:
        return ""
    lines: List[Dict[str, Any]] = []
    for word in sorted(words, key=lambda item: (item["y"], item["x"])):
        top, bottom = word["y"], word["y"] + word["height"]
        match = None
        for line in lines:
            overlap = max(0, min(bottom, line["bottom"]) - max(top, line["top"]))
            smaller_height = max(1, min(bottom - top, line["bottom"] - line["top"]))
            center_delta = abs((top + bottom) / 2 - line["center"])
            if overlap / smaller_height >= 0.35 or center_delta <= max(
                4, 0.45 * max(word["height"], line["height"])
            ):
                match = line
                break
        if match is None:
            lines.append({
                "top": top,
                "bottom": bottom,
                "center": (top + bottom) / 2,
                "height": word["height"],
                "words": [word],
            })
        else:
            match["top"] = min(match["top"], top)
            match["bottom"] = max(match["bottom"], bottom)
            match["center"] = sum(
                (item["y"] + item["height"] / 2) for item in match["words"] + [word]
            ) / (len(match["words"]) + 1)
            match["height"] = max(match["height"], word["height"])
            match["words"].append(word)

    lines.sort(key=lambda line: (line["top"], min(w["x"] for w in line["words"])))
    output = []
    previous_bottom = None
    previous_height = 0
    for line in lines:
        if previous_bottom is not None:
            gap = line["top"] - previous_bottom
            output.append("\n\n" if gap > max(12, 1.6 * max(previous_height, line["height"])) else "\n")
        output.append(" ".join(
            word["text"] for word in sorted(line["words"], key=lambda item: item["x"])
        ))
        previous_bottom = line["bottom"]
        previous_height = line["height"]
    return "".join(output).strip()


def _word_iou(left: Dict[str, Any], right: Dict[str, Any]) -> float:
    x1, y1 = max(left["x"], right["x"]), max(left["y"], right["y"])
    x2 = min(left["x"] + left["width"], right["x"] + right["width"])
    y2 = min(left["y"] + left["height"], right["y"] + right["height"])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    union = (
        left["width"] * left["height"] + right["width"] * right["height"]
        - intersection
    )
    return intersection / union if union else 0.0


def _merge_ocr_words(word_sets: List[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    merged: List[Dict[str, Any]] = []
    for words in word_sets:
        for word in words:
            duplicate_index = None
            normalized = re.sub(r"\W+", "", word["text"]).casefold()
            for index, existing in enumerate(merged):
                existing_normalized = re.sub(r"\W+", "", existing["text"]).casefold()
                center_distance = math.hypot(
                    (word["x"] + word["width"] / 2)
                    - (existing["x"] + existing["width"] / 2),
                    (word["y"] + word["height"] / 2)
                    - (existing["y"] + existing["height"] / 2),
                )
                same_location = (
                    center_distance <= max(
                        8, 0.45 * max(word["height"], existing["height"])
                    )
                )
                if _word_iou(word, existing) >= 0.55 or (
                    normalized == existing_normalized and same_location
                ):
                    duplicate_index = index
                    break
            if duplicate_index is None:
                merged.append(word)
            elif word["confidence"] > merged[duplicate_index]["confidence"]:
                merged[duplicate_index] = word
    return sorted(merged, key=lambda item: (item["y"], item["x"]))


class OCRProcessor:
    def __init__(self):
        self.supported_formats = {".png", ".jpg", ".jpeg", ".webp", ".tiff", ".bmp"}

    def _run_tesseract_pass(
        self,
        image: Image.Image,
        psm: int,
        origin: tuple[int, int] = (0, 0),
        scale: float = 1.0,
    ) -> tuple[str, List[Dict[str, Any]]]:
        if pytesseract is None:
            words = _tesseract_cli_data(image, psm, origin, scale)
            return _words_to_text(words), words
        config = f"--psm {psm}"
        data_method = getattr(pytesseract, "image_to_data", None)
        if callable(data_method):
            try:
                output_type = getattr(
                    getattr(pytesseract, "Output", None), "DICT", "dict"
                )
                data = data_method(
                    image,
                    lang=_OCR_LANGUAGE,
                    config=config,
                    output_type=output_type,
                )
                words = _parse_ocr_data(data, psm, origin, scale)
                if words:
                    return _words_to_text(words), words
            except Exception as exc:
                logger.warning("Tesseract data pass (PSM %s) failed: %s", psm, exc)
        try:
            text = pytesseract.image_to_string(
                image, lang=_OCR_LANGUAGE, config=config
            )
        except Exception as exc:
            logger.warning("Tesseract text pass (PSM %s) failed: %s", psm, exc)
            return "", []
        return text.strip(), []

    @staticmethod
    def _low_confidence_crops(
        image: Image.Image, words: List[Dict[str, Any]]
    ) -> List[tuple[Image.Image, tuple[int, int], float]]:
        lines: Dict[tuple[Any, ...], List[Dict[str, Any]]] = {}
        for word in words:
            if word["confidence"] < _LOW_CONFIDENCE:
                key = (word["psm"],) + tuple(word["line_key"])
                lines.setdefault(key, []).append(word)
        crops = []
        for line_words in sorted(
            lines.values(),
            key=lambda group: min(word["confidence"] for word in group),
        )[:_MAX_LOW_CONFIDENCE_CROPS]:
            padding = max(10, max(word["height"] for word in line_words))
            left = max(0, min(word["x"] for word in line_words) - padding)
            top = max(0, min(word["y"] for word in line_words) - padding)
            right = min(
                image.width,
                max(word["x"] + word["width"] for word in line_words) + padding,
            )
            bottom = min(
                image.height,
                max(word["y"] + word["height"] for word in line_words) + padding,
            )
            if right <= left or bottom <= top:
                continue
            crop = image.crop((left, top, right, bottom))
            scale = min(2.5, 3000 / max(crop.size))
            crops.append((
                _preprocess_ocr_image(crop, upscale=max(1.0, scale), threshold=True),
                (left, top),
                max(1.0, scale),
            ))
        return crops

    @staticmethod
    def _diagram_crop(image: Image.Image) -> Optional[tuple[Image.Image, tuple[int, int], float]]:
        if image.width < 600 or image.height < 400 or image.width / image.height < 1.2:
            return None
        top = round(image.height * 0.42)
        crop = image.crop((0, top, image.width, image.height))
        scale = min(2.0, 3000 / max(crop.size))
        return (
            _preprocess_ocr_image(crop, upscale=max(1.0, scale), threshold=True),
            (0, top),
            max(1.0, scale),
        )

    @staticmethod
    def _format_ocr_evidence(
        ocr_text: str, words: List[Dict[str, Any]], image_size: tuple[int, int]
    ) -> str:
        if not words:
            return (ocr_text or "(no OCR text detected)")[:300]
        width, height = image_size
        candidates = []
        selected_words = sorted(
            words, key=lambda word: (word["y"], word["x"])
        )[:40]
        for word in selected_words:
            location = (
                round(word["x"] / max(1, width), 2),
                round(word["y"] / max(1, height), 2),
            )
            candidates.append(
                f'{word.get("id", "?")}:{word["text"]!r}'
                f'@{location[0]},{location[1]}/{word["confidence"]:.0f}'
            )
        return "; ".join(candidates)

    def _vision_analysis(
        self,
        img: Image.Image,
        ocr_text: str,
        ocr_words: List[Dict[str, Any]],
        preliminary_category: str = "general_image",
        layout: Optional[Dict[str, Any]] = None,
        diagram_panels: Optional[List[Dict[str, int]]] = None,
    ) -> Dict[str, Any]:
        """Describe an image while keeping OCR evidence explicitly unverified."""
        result = {
            "description": "",
            "model": None,
            "model_digest": None,
            "diagram_crop_used": False,
            "parsed": None,
            "finish_reason": None,
            "completion_tokens": None,
            "prompt_tokens": None,
            "error": None,
        }
        if os.getenv("ACP_SKIP_VIDEO_VISION", "").lower() in {"1", "true", "yes"}:
            result["error"] = "Vision analysis skipped because ACP_SKIP_VIDEO_VISION is enabled."
            return result
        try:
            from src.llm.local_llm import LocalLLM
            llm = LocalLLM()
            if not llm.is_vision_available():
                result["error"] = "No installed local vision model is available."
                return result
            evidence = self._format_ocr_evidence(ocr_text, ocr_words, img.size)
            prompt = build_vision_prompt(
                evidence,
                preliminary_category,
                layout or analyze_image_layout(img),
            )
            with tempfile.TemporaryDirectory(prefix="acp_image_vision_") as temp_dir:
                full_path = Path(temp_dir) / "full.png"
                rgb_image = _rgb_image(img)
                rgb_image.save(full_path, format="PNG")
                vision_image_path = full_path
                additional_image_paths = []
                vision_crop_used = False
                if diagram_panels:
                    left = max(0, min(panel["x"] for panel in diagram_panels) - 8)
                    top = max(0, min(panel["y"] for panel in diagram_panels) - 8)
                    right = min(
                        img.width,
                        max(
                            panel["x"] + panel["width"]
                            for panel in diagram_panels
                        ) + 8,
                    )
                    bottom = img.height
                    if right > left and bottom > top:
                        crop_path = Path(temp_dir) / "diagram-panels.png"
                        rgb_image.crop((left, top, right, bottom)).save(
                            crop_path, format="PNG"
                        )
                        vision_image_path = crop_path
                        vision_crop_used = True
                response = llm.generate_with_image(
                    prompt=prompt,
                    image_path=str(vision_image_path),
                    additional_image_paths=additional_image_paths,
                    max_tokens=_VISION_MAX_TOKENS,
                    temperature=0.0,
                )
                raw_output = (
                    response.content.strip() if response.success else ""
                )
                result.update({
                    "description": raw_output,
                    "parsed": parse_vision_response(raw_output) if raw_output else None,
                    "model": getattr(response, "model", None),
                    "model_digest": getattr(response, "model_digest", None),
                    "diagram_crop_used": vision_crop_used,
                    "finish_reason": getattr(response, "finish_reason", None),
                    "completion_tokens": getattr(
                        response, "completion_tokens", None
                    ),
                    "prompt_tokens": getattr(response, "prompt_tokens", None),
                    "error": getattr(response, "error", None),
                })
                if not response.success:
                    logger.warning(
                        "Vision analysis returned no description: %s",
                        getattr(response, "error", "empty response"),
                    )
                return result
        except Exception as exc:
            logger.warning("Local vision analysis failed: %s", exc)
            result["error"] = str(exc)
            return result

    def _vision_description(self, img: Image.Image) -> str:
        """Compatibility wrapper for callers that only need a description."""
        return self._vision_analysis(img, "", [])["description"]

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

            layout = analyze_image_layout(img)
            diagram_panels = detect_diagram_panels(img)
            initial_classification = classify_image(layout)
            ocr_strategy = ocr_strategy_for_category(
                initial_classification["category"]
            )

            # Preserve a full-page pass, then adapt supplemental passes by type.
            ocr_engine = "tesseract"
            fallback_used = False
            baseline_text = ""
            word_sets = []
            try:
                ocr_image = _rgb_image(img)
                baseline_text, baseline_words = self._run_tesseract_pass(
                    ocr_image, psm=3
                )
                word_sets.append(baseline_words)
                if width >= 600 and height < 500 and width / max(1, height) >= 1.2:
                    upscale = 2.0
                    resampling = getattr(Image, "Resampling", Image).LANCZOS
                    enlarged = ocr_image.resize(
                        (width * 2, height * 2), resampling
                    )
                    _, enlarged_words = self._run_tesseract_pass(
                        enlarged, psm=3, scale=upscale
                    )
                    word_sets.append(enlarged_words)
                    _, enlarged_sparse_words = self._run_tesseract_pass(
                        enlarged, psm=11, scale=upscale
                    )
                    word_sets.append([
                        word for word in enlarged_sparse_words
                        if word["confidence"] >= _MIN_CROP_CONFIDENCE
                    ])
                if 6 in ocr_strategy["full_page_psm"]:
                    _, paragraph_words = self._run_tesseract_pass(
                        ocr_image, psm=6
                    )
                    word_sets.append(paragraph_words)
                if ocr_strategy["sparse_full_page"]:
                    _, sparse_words = self._run_tesseract_pass(
                        ocr_image, psm=11
                    )
                    word_sets.append([
                        word for word in sparse_words
                        if word["confidence"] >= _MIN_CROP_CONFIDENCE
                    ])

                diagram_crop = (
                    self._diagram_crop(ocr_image)
                    if ocr_strategy["diagram_crop"] else None
                )
                if diagram_crop is not None:
                    crop, origin, scale = diagram_crop
                    _, diagram_words = self._run_tesseract_pass(
                        crop, psm=11, origin=origin, scale=scale
                    )
                    word_sets.append([
                        word for word in diagram_words
                        if word["confidence"] >= _MIN_CROP_CONFIDENCE
                    ])

                for panel in diagram_panels:
                    left = max(0, panel["x"] - 4)
                    top = max(0, panel["y"] - 4)
                    right = min(img.width, panel["x"] + panel["width"] + 5)
                    bottom = min(img.height, panel["y"] + panel["height"] + 5)
                    panel_crop = ocr_image.crop((left, top, right, bottom))
                    panel_scale = min(3.0, 3000 / max(panel_crop.size))
                    panel_crop = _preprocess_ocr_image(
                        panel_crop, upscale=max(1.0, panel_scale)
                    )
                    _, panel_words = self._run_tesseract_pass(
                        panel_crop,
                        psm=6,
                        origin=(left, top),
                        scale=max(1.0, panel_scale),
                    )
                    word_sets.append([
                        word for word in panel_words
                        if word["confidence"] >= _MIN_CROP_CONFIDENCE
                    ])

                initial_words = _merge_ocr_words(word_sets)
                for crop, origin, scale in self._low_confidence_crops(
                    ocr_image, initial_words
                ):
                    _, crop_words = self._run_tesseract_pass(
                        crop, psm=11, origin=origin, scale=scale
                    )
                    word_sets.append([
                        word for word in crop_words
                        if word["confidence"] >= _MIN_CROP_CONFIDENCE
                    ])
                words = _merge_ocr_words(word_sets)
                text = _words_to_text([
                    word for word in words
                    if word["confidence"] >= _MIN_DISPLAY_CONFIDENCE
                    and re.search(r"[A-Za-z0-9]", word["text"])
                ]) or baseline_text
            except Exception as e:
                logger.warning(f"Tesseract unavailable/failed: {e}")
                text = ""
                words = []

            confidence_values = [word["confidence"] for word in words]
            average_confidence = (
                round(sum(confidence_values) / len(confidence_values), 1)
                if confidence_values else None
            )
            low_confidence_ratio = (
                sum(value < _LOW_CONFIDENCE for value in confidence_values)
                / len(confidence_values)
                if confidence_values else 0.0
            )
            needs_fallback = (
                not text.strip()
                or (
                    average_confidence is not None
                    and (
                        average_confidence < 40
                        or (len(words) >= 3 and low_confidence_ratio >= 0.65)
                    )
                )
            )
            if needs_fallback:
                rapid_text = self._ocr_with_rapidocr(img)
                if rapid_text.strip():
                    fallback_used = True
                    if not text.strip():
                        text = rapid_text.strip()
                        ocr_engine = "rapidocr"
                    else:
                        existing = re.sub(r"\s+", " ", text).casefold()
                        additions = [
                            line.strip() for line in rapid_text.splitlines()
                            if line.strip()
                            and re.sub(r"\s+", " ", line).casefold() not in existing
                        ]
                        if additions:
                            text = f"{text.rstrip()}\n" + "\n".join(additions)
                            ocr_engine = "tesseract+rapidocr"

            segmentation = segment_ocr_regions(words, (width, height))
            visual_geometry = analyze_diagram_geometry(
                img,
                diagram_panels,
                segmentation["lines"],
                text,
            )
            refined_classification = classify_image(
                layout, segmentation["regions"], diagram_panels
            )
            vision = self._vision_analysis(
                img,
                text,
                segmentation["words"],
                refined_classification["category"],
                layout,
                diagram_panels,
            )
            image_analysis = combine_image_analysis(
                layout=layout,
                heuristic_category=refined_classification,
                ocr={
                    "raw_text": baseline_text.strip(),
                    "text": text.strip(),
                    "words": segmentation["words"],
                    "regions": segmentation["regions"],
                },
                raw_vision=vision["description"],
                vision_model=vision["model"],
                vision_model_digest=vision["model_digest"],
                diagram_crop_used=vision["diagram_crop_used"],
                visual_geometry=visual_geometry,
                vision_finish_reason=vision.get("finish_reason"),
                vision_completion_tokens=vision.get("completion_tokens"),
                vision_prompt_tokens=vision.get("prompt_tokens"),
                vision_error=vision.get("error"),
            )
            structured_description = format_structured_description(
                image_analysis
            )
            visual_description = structured_description
            academic_image_report = format_academic_image_report(
                image_analysis
            )

            # Create content
            content_parts = [f"[Image: {file_path.name}]"]
            content_parts.append(f"Dimensions: {width}x{height}, Mode: {mode}")

            if text.strip():
                content_parts.append(f"OCR Text:\n{text.strip()}")
            else:
                content_parts.append("No text detected via OCR.")
            if visual_description:
                content_parts.append(
                    f"Structured Image Analysis:\n{visual_description}"
                )
            if academic_image_report:
                content_parts.append(
                    f"Academic Image Report:\n{academic_image_report}"
                )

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
                    "ocr_baseline_text": baseline_text.strip() or None,
                    "raw_ocr_text": baseline_text.strip() or None,
                    "ocr_words": [
                        {
                            "id": word.get("id"),
                            "text": word["text"],
                            "confidence": word["confidence"],
                            "x": word["x"],
                            "y": word["y"],
                            "width": word["width"],
                            "height": word["height"],
                            "normalized_bbox": word["normalized_bbox"],
                        }
                        for word in segmentation["words"]
                    ],
                    "ocr_average_confidence": average_confidence,
                    "ocr_low_confidence_ratio": round(low_confidence_ratio, 3),
                    "ocr_fallback_used": fallback_used,
                    "visual_description": visual_description or None,
                    "academic_image_report": academic_image_report or None,
                    "raw_vision_output": vision["description"] or None,
                    "vision_model": vision["model"],
                    "vision_model_digest": vision["model_digest"],
                    "vision_diagram_crop_used": vision["diagram_crop_used"],
                    "vision_finish_reason": vision.get("finish_reason"),
                    "vision_completion_tokens": vision.get("completion_tokens"),
                    "vision_prompt_tokens": vision.get("prompt_tokens"),
                    "vision_error": vision.get("error"),
                    "image_analysis": image_analysis,
                    "preliminary_image_type": initial_classification,
                    "image_type": image_analysis["image_type"],
                    "text_regions": segmentation["regions"],
                    "diagram_components": image_analysis["components"],
                    "diagram_connections": image_analysis["connections"],
                    "diagram_groups": image_analysis["groups"],
                    "evidence_conflicts": image_analysis["conflicts"],
                    "uncertain_elements": image_analysis["uncertain_elements"],
                    "quality_assessment": image_analysis["quality_assessment"],
                    "academic_explanation": image_analysis["academic_explanation"],
                    "learning_points": image_analysis["learning_points"],
                    "discussion_questions": image_analysis["discussion_questions"],
                    "source_type_detail": "image",
                    "analysis_type": (
                        "vision"
                        if vision["description"]
                        else (
                            "image_geometry_and_ocr"
                            if visual_geometry["components"]
                            or visual_geometry["connections"]
                            else "ocr_only"
                        )
                    ),
                    "ocr_engine": ocr_engine,
                    "visual_analysis_available": bool(
                        vision["description"]
                        or visual_geometry["components"]
                        or visual_geometry["connections"]
                    ),
                    "evidence_origin": (
                        "vision"
                        if vision["description"]
                        else (
                            "image_geometry_and_ocr"
                            if visual_geometry["components"]
                            or visual_geometry["connections"]
                            else "ocr_text"
                        )
                    ),
                },
            )
            chunks.append(chunk)

        except Exception as e:
            logger.error(f"Error processing image {file_path.name}: {e}")
            raise

        logger.info(f"Processed image: {len(chunks)} chunks")
        return chunks

    def is_ocr_available(self) -> bool:
        if pytesseract is not None:
            try:
                pytesseract.get_tesseract_version()
                return True
            except Exception:
                pass
        if not _TESSERACT_COMMAND:
            return False
        try:
            result = subprocess.run(
                [_TESSERACT_COMMAND, "--version"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
                check=False,
            )
            return result.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    def get_brief_image_summary(self, file_path: str) -> str:
        """Extract a brief, human-readable summary of image content in Arabic.

        Returns a general understanding suitable for chatbot context,
        e.g. "هذا مخطط flowchart يوضح خطوات عملية الضبط. النص المستخرج: الضبط و المعايرة."
        """
        try:
            chunks = self.process_image(file_path)
            if not chunks:
                return "لا يمكن استخراج نص أو محتوى من هذه الصورة."
            chunk = chunks[0]
            meta = chunk.metadata or {}
            ocr_text = meta.get("ocr_text") or ""
            visual_description = meta.get("visual_description") or ""
            # Also check academic_explanation for a concise description
            academic_explanation = meta.get("academic_explanation") or ""
            # Image category from heuristic classification
            preliminary_category = meta.get("preliminary_image_type", {}).get("category", "") or ""

            parts = []

            # Build category label in Arabic
            category_ar = {
                "educational_slide": "شريحة تعليمية",
                "technical_diagram": "تقنية-diagram",
                "flowchart_process_diagram": "مخطط تدفقي",
                "chart_graph": "رسم بياني / chart",
                "table": "جدول",
                "scientific_illustration": "توضيح علمي",
                "architectural_industrial_drawing": "رسم هندسي/صناعي",
                "general_image": "صورة عامة",
            }.get(preliminary_category, "صورة")

            if ocr_text.strip():
                # Take only the very first sentence or ~50 chars from OCR
                first_line = ocr_text.strip().split("\n")[0]
                ocr_summary = first_line[:50] + ("..." if len(first_line) > 50 else "")
                parts.append(f"النص المستخرج: {ocr_summary}")

            if visual_description.strip():
                # Take first ~120 chars as a brief summary
                vd = visual_description.strip()
                vd_summary = vd[:120] + ("..." if len(vd) > 120 else "")
                parts.append(f"هذا {category_ar} يحتوي على: {vd_summary}")

            elif academic_explanation.strip():
                ae = academic_explanation.strip()
                ae_summary = ae[:120] + ("..." if len(ae) > 120 else "")
                parts.append(f"وصف الصورة: {ae_summary}")

            if not parts:
                return f"هذه {category_ar} ولا يحتوي على نص مستخرج."

            # Return first part only for very brief summary, or join with " | "
            return parts[0]
        except Exception as e:
            logger.warning(f"Could not generate image summary: {e}")
            return "ملخص الصورة غير متوفر"
