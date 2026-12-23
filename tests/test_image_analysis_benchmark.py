"""Reproducible, read-only OCR benchmark for the bundled ETL slide."""

import json
import re
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from src.image_processing import ocr_processor
from src.image_processing.ocr_processor import (
    OCRProcessor,
    _tesseract_cli_data,
    _words_to_text,
)


ETL_REFERENCE_TEXT = """
Architectures and data warehouses: as a model for organizing data collection
and consolidation. Therefore, to transfer initial data from various sources
to a data warehouse, special tools should be used, which should extract data
from sources of various formats, convert them into a single format supported
by the data warehouse, and, if necessary, clean the data from factors that
interfere with their analytical processing. Such a set of software tools
received the generalized name ETL ("extraction", "transformation", "loading").
The data migration process itself and related actions are called the ETL
process, and the corresponding software tools are called ETL systems. ETL is
a set of methods that implement the process of transferring source data from
various sources to an analytical application or a data warehouse that supports
it. Extract. Transform. Load. Data source 1. Data source 2. Transformation
engine. Target. 19.
"""
ETL_DIAGRAM_LABELS = (
    "Extract",
    "Transform",
    "Load",
    "Data source 1",
    "Data source 2",
    "Transformation engine",
    "Target",
)
_DIAGRAM_TOKEN_VOCABULARY = {
    "extract", "transform", "load", "data", "source", "1", "2",
    "transformation", "engine", "target", "19",
}


def _tokens(text):
    return re.findall(r"[a-z0-9]+", text.casefold())


def _edit_distance(left, right):
    previous = list(range(len(right) + 1))
    for row, left_char in enumerate(left, 1):
        current = [row]
        for column, right_char in enumerate(right, 1):
            current.append(min(
                current[-1] + 1,
                previous[column] + 1,
                previous[column - 1] + (left_char != right_char),
            ))
        previous = current
    return previous[-1]


def _error_rates(output, reference):
    output_words = _tokens(output)
    reference_words = _tokens(reference)
    output_chars = "".join(output_words)
    reference_chars = "".join(reference_words)
    return {
        "word_error_rate": _edit_distance(output_words, reference_words)
        / max(1, len(reference_words)),
        "character_error_rate": _edit_distance(output_chars, reference_chars)
        / max(1, len(reference_chars)),
    }


def _diagram_metrics(words, image_height, filter_unaccepted=False):
    diagram_words = [
        word for word in words if word["y"] >= image_height * 0.58
    ]
    if filter_unaccepted:
        diagram_words = [
            word for word in diagram_words
            if word["confidence"] >= 65
            and re.search(r"[A-Za-z0-9]", word["text"])
        ]
    diagram_text = _words_to_text(diagram_words)
    found = [
        label for label in ETL_DIAGRAM_LABELS
        if " ".join(_tokens(label)) in " ".join(_tokens(diagram_text))
    ]
    vocabulary_hits = sum(
        _tokens(word["text"])[0] in _DIAGRAM_TOKEN_VOCABULARY
        for word in diagram_words if _tokens(word["text"])
    )
    return {
        "label_recall": len(found) / len(ETL_DIAGRAM_LABELS),
        "exact_labels_found": found,
        "diagram_token_precision": vocabulary_hits / max(1, len(diagram_words)),
        "diagram_word_count": len(diagram_words),
        "diagram_text": diagram_text,
    }


def test_etl_ocr_benchmark_compares_legacy_and_multistage_on_same_pixels(
    monkeypatch,
):
    image_path = Path(__file__).resolve().parents[1] / "sourses" / "ETL.png"
    if not image_path.is_file() or not ocr_processor._TESSERACT_COMMAND:
        pytest.skip("Bundled ETL image or Tesseract executable is unavailable")
    original_bytes = image_path.read_bytes()

    legacy = subprocess.run(
        [
            ocr_processor._TESSERACT_COMMAND,
            str(image_path),
            "stdout",
            "-l",
            "eng",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=True,
    ).stdout
    with Image.open(image_path) as image:
        baseline_words = _tesseract_cli_data(image.convert("RGB"), 3, (0, 0), 1.0)
        dimensions = image.size

    monkeypatch.setenv("ACP_SKIP_VIDEO_VISION", "1")
    chunk = OCRProcessor().process_image(str(image_path))[0]
    result = chunk.metadata
    legacy_metrics = _error_rates(legacy, ETL_REFERENCE_TEXT)
    upgraded_metrics = _error_rates(result["ocr_text"], ETL_REFERENCE_TEXT)
    legacy_diagram = _diagram_metrics(baseline_words, dimensions[1])
    upgraded_diagram = _diagram_metrics(
        result["ocr_words"], dimensions[1], filter_unaccepted=True
    )
    measurement = {
        "reference_words": len(_tokens(ETL_REFERENCE_TEXT)),
        "legacy": {
            **legacy_metrics,
            **legacy_diagram,
        },
        "multistage": {
            **upgraded_metrics,
            **upgraded_diagram,
        },
    }
    print("ETL benchmark:", json.dumps(measurement, ensure_ascii=False))

    assert result["image_type"]["category"] == "educational_slide"
    assert result["raw_ocr_text"]
    assert result["ocr_words"]
    labels = {
        str(component.get("label", "")).casefold()
        for component in result["diagram_components"]
    }
    assert {"extract", "transform", "load", "data source 1", "data source 2"} <= labels
    extract = next(
        component for component in result["diagram_components"]
        if component.get("label") == "Extract"
    )
    assert extract["label_source"] == "contextual_ocr_inference"
    assert extract["ocr_candidates"][0]["text"] == "Tract"
    assert len(result["diagram_connections"]) == 2
    assert all(
        connection["direction"] == "source_to_target"
        and connection["arrowhead_visible"]
        for connection in result["diagram_connections"]
    )
    assert result["academic_explanation"]["text"]
    assert result["learning_points"]
    assert "H. Academic explanation" in chunk.content
    assert "I. Teach and discuss" in chunk.content
    assert "## 1. النص المستخرج من الصورة — Extracted Text" in chunk.metadata["academic_image_report"]
    assert "## 2. تحليل عناصر المخطط — Diagram Analysis" in chunk.metadata["academic_image_report"]
    assert "## 3. ماذا فهم النظام من الصورة؟ — Understanding and Interpretation" in chunk.metadata["academic_image_report"]
    assert "## أسئلة للمناقشة" in chunk.metadata["academic_image_report"]
    assert all(word.get("id") for word in result["ocr_words"])
    assert {
        "explanatory",
        "critical_thinking",
        "practical_application",
    } <= {
        question["type"] for question in result["discussion_questions"]
    }
    assert image_path.read_bytes() == original_bytes
