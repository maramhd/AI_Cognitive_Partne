"""Batch 2 citation and evidence propagation tests."""

import os
import sys
import tempfile
import shutil
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.generation.rag import RAGGenerator, validate_citation_references


def _result(source_type, metadata, page_number=None, content="supporting evidence text"):
    return {
        "id": "chunk1",
        "score": 0.9,
        "content": content,
        "citation": {
            "source_file": "source." + source_type,
            "source_type": source_type,
            "page_number": page_number,
            "chunk_index": 0,
            "start_char": 0,
            "end_char": len(content),
        },
        "metadata": metadata,
    }


def test_citation_propagation_pdf():
    res = [_result("pdf", {"evidence_origin": "document_text"}, page_number=7)]
    context, sources = RAGGenerator._format_context_with_citations(None, res, 10, 10000)
    s = sources[0]
    assert s["source_type"] == "pdf"
    assert s["page_number"] == 7
    assert s["location"] == "Page 7"
    assert s["content"] == "supporting evidence text"
    assert s["excerpt"].startswith("supporting")


def test_citation_propagation_docx():
    res = [_result("docx", {"heading": "Methods", "paragraph_range": "3-5"}, page_number=None)]
    context, sources = RAGGenerator._format_context_with_citations(None, res, 10, 10000)
    s = sources[0]
    assert s["heading"] == "Methods"
    assert s["paragraph_range"] == "3-5"
    assert "Section: Methods" in s["location"]
    assert "Paragraphs 3-5" in s["location"]


def test_citation_propagation_pptx():
    res = [_result("pptx", {"slide_number": 4, "slide_title": "Results"}, page_number=4)]
    context, sources = RAGGenerator._format_context_with_citations(None, res, 10, 10000)
    s = sources[0]
    assert s["slide_number"] == 4
    assert s["slide_title"] == "Results"
    assert s["location"] == "Slide 4: Results"


def test_citation_propagation_xlsx():
    res = [_result("xlsx", {"sheet_name": "Sales", "row_range": "2-5", "cell_range": "A2:D5", "headers": ["A", "B"]}, page_number=None)]
    context, sources = RAGGenerator._format_context_with_citations(None, res, 10, 10000)
    s = sources[0]
    assert s["sheet_name"] == "Sales"
    assert s["row_range"] == "2-5"
    assert s["cell_range"] == "A2:D5"
    assert "Sheet Sales" in s["location"]
    assert "A2:D5" in s["location"]


def test_citation_propagation_image():
    res = [_result("image", {"analysis_type": "ocr_only", "visual_analysis_available": False, "ocr_text": "OCR text"}, page_number=None)]
    context, sources = RAGGenerator._format_context_with_citations(None, res, 10, 10000)
    s = sources[0]
    assert s["analysis_type"] == "ocr_only"
    assert s["visual_analysis_available"] is False
    assert s["location"] == "OCR text"


def test_citation_propagation_video():
    res = [_result("video", {
        "timestamp_display": "00:01:00 – 00:01:30",
        "video_timestamp_start": 60.0,
        "video_timestamp_end": 90.0,
        "transcript_text": "hello",
    }, page_number=None)]
    context, sources = RAGGenerator._format_context_with_citations(None, res, 10, 10000)
    s = sources[0]
    assert s["timestamp"] == "00:01:00 – 00:01:30"
    assert s["timestamp_start"] == 60.0
    assert s["timestamp_end"] == 90.0
    assert s["location"] == "Time 00:01:00 – 00:01:30"


def test_validate_citation_references():
    assert validate_citation_references("Answer [1] and [2].", 2) == []
    assert validate_citation_references("Answer [1] and [3].", 2) == [3]
    assert validate_citation_references("No citations here.", 2) == []
    assert validate_citation_references("Bad [0] and [9].", 2) == [0, 9]


def test_app_helpers_uses_content():
    from app_helpers import create_interactive_citations
    sources = [{"reference": "[1]", "source_file": "a.pdf", "location": "Page 2", "content": "exact evidence"}]
    out = create_interactive_citations("Claim [1].", sources)
    assert "exact evidence" in out
    assert "Page 2" in out


if __name__ == "__main__":
    test_citation_propagation_pdf()
    test_citation_propagation_docx()
    test_citation_propagation_pptx()
    test_citation_propagation_xlsx()
    test_citation_propagation_image()
    test_citation_propagation_video()
    test_validate_citation_references()
    test_app_helpers_uses_content()
    print("Batch 2 citation tests: PASS")
