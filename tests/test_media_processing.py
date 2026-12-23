"""Tests for media format support and processing-state metadata.

Covers the extended audio/video allowlists and the additive processing-stage
history recorded during material ingestion (no status/approval changes).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.courses.processing_states import (
    PROCESSING_STAGE_LABELS,
    PROCESSING_STAGE_ORDER,
    describe_stages,
    stage_index,
    stage_label,
)
from src.security.security import (
    ALLOWED_EXTENSIONS,
    AUDIO_EXTENSIONS,
    VIDEO_EXTENSIONS,
    validate_file_extension,
)
from src.document_processing.unified_processor import UnifiedDocumentProcessor


# ---------------------------------------------------------------------------
# Format allowlists
# ---------------------------------------------------------------------------
NEW_AUDIO = {".flac", ".opus", ".wma"}
NEW_VIDEO = {".mpeg", ".mpg"}
NEW_IMAGE = {".bmp", ".tiff"}


@pytest.mark.parametrize("ext", sorted(NEW_IMAGE))
def test_image_extensions_are_allowed_everywhere(ext):
    assert ext in ALLOWED_EXTENSIONS
    ok, _ = validate_file_extension(f"diagram{ext}")
    assert ok is True


@pytest.mark.parametrize("ext", sorted(NEW_AUDIO))
def test_new_audio_extensions_are_allowed_everywhere(ext):
    assert ext in AUDIO_EXTENSIONS
    assert ext in ALLOWED_EXTENSIONS
    ok, _ = validate_file_extension(f"lecture{ext}")
    assert ok is True


@pytest.mark.parametrize("ext", sorted(NEW_VIDEO))
def test_new_video_extensions_are_allowed_everywhere(ext):
    assert ext in VIDEO_EXTENSIONS
    assert ext in ALLOWED_EXTENSIONS
    ok, _ = validate_file_extension(f"lecture{ext}")
    assert ok is True


def test_legacy_and_unknown_extensions_still_rejected():
    for name in ("lecture.doc", "notes.rtf", "virus.exe", "data.pkl"):
        ok, message = validate_file_extension(name)
        assert ok is False
        assert "Unsupported file extension" in message


def test_supported_format_set_matches_processor_routing():
    supported = UnifiedDocumentProcessor().get_supported_formats()
    media = VIDEO_EXTENSIONS | AUDIO_EXTENSIONS
    assert media <= supported
    assert {".pdf", ".docx", ".pptx", ".xlsx", ".csv"} <= supported


def test_course_upload_ui_does_not_use_version_specific_uploader_argument():
    source = (
        (Path(__file__).resolve().parents[1] / "ui" / "pages" / "course_management.py")
        .read_text(encoding="utf-8")
    )
    assert "max_upload_size=" not in source


def test_unified_processor_routes_new_audio_and_video_extensions(tmp_path):
    processor = UnifiedDocumentProcessor()
    # Routing decision only: the files do not exist, so a raise from the
    # processor itself proves the extension was accepted by the router.
    for ext in sorted(NEW_AUDIO | NEW_VIDEO):
        with pytest.raises(FileNotFoundError):
            processor.process_document(str(tmp_path / f"clip{ext}"))
    with pytest.raises(ValueError, match="Unsupported file format"):
        processor.process_document(str(tmp_path / "clip.xyz"))


def test_audio_processor_accepts_new_extensions():
    from src.audio_processing.audio_processor import AUDIO_EXTENSIONS as AP_EXT
    assert NEW_AUDIO <= AP_EXT


def test_image_processor_adds_ocr_and_optional_vision_metadata(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from PIL import Image
    from src.image_processing import ocr_processor

    image_path = tmp_path / "diagram.png"
    Image.new("RGB", (320, 180), color="white").save(image_path)

    monkeypatch.setattr(
        ocr_processor,
        "pytesseract",
        SimpleNamespace(
            image_to_string=lambda _image, **_kwargs: "Visible heading"
        ),
    )
    processor = ocr_processor.OCRProcessor()
    monkeypatch.setattr(
        processor,
        "_vision_analysis",
        lambda *_args: {
            "description": "A process diagram with three connected stages.",
            "model": "moondream:latest",
            "model_digest": "sha256:test",
            "diagram_crop_used": False,
        },
    )

    chunks = processor.process_image(str(image_path))

    assert len(chunks) == 1
    metadata = chunks[0].metadata
    assert metadata["ocr_text"] == "Visible heading"
    assert metadata["raw_vision_output"] == "A process diagram with three connected stages."
    assert "A. Image type and general description" in metadata["visual_description"]
    assert metadata["visual_analysis_available"] is True
    assert metadata["analysis_type"] == "vision"
    assert metadata["image_analysis"]["raw_vision_output"] == metadata["raw_vision_output"]
    assert metadata["vision_model"] == "moondream:latest"
    assert metadata["vision_model_digest"] == "sha256:test"


def _ocr_data(words):
    return {
        "text": [word[0] for word in words],
        "conf": [str(word[1]) for word in words],
        "left": [word[2] for word in words],
        "top": [word[3] for word in words],
        "width": [word[4] for word in words],
        "height": [word[5] for word in words],
        "block_num": [1] * len(words),
        "par_num": [1] * len(words),
        "line_num": [1] * len(words),
    }


def test_ocr_uses_page_modes_and_recovers_diagram_labels(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from PIL import Image
    from src.image_processing import ocr_processor

    image_path = tmp_path / "educational-slide.png"
    Image.new("RGB", (1000, 600), color="white").save(image_path)
    calls = []
    sparse_passes = 0

    def image_to_data(_image, config, **_kwargs):
        nonlocal sparse_passes
        psm = int(config.rsplit(" ", 1)[1])
        calls.append(psm)
        if psm == 3:
            return _ocr_data([
                ("Slide", 94, 20, 20, 50, 20),
                ("uncertain", 38, 40, 500, 70, 18),
            ])
        if psm == 6:
            return _ocr_data([("Slide", 92, 20, 20, 50, 20)])
        sparse_passes += 1
        if sparse_passes == 1:
            return _ocr_data([
                ("Extract", 88, 30, 20, 65, 16),
                ("Transform", 91, 180, 20, 90, 16),
                ("Load", 85, 360, 20, 45, 16),
            ])
        return _ocr_data([("Target", 82, 5, 5, 45, 15)])

    monkeypatch.setattr(
        ocr_processor,
        "pytesseract",
        SimpleNamespace(
            Output=SimpleNamespace(DICT="dict"),
            image_to_data=image_to_data,
            image_to_string=lambda *_args, **_kwargs: "",
        ),
    )
    processor = ocr_processor.OCRProcessor()
    monkeypatch.setattr(
        processor,
        "_vision_analysis",
        lambda *_args: {
            "description": "",
            "model": None,
            "model_digest": None,
            "diagram_crop_used": False,
        },
    )

    chunk = processor.process_image(str(image_path))[0]
    metadata = chunk.metadata
    assert 3 in calls and 6 in calls and calls.count(11) >= 2
    assert all(label in metadata["ocr_text"] for label in ("Extract", "Transform", "Load"))
    assert "Target" in metadata["ocr_text"]
    assert metadata["ocr_average_confidence"] is not None
    assert any(
        word["text"] == "Transform"
        and word["confidence"] == 91
        and word["x"] > 0
        and word["y"] > 0
        for word in metadata["ocr_words"]
    )


def test_low_confidence_nonempty_ocr_activates_rapidocr_fallback(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace
    from PIL import Image
    from src.image_processing import ocr_processor

    image_path = tmp_path / "low-confidence.png"
    Image.new("RGB", (320, 180), color="white").save(image_path)
    monkeypatch.setattr(
        ocr_processor,
        "pytesseract",
        SimpleNamespace(
            Output=SimpleNamespace(DICT="dict"),
            image_to_data=lambda *_args, **_kwargs: _ocr_data([
                ("unclear", 18, 30, 35, 55, 16),
            ]),
            image_to_string=lambda *_args, **_kwargs: "",
        ),
    )
    processor = ocr_processor.OCRProcessor()
    monkeypatch.setattr(processor, "_ocr_with_rapidocr", lambda _image: "Recovered label")
    monkeypatch.setattr(
        processor,
        "_vision_analysis",
        lambda *_args: {
            "description": "",
            "model": None,
            "model_digest": None,
            "diagram_crop_used": False,
        },
    )

    metadata = processor.process_image(str(image_path))[0].metadata
    assert metadata["ocr_fallback_used"] is True
    assert metadata["ocr_engine"] == "tesseract+rapidocr"
    assert "Recovered label" in metadata["ocr_text"]


def test_vision_uses_ocr_context_and_a_panel_crop(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from PIL import Image
    from src.image_processing import ocr_processor

    image = Image.new("RGB", (800, 500), color="white")
    processor = ocr_processor.OCRProcessor()
    received = {}

    class FakeLLM:
        def is_vision_available(self):
            return True

        def generate_with_image(self, **kwargs):
            received.update(kwargs)
            assert Path(kwargs["image_path"]).is_file()
            assert kwargs["additional_image_paths"] == []
            with Image.open(kwargs["image_path"]) as image:
                assert image.size == (516, 478)
            return SimpleNamespace(
                success=True,
                content="A diagram contains several outlined process stages.",
                model="moondream:latest",
                model_digest="sha256:vision",
            )

    monkeypatch.setitem(
        sys.modules,
        "src.llm.local_llm",
        SimpleNamespace(LocalLLM=FakeLLM),
    )
    result = processor._vision_analysis(
        image,
        "unclear label",
        [{
            "text": "unclear",
            "confidence": 22.0,
            "x": 20,
            "y": 30,
            "width": 45,
            "height": 12,
        }],
        diagram_panels=[{"x": 20, "y": 30, "width": 500, "height": 300}],
    )

    prompt = received["prompt"]
    assert "OCR candidates with word IDs" in prompt
    assert "not proof that text is visually readable" in prompt
    assert "Return only one valid JSON object" in prompt
    assert received["max_tokens"] == 512
    assert result["description"].startswith("A diagram")
    assert result["model_digest"] == "sha256:vision"
    assert result["diagram_crop_used"] is True


def test_generate_with_image_sends_supplementary_crop_and_model_digest(tmp_path):
    import base64
    from types import SimpleNamespace
    from io import BytesIO
    from PIL import Image
    from src.llm.local_llm import LocalLLM

    full_image = tmp_path / "full.png"
    crop_image = tmp_path / "crop.png"
    Image.new("RGB", (30, 20), "red").save(full_image)
    Image.new("RGB", (10, 8), "blue").save(crop_image)
    captured = {}
    backend = SimpleNamespace(
        is_running=lambda: True,
        list_models=lambda: ["moondream:latest"],
        get_model_digest=lambda _model: "sha256:pinned-model",
        _post=lambda _endpoint, payload: (
            captured.update(payload) or {"response": "Structured description"}
        ),
    )
    llm = object.__new__(LocalLLM)
    llm.ollama = backend

    response = llm.generate_with_image(
        prompt="Analyze both images",
        image_path=str(full_image),
        additional_image_paths=[str(crop_image)],
        max_tokens=512,
        temperature=0.1,
    )

    assert response.success
    assert response.model_digest == "sha256:pinned-model"
    assert captured["model"] == "moondream:latest"
    decoded_images = [
        Image.open(BytesIO(base64.b64decode(image)))
        for image in captured["images"]
    ]
    assert [image.size for image in decoded_images] == [(30, 20), (10, 8)]
    assert decoded_images[0].getpixel((0, 0)) == (255, 0, 0)
    assert decoded_images[1].getpixel((0, 0)) == (0, 0, 255)
    assert captured["options"] == {"num_predict": 512, "temperature": 0.1}


def test_generate_with_image_preserves_empty_completion_diagnostics(tmp_path):
    from types import SimpleNamespace
    from src.llm.local_llm import LocalLLM

    image_path = tmp_path / "image.png"
    from PIL import Image
    Image.new("RGB", (12, 8), "white").save(image_path)
    backend = SimpleNamespace(
        is_running=lambda: True,
        list_models=lambda: ["moondream:latest"],
        get_model_digest=lambda _model: "sha256:empty-response",
        _post=lambda _endpoint, _payload: {
            "response": "",
            "done_reason": "stop",
            "eval_count": 1,
            "prompt_eval_count": 743,
        },
    )
    llm = object.__new__(LocalLLM)
    llm.ollama = backend

    response = llm.generate_with_image(
        prompt="What is shown?",
        image_path=str(image_path),
        max_tokens=8,
    )

    assert not response.success
    assert response.error == "Vision model returned an empty response."
    assert response.finish_reason == "stop"
    assert response.completion_tokens == 1
    assert response.prompt_tokens == 743
    assert response.model_digest == "sha256:empty-response"


def test_generate_with_image_resizes_large_inputs_and_reports_http_body(tmp_path):
    import base64
    import json
    import urllib.error
    from io import BytesIO
    from types import SimpleNamespace
    from PIL import Image
    from src.llm.local_llm import LocalLLM, OllamaBackend

    image_path = tmp_path / "large.png"
    Image.new("RGB", (3000, 1000), "white").save(image_path)
    captured = {}
    backend = SimpleNamespace(
        is_running=lambda: True,
        list_models=lambda: ["moondream:latest"],
        get_model_digest=lambda _model: None,
        _post=lambda _endpoint, payload: (
            captured.update(payload) or {"response": "Resized image analyzed."}
        ),
    )
    llm = object.__new__(LocalLLM)
    llm.ollama = backend

    response = llm.generate_with_image(
        prompt="Analyze this image",
        image_path=str(image_path),
    )
    prepared = Image.open(BytesIO(base64.b64decode(captured["images"][0])))

    assert response.success
    assert prepared.size == (2048, 683)
    assert image_path.stat().st_size > 0

    error = urllib.error.HTTPError(
        "http://localhost:11434/api/generate",
        500,
        "Internal Server Error",
        {},
        BytesIO(b'{"error":"vision model out of memory"}'),
    )
    message = OllamaBackend.friendly_error(error)
    assert "HTTP 500" in message
    assert "vision model out of memory" in message


def test_vision_model_matching_uses_installed_model_family():
    from types import SimpleNamespace
    from src.llm.local_llm import LocalLLM

    backend = SimpleNamespace(
        is_running=lambda: True,
        list_models=lambda: ["moondream2:latest"],
    )
    llm = object.__new__(LocalLLM)
    llm.ollama = backend
    assert llm.is_vision_available() is False

    backend.list_models = lambda: ["moondream:latest"]
    assert llm.is_vision_available() is True
    assert llm.resolve_vision_model() == "moondream:latest"


def test_vision_failure_keeps_ocr_processing_available(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from PIL import Image
    from src.image_processing import ocr_processor

    image_path = tmp_path / "vision-failure.png"
    Image.new("RGB", (320, 180), color="white").save(image_path)

    class BrokenLLM:
        def is_vision_available(self):
            return True

        def generate_with_image(self, **_kwargs):
            raise RuntimeError("mock Ollama failure")

    monkeypatch.setitem(
        sys.modules,
        "src.llm.local_llm",
        SimpleNamespace(LocalLLM=BrokenLLM),
    )
    monkeypatch.setattr(
        ocr_processor,
        "pytesseract",
        SimpleNamespace(
            Output=SimpleNamespace(DICT="dict"),
            image_to_data=lambda *_args, **_kwargs: _ocr_data([
                ("Visible", 91, 20, 30, 60, 16),
            ]),
            image_to_string=lambda *_args, **_kwargs: "",
        ),
    )

    chunk = ocr_processor.OCRProcessor().process_image(str(image_path))[0]
    assert chunk.metadata["ocr_text"]
    assert chunk.metadata["raw_vision_output"] is None
    assert chunk.metadata["visual_analysis_available"] is False
    assert chunk.metadata["analysis_type"] == "ocr_only"
    assert chunk.metadata["vision_model"] is None
    assert chunk.metadata["vision_error"] == "mock Ollama failure"
    assert "Vision status: no usable model analysis" in chunk.metadata["academic_image_report"]


def test_actual_etl_slide_uses_crop_path_without_changing_source(monkeypatch):
    from types import SimpleNamespace
    from src.image_processing import ocr_processor

    image_path = Path(__file__).resolve().parents[1] / "sourses" / "ETL.png"
    if not image_path.is_file():
        pytest.skip("Bundled ETL image is unavailable")
    before = image_path.read_bytes()
    calls = []

    def image_to_data(_image, config, **_kwargs):
        psm = int(config.rsplit(" ", 1)[1])
        calls.append(psm)
        if psm == 11:
            return _ocr_data([
                ("Extract", 88, 20, 20, 60, 16),
                ("Transform", 90, 150, 20, 85, 16),
                ("Load", 87, 320, 20, 40, 16),
            ])
        return _ocr_data([("ETL", 95, 40, 40, 35, 18)])

    monkeypatch.setattr(
        ocr_processor,
        "pytesseract",
        SimpleNamespace(
            Output=SimpleNamespace(DICT="dict"),
            image_to_data=image_to_data,
            image_to_string=lambda *_args, **_kwargs: "",
        ),
    )
    processor = ocr_processor.OCRProcessor()
    monkeypatch.setattr(
        processor,
        "_vision_analysis",
        lambda *_args: {
            "description": "",
            "model": None,
            "model_digest": None,
            "diagram_crop_used": False,
        },
    )

    metadata = processor.process_image(str(image_path))[0].metadata
    labels = ("Extract", "Transform", "Load")
    found = {label: label.casefold() in metadata["ocr_text"].casefold() for label in labels}
    assert all(found.values()), found
    assert metadata["ocr_words"]
    assert 3 in calls and 6 in calls and 11 in calls
    assert metadata["vision_diagram_crop_used"] is False
    assert image_path.read_bytes() == before


def test_scanned_pdf_uses_rapidocr_when_tesseract_returns_no_text(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    import pymupdf
    from src.document_processing.doc_processor import DocumentProcessor
    from src.image_processing.ocr_processor import OCRProcessor

    pdf_path = tmp_path / "scanned.pdf"
    pdf = pymupdf.open()
    pdf.new_page()
    pdf.save(pdf_path)
    pdf.close()

    monkeypatch.setitem(
        sys.modules,
        "pytesseract",
        SimpleNamespace(image_to_string=lambda _image: ""),
    )
    monkeypatch.setattr(
        OCRProcessor,
        "_ocr_with_rapidocr",
        lambda _self, _image: "Scanned page text",
    )

    chunks = DocumentProcessor().process_document(str(pdf_path))

    assert len(chunks) == 1
    assert chunks[0].content == "Scanned page text"
    assert chunks[0].page_number == 1
    assert chunks[0].metadata["evidence_origin"] == "ocr_text"
    assert chunks[0].metadata["ocr_engine"] == "rapidocr"


def test_embedded_image_uses_rapidocr_when_tesseract_has_no_text(monkeypatch):
    import sys
    from types import SimpleNamespace
    from PIL import Image
    from src.document_processing import image_extractor

    monkeypatch.setattr(
        image_extractor,
        "pytesseract",
        SimpleNamespace(image_to_string=lambda _image: ""),
    )
    monkeypatch.setitem(
        sys.modules,
        "rapidocr_onnxruntime",
        SimpleNamespace(
            RapidOCR=lambda: lambda _image: (
                [([0, 0, 10, 10], "Embedded image text", 0.99)],
                None,
            )
        ),
    )

    assert image_extractor._ocr_text(Image.new("RGB", (20, 20))) == "Embedded image text"


def test_project_runtime_cache_paths_override_external_cache_settings(tmp_path, monkeypatch):
    import os
    from src.core.config import configure_project_runtime_paths

    variables = (
        "TEMP_DIR", "MODELS_DIR", "CACHE_DIR", "HF_HOME", "HF_HUB_CACHE",
        "TRANSFORMERS_CACHE", "TORCH_HOME", "FASTEMBED_CACHE_PATH",
        "OLLAMA_MODELS",
    )
    for variable in variables:
        monkeypatch.setenv(variable, "C:/external-cache")

    paths = configure_project_runtime_paths(tmp_path)

    assert set(paths) == set(variables)
    for variable, path in paths.items():
        assert path.is_relative_to(tmp_path.resolve())
        assert path.is_dir()
        assert Path(os.environ[variable]) == path


def test_media_review_gate_rejects_metadata_only_all_supported_extensions():
    from ui.pages.course_management import _has_reviewable_extraction

    for extension in VIDEO_EXTENSIONS | AUDIO_EXTENSIONS:
        metadata_only = [{
            "source_type": extension.lstrip("."),
            "content": "Duration metadata only",
        }]
        assert not _has_reviewable_extraction(metadata_only), extension

    assert _has_reviewable_extraction([{
        "source_type": "audio",
        "metadata": {
            "evidence_origin": "transcript",
            "transcript_text": "The student asked a question.",
        },
    }])


# ---------------------------------------------------------------------------
# Processing stage metadata
# ---------------------------------------------------------------------------
def test_stage_labels_cover_required_states():
    for key in ("uploaded", "processing", "extracting_audio", "transcribing",
                "indexing", "completed", "failed"):
        assert key in PROCESSING_STAGE_LABELS
    assert stage_label("extracting_audio") == "Extracting Audio"
    assert stage_label(None) == ""
    assert stage_label("unknown_stage") == "Unknown Stage"


def test_stage_index_orders_pipeline():
    assert stage_index("uploaded") == 0
    assert stage_index("completed") == PROCESSING_STAGE_ORDER.index("completed")
    assert stage_index("failed") == -1
    assert stage_index(None) == -1


def test_describe_stages_from_empty_metadata_is_honest():
    info = describe_stages({})
    assert info["stage"] == ""
    assert info["label"] == ""
    assert info["history"] == []


def test_describe_stages_builds_history():
    info = describe_stages({
        "processing_stage": "indexing",
        "processing_stages": [
            {"stage": "uploaded", "at": "2026-01-01T00:00:00"},
            {"stage": "indexing", "at": "2026-01-01T00:00:05",
             "detail": "Embedding 3 chunks"},
            "not-a-dict",
            {"at": "missing-stage"},
        ],
    })
    assert info["stage"] == "indexing"
    assert info["label"] == "Indexing"
    assert len(info["history"]) == 2
    assert info["history"][1]["detail"] == "Embedding 3 chunks"


def test_record_processing_stage_is_additive_and_never_raises():
    """_record_processing_stage must not modify status or raise."""
    from src.courses.course_material_service import CourseMaterialService

    class _FakeStore:
        def __init__(self):
            self.updates = []

        def list_documents(self):
            return [{
                "doc_id": "d1",
                "metadata": {
                    "processing_stage": "processing",
                    "processing_stages": [
                        {"stage": "uploaded", "at": "2026-01-01T00:00:00"},
                        {"stage": "processing", "at": "2026-01-01T00:00:01"},
                    ],
                },
            }]

        def update_document_metadata(self, doc_id, updates):
            self.updates.append((doc_id, updates))

    service = CourseMaterialService.__new__(CourseMaterialService)
    service.vector_store = _FakeStore()

    service._record_processing_stage("d1", "transcribing", detail="2 segments")
    service._record_processing_stage("missing-doc", "failed", detail="boom")

    assert len(service.vector_store.updates) == 1
    doc_id, updates = service.vector_store.updates[0]
    assert doc_id == "d1"
    assert updates["processing_stage"] == "transcribing"
    assert updates["processing_stage_label"] == "Transcribing"
    # Full history preserved (append-only).
    stages = [e["stage"] for e in updates["processing_stages"]]
    assert stages == ["uploaded", "processing", "transcribing"]
    # Stage metadata never touches status/approval fields.
    assert "status" not in updates
    assert "governance_status" not in updates
