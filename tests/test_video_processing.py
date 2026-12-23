from pathlib import Path
import sys
from types import SimpleNamespace

from src.generation.rag import RAGGenerator
from src.video_processing import video_processor
from src.video_processing.video_processor import VideoProcessor


def test_video_transcription_uses_bounded_segments_and_absolute_timestamps(
    tmp_path, monkeypatch
):
    video_path = tmp_path / "lesson.mp4"
    video_path.write_bytes(b"video")
    processor = VideoProcessor()
    calls = []

    class FakeModel:
        def transcribe(self, audio_path, **kwargs):
            calls.append((Path(audio_path).name, kwargs))
            return (
                [SimpleNamespace(start=8.0, end=9.0, text="A spoken sentence.")],
                SimpleNamespace(language="en"),
            )

    def extract_audio(video, output, start, duration):
        Path(output).write_bytes(b"audio")
        calls.append((start, duration))
        return True

    monkeypatch.setattr(video_processor, "TRANSCRIPTION_CHUNK_SECONDS", 10)
    monkeypatch.setattr(processor, "_get_video_duration", lambda _: 25.0)
    monkeypatch.setattr(processor, "_get_whisper_model", lambda: FakeModel())
    monkeypatch.setattr(processor, "_extract_audio_segment", extract_audio)
    monkeypatch.setattr(processor, "_extract_frames", lambda *args: [])

    chunks = processor.process_video(str(video_path))

    assert len(chunks) == 1
    transcript = chunks[0]
    assert transcript.metadata["transcript_text"] == (
        "A spoken sentence. A spoken sentence. A spoken sentence."
    )
    assert transcript.metadata["video_timestamp_start"] == 8.0
    assert transcript.metadata["video_timestamp_end"] == 29.0
    assert transcript.metadata["timestamp_display"] == "00:00:08 - 00:00:29"
    assert transcript.metadata["evidence_origin"] == "transcript"
    assert [call for call in calls if isinstance(call[0], int)] == [
        (0, 10.0),
        (10, 10.0),
        (20, 5.0),
    ]
    assert all(
        options == {
            "beam_size": 1,
            "vad_filter": True,
            "condition_on_previous_text": False,
        }
        for audio_name, options in calls
        if isinstance(audio_name, str)
    )


def test_video_frame_ocr_is_searchable_with_its_timestamp(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from src.image_processing.ocr_processor import OCRProcessor

    video_path = tmp_path / "lesson.mp4"
    frame_path = tmp_path / "frame.jpg"
    video_path.write_bytes(b"video")
    frame_path.write_bytes(b"frame")
    processor = VideoProcessor()

    class SilentModel:
        def transcribe(self, _audio_path, **_kwargs):
            return ([], SimpleNamespace(language="en"))

    monkeypatch.setattr(processor, "_get_video_duration", lambda _: 10.0)
    monkeypatch.setattr(processor, "_get_whisper_model", lambda: SilentModel())
    monkeypatch.setattr(
        processor,
        "_extract_audio_segment",
        lambda _video, output, _start, _duration: Path(output).write_bytes(b"audio") > 0,
    )
    monkeypatch.setattr(
        processor, "_extract_frames", lambda *_args: [(6.0, str(frame_path))]
    )
    monkeypatch.setattr(
        OCRProcessor,
        "process_image",
        lambda _self, _path: [SimpleNamespace(metadata={
            "ocr_text": "Question: why?",
            "visual_description": None,
        })],
    )

    chunks = processor.process_video(str(video_path))
    frame_chunk = next(
        chunk for chunk in chunks
        if chunk.metadata.get("source_type_detail") == "video_frame_analysis"
    )

    assert "Question: why?" in frame_chunk.content
    assert frame_chunk.metadata["timestamp_display"] == "00:00:06"
    assert frame_chunk.metadata["video_timestamp_start"] == 6.0
    assert frame_chunk.metadata["ocr_text"] == "Question: why?"


def test_transcript_citation_contains_timestamp_and_extracted_text():
    chunk = {
        "id": "video-chunk",
        "score": 0.9,
        "content": "[Video: lesson.mp4] [00:01:02 - 00:01:08]\nA spoken sentence.",
        "citation": {
            "source_file": "lesson.mp4",
            "source_type": "mp4",
            "page_number": None,
            "chunk_index": 0,
        },
        "metadata": {
            "source_type_detail": "video",
            "evidence_origin": "transcript",
            "video_timestamp_start": 62.0,
            "video_timestamp_end": 68.0,
            "timestamp_display": "00:01:02 - 00:01:08",
            "transcript_text": "A spoken sentence.",
        },
    }

    context, sources = RAGGenerator._format_context_with_citations(
        None, [chunk], 5, 4000
    )

    assert "A spoken sentence." in context
    assert sources[0]["location"] == "Time 00:01:02 - 00:01:08"
    assert sources[0]["transcript_text"] == "A spoken sentence."
    from ui.pages.ai_workspace import _citations_from_sources

    citation = _citations_from_sources(sources)[0]
    assert citation.startswith("[1] ")
    # Citation format uses "Time:" with colon
    assert "| Time:" in citation
    assert "A spoken sentence." in citation


def test_low_memory_error_has_recovery_guidance():
    message = video_processor._friendly_transcription_error(
        RuntimeError("Unable to allocate memory for audio buffer")
    )

    assert "WHISPER_MODEL_SIZE=tiny" in message
    assert "WHISPER_CPU_THREADS=1" in message


def test_video_whisper_uses_configured_huggingface_cache(tmp_path, monkeypatch):
    cache_path = tmp_path / "huggingface" / "hub"
    calls = []

    def fake_whisper_model(*args, **kwargs):
        calls.append((args, kwargs))
        return object()

    monkeypatch.setenv("HF_HUB_CACHE", str(cache_path))
    monkeypatch.setitem(
        sys.modules,
        "faster_whisper",
        SimpleNamespace(WhisperModel=fake_whisper_model),
    )

    model = VideoProcessor()._get_whisper_model()

    assert model is not None
    assert calls[0][1]["download_root"] == str(cache_path)


def test_video_extensions_are_shown_as_videos_and_supported():
    from ui.pages.my_learning import _media_type_badge

    assert _media_type_badge("mp4") == ("secondary", "Video")
    assert _media_type_badge("video") == ("secondary", "Video")


def test_reprocess_video_reimports_the_existing_file(tmp_path):
    from src.courses.course_material_service import CourseMaterialService

    video_path = tmp_path / "lesson.mp4"
    video_path.write_bytes(b"original video bytes")
    document = {
        "doc_id": "doc-1",
        "course_id": "course-1",
        "filename": "lesson.mp4",
    }
    service = CourseMaterialService.__new__(CourseMaterialService)
    service._get_document = lambda _: document
    service._resolve_file_path = lambda _: video_path
    service.vector_store = SimpleNamespace(
        consistency_check=lambda: {"consistent": True}
    )
    deleted = []
    imported = []
    service.delete_material = lambda doc_id, course_id: deleted.append(
        (doc_id, course_id)
    )
    service.import_document = lambda filename, content, course_id: imported.append(
        (filename, content, course_id)
    ) or {"status": "ready"}

    result = service.reprocess_video("doc-1", "course-1")

    assert result == {"status": "ready"}
    assert deleted == [("doc-1", "course-1")]
    assert imported == [("lesson.mp4", b"original video bytes", "course-1")]
