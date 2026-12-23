"""Audio file processor for AI Cognitive Partner V2.

Extracts metadata from audio files (duration, format, etc.) and creates
searchable text chunks with timestamp information. Transcription requires
faster-whisper + FFmpeg; when unavailable, the processor stores metadata-only
chunks so the audio can still be referenced and played back.
"""

import hashlib
import logging
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.core.config import hf_hub_cache
from src.document_processing.doc_processor import DocumentChunk

logger = logging.getLogger(__name__)

AUDIO_EXTENSIONS = {
    ".mp3", ".wav", ".m4a", ".ogg", ".aac", ".webm",
    ".flac", ".opus", ".wma",
}


def _find_ffmpeg() -> Optional[str]:
    """Return the absolute path of the bundled FFmpeg binary when available."""
    found = shutil.which("ffmpeg") or shutil.which("ffmpeg.exe")
    if found:
        return found
    bundled = Path(__file__).resolve().parents[2] / "bin" / "ffmpeg"
    for candidate in (bundled / "ffmpeg.exe", bundled / "ffmpeg"):
        if candidate.exists() and os.access(str(candidate), os.X_OK):
            return str(candidate)
    return None


def _format_duration(seconds: Optional[float]) -> str:
    """Format seconds as HH:MM:SS."""
    if seconds is None:
        return "N/A"
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _get_audio_duration(file_path: str) -> Optional[float]:
    """Best-effort audio duration using stdlib only.

    For WAV files, we can parse the header directly. For other formats,
    duration is estimated from file size or left unknown.
    """
    try:
        path = Path(file_path)
        ext = path.suffix.lower()
        if ext == ".wav":
            with open(path, "rb") as f:
                riff = f.read(12)
                if riff[:4] == b"RIFF" and riff[8:12] == b"WAVE":
                    while True:
                        chunk_header = f.read(8)
                        if len(chunk_header) < 8:
                            break
                        chunk_id = chunk_header[:4]
                        chunk_size = int.from_bytes(chunk_header[4:8], "little")
                        if chunk_id == b"fmt ":
                            fmt_data = f.read(min(chunk_size, 16))
                            if len(fmt_data) >= 16:
                                audio_format = int.from_bytes(fmt_data[0:2], "little")
                                channels = int.from_bytes(fmt_data[2:4], "little")
                                sample_rate = int.from_bytes(fmt_data[4:8], "little")
                                byte_rate = int.from_bytes(fmt_data[8:12], "little")
                                if byte_rate > 0:
                                    f.seek(12)
                                    while True:
                                        ch = f.read(8)
                                        if len(ch) < 8:
                                            break
                                        if ch[:4] == b"data":
                                            data_size = int.from_bytes(ch[4:8], "little")
                                            return data_size / byte_rate
                                        f.seek(chunk_size, 1)
        size = path.stat().st_size
        if ext == ".mp3":
            return size / 16000
        if ext == ".m4a":
            return size / 12000
        if ext == ".ogg":
            return size / 10000
    except Exception as exc:
        logger.warning("Could not determine audio duration for %s: %s", file_path, exc)
    return None


class AudioProcessor:
    """Process audio files into DocumentChunk objects with metadata."""

    def __init__(self, language: Optional[str] = None) -> None:
        self._whisper_model = None
        self._whisper_initialized = False
        # Auto-detection on short recordings frequently picks a random
        # language (e.g. Korean). Callers can force the spoken language.
        self.language = (language or os.getenv("WHISPER_LANGUAGE") or "").strip() or None

    # ------------------------------------------------------------------
    # Transcription via faster-whisper (FFmpeg required for audio decoding)
    # ------------------------------------------------------------------
    def is_transcription_available(self) -> bool:
        """Return True when faster-whisper and a usable FFmpeg binary exist."""
        try:
            from faster_whisper import WhisperModel  # noqa: F401
        except Exception:
            return False
        return _find_ffmpeg() is not None

    def _get_whisper_model(self):
        if not self._whisper_initialized:
            try:
                from faster_whisper import WhisperModel
                model_size = os.getenv("WHISPER_MODEL_SIZE", "tiny")
                device = os.getenv("WHISPER_DEVICE", "cpu")
                compute_type = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
                self._whisper_model = WhisperModel(
                    model_size,
                    device=device,
                    compute_type=compute_type,
                    download_root=hf_hub_cache(),
                )
                self._whisper_initialized = True
            except Exception as exc:
                logger.error(f"faster-whisper initialization failed: {exc}")
                self._whisper_initialized = True
                self._whisper_model = None
        return self._whisper_model

    def transcribe(self, file_path: str) -> Optional[List[Dict[str, Any]]]:
        """Transcribe an audio file to text with segment timestamps.

        Returns a list of segments: {"start": float, "end": float, "text": str}.
        Returns None when transcription is unavailable or fails.
        """
        if not self.is_transcription_available():
            return None
        model = self._get_whisper_model()
        if model is None:
            return None
        try:
            transcribe_kwargs = {"beam_size": 1, "vad_filter": True}
            if self.language:
                transcribe_kwargs["language"] = self.language
            segments, info = model.transcribe(str(file_path), **transcribe_kwargs)
            result: List[Dict[str, Any]] = []
            for segment in segments:
                text = (getattr(segment, "text", "") or "").strip()
                if not text:
                    continue
                result.append({
                    "start": float(getattr(segment, "start", 0.0) or 0.0),
                    "end": float(getattr(segment, "end", 0.0) or 0.0),
                    "text": text,
                })
            if not result:
                return None
            language = getattr(info, "language", None) if info is not None else None
            logger.info(
                f"Transcribed {len(result)} segments from {file_path} (language={language or 'auto'})"
            )
            return result
        except Exception as exc:
            logger.error(f"Transcription failed for {file_path}: {exc}")
            return None

    # ------------------------------------------------------------------
    # Audio -> DocumentChunks
    # ------------------------------------------------------------------
    def process_audio(self, file_path: str) -> List[DocumentChunk]:
        """Extract metadata (and optional speech segments) from an audio file.

        When faster-whisper + FFmpeg are available, the audio is transcribed
        into timestamped text segments, one DocumentChunk per segment so the
        AI can cite exact timestamps. Otherwise a metadata-only chunk is created.
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        ext = file_path.suffix.lower()
        if ext not in AUDIO_EXTENSIONS:
            raise ValueError(f"Unsupported audio format: {ext}")

        duration = _get_audio_duration(str(file_path))
        file_size = file_path.stat().st_size
        content_hash = hashlib.sha256(file_path.read_bytes()).hexdigest()[:16]

        timestamp_str = _format_duration(duration)
        transcription = self.transcribe(str(file_path))
        segments = transcription if transcription else []

        if segments:
            chunks: List[DocumentChunk] = []
            for idx, seg in enumerate(segments):
                seg_text = (
                    f"[Audio: {file_path.name}] "
                    f"[{_format_duration(seg['start'])} - {_format_duration(seg['end'])}] "
                    f"{seg['text']}"
                )
                chunks.append(DocumentChunk(
                    content=seg_text,
                    source_file=file_path.name,
                    source_type="audio",
                    page_number=None,
                    chunk_index=idx,
                    start_char=None,
                    end_char=None,
                    metadata={
                        "audio_duration": duration,
                        "duration_display": timestamp_str,
                        "file_size": file_size,
                        "source_type_detail": "audio",
                        "evidence_origin": "audio_transcription",
                        "media_type": "audio",
                        "content_hash": content_hash,
                        "timestamp_display": f"{_format_duration(seg['start'])} - {_format_duration(seg['end'])}",
                        "audio_timestamp_start": seg["start"],
                        "audio_timestamp_end": seg["end"],
                        "transcript_text": seg["text"],
                        "transcription_available": True,
                        "language": "auto",
                    },
                ))
            return chunks

        content = (
            f"[Audio: {file_path.name}] "
            f"[{timestamp_str}] "
            f"File size: {file_size / 1024:.1f} KB. "
            f"Automatic speech transcription is not yet available "
            f"(requires FFmpeg and faster-whisper). "
            f"The student can listen to the audio file directly from the student interface."
        )
        return [DocumentChunk(
            content=content,
            source_file=file_path.name,
            source_type="audio",
            page_number=None,
            chunk_index=0,
            start_char=None,
            end_char=None,
            metadata={
                "audio_duration": duration,
                "duration_display": timestamp_str,
                "file_size": file_size,
                "source_type_detail": "audio",
                "evidence_origin": "audio_metadata",
                "media_type": "audio",
                "content_hash": content_hash,
                "timestamp_display": timestamp_str,
                "transcription_available": False,
            },
        )]

    def is_supported(self, file_path: str) -> bool:
        return Path(file_path).suffix.lower() in AUDIO_EXTENSIONS
