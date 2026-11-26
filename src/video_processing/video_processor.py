"""Video processing for AI Cognitive Partner V2.

Pipeline:
1. Extract audio using FFmpeg.
2. Transcribe speech using faster-whisper.
3. Preserve timestamps.
4. Split transcripts into meaningful segments.
5. Extract representative video frames.
"""

import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

from src.document_processing.doc_processor import DocumentChunk

logger = logging.getLogger(__name__)


def _friendly_transcription_error(exc: Exception) -> str:
    """Turn low-level model/runtime errors into an actionable message."""
    text = str(exc).lower()
    if any(token in text for token in ("memory", "mkl_malloc", "alloc", "out of memory")):
        return (
            "Audio transcription is unavailable on this device (insufficient memory). "
            "The video was saved with metadata only; upload a text transcript to make it searchable."
        )
    return f"Audio transcription failed: {exc}"


def _find_ffmpeg() -> Optional[str]:
    """Return the absolute path of the bundled FFmpeg binary when available."""
    import shutil
    found = shutil.which("ffmpeg") or shutil.which("ffmpeg.exe")
    if found:
        return found
    from pathlib import Path as _Path
    bundled = _Path(__file__).resolve().parents[2] / "bin" / "ffmpeg"
    for candidate in (bundled / "ffmpeg.exe", bundled / "ffmpeg"):
        if candidate.exists():
            return str(candidate)
    return None


def _find_ffprobe() -> Optional[str]:
    """Return the absolute path of the bundled FFprobe binary when available."""
    import shutil
    found = shutil.which("ffprobe") or shutil.which("ffprobe.exe")
    if found:
        return found
    from pathlib import Path as _Path
    bundled = _Path(__file__).resolve().parents[2] / "bin" / "ffmpeg"
    for candidate in (bundled / "ffprobe.exe", bundled / "ffprobe"):
        if candidate.exists():
            return str(candidate)
    return None


class VideoProcessor:
    def __init__(self, whisper_model_size: Optional[str] = None,
                 frame_interval_seconds: int = 30,
                 max_frames: int = 10):
        # "tiny" needs far less RAM than "base"/"small" on low-memory machines.
        self.whisper_model_size = whisper_model_size or os.getenv("WHISPER_MODEL_SIZE", "tiny")
        self.frame_interval_seconds = frame_interval_seconds
        self.max_frames = max_frames
        self._whisper_model = None
        self._whisper_failed = False

    def _get_whisper_model(self):
        if self._whisper_model is None and not self._whisper_failed:
            try:
                from faster_whisper import WhisperModel
                logger.info(f"Loading Whisper model: {self.whisper_model_size}")
                self._whisper_model = WhisperModel(
                    self.whisper_model_size,
                    device=os.getenv("WHISPER_DEVICE", "cpu"),
                    compute_type=os.getenv("WHISPER_COMPUTE_TYPE", "int8"),
                )
                logger.info("Whisper model loaded")
            except ImportError:
                logger.error("faster-whisper not installed. Install with: pip install faster-whisper")
                self._whisper_failed = True
                raise
            except Exception as exc:
                # Cache the failure so every subsequent video does not retry
                # a model that cannot be allocated on this machine.
                logger.error(f"Whisper model could not be loaded: {exc}")
                self._whisper_failed = True
                self._whisper_model = None
        return self._whisper_model

    def _extract_audio(self, video_path: str, output_path: str) -> bool:
        """Extract audio from video using FFmpeg."""
        ffmpeg_bin = _find_ffmpeg()
        if not ffmpeg_bin:
            logger.error("FFmpeg binary not found. Install FFmpeg and add to PATH.")
            return False
        try:
            cmd = [
                ffmpeg_bin, "-i", video_path,
                "-vn", "-acodec", "pcm_s16le",
                "-ar", "16000", "-ac", "1",
                "-y", output_path,
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            if result.returncode != 0:
                logger.error(f"FFmpeg audio extraction failed: {result.stderr}")
                return False
            return os.path.exists(output_path)
        except Exception as e:
            logger.error(f"Audio extraction error: {e}")
            return False

    def _get_video_duration(self, video_path: str) -> Optional[float]:
        """Get video duration in seconds using FFmpeg."""
        ffprobe_bin = _find_ffprobe()
        if not ffprobe_bin:
            return None
        try:
            cmd = [
                ffprobe_bin, "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                video_path,
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if result.returncode == 0:
                return float(result.stdout.strip())
        except Exception:
            pass
        return None

    def _format_timestamp(self, seconds: float) -> str:
        """Format seconds as HH:MM:SS."""
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = int(seconds % 60)
        return f"{h:02d}:{m:02d}:{s:02d}"

    def _extract_frames(self, video_path: str, output_dir: str,
                        duration: Optional[float]) -> List[Tuple[float, str]]:
        """Extract representative frames at intervals."""
        frames = []
        if duration is None or duration <= 0:
            return frames

        interval = max(self.frame_interval_seconds, duration / self.max_frames)
        timestamps = []
        t = 0
        while t < duration and len(timestamps) < self.max_frames:
            timestamps.append(t)
            t += interval

        for ts in timestamps:
            frame_path = os.path.join(output_dir, f"frame_{self._format_timestamp(ts).replace(':', '')}.jpg")
            try:
                cmd = [
                    _find_ffmpeg(), "-ss", str(ts), "-i", video_path,
                    "-frames:v", "1", "-q:v", "2",
                    "-y", frame_path,
                ]
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
                if result.returncode == 0 and os.path.exists(frame_path):
                    frames.append((ts, frame_path))
            except Exception as e:
                logger.warning(f"Frame extraction failed at {ts}s: {e}")

        return frames

    def process_video(self, file_path: str) -> List[DocumentChunk]:
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        logger.info(f"Processing video: {file_path.name}")
        chunks = []

        # Get video duration
        duration = self._get_video_duration(str(file_path))
        logger.info(f"Video duration: {duration}s")

        # Extract audio
        audio_path = os.path.join(tempfile.gettempdir(), f"{file_path.stem}_audio.wav")
        if not self._extract_audio(str(file_path), audio_path):
            logger.error("Audio extraction failed")
            # Return metadata-only chunk
            chunk = DocumentChunk(
                content=f"[Video: {file_path.name}] Duration: {duration}s. Audio extraction failed.",
                source_file=file_path.name,
                source_type="video",
                page_number=None,
                chunk_index=0,
                metadata={
                    "video_duration": duration,
                    "audio_extracted": False,
                    "source_type_detail": "video",
                    "evidence_origin": "metadata_only",
                    "media_type": "video",
                },
            )
            return [chunk]

        # Transcribe
        try:
            model = self._get_whisper_model()
            if model is None:
                raise RuntimeError(
                    "Speech-to-text model is unavailable on this device (memory limit)."
                )
            segments, info = model.transcribe(audio_path, beam_size=5)

            segment_list = []
            for segment in segments:
                segment_list.append({
                    "start": segment.start,
                    "end": segment.end,
                    "text": segment.text.strip(),
                })

            logger.info(f"Transcribed {len(segment_list)} segments")

            # Create chunks from transcript segments
            # Group segments into chunks of ~30 seconds or ~500 chars
            current_text = []
            current_start = None
            current_end = None
            chunk_index = 0

            for seg in segment_list:
                if current_start is None:
                    current_start = seg["start"]
                current_end = seg["end"]
                current_text.append(seg["text"])

                # Check if we should create a chunk
                combined = " ".join(current_text)
                if len(combined) > 500 or (current_end - current_start) > 30:
                    timestamp_str = f"{self._format_timestamp(current_start)} - {self._format_timestamp(current_end)}"
                    content = f"[Video: {file_path.name}] [{timestamp_str}]\n{combined}"
                    chunk = DocumentChunk(
                        content=content,
                        source_file=file_path.name,
                        source_type="video",
                        page_number=None,
                        chunk_index=chunk_index,
                        metadata={
                            "video_timestamp_start": current_start,
                            "video_timestamp_end": current_end,
                            "timestamp_display": timestamp_str,
                            "transcript_text": combined,
                            "source_type_detail": "video",
                            "evidence_origin": "transcript",
                            "media_type": "video",
                        },
                    )
                    chunks.append(chunk)
                    chunk_index += 1
                    current_text = []
                    current_start = None

            # Process remaining
            if current_text:
                combined = " ".join(current_text)
                if current_start is None:
                    current_start = segment_list[-1]["start"] if segment_list else 0
                    current_end = segment_list[-1]["end"] if segment_list else 0
                timestamp_str = f"{self._format_timestamp(current_start)} - {self._format_timestamp(current_end)}"
                content = f"[Video: {file_path.name}] [{timestamp_str}]\n{combined}"
                chunk = DocumentChunk(
                    content=content,
                    source_file=file_path.name,
                    source_type="video",
                    page_number=None,
                    chunk_index=chunk_index,
                    metadata={
                        "video_timestamp_start": current_start,
                        "video_timestamp_end": current_end,
                        "timestamp_display": timestamp_str,
                        "transcript_text": combined,
                        "source_type_detail": "video",
                    },
                )
                chunks.append(chunk)
                chunk_index += 1

        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            friendly = _friendly_transcription_error(e)
            chunk = DocumentChunk(
                content=f"[Video: {file_path.name}] {friendly}",
                source_file=file_path.name,
                source_type="video",
                page_number=None,
                chunk_index=0,
                metadata={
                    "video_duration": duration,
                    "transcription_error": str(e),
                    "transcription_message": friendly,
                    "source_type_detail": "video",
                    "evidence_origin": "metadata_only",
                    "media_type": "video",
                },
            )
            chunks.append(chunk)

        # Extract frames (optional, store metadata)
        try:
            frames_dir = os.path.join(tempfile.gettempdir(), f"{file_path.stem}_frames")
            os.makedirs(frames_dir, exist_ok=True)
            frames = self._extract_frames(str(file_path), frames_dir, duration)
            if frames:
                frame_info = "\n".join(
                    f"Frame at {self._format_timestamp(ts)}: {path}" for ts, path in frames
                )
                chunk = DocumentChunk(
                    content=f"[Video: {file_path.name}] Extracted frames:\n{frame_info}",
                    source_file=file_path.name,
                    source_type="video",
                    page_number=None,
                    chunk_index=chunk_index,
                    metadata={
                        "frame_timestamps": [ts for ts, _ in frames],
                        "frame_paths": [p for _, p in frames],
                        "source_type_detail": "video_frame",
                        "evidence_origin": "extracted_frame",
                        "media_type": "video",
                    },
                )
                chunks.append(chunk)
        except Exception as e:
            logger.warning(f"Frame extraction failed: {e}")

        # Clean up audio file
        try:
            if os.path.exists(audio_path):
                os.unlink(audio_path)
        except Exception:
            pass

        logger.info(f"Processed video: {len(chunks)} chunks")
        return chunks

    def is_ffmpeg_available(self) -> bool:
        ffmpeg_bin = _find_ffmpeg()
        if not ffmpeg_bin:
            return False
        try:
            subprocess.run([ffmpeg_bin, "-version"], capture_output=True, timeout=10)
            return True
        except Exception:
            return False

    def is_whisper_available(self) -> bool:
        try:
            import faster_whisper
            from faster_whisper import WhisperModel  # noqa: F401
            return _find_ffmpeg() is not None
        except Exception:
            return False