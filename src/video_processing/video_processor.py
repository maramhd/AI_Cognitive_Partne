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

from src.core.config import hf_hub_cache
from src.document_processing.doc_processor import DocumentChunk

logger = logging.getLogger(__name__)

TRANSCRIPTION_CHUNK_SECONDS = 300


def _friendly_transcription_error(exc: Exception) -> str:
    """Turn low-level model/runtime errors into an actionable message."""
    text = str(exc).lower()
    if any(token in text for token in ("memory", "mkl_malloc", "alloc", "out of memory")):
        return (
            "Speech transcription could not allocate enough memory. The video was "
            "saved without searchable speech. Try WHISPER_MODEL_SIZE=tiny and "
            "WHISPER_CPU_THREADS=1, then retry transcription."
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
        self._whisper_error: Optional[Exception] = None

    def _get_whisper_model(self):
        if self._whisper_model is None and not self._whisper_failed:
            try:
                from faster_whisper import WhisperModel
                logger.info(f"Loading Whisper model: {self.whisper_model_size}")
                self._whisper_model = WhisperModel(
                    self.whisper_model_size,
                    device=os.getenv("WHISPER_DEVICE", "cpu"),
                    compute_type=os.getenv("WHISPER_COMPUTE_TYPE", "int8"),
                    cpu_threads=max(1, int(os.getenv("WHISPER_CPU_THREADS", "2"))),
                    num_workers=1,
                    download_root=hf_hub_cache(),
                )
                logger.info("Whisper model loaded")
            except ImportError:
                logger.error("faster-whisper not installed. Install with: pip install faster-whisper")
                self._whisper_failed = True
                raise
            except Exception as exc:
                logger.error(f"Whisper model could not be loaded: {exc}")
                self._whisper_failed = True
                self._whisper_error = exc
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

    def _extract_audio_segment(
        self,
        video_path: str,
        output_path: str,
        start_seconds: float,
        duration_seconds: float,
    ) -> bool:
        """Extract a bounded audio segment to avoid loading a whole video in RAM."""
        ffmpeg_bin = _find_ffmpeg()
        if not ffmpeg_bin:
            logger.error("FFmpeg binary not found. Install FFmpeg and add to PATH.")
            return False
        try:
            result = subprocess.run(
                [
                    ffmpeg_bin,
                    "-ss", str(start_seconds),
                    "-i", video_path,
                    "-t", str(duration_seconds),
                    "-vn",
                    "-acodec", "pcm_s16le",
                    "-ar", "16000",
                    "-ac", "1",
                    "-y", output_path,
                ],
                capture_output=True,
                text=True,
                timeout=300,
            )
            if result.returncode != 0:
                logger.error(
                    "FFmpeg audio segment extraction failed at %.1fs: %s",
                    start_seconds,
                    result.stderr,
                )
                return False
            return os.path.exists(output_path)
        except Exception as exc:
            logger.error("Audio segment extraction error at %.1fs: %s", start_seconds, exc)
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
        chunks: List[DocumentChunk] = []
        duration = self._get_video_duration(str(file_path))
        logger.info(f"Video duration: {duration}s")
        if duration is None or duration <= 0:
            chunks.append(self._transcription_status_chunk(
                file_path.name, None,
                "Could not determine video duration; speech was not transcribed.",
                "duration_unavailable",
            ))
        else:
            try:
                model = self._get_whisper_model()
                if model is None:
                    if self._whisper_error:
                        raise RuntimeError(
                            f"Could not initialize the speech model: {self._whisper_error}"
                        ) from self._whisper_error
                    raise RuntimeError("The speech-to-text model is unavailable.")

                segment_list = []
                with tempfile.TemporaryDirectory(prefix="acp_video_audio_") as temp_dir:
                    for start in range(0, int(duration + 1), TRANSCRIPTION_CHUNK_SECONDS):
                        segment_duration = min(
                            TRANSCRIPTION_CHUNK_SECONDS, duration - start
                        )
                        if segment_duration <= 0:
                            continue
                        audio_path = os.path.join(temp_dir, f"audio_{start:010d}.wav")
                        if not self._extract_audio_segment(
                            str(file_path), audio_path, start, segment_duration
                        ):
                            raise RuntimeError(
                                f"Could not extract audio near {self._format_timestamp(start)}."
                            )
                        segments, _ = model.transcribe(
                            audio_path,
                            beam_size=1,
                            vad_filter=True,
                            condition_on_previous_text=False,
                        )
                        for segment in segments:
                            text = (getattr(segment, "text", "") or "").strip()
                            if not text:
                                continue
                            segment_list.append({
                                "start": float(segment.start) + start,
                                "end": float(segment.end) + start,
                                "text": text,
                            })

                logger.info("Transcribed %s segments", len(segment_list))
                chunks.extend(self._build_transcript_chunks(file_path.name, segment_list))
                if not chunks:
                    chunks.append(self._transcription_status_chunk(
                        file_path.name, duration,
                        "No speech was detected in this video.",
                        "no_speech_detected",
                    ))
            except Exception as exc:
                logger.error("Transcription failed: %s", exc)
                friendly = _friendly_transcription_error(exc)
                chunks.append(self._transcription_status_chunk(
                    file_path.name, duration, friendly, "metadata_only", exc
                ))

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
                    chunk_index=len(chunks),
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

        logger.info(f"Processed video: {len(chunks)} chunks")
        return chunks

    def _build_transcript_chunks(
        self, filename: str, segments: List[Dict[str, Any]]
    ) -> List[DocumentChunk]:
        """Group nearby transcript segments while retaining absolute timestamps."""
        chunks: List[DocumentChunk] = []
        current_segments: List[Dict[str, Any]] = []

        def append_chunk() -> None:
            if not current_segments:
                return
            start = current_segments[0]["start"]
            end = current_segments[-1]["end"]
            transcript = " ".join(item["text"] for item in current_segments)
            timestamp = (
                f"{self._format_timestamp(start)} - {self._format_timestamp(end)}"
            )
            chunks.append(DocumentChunk(
                content=f"[Video: {filename}] [{timestamp}]\n{transcript}",
                source_file=filename,
                source_type="video",
                page_number=None,
                chunk_index=len(chunks),
                metadata={
                    "video_timestamp_start": start,
                    "video_timestamp_end": end,
                    "timestamp_display": timestamp,
                    "transcript_text": transcript,
                    "source_type_detail": "video",
                    "evidence_origin": "transcript",
                    "media_type": "video",
                },
            ))
            current_segments.clear()

        for segment in segments:
            text = str(segment.get("text") or "").strip()
            if not text:
                continue
            if current_segments:
                proposed_text = " ".join(
                    [item["text"] for item in current_segments] + [text]
                )
                proposed_duration = segment["end"] - current_segments[0]["start"]
                if len(proposed_text) > 500 or proposed_duration > 30:
                    append_chunk()
            current_segments.append({
                "start": float(segment["start"]),
                "end": float(segment["end"]),
                "text": text,
            })
        append_chunk()
        return chunks

    def _transcription_status_chunk(
        self,
        filename: str,
        duration: Optional[float],
        message: str,
        evidence_origin: str,
        error: Optional[Exception] = None,
    ) -> DocumentChunk:
        metadata = {
            "video_duration": duration,
            "transcription_message": message,
            "source_type_detail": "video",
            "evidence_origin": evidence_origin,
            "media_type": "video",
        }
        if error is not None:
            metadata["transcription_error"] = str(error)
        return DocumentChunk(
            content=f"[Video: {filename}] {message}",
            source_file=filename,
            source_type="video",
            page_number=None,
            chunk_index=0,
            metadata=metadata,
        )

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