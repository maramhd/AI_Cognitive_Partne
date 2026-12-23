"""Audio recording service for student voice notes.

Manages storage, retrieval, and metadata of audio recordings uploaded or
recorded by students/teachers. Recordings are stored as files on disk with
metadata in SQLite. Supports playback in the AI workspace similar to
NotebookLM audio notes.

Tables:
  audio_recordings - one row per audio recording.
"""
import hashlib
import logging
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def _conn(db_path: str):
    import sqlite3
    c = sqlite3.connect(db_path, timeout=30)
    c.row_factory = sqlite3.Row
    return c


def ensure_audio_tables(db_path: str) -> None:
    """Create the audio_recordings table if it does not exist.
    Safe: only CREATE TABLE IF NOT EXISTS. No data modification.

    Also adds new columns (``concept_id``, ``concept_name``, ``activity_kind``,
    ``feedback``, ``transcript_status``) when missing via guarded ALTERs so
    existing rows are never touched.
    """
    import sqlite3
    conn = _conn(db_path)
    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS audio_recordings (
                recording_id TEXT PRIMARY KEY,
                course_id TEXT NOT NULL,
                student_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                stored_path TEXT NOT NULL,
                file_hash TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                duration_seconds REAL,
                mime_type TEXT NOT NULL DEFAULT 'audio/webm',
                transcript TEXT,
                status TEXT NOT NULL DEFAULT 'uploaded',
                created_at TEXT NOT NULL,
                FOREIGN KEY (course_id) REFERENCES courses(course_id)
            )
        """)
        # Additive columns for the structured learning-activity flow.
        existing = {
            row[1] for row in conn.execute("PRAGMA table_info(audio_recordings)")
        }
        for column_ddl in (
            "ALTER TABLE audio_recordings ADD COLUMN concept_id TEXT",
            "ALTER TABLE audio_recordings ADD COLUMN concept_name TEXT",
            "ALTER TABLE audio_recordings ADD COLUMN activity_kind TEXT",
            "ALTER TABLE audio_recordings ADD COLUMN feedback TEXT",
            "ALTER TABLE audio_recordings ADD COLUMN transcript_status TEXT",
        ):
            column_name = column_ddl.split("ADD COLUMN")[1].split()[0]
            if column_name not in existing:
                conn.execute(column_ddl)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_audio_course "
            "ON audio_recordings(course_id, created_at DESC)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_audio_student "
            "ON audio_recordings(student_id)"
        )
        conn.commit()
        logger.info("audio_recordings table ensured.")
    finally:
        conn.close()


def store_audio_recording(
    db_path: str,
    course_id: str,
    student_id: str,
    filename: str,
    content: bytes,
    mime_type: str = "audio/webm",
    duration_seconds: Optional[float] = None,
) -> str:
    """Store an audio recording file and return its recording_id.

    Args:
        db_path: Path to the SQLite database.
        course_id: Target course ID.
        student_id: ID of the student who recorded/uploaded.
        filename: Original filename.
        content: Raw audio bytes.
        mime_type: MIME type of the audio.
        duration_seconds: Optional duration in seconds.

    Returns:
        The new recording_id.

    Raises:
        ValueError: If required fields are missing.
    """
    if not course_id or not str(course_id).strip():
        raise ValueError("course_id is required.")
    if not student_id or not str(student_id).strip():
        raise ValueError("student_id is required.")
    if not filename or not str(filename).strip():
        raise ValueError("filename is required.")
    if not content:
        raise ValueError("audio content is required.")

    recording_id = str(uuid.uuid4())
    file_hash = hashlib.sha256(content).hexdigest()
    now = datetime.now().isoformat()

    # Persist file to disk under course storage directory
    from src.courses.course_material_service import CourseMaterialService
    # Use a relative storage path under course_materials/audio/<course_key>/<recording_id>/
    course_key = hashlib.sha256(course_id.encode("utf-8")).hexdigest()[:24]
    data_dir = Path(db_path).resolve().parent  # data/ directory
    relative_path = (
        Path("course_materials")
        / "audio"
        / course_key
        / recording_id
        / filename
    )
    destination = (data_dir / relative_path).resolve()
    try:
        destination.relative_to(data_dir)
    except ValueError as error:
        raise ValueError("Audio storage path escaped the data directory.") from error
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_name(destination.name + ".tmp")
    temporary_path.write_bytes(content)
    os.replace(temporary_path, destination)

    conn = _conn(db_path)
    try:
        conn.execute(
            """INSERT INTO audio_recordings
               (recording_id, course_id, student_id, filename, stored_path,
                file_hash, file_size, duration_seconds, mime_type, status, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                recording_id,
                course_id,
                student_id,
                filename.strip(),
                relative_path.as_posix(),
                file_hash,
                len(content),
                duration_seconds,
                mime_type,
                "uploaded",
                now,
            ),
        )
        conn.commit()
        logger.info(
            "Audio recording stored: id=%s course=%s student=%s file=%s size=%s",
            recording_id, course_id, student_id, filename, len(content),
        )
        return recording_id
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def list_audio_recordings(
    db_path: str,
    course_id: str,
    student_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """List audio recordings for a course, optionally filtered by student."""
    conn = _conn(db_path)
    try:
        if student_id:
            rows = conn.execute(
                """SELECT * FROM audio_recordings
                   WHERE course_id = ? AND student_id = ?
                   ORDER BY created_at DESC""",
                (course_id, student_id),
            ).fetchall()
        else:
            rows = conn.execute(
                """SELECT * FROM audio_recordings
                   WHERE course_id = ?
                   ORDER BY created_at DESC""",
                (course_id,),
            ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_audio_recording(
    db_path: str,
    recording_id: str,
) -> Optional[Dict[str, Any]]:
    """Return a single audio recording by ID."""
    conn = _conn(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM audio_recordings WHERE recording_id = ?",
            (recording_id,),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def read_audio_file(
    db_path: str,
    recording_id: str,
    student_id: str,
    course_id: str,
) -> Optional[bytes]:
    """Read the stored audio file bytes if the student has access."""
    recording = get_audio_recording(db_path, recording_id)
    if not recording:
        return None
    if recording["course_id"] != course_id or recording["student_id"] != student_id:
        return None
    data_dir = Path(db_path).resolve().parent
    relative_path = recording.get("stored_path")
    if not relative_path:
        return None
    try:
        relative = Path(relative_path)
        if relative.is_absolute() or ".." in relative.parts:
            return None
        resolved = (data_dir / relative).resolve()
        resolved.relative_to(data_dir)
    except (ValueError, OSError):
        return None
    if not resolved.is_file():
        return None
    return resolved.read_bytes()


def delete_audio_recording(
    db_path: str,
    recording_id: str,
    student_id: str,
    course_id: str,
) -> bool:
    """Delete an audio recording if owned by the student in the course."""
    recording = get_audio_recording(db_path, recording_id)
    if not recording:
        return False
    if recording["course_id"] != course_id or recording["student_id"] != student_id:
        return False
    # Delete file from disk
    data_dir = Path(db_path).resolve().parent
    relative_path = recording.get("stored_path")
    if relative_path:
        try:
            relative = Path(relative_path)
            if not relative.is_absolute() and ".." not in relative.parts:
                resolved = (data_dir / relative).resolve()
                resolved.relative_to(data_dir)
                if resolved.is_file():
                    resolved.unlink()
        except (ValueError, OSError):
            pass
    # Delete row
    conn = _conn(db_path)
    try:
        cursor = conn.execute(
            "DELETE FROM audio_recordings WHERE recording_id = ?",
            (recording_id,),
        )
        conn.commit()
        return cursor.rowcount == 1
    finally:
        conn.close()


def update_audio_transcript(
    db_path: str,
    recording_id: str,
    transcript: Optional[str],
    transcript_status: str = "transcribed",
) -> bool:
    """Store (or correct) the transcript of a recording.

    ``transcript_status`` is one of: ``pending``, ``transcribing``,
    ``transcribed``, ``failed``, ``corrected``. Ownership is verified by
    the caller through :func:`get_audio_recording`; this helper only writes
    when the row exists.
    """
    conn = _conn(db_path)
    try:
        cursor = conn.execute(
            """UPDATE audio_recordings
               SET transcript = ?, transcript_status = ?,
                   status = CASE WHEN ? = 'transcribed' THEN 'completed'
                                 WHEN ? = 'failed' THEN 'failed'
                                 ELSE status END
               WHERE recording_id = ?""",
            (transcript, transcript_status,
             transcript_status, transcript_status, recording_id),
        )
        conn.commit()
        return cursor.rowcount == 1
    finally:
        conn.close()


def update_audio_learning_metadata(
    db_path: str,
    recording_id: str,
    student_id: str,
    course_id: str,
    activity_kind: Optional[str] = None,
    concept_id: Optional[str] = None,
    concept_name: Optional[str] = None,
    feedback: Optional[str] = None,
) -> bool:
    """Attach structured learning-activity metadata to a recording.

    Only the owner (student) in the given course can update their own row.
    ``activity_kind`` is one of: ``explain_concept``, ``oral_answer``,
    ``application``, ``reflection``.
    """
    allowed_kinds = {"explain_concept", "oral_answer", "application", "reflection"}
    if activity_kind is not None and activity_kind not in allowed_kinds:
        raise ValueError(f"Unsupported activity kind: {activity_kind}")
    recording = get_audio_recording(db_path, recording_id)
    if not recording:
        return False
    if recording["course_id"] != course_id or recording["student_id"] != student_id:
        return False
    conn = _conn(db_path)
    try:
        conn.execute(
            """UPDATE audio_recordings
               SET activity_kind = COALESCE(?, activity_kind),
                   concept_id = COALESCE(?, concept_id),
                   concept_name = COALESCE(?, concept_name),
                   feedback = COALESCE(?, feedback)
               WHERE recording_id = ?""",
            (activity_kind, concept_id, concept_name, feedback, recording_id),
        )
        conn.commit()
        return True
    finally:
        conn.close()


def set_audio_status(
    db_path: str,
    recording_id: str,
    status: str,
) -> bool:
    """Update the processing status of a recording.

    Known states: ``uploaded``, ``transcribing``, ``completed``, ``failed``.
    """
    allowed = {"uploaded", "transcribing", "completed", "failed"}
    if status not in allowed:
        raise ValueError(f"Unsupported audio status: {status}")
    conn = _conn(db_path)
    try:
        cursor = conn.execute(
            "UPDATE audio_recordings SET status = ? WHERE recording_id = ?",
            (status, recording_id),
        )
        conn.commit()
        return cursor.rowcount == 1
    finally:
        conn.close()
