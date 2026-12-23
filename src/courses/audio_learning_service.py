"""Student audio recording -> learning activity pipeline.

Turns the existing "New audio recording" feature into a structured
educational evidence flow:

    Recording -> file storage -> transcription (faster-whisper, segment
    timestamps) -> concept mapping -> evidence extraction -> preliminary
    feedback (optional local LLM) -> student learning feedback -> evidence
    available for the teacher report.

Design constraints:

- Never fabricates a transcript: when transcription is unavailable or
  fails, ``transcript_status`` is ``failed`` and the student sees an
  honest message; the recording itself is kept.
- Feedback focuses on the *intellectual content* of the response only.
  Pronunciation, accent, voice quality and fluency are never assessed.
- Feedback is advisory learning feedback, never a grade.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

ACTIVITY_KINDS = {
    "explain_concept": "Explain a concept",
    "oral_answer": "Answer an oral question",
    "application": "Practical application",
    "reflection": "Learning reflection",
}

_FEEDBACK_SYSTEM_PROMPT = (
    "You are a supportive learning coach giving a student preliminary "
    "feedback on an oral (recorded) response. Assess ONLY the intellectual "
    "content of what the student said. Never comment on pronunciation, "
    "accent, voice, speed or fluency. Structure your reply:\n"
    "STRENGTH: one sentence on what the student understood well.\n"
    "GAPS: one or two sentences on missing or incorrect ideas (or 'None "
    "detected').\n"
    "NEXT STEP: one concrete activity to deepen understanding.\n"
    "Be encouraging and concrete. Do not assign a grade or score. If the "
    "transcript is empty or unclear, say that you could not read enough "
    "content to give feedback."
)


def _load_concepts(db_path: str, course_id: str) -> List[Dict[str, Any]]:
    try:
        from src.assessment.concept_map_service import list_concepts
        return list_concepts(db_path, course_id)
    except Exception as exc:
        logger.debug("Concept map unavailable for audio mapping: %s", exc)
        return []


def transcribe_recording(
    db_path: str, recording_id: str, language: Optional[str] = None
) -> Dict[str, Any]:
    """Transcribe a stored recording and persist the transcript.

    Returns ``{"status": "transcribed"|"failed"|"unavailable",
    "segments": [...], "transcript": str}``. Never raises; never invents
    transcript text.
    """
    from src.courses.audio_recording_service import (
        get_audio_recording,
        update_audio_transcript,
        set_audio_status,
    )

    recording = get_audio_recording(db_path, recording_id)
    if not recording:
        return {"status": "failed", "segments": [], "transcript": "",
                "error": "Recording not found."}

    set_audio_status(db_path, recording_id, "transcribing")
    try:
        from src.audio_processing.audio_processor import AudioProcessor
        processor = AudioProcessor(language=language)
        if not processor.is_transcription_available():
            update_audio_transcript(
                db_path, recording_id, None, transcript_status="failed"
            )
            set_audio_status(db_path, recording_id, "failed")
            return {
                "status": "unavailable",
                "segments": [],
                "transcript": "",
                "error": (
                    "Speech transcription is unavailable on this server "
                    "(FFmpeg / faster-whisper missing). The recording is "
                    "saved, but no transcript could be created."
                ),
            }
        data_dir = Path(db_path).resolve().parent
        stored = Path(recording.get("stored_path") or "")
        if stored.is_absolute() or ".." in stored.parts:
            raise ValueError("Invalid stored path.")
        file_path = (data_dir / stored).resolve()
        file_path.relative_to(data_dir)
        if not file_path.is_file():
            raise FileNotFoundError("Stored audio file is missing.")

        segments = processor.transcribe(str(file_path)) or []
        if not segments:
            update_audio_transcript(
                db_path, recording_id, None, transcript_status="failed"
            )
            set_audio_status(db_path, recording_id, "failed")
            return {
                "status": "failed",
                "segments": [],
                "transcript": "",
                "error": (
                    "No speech could be detected in this recording. Check "
                    "the microphone and try again."
                ),
            }
        transcript = " ".join(s["text"] for s in segments).strip()
        update_audio_transcript(
            db_path, recording_id, transcript, transcript_status="transcribed"
        )
        set_audio_status(db_path, recording_id, "completed")
        return {"status": "transcribed", "segments": segments,
                "transcript": transcript}
    except Exception as exc:
        logger.warning("Transcription failed for %s: %s", recording_id, exc)
        try:
            update_audio_transcript(
                db_path, recording_id, None, transcript_status="failed"
            )
            set_audio_status(db_path, recording_id, "failed")
        except Exception:  # pragma: no cover - defensive
            pass
        return {"status": "failed", "segments": [], "transcript": "",
                "error": f"Transcription failed: {exc}"}


def map_recording_to_concept(
    db_path: str,
    course_id: str,
    text: str,
    selected_concept_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Map a transcript to a course concept.

    Priority: the concept the student explicitly selected, then
    deterministic keyword matching against the teacher's concept map.
    Returns ``{"concept_id", "concept_name"}`` or empty strings when no
    concept can be identified (never a guess).
    """
    concepts = _load_concepts(db_path, course_id)
    if not concepts:
        return {"concept_id": "", "concept_name": ""}
    if selected_concept_id:
        for concept in concepts:
            if concept.get("concept_id") == selected_concept_id:
                return {
                    "concept_id": concept["concept_id"],
                    "concept_name": concept.get("concept_name", ""),
                }
    from src.generation.guided_learning import identify_concept
    matched = identify_concept(text, concepts)
    if not matched:
        return {"concept_id": "", "concept_name": ""}
    return {
        "concept_id": matched["concept_id"],
        "concept_name": matched.get("concept_name", ""),
    }


def generate_audio_feedback(
    db_path: str,
    course_id: str,
    transcript: str,
    activity_kind: str,
    concept_name: str = "",
    llm: Any = None,
) -> str:
    """Preliminary educational feedback on the transcript's content.

    Returns "" when no LLM is available - callers show a neutral notice
    instead of fabricating feedback.
    """
    if not transcript or not transcript.strip():
        return ""
    if llm is None:
        try:
            from src.llm.local_llm import LocalLLM
            llm = LocalLLM()
        except Exception:
            return ""
    try:
        if hasattr(llm, "is_available") and not llm.is_available():
            return ""
        guidance = ""
        try:
            from src.courses.course_ai_prompt_service import (
                append_teacher_guidance,
                get_active_course_ai_prompt,
            )
            row = get_active_course_ai_prompt(db_path, course_id)
            guidance = str((row or {}).get("system_prompt") or "").strip()
        except Exception:
            guidance = ""
        kind_label = ACTIVITY_KINDS.get(activity_kind, "Oral response")
        user_prompt = (
            f"Activity type: {kind_label}\n"
            f"Related course concept: {concept_name or 'not identified'}\n"
            "\nSTUDENT TRANSCRIPT (intellectual content only):\n"
            + transcript[:4000]
        )
        # Teacher guidance belongs in the instruction context (system
        # prompt), never appended to the student's message text.
        system_prompt = _FEEDBACK_SYSTEM_PROMPT
        if guidance:
            system_prompt = append_teacher_guidance(system_prompt, guidance)
        response = llm.generate_with_system(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=400,
            temperature=0.1,
        )
        if getattr(response, "error", None):
            return ""
        return str(getattr(response, "content", "") or "").strip()
    except Exception as exc:
        logger.info("Audio feedback unavailable: %s", exc)
        return ""


def process_student_recording(
    db_path: str,
    recording_id: str,
    course_id: str,
    student_id: str,
    activity_kind: str,
    selected_concept_id: Optional[str] = None,
    use_llm_feedback: bool = True,
    llm: Any = None,
) -> Dict[str, Any]:
    """Full pipeline for one submitted student recording.

    Transcribes, maps to a concept, generates optional feedback, stores
    everything on the recording row, and records an activity event.

    Returns a result dict with ``transcript_status``, ``transcript``,
    ``concept``, ``feedback``, ``error``. Never raises for recoverable
    problems and never fabricates data.
    """
    from src.courses.audio_recording_service import (
        get_audio_recording,
        update_audio_learning_metadata,
    )

    recording = get_audio_recording(db_path, recording_id)
    if not recording:
        return {"transcript_status": "failed", "transcript": "",
                "concept": {"concept_id": "", "concept_name": ""},
                "feedback": "", "error": "Recording not found."}
    if recording["student_id"] != student_id or recording["course_id"] != course_id:
        return {"transcript_status": "failed", "transcript": "",
                "concept": {"concept_id": "", "concept_name": ""},
                "feedback": "", "error": "Not authorized for this recording."}

    transcription = transcribe_recording(db_path, recording_id)
    transcript = transcription.get("transcript") or ""

    concept = {"concept_id": "", "concept_name": ""}
    if transcript:
        concept = map_recording_to_concept(
            db_path, course_id, transcript, selected_concept_id
        )
    elif selected_concept_id:
        concept = map_recording_to_concept(
            db_path, course_id, "", selected_concept_id
        )

    feedback = ""
    feedback_error = ""
    if transcript and use_llm_feedback:
        feedback = generate_audio_feedback(
            db_path, course_id, transcript, activity_kind,
            concept.get("concept_name", ""), llm=llm,
        )
        if not feedback:
            feedback_error = (
                "The local AI feedback service is unavailable right now. "
                "Your transcript and concept mapping were still saved."
            )
    elif not transcript:
        feedback_error = transcription.get("error", "")

    update_audio_learning_metadata(
        db_path,
        recording_id,
        student_id,
        course_id,
        activity_kind=activity_kind,
        concept_id=concept.get("concept_id") or None,
        concept_name=concept.get("concept_name") or None,
        feedback=feedback or None,
    )

    # Activity log: participation event only (never mastery evidence).
    try:
        from src.analytics.activity_service import record_activity
        record_activity(
            db_path, student_id, course_id, "audio_explanation",
            {
                "recording_id": recording_id,
                "activity_kind": activity_kind,
                "concept_name": concept.get("concept_name", ""),
                "transcribed": bool(transcript),
            },
        )
    except Exception as exc:  # pragma: no cover - analytics never blocks
        logger.debug("Audio activity event skipped: %s", exc)

    return {
        "transcript_status": transcription.get("status", "failed"),
        "transcript": transcript,
        "segments": transcription.get("segments", []),
        "concept": concept,
        "feedback": feedback,
        "error": feedback_error or transcription.get("error", ""),
    }
