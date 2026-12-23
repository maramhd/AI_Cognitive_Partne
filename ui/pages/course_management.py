"""Teacher course and material management.

All course business logic is delegated to CourseService
(src.courses.course_service). UI responsibilities are limited to
collecting input, calling services, and displaying results.
"""

import html
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import streamlit as st

from ui.components import (
    badge,
    button,
    caption,
    card,
    heading,
    inject_design_system,
    metric_card,
    notice,
    page_close,
    page_container,
    section,
    section_close,
    subheading,
    table,
    toast,
)
from ui.navigation import current_auth_user, current_role, require_role
from ui.concept_map_panel import render_concept_map_panel
from src.courses.course_service import CourseService
from src.assignments.assignment_service import AssignmentService
from src.courses.course_structure_service import (
    create_unit,
    delete_lesson,
    delete_unit,
    ensure_course_structure_tables,
    list_course_structure,
    list_material_links,
    remove_material_link,
    reorder_lessons,
    reorder_units,
    save_lesson,
    save_material_link,
    update_unit,
)
from src.courses.material_catalog import (
    CATEGORY_ORDER,
    MATERIAL_CATEGORIES,
    MATERIAL_SESSION_TYPES,
    category_label,
    get_material_classification,
    set_material_classification,
    session_type_label,
)
from src.courses.material_version_service import list_material_versions
from src.security.security import (
    AUDIO_EXTENSIONS,
    DEFAULT_MAX_FILE_SIZE,
    DEFAULT_MAX_VIDEO_SIZE,
    VIDEO_EXTENSIONS,
)
from src.courses.course_ai_prompt_service import (
    append_teacher_guidance,
    ensure_course_ai_prompt_tables,
    set_course_ai_prompt,
    get_active_course_ai_prompt,
    list_course_ai_prompts,
    deactivate_course_ai_prompt,
)
from src.video_processing.video_processor import VideoProcessor


_MATERIAL_UPLOAD_TYPES = [
    "pdf", "docx", "pptx", "xlsx", "txt", "md", "csv",
    "ipynb",
    "png", "jpg", "jpeg", "webp", "bmp", "tiff", "mp4", "m4v", "mov", "avi",
    "mkv", "mpeg", "mpg", "mp3", "wav", "m4a", "ogg", "aac",
    "webm", "flac", "opus", "wma",
]
_STANDARD_UPLOAD_LIMIT_MB = DEFAULT_MAX_FILE_SIZE // (1024 * 1024)
_VIDEO_UPLOAD_LIMIT_MB = DEFAULT_MAX_VIDEO_SIZE // (1024 * 1024)


def _start_media_reprocess(doc_id: str, course_id: str) -> None:
    """Launch transcription/indexing outside Streamlit so a page refresh
    cannot interrupt it and RAM-heavy models stay in their own process."""
    project_root = Path(__file__).resolve().parents[2]
    script = project_root / "scripts" / "reprocess_stuck_media.py"
    log_dir = project_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"reprocess_{doc_id[:12]}.log"
    env = os.environ.copy()
    # Full analysis (speech + frame OCR + vision descriptions) is the default.
    env.setdefault("WHISPER_MODEL_SIZE", "tiny")
    env.setdefault("WHISPER_CPU_THREADS", "1")
    env.setdefault("TRANSCRIPTION_CHUNK_SECONDS", "150")
    python = sys.executable
    creationflags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(
        subprocess, "CREATE_NEW_PROCESS_GROUP", 0
    )
    with log_path.open("ab") as log_file:
        subprocess.Popen(
            [python, str(script), doc_id, "--course-id", course_id],
            cwd=str(project_root),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
        )
    st.session_state[f"reprocess_started_{doc_id}"] = datetime.now().isoformat(
        timespec="seconds"
    )


def _show_import_result(result: Dict[str, Any], filename: str) -> None:
    status = result["status"]
    if status == "ready":
        toast(f"{filename} processed and indexed successfully.", variant="success")
    elif status == "duplicate":
        toast(f"{filename} is already registered in this course.", variant="info")
    else:
        document = result["document"]
        st.warning(
            f"{filename} is already registered in course "
            f"{document['course_id']}. Assign the existing record to this course "
            "to avoid creating duplicate vectors."
        )
        st.session_state["course_pending_duplicate"] = {
            "doc_id": document["doc_id"],
            "filename": filename,
            "content": result["document"].get("_content", b""),
            "course_id": st.session_state.get("course_management_selected_course", ""),
        }


def _chunk_review_location(chunk: Dict[str, Any]) -> str:
    metadata = chunk.get("metadata") or {}
    timestamp = metadata.get("timestamp_display")
    if timestamp:
        return f"Time {timestamp}"
    if metadata.get("slide_number"):
        return f"Slide {metadata['slide_number']}"
    if chunk.get("page_number"):
        return f"Page {chunk['page_number']}"
    if metadata.get("sheet_name"):
        row_range = metadata.get("row_range")
        return f"Sheet {metadata['sheet_name']}" + (
            f", rows {row_range}" if row_range and row_range != "summary" else ""
        )
    return f"Section {int(chunk.get('chunk_index') or 0) + 1}"


def _has_reviewable_extraction(chunks: list) -> bool:
    non_content_origins = {
        "audio_metadata",
        "duration_unavailable",
        "extracted_frame",
        "metadata_only",
        "no_speech_detected",
    }
    image_types = {"image", "png", "jpg", "jpeg", "webp", "bmp", "tiff"}
    media_types = {"audio", "video"} | {
        extension.lstrip(".") for extension in VIDEO_EXTENSIONS | AUDIO_EXTENSIONS
    }
    for chunk in chunks:
        metadata = chunk.get("metadata") or {}
        if metadata.get("evidence_origin") in non_content_origins:
            continue
        if any(
            str(metadata.get(field) or "").strip()
            for field in ("transcript_text", "ocr_text", "visual_description")
        ):
            return True
        source_type = str(chunk.get("source_type") or "").lower()
        if source_type in image_types | media_types:
            continue
        if str(chunk.get("content") or "").strip():
            return True
    return False


def _get_course_service(pipeline: Dict[str, Any]) -> CourseService:
    """Build a CourseService from the pipeline's database path."""
    vector_store = pipeline["vector_db"]
    db_path = str(vector_store.meta_db_path)
    return CourseService(db_path=db_path)


def _create_course(course_service: CourseService) -> None:
    with st.expander("Create course", expanded=False):
        with st.form("course_create_form"):
            title = st.text_input("Course title", placeholder="Practical Entrepreneurship")
            description = st.text_area("Description")
            submit = st.form_submit_button("Create course")
        if submit:
            if not title.strip():
                st.error("Enter a course title.")
                return
            actor_id = current_auth_user().get("id", "")
            try:
                course_id = course_service.create_course(
                    actor_user_id=actor_id,
                    title=title.strip(),
                    description=description.strip(),
                    owner_user_id=actor_id if current_role() == "teacher" else None,
                )
                st.session_state["course_management_selected_course"] = course_id
                toast(f"Course '{title.strip()}' created successfully.", variant="success")
                st.rerun()
            except Exception as error:
                st.error(f"Could not create the course: {error}")


def _render_course_settings(course_service: CourseService, course_id: str) -> None:
    course = course_service.get_course(course_id)
    if not course:
        st.error("The selected course no longer exists.")
        return

    with st.expander("Course settings", expanded=False):
        with st.form(f"course_settings_{course_id}"):
            title = st.text_input("Course title", value=course.get("title") or "")
            description = st.text_area(
                "Description", value=course.get("description") or ""
            )
            status = course.get("status") or "draft"
            if status != "archived":
                status = st.selectbox(
                    "Course status",
                    options=["draft", "active", "published"],
                    index=["draft", "active", "published"].index(
                        status if status in {"draft", "active", "published"} else "draft"
                    ),
                    format_func=lambda value: value.replace("_", " ").title(),
                    help="Published or active courses are available for enrollment and reporting.",
                )
            save = st.form_submit_button("Save course settings")
        if save:
            try:
                course_service.update_course(
                    actor_user_id=current_auth_user().get("id", ""),
                    course_id=course_id,
                    title=title,
                    description=description,
                    owner_user_id=course.get("owner_user_id"),
                    status=status,
                )
                toast("Course settings saved.", variant="success")
                st.rerun()
            except Exception as error:
                st.error(f"Could not save course settings: {error}")

        st.caption(
            f"Status: {(course.get('status') or 'unknown').replace('_', ' ').title()}"
            " — students only see active or published courses."
        )
        if course.get("status") == "archived":
            if st.button("Restore course for students", key=f"restore_course_{course_id}"):
                try:
                    course_service.update_course(
                        actor_user_id=current_auth_user().get("id", ""),
                        course_id=course_id,
                        title=course["title"],
                        description=course.get("description") or "",
                        owner_user_id=course.get("owner_user_id"),
                        status="active",
                    )
                    toast(
                        "Course restored and visible to enrolled students.",
                        variant="success",
                    )
                    st.rerun()
                except Exception as error:
                    st.error(f"Could not restore the course: {error}")
            confirmed_delete = st.checkbox(
                "I understand this permanently deletes the archived course "
                "and remaining empty-course configuration.",
                key=f"confirm_delete_course_{course_id}",
            )
            if st.button(
                "Delete archived course",
                key=f"delete_course_{course_id}",
                disabled=not confirmed_delete,
            ):
                try:
                    course_service.delete_course(
                        actor_user_id=current_auth_user().get("id", ""),
                        course_id=course_id,
                    )
                    st.session_state.pop("course_management_selected_course", None)
                    toast("Course deleted permanently.", variant="info")
                    st.rerun()
                except Exception as error:
                    st.error(f"Could not delete the course: {error}")
        else:
            confirmed = st.checkbox(
                "I understand this archives the course without deleting its data.",
                key=f"confirm_archive_course_{course_id}",
            )
            if st.button(
                "Archive course",
                key=f"archive_course_{course_id}",
                disabled=not confirmed,
            ):
                try:
                    course_service.update_course(
                        actor_user_id=current_auth_user().get("id", ""),
                        course_id=course_id,
                        title=course["title"],
                        description=course.get("description") or "",
                        owner_user_id=course.get("owner_user_id"),
                        status="archived",
                    )
                    toast("Course archived. Its data has been retained.", variant="info")
                    st.rerun()
                except Exception as error:
                    st.error(f"Could not archive the course: {error}")


def _render_enrollment(course_service: CourseService, course_id: str) -> None:
    actor_id = current_auth_user().get("id", "")

    # List active students for enrollment dropdown
    try:
        students = course_service._auth_service.list_users(
            include_inactive=False, role="student"
        )
    except Exception as error:
        st.error(f"Could not load student list: {error}")
        return

    enrolled_students = course_service.get_course_students(course_id)
    enrolled_ids = {s["id"] for s in enrolled_students}
    available = [s for s in students if s["id"] not in enrolled_ids]
    labels = {
        student["id"]: (
            f"{student.get('display_name') or student['username']} "
            f"({student['username']})"
        )
        for student in students
    }

    if available:
        with st.form(f"enroll_student_{course_id}"):
            selected_ids = st.multiselect(
                "Choose active student accounts",
                [student["id"] for student in available],
                format_func=lambda user_id: labels[user_id],
            )
            submitted = st.form_submit_button("Enroll selected students")
        if submitted:
            try:
                added = 0
                for student_id in selected_ids:
                    if course_service.enroll_student(actor_id, student_id, course_id):
                        added += 1
                toast(f"Enrolled {added} student(s).", variant="success")
                st.rerun()
            except Exception as error:
                st.error(f"Could not enroll students: {error}")
    else:
        st.info("There are no active student accounts available to enroll.")

    if enrolled_ids:
        enrolled = [s for s in students if s["id"] in enrolled_ids]
        st.caption(f"Enrolled students: {len(enrolled_ids)}")
        st.table(
            [
                {
                    "Student": s.get("display_name") or s["username"],
                    "Username": s["username"],
                }
                for s in enrolled
            ]
        )
        student_to_remove = st.selectbox(
            "Student to remove",
            sorted(enrolled_ids),
            format_func=lambda user_id: labels.get(user_id, user_id),
            key=f"remove_student_select_{course_id}",
        )
        if st.button("Remove student", key=f"remove_student_{course_id}"):
            try:
                if course_service.remove_student(actor_id, student_to_remove, course_id):
                    toast("Student removed from the course.", variant="success")
                else:
                    st.info("That student was not enrolled in this course.")
                st.rerun()
            except Exception as error:
                st.error(f"Could not remove student: {error}")


def _render_materials(service, course_id: str) -> None:
    heading("Upload Course Materials", level=2)
    caption(
        "Upload documents, videos, or audio files. Each file is validated, "
        "extracted, chunked, embedded, and indexed before it becomes available to students."
    )

    # Video support notice: FFmpeg required for transcription.
    try:
        _vp = VideoProcessor()
        _ffmpeg_ok = _vp.is_ffmpeg_available()
        _whisper_ok = _vp.is_whisper_available()
    except Exception:
        _ffmpeg_ok = False
        _whisper_ok = False

    if not _ffmpeg_ok or not _whisper_ok:
        notice(
            f"Video upload is enabled (up to {_VIDEO_UPLOAD_LIMIT_MB} MB), but FFmpeg and/or "
            "faster-whisper are not installed on this server. Videos will be "
            "registered with metadata only and cannot be transcribed for AI "
            "retrieval until FFmpeg and faster-whisper are installed.",
            variant="warning",
        )

    supported = ", ".join(
        sorted(
            {
                ".pdf", ".docx", ".pptx", ".xlsx", ".txt", ".md", ".csv",
                ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff",
                ".mp4", ".m4v", ".mov", ".avi", ".mkv", ".mpeg", ".mpg",
                ".mp3", ".wav", ".m4a", ".ogg", ".aac", ".webm",
                ".flac", ".opus", ".wma",
            }
        )
    )
    caption(
        f"File limits: documents and audio up to {_STANDARD_UPLOAD_LIMIT_MB} MB; "
        f"video up to {_VIDEO_UPLOAD_LIMIT_MB} MB."
    )
    uploads = st.file_uploader(
        "Select course materials",
        type=_MATERIAL_UPLOAD_TYPES,
        accept_multiple_files=True,
        key=f"course_upload_{course_id}",
    )
    st.caption(f"Supported formats: {supported}.")
    if st.button("Process selected files", key=f"process_uploads_{course_id}", type="primary"):
        if not uploads:
            st.info("Select one or more files first.")
        else:
            with st.spinner("Extracting, embedding, and indexing course materials..."):
                for uploaded in uploads:
                    content = uploaded.getvalue()
                    try:
                        result = service.import_document(uploaded.name, content, course_id)
                        _show_import_result(result, uploaded.name)
                    except Exception as error:
                        st.error(f"Processing failed for {uploaded.name}: {error}")

    source_dir = Path(__file__).resolve().parents[2] / "sourses"
    local_files = sorted(source_dir.iterdir()) if source_dir.is_dir() else []
    supported_exts = {
        ".pdf", ".docx", ".pptx", ".xlsx", ".txt", ".md", ".csv",
        ".png", ".jpg", ".jpeg", ".webp",
        ".mp4", ".m4v", ".mov", ".avi", ".mkv", ".mpeg", ".mpg",
        ".mp3", ".wav", ".m4a", ".ogg", ".aac", ".webm", ".flac", ".opus", ".wma",
    }
    local_supported = [p for p in local_files if p.suffix.lower() in supported_exts]
    if local_supported:
        with st.expander("Import files from the project sourses folder"):
            st.caption("This imports the original files through the same teacher workflow.")
            selected_paths = st.multiselect(
                "Project files",
                local_supported,
                format_func=lambda path: path.name,
                key=f"source_folder_selection_{course_id}",
            )
            if st.button("Import selected project files", key=f"import_sourses_{course_id}"):
                for path in selected_paths:
                    try:
                        content = path.read_bytes()
                        result = service.import_document(path.name, content, course_id)
                        _show_import_result(result, path.name)
                    except Exception as error:
                        st.error(f"Processing failed for {path.name}: {error}")

    pending = st.session_state.get("course_pending_duplicate")
    if pending and pending.get("course_id") == course_id:
        if st.button(
            f"Assign existing {pending['filename']} record to this course",
            key=f"assign_duplicate_{pending['doc_id']}_{course_id}",
        ):
            try:
                service.assign_existing_document(
                    pending["doc_id"],
                    course_id,
                    pending["filename"],
                    pending.get("content", b""),
                )
                st.session_state.pop("course_pending_duplicate", None)
                toast("Existing document assigned without re-embedding.", variant="success")
                st.rerun()
            except Exception as error:
                st.error(f"Could not assign the existing material: {error}")

    documents = service.list_course_materials(course_id)
    try:
        material_links = list_material_links(
            str(service.vector_store.meta_db_path),
            current_auth_user().get("id", ""),
            course_id,
        )
    except Exception as error:
        st.error(f"Could not load material placements: {error}")
        return
    if not documents:
        st.info("No materials have been registered in this course.")
        return

    heading(f"Course Materials ({len(documents)})", level=2)
    for document in documents:
        metadata = document.get("metadata", {})
        approval = document.get("governance_status", "unknown").replace("_", " ").title()
        publication = "Published" if document.get("enabled") else "Unpublished"
        source_type = document.get("source_type", "document")
        is_video = (
            str(source_type).lower() == "video"
            or f".{str(source_type).lower().lstrip('.')}" in VIDEO_EXTENSIONS
        )
        variant, label = (
            ("secondary", "Video") if is_video
            else ("attention", "Audio") if source_type == "audio"
            else ("outline", "Document")
        )
        type_class = f"acp-source-item--{source_type}"
        material_name = html.escape(str(document["filename"]))
        teacher_label = material_links.get(document["doc_id"], {}).get("display_name")
        if teacher_label and teacher_label != document["filename"]:
            material_name += (
                "<div style='font-size:0.75rem;color:var(--acp-text-secondary);'>"
                f"Teacher label: {html.escape(str(teacher_label))}</div>"
            )

        with st.container(border=True):
            st.markdown(
                f"""
                <div class="acp-source-item {type_class}">
                    <div style="flex:1;">
                        <div style="font-weight:600;color:var(--acp-text);">{material_name}</div>
                        <div style="font-size:0.75rem;color:var(--acp-text-secondary);margin-top:2px;">
                            {label} &bull; {document.get('total_pages', 0)} pages &bull;
                            {document.get('chunk_count', 0)} chunks &bull;
                            {document.get('file_size', 0) / 1024:.1f} KB
                        </div>
                        <div style="font-size:0.75rem;color:var(--acp-text-secondary);margin-top:4px;">
                            Processing: {document['status']} &bull; Approval: {approval} &bull;
                            Publication: {publication}
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if metadata.get("processing_error"):
                st.error(metadata["processing_error"])
            if metadata.get("superseded_by"):
                st.info(
                    "This material is an archived previous version. "
                    f"Replacement record: {metadata['superseded_by']}."
                )

            from src.courses.processing_states import describe_stages

            stage_info = describe_stages(metadata)
            if stage_info["label"]:
                stage_detail = metadata.get("processing_stage_detail")
                if not stage_detail and stage_info["history"]:
                    stage_detail = stage_info["history"][-1].get("detail")
                st.caption(
                    f"Pipeline stage: {stage_info['label']}"
                    + (f" — {stage_detail}" if stage_detail else "")
                )

            document_chunks = service.vector_store.get_chunks_for_document(
                document["doc_id"]
            )
            if document["status"] == "processing":
                st.info(
                    "This material is still being extracted and indexed. "
                    "Its text will appear here when processing finishes. "
                    "Long lectures (about an hour) can take 20+ minutes on a CPU."
                )
                if st.button(
                    "Refresh processing status",
                    key=f"refresh_material_{document['doc_id']}",
                ):
                    st.rerun()
                # A browser refresh or app restart can interrupt ingestion and
                # leave a media row in "processing" forever. Resume it in a
                # detached process: transcription needs the RAM that Streamlit
                # already uses for E5/FAISS, and a browser refresh would kill
                # an in-page job again.
                if str(source_type).lower() in {"video", "audio"} and st.button(
                    "Resume processing",
                    key=f"resume_media_{document['doc_id']}",
                ):
                    _start_media_reprocess(document["doc_id"], course_id)
                    toast(
                        "Resumed in the background. Refresh this page in a few minutes.",
                        variant="success",
                    )
                    st.rerun()
            elif document["status"] == "processing_error":
                st.error(
                    "Processing failed. Review the error above, then replace the "
                    "file with a valid copy before approving it."
                )

            is_audio = str(source_type).lower() == "audio"
            media_retry_extensions = VIDEO_EXTENSIONS | AUDIO_EXTENSIONS
            needs_media_transcription = (
                is_video or is_audio
            ) and any(
                (chunk.get("metadata") or {}).get("evidence_origin")
                in {"metadata_only", "audio_metadata", "duration_unavailable", "no_speech_detected"}
                for chunk in document_chunks
            )
            if needs_media_transcription and st.button(
                "Retry transcription",
                key=f"retry_video_{document['doc_id']}",
            ):
                try:
                    if (
                        Path(document["filename"]).suffix.lower()
                        in media_retry_extensions
                    ):
                        _start_media_reprocess(document["doc_id"], course_id)
                        toast(
                            "Transcription resumed in the background. "
                            "Refresh this page when it finishes.",
                            variant="success",
                        )
                    else:
                        st.warning("This material cannot be reprocessed as media.")
                except Exception as error:
                    st.error(f"Transcription retry failed: {error}")

            has_reviewable_content = _has_reviewable_extraction(document_chunks)
            with st.expander(
                f"Review extracted content ({len(document_chunks)} sections)"
            ):
                if document_chunks:
                    page_size = 5
                    page_count = (len(document_chunks) + page_size - 1) // page_size
                    selected_page = st.selectbox(
                        "Review section batch",
                        options=list(range(1, page_count + 1)),
                        format_func=lambda value: (
                            f"Sections {(value - 1) * page_size + 1}-"
                            f"{min(value * page_size, len(document_chunks))} "
                            f"of {len(document_chunks)}"
                        ),
                        key=f"material_review_page_{document['doc_id']}",
                    )
                    start = (selected_page - 1) * page_size
                    for index, chunk in enumerate(
                        document_chunks[start:start + page_size], start=start
                    ):
                        st.markdown(f"**{_chunk_review_location(chunk)}**")
                        chunk_metadata = chunk.get("metadata") or {}
                        academic_image_report = str(
                            chunk_metadata.get("academic_image_report") or ""
                        ).strip()
                        if (
                            str(chunk.get("source_type") or "").lower()
                            in {"image", "png", "jpg", "jpeg", "webp", "bmp", "tiff"}
                        ):
                            from ui.image_source_guide import render_legacy_image_report

                            report_metadata = dict(chunk_metadata)
                            embedded_analysis = report_metadata.get("image_analysis")
                            if isinstance(embedded_analysis, dict):
                                report_metadata = {**embedded_analysis, **report_metadata}
                            render_legacy_image_report(
                                source_filename=document["filename"],
                                metadata=report_metadata,
                            )
                            with st.expander(
                                "Developer / debug details",
                                expanded=False,
                            ):
                                st.json(chunk_metadata)
                                st.text_area(
                                    "OCR and technical evidence",
                                    value=str(chunk.get("content") or ""),
                                    height=220,
                                    disabled=True,
                                    label_visibility="collapsed",
                                    key=(
                                        f"material_review_image_{document['doc_id']}"
                                        f"_{index}"
                                    ),
                                )
                        else:
                            st.text_area(
                                "Extracted text",
                                value=str(chunk.get("content") or ""),
                                height=160,
                                disabled=True,
                                label_visibility="collapsed",
                                key=f"material_review_text_{document['doc_id']}_{index}",
                            )
                    st.caption(
                        "Use the section selector to review every extracted part. "
                        "Video and audio citations retain their original timestamps."
                    )
                    image_chunks = [
                        chunk for chunk in document_chunks
                        if str(chunk.get("source_type") or "").lower()
                        in {"image", "png", "jpg", "jpeg", "webp", "bmp", "tiff"}
                    ]
                    if image_chunks and any(
                        not (chunk.get("metadata") or {}).get("visual_analysis_available")
                        for chunk in image_chunks
                    ):
                        st.info(
                            "OCR text is available for image review. A visual "
                            "description was not produced for every image; check "
                            "the extracted text against the original before approval."
                        )
                elif document["status"] == "processing":
                    st.info("Text extraction is still running; no preview is ready yet.")
                elif metadata.get("text_preview"):
                    st.text_area(
                        "Extracted text preview",
                        value=str(metadata["text_preview"]),
                        height=240,
                        disabled=True,
                        key=f"material_preview_fallback_{document['doc_id']}",
                    )
                    st.warning(
                        "Full extracted sections are unavailable. This material "
                        "cannot be approved until processing is retried."
                    )
                else:
                    st.warning(
                        "No extracted text is available. The file cannot be "
                        "approved or published in this state."
                    )
                if stage_info["history"]:
                    with st.expander("Processing history"):
                        for entry in stage_info["history"]:
                            at = entry.get("at") or "unknown time"
                            detail = entry.get("detail")
                            st.markdown(
                                f"- **{entry['label']}** — {at}"
                                + (f": {detail}" if detail else "")
                            )

            reviewed_extraction = st.checkbox(
                "I reviewed the extracted text and its page/slide/time citations.",
                key=f"reviewed_extraction_{document['doc_id']}",
                disabled=(
                    document["status"] != "ready"
                    or not has_reviewable_content
                ),
            )
            if document["status"] == "ready" and not has_reviewable_content:
                st.warning(
                    "Approval is disabled because no reviewable text, transcript, "
                    "OCR, or image description was extracted."
                )

            actions = st.columns(4)
            if document["status"] == "ready" and document["governance_status"] in {
                "pending_review", "rejected",
            }:
                if actions[0].button(
                    "Approve",
                    key=f"approve_{document['doc_id']}",
                    disabled=not (has_reviewable_content and reviewed_extraction),
                    help=(
                        "Review the extracted content and confirm above before approval."
                    ),
                ):
                    try:
                        service.approve(document["doc_id"])
                        toast("Material approved. Publish it to grant student access.", variant="success")
                        st.rerun()
                    except Exception as error:
                        st.error(f"Approval failed: {error}")
                if actions[1].button("Reject", key=f"reject_{document['doc_id']}"):
                    try:
                        service.reject(document["doc_id"])
                        toast("Material rejected.", variant="info")
                        st.rerun()
                    except Exception as error:
                        st.error(f"Rejection failed: {error}")
            elif document["governance_status"] == "approved" and not document["enabled"]:
                if actions[0].button("Publish", key=f"publish_{document['doc_id']}"):
                    try:
                        service.publish(document["doc_id"])
                        toast("Material published to enrolled students.", variant="success")
                        st.rerun()
                    except Exception as error:
                        st.error(f"Publication failed: {error}")
            if document["enabled"]:
                if actions[0].button("Unpublish", key=f"unpublish_{document['doc_id']}"):
                    try:
                        service.unpublish(document["doc_id"])
                        toast("Material unpublished.", variant="info")
                        st.rerun()
                    except Exception as error:
                        st.error(f"Unpublish failed: {error}")

            with st.expander("Classify this material (УМК package)"):
                db_path = str(service.vector_store.meta_db_path)
                actor_id = current_auth_user().get("id", "")
                try:
                    classification = get_material_classification(
                        db_path, document["doc_id"]
                    )
                except Exception as error:
                    st.error(f"Could not load the material classification: {error}")
                    classification = {}

                current_category = str(classification.get("category") or "")
                category_options = [""] + CATEGORY_ORDER
                if current_category not in category_options:
                    category_options.append(current_category)
                current_session = str(
                    classification.get("session_type") or "general"
                )
                session_options = list(MATERIAL_SESSION_TYPES)
                if current_session not in session_options:
                    current_session = "general"

                st.caption(
                    "Current category: "
                    + (
                        category_label(current_category)
                        if current_category
                        else "not categorised"
                    )
                    + " · Session: "
                    + session_type_label(current_session)
                )
                with st.form(f"classify_material_{document['doc_id']}"):
                    selected_category = st.selectbox(
                        "УМК content category",
                        options=category_options,
                        index=category_options.index(current_category),
                        format_func=lambda value: (
                            "Not categorised" if not value
                            else category_label(value)
                        ),
                        help=(
                            "Categories of a complete package: "
                            + ", ".join(
                                category_label(key) for key in CATEGORY_ORDER
                            )
                            + "."
                        ),
                        key=f"classify_category_{document['doc_id']}",
                    )
                    selected_session = st.selectbox(
                        "Teaching session",
                        options=session_options,
                        index=session_options.index(current_session),
                        format_func=session_type_label,
                        key=f"classify_session_{document['doc_id']}",
                    )
                    topic_value = st.text_input(
                        "Topic",
                        value=str(classification.get("topic") or ""),
                        max_chars=200,
                        placeholder="e.g. Business model canvas",
                        key=f"classify_topic_{document['doc_id']}",
                    )
                    description_value = st.text_area(
                        "Description",
                        value=str(classification.get("description") or ""),
                        max_chars=2000,
                        placeholder="What this material covers and how to use it.",
                        key=f"classify_description_{document['doc_id']}",
                    )
                    save_classification = st.form_submit_button(
                        "Save classification"
                    )
                if save_classification:
                    try:
                        updated = set_material_classification(
                            db_path,
                            actor_id,
                            course_id,
                            document["doc_id"],
                            category=selected_category,
                            session_type=selected_session,
                            topic=topic_value,
                            description=description_value,
                        )
                        toast(
                            "Material classified as "
                            + (
                                updated["category_label"]
                                if updated["is_categorized"]
                                else "uncategorised"
                            )
                            + ".",
                            variant="success",
                        )
                        st.rerun()
                    except Exception as error:
                        st.error(f"Could not save the classification: {error}")

                try:
                    versions = list_material_versions(
                        db_path, document["doc_id"], course_id=course_id
                    )
                except Exception:
                    versions = []
                if versions:
                    st.caption("Version history")
                    for version in versions:
                        changelog = str(version.get("changelog") or "")
                        st.markdown(
                            f"- **v{version.get('version_number')}** — "
                            f"{html.escape(str(version.get('filename') or ''))}"
                            f" · {html.escape(str(version.get('uploaded_at') or ''))}"
                            + (f" · {html.escape(changelog)}" if changelog else "")
                        )
                else:
                    st.caption(
                        "No file version has been recorded for this material yet."
                    )

            with st.expander("Rename or replace this material"):
                with st.form(f"rename_material_{document['doc_id']}"):
                    new_filename = st.text_input(
                        "Stored filename",
                        value=document["filename"],
                        max_chars=255,
                    )
                    rename_submitted = st.form_submit_button("Rename file")
                if rename_submitted:
                    try:
                        service.rename_material(
                            document["doc_id"], course_id, new_filename
                        )
                        toast("Filename and citations were updated.", variant="success")
                        st.rerun()
                    except Exception as error:
                        st.error(f"Could not rename material: {error}")

                replacement_upload = st.file_uploader(
                    "Replacement file",
                    type=_MATERIAL_UPLOAD_TYPES,
                    key=f"replacement_upload_{document['doc_id']}",
                )
                confirm_replace = st.checkbox(
                    "Process the new file first, then archive this version "
                    "without deleting its original file.",
                    key=f"confirm_replace_{document['doc_id']}",
                )
                if st.button(
                    "Process and replace",
                    key=f"replace_material_{document['doc_id']}",
                    disabled=not replacement_upload or not confirm_replace,
                ):
                    try:
                        service.replace_material(
                            document["doc_id"],
                            course_id,
                            replacement_upload.name,
                            replacement_upload.getvalue(),
                        )
                        toast(
                            "Replacement processed. The previous version is archived; "
                            "review and approve the new version before publishing.",
                            variant="success",
                        )
                        st.rerun()
                    except Exception as error:
                        st.error(f"Could not replace material: {error}")

            with st.expander("Move this material to another course"):
                other_courses = [
                    course for course in service.vector_store.list_courses()
                    if course["course_id"] != course_id
                ]
                if not other_courses:
                    st.caption("No other course is available.")
                else:
                    course_titles = {
                        course["course_id"]: course.get("title") or course["course_id"]
                        for course in other_courses
                    }
                    target_course = st.selectbox(
                        "Target course",
                        list(course_titles),
                        format_func=lambda value: course_titles[value],
                        key=f"move_material_target_{document['doc_id']}",
                    )
                    st.caption(
                        "The extracted chunks stay exactly as they are. Only the "
                        "course ownership changes; the material returns to "
                        "Pending Review so you can approve it in its new course."
                    )
                    if st.button(
                        f"Move to {course_titles[target_course]}",
                        key=f"move_material_{document['doc_id']}",
                    ):
                        try:
                            service.move_material(
                                document["doc_id"], course_id, target_course
                            )
                            st.session_state["course_management_selected_course"] = (
                                target_course
                            )
                            toast(
                                "Material moved with its extracted content intact.",
                                variant="success",
                            )
                            st.rerun()
                        except Exception as error:
                            st.error(f"Could not move the material: {error}")

            with st.expander("Remove material from this course"):
                confirmed = st.checkbox(
                    "I understand this permanently removes the indexed material "
                    "and its stored file.",
                    key=f"confirm_delete_material_{document['doc_id']}",
                )
                if st.button(
                    "Delete material",
                    key=f"delete_material_{document['doc_id']}",
                    disabled=not confirmed,
                ):
                    try:
                        service.delete_material(document["doc_id"], course_id)
                        toast("Material and its course placement were deleted.", variant="info")
                        st.rerun()
                    except Exception as error:
                        st.error(f"Could not delete the material: {error}")


def _render_ai_guidance(
    course_service: CourseService,
    selected_course: str,
    db_path: str,
    pipeline: Dict[str, Any],
) -> None:
    """Teacher-guided AI prompt management for a course.

    Allows the teacher to define custom instructions that the AI assistant
    will follow when answering student questions in this course.
    """
    st.divider()
    heading("AI Teacher Guidance", level=2)
    caption(
        "Define custom instructions for the AI assistant used by students in "
        "this course. The guidance is prepended to the assistant's system "
        "prompt and applies to all student conversations in this course, and "
        "it is also applied when the system builds preliminary student "
        "diagnostic reports. These instructions directly influence how the AI "
        "responds; they are stored as configuration, not as model training."
    )

    # Ensure tables exist (safe: CREATE IF NOT EXISTS only)
    try:
        ensure_course_ai_prompt_tables(db_path)
    except Exception as e:
        st.error(f"Could not initialize AI guidance tables: {e}")
        return

    actor_id = current_auth_user().get("id", "")
    try:
        structure = list_course_structure(db_path, actor_id, selected_course)
    except Exception as error:
        st.error(f"Could not load course units and lessons: {error}")
        return
    unit_options = {
        unit["unit_id"]: unit["title"] for unit in structure
    }
    lesson_options = {
        lesson["lesson_id"]: f"{unit['title']} / {lesson['title']}"
        for unit in structure
        for lesson in unit["lessons"]
    }
    try:
        assignments = AssignmentService(
            db_path, pipeline.get("data_dir", "data")
        ).list_assignments_for_course(selected_course)
    except Exception as error:
        st.warning(
            "Educational-task prompt scopes are unavailable because assignments "
            f"could not be loaded: {error}"
        )
        assignments = []
    assignment_options = {
        assignment["assignment_id"]: assignment["title"]
        for assignment in assignments
    }

    # --- Create / update prompt form ---
    prompt_edit = st.session_state.get(
        f"ai_prompt_edit_{selected_course}",
        {},
    )
    with st.expander("Create or update AI guidance", expanded=False):
        edit_scope = "Course"
        if prompt_edit:
            if prompt_edit.get("unit_id"):
                edit_scope = "Unit"
            elif prompt_edit.get("lesson_id"):
                edit_scope = "Lesson"
            elif prompt_edit.get("task_id"):
                edit_scope = "Educational task"
        scope_type = st.selectbox(
            "Prompt scope",
            options=["Course", "Unit", "Lesson", "Educational task"],
            index=["Course", "Unit", "Lesson", "Educational task"].index(edit_scope),
            key=f"prompt_scope_type_{selected_course}",
        )
        with st.form("ai_prompt_form"):
            title = st.text_input(
                "Guidance title",
                value=prompt_edit.get("title", ""),
                placeholder="e.g., Entrepreneurship Course Teaching Style",
            )
            unit_id = None
            lesson_id = None
            task_id = None
            if scope_type == "Unit":
                if unit_options:
                    unit_id = st.selectbox(
                        "Course unit",
                        options=list(unit_options),
                        format_func=unit_options.get,
                    )
                else:
                    st.info("Create a course unit before adding a unit-level prompt.")
            elif scope_type == "Lesson":
                if lesson_options:
                    lesson_id = st.selectbox(
                        "Course lesson",
                        options=list(lesson_options),
                        format_func=lesson_options.get,
                    )
                else:
                    st.info("Create a course lesson before adding a lesson-level prompt.")
            elif scope_type == "Educational task":
                if assignment_options:
                    task_id = st.selectbox(
                        "Educational task",
                        options=list(assignment_options),
                        format_func=assignment_options.get,
                    )
                else:
                    st.info("Create a course assignment before adding a task-level prompt.")
            system_prompt = st.text_area(
                "System prompt (instructions for the AI)",
                height=200,
                value=prompt_edit.get("system_prompt", ""),
                placeholder=(
                    "You are a supportive entrepreneurship tutor. "
                    "Encourage students to think critically about business models. "
                    "Always cite sources from the course materials."
                ),
            )
            is_active = st.checkbox("Active", value=True)
            submit = st.form_submit_button("Save AI guidance")
        if submit:
            if not title.strip():
                st.error("Enter a guidance title.")
            elif not system_prompt.strip():
                st.error("Enter the system prompt instructions.")
            elif (
                scope_type == "Unit" and not unit_id
                or scope_type == "Lesson" and not lesson_id
                or scope_type == "Educational task" and not task_id
            ):
                st.error("Create or select an item for the chosen prompt scope.")
            else:
                try:
                    set_course_ai_prompt(
                        db_path=db_path,
                        course_id=selected_course,
                        created_by=actor_id,
                        title=title.strip(),
                        system_prompt=system_prompt.strip(),
                        lesson_id=lesson_id,
                        is_active=is_active,
                        unit_id=unit_id,
                        task_id=task_id,
                    )
                    st.session_state.pop(
                        f"ai_prompt_edit_{selected_course}",
                        None,
                    )
                    toast("AI guidance saved successfully.", variant="success")
                    st.rerun()
                except Exception as error:
                    st.error(f"Could not save AI guidance: {error}")

    # --- List existing prompts ---
    st.markdown("### Existing guidance")
    try:
        prompts = list_course_ai_prompts(db_path, selected_course, include_inactive=True)
    except Exception as error:
        st.error(f"Could not load AI guidance: {error}")
        return

    if not prompts:
        st.info("No AI guidance defined for this course yet.")
    else:
        for p in prompts:
            status_badge = "Active" if p["is_active"] else "Inactive"
            if p.get("unit_id"):
                scope = f"Unit: {unit_options.get(p['unit_id'], p['unit_id'])}"
            elif p.get("lesson_id"):
                scope = f"Lesson: {lesson_options.get(p['lesson_id'], p['lesson_id'])}"
            elif p.get("task_id"):
                scope = f"Educational task: {assignment_options.get(p['task_id'], p['task_id'])}"
            else:
                scope = "Course-level"
            with st.container(border=True):
                col1, col2, col3 = st.columns([3, 2, 1])
                with col1:
                    st.markdown(f"**{p['title']}**")
                    st.caption(
                        f"Version {p.get('version_number', '?')} · "
                        f"Scope: {scope} · Status: {status_badge}"
                    )
                    st.caption(f"Prompt version ID: {p['prompt_id']}")
                    st.caption(f"Created by: {p.get('created_by', '')} at {p.get('created_at', '')}")
                    with st.expander("View prompt text"):
                        st.write(p["system_prompt"])
                with col2:
                    if st.button(
                        "Edit as new version",
                        key=f"edit_prompt_{p['prompt_id']}",
                        type="secondary",
                    ):
                        st.session_state[f"ai_prompt_edit_{selected_course}"] = dict(p)
                        st.rerun()
                    if p["is_active"]:
                        if st.button(
                            "Deactivate",
                            key=f"deactivate_prompt_{p['prompt_id']}",
                            type="secondary",
                        ):
                            try:
                                deactivate_course_ai_prompt(db_path, p["prompt_id"])
                                toast("Guidance deactivated.", variant="info")
                                st.rerun()
                            except Exception as error:
                                st.error(f"Could not deactivate: {error}")
                    else:
                        if st.button(
                            "Restore as new active version",
                            key=f"reactivate_prompt_{p['prompt_id']}",
                            type="secondary",
                        ):
                            try:
                                set_course_ai_prompt(
                                    db_path=db_path,
                                    course_id=selected_course,
                                    created_by=actor_id,
                                    title=p["title"],
                                    system_prompt=p["system_prompt"],
                                    lesson_id=p["lesson_id"],
                                    is_active=True,
                                    unit_id=p.get("unit_id"),
                                    task_id=p.get("task_id"),
                                )
                                toast("Guidance reactivated.", variant="success")
                                st.rerun()
                            except Exception as error:
                                st.error(f"Could not reactivate: {error}")
                with col3:
                    st.write("")  # spacing

        with st.expander("Preview a saved prompt with safe sample input"):
            prompt_ids = [prompt["prompt_id"] for prompt in prompts]
            preview_id = st.selectbox(
                "Prompt version",
                options=prompt_ids,
                format_func=lambda prompt_id: next(
                    f"v{prompt.get('version_number', '?')} — {prompt['title']}"
                    for prompt in prompts if prompt["prompt_id"] == prompt_id
                ),
                key=f"prompt_preview_version_{selected_course}",
            )
            sample_question = st.text_input(
                "Test question",
                value="What is a value proposition?",
                max_chars=500,
                key=f"prompt_preview_question_{selected_course}",
                help="This preview uses a fixed sample source and no student data.",
            )
            if st.button(
                "Run local preview",
                key=f"prompt_preview_run_{selected_course}",
            ):
                prompt = next(item for item in prompts if item["prompt_id"] == preview_id)
                llm = pipeline.get("llm")
                if llm is None:
                    st.error("The local language model is unavailable.")
                elif not sample_question.strip():
                    st.error("Enter a test question for the preview.")
                else:
                    try:
                        from src.generation.rag import RAGGenerator

                        result = llm.generate_with_system(
                            system_prompt=append_teacher_guidance(
                                RAGGenerator.SYSTEM_PROMPT,
                                prompt["system_prompt"],
                            ),
                            user_prompt=(
                                "SAFE PREVIEW ONLY. Use this sample source, not "
                                "external knowledge.\n"
                                "[1] A value proposition describes the value a "
                                "product offers to a specific customer group.\n\n"
                                f"TEST QUESTION: {sample_question.strip()}"
                            ),
                            max_tokens=256,
                            temperature=0.1,
                        )
                        if result.error:
                            st.error(f"Preview failed: {result.error}")
                        elif result.content:
                            st.write(result.content)
                        else:
                            st.error("The local model returned an empty preview.")
                    except Exception as error:
                        st.error(f"Preview failed: {error}")


def _render_course_structure(
    material_service: Any,
    course_id: str,
    db_path: str,
) -> None:
    actor_id = current_auth_user().get("id", "")
    try:
        ensure_course_structure_tables(db_path)
        structure = list_course_structure(db_path, actor_id, course_id)
        material_links = list_material_links(db_path, actor_id, course_id)
        documents = material_service.list_course_materials(course_id)
    except Exception as error:
        st.error(f"Could not load course structure: {error}")
        return

    st.markdown("### Units and lessons")
    unit_ids = ["new"] + [unit["unit_id"] for unit in structure]
    selected_unit = st.selectbox(
        "Unit to add or edit",
        options=unit_ids,
        format_func=lambda unit_id: (
            "Add a new unit"
            if unit_id == "new"
            else next(unit["title"] for unit in structure if unit["unit_id"] == unit_id)
        ),
        key=f"course_unit_editor_{course_id}",
    )
    unit_record = next(
        (unit for unit in structure if unit["unit_id"] == selected_unit), {}
    )
    with st.form(f"course_unit_form_{course_id}"):
        unit_title = st.text_input(
            "Unit title", value=unit_record.get("title", ""),
            placeholder="Unit 1: Foundations",
            key=f"unit_title_{course_id}_{selected_unit}",
        )
        unit_description = st.text_area(
            "Unit description", value=unit_record.get("description", ""),
            key=f"unit_description_{course_id}_{selected_unit}",
        )
        save_unit = st.form_submit_button(
            "Create unit" if selected_unit == "new" else "Save unit"
        )
    if save_unit:
        try:
            if selected_unit == "new":
                create_unit(db_path, actor_id, course_id, unit_title, unit_description)
            else:
                update_unit(
                    db_path, actor_id, course_id, selected_unit,
                    unit_title, unit_description,
                )
            toast("Unit saved.", variant="success")
            st.rerun()
        except Exception as error:
            st.error(f"Could not save unit: {error}")

    unit_order = [unit["unit_id"] for unit in structure]
    for index, unit in enumerate(structure):
        controls = st.columns([5, 1, 1])
        controls[0].markdown(f"**{unit['title']}** — {unit.get('description') or ''}")
        if controls[1].button(
            "Move up", key=f"unit_up_{unit['unit_id']}", disabled=index == 0,
        ):
            reordered = unit_order[:]
            reordered[index - 1], reordered[index] = reordered[index], reordered[index - 1]
            try:
                reorder_units(db_path, actor_id, course_id, reordered)
                st.rerun()
            except Exception as error:
                st.error(f"Could not reorder units: {error}")
        if controls[2].button(
            "Move down",
            key=f"unit_down_{unit['unit_id']}",
            disabled=index == len(unit_order) - 1,
        ):
            reordered = unit_order[:]
            reordered[index], reordered[index + 1] = reordered[index + 1], reordered[index]
            try:
                reorder_units(db_path, actor_id, course_id, reordered)
                st.rerun()
            except Exception as error:
                st.error(f"Could not reorder units: {error}")

    if structure and selected_unit != "new":
        selected_unit_record = next(
            unit for unit in structure if unit["unit_id"] == selected_unit
        )
        lessons = selected_unit_record["lessons"]
        lesson_ids = ["new"] + [lesson["lesson_id"] for lesson in lessons]
        selected_lesson = st.selectbox(
            "Lesson to add or edit",
            options=lesson_ids,
            format_func=lambda lesson_id: (
                "Add a new lesson"
                if lesson_id == "new"
                else next(
                    lesson["title"] for lesson in lessons
                    if lesson["lesson_id"] == lesson_id
                )
            ),
            key=f"course_lesson_editor_{course_id}_{selected_unit}",
        )
        lesson_record = next(
            (lesson for lesson in lessons if lesson["lesson_id"] == selected_lesson),
            {},
        )
        with st.form(f"course_lesson_form_{course_id}_{selected_unit}"):
            lesson_title = st.text_input(
                "Lesson title", value=lesson_record.get("title", ""),
                placeholder="Introduction and key terms",
                key=f"lesson_title_{course_id}_{selected_unit}_{selected_lesson}",
            )
            lesson_description = st.text_area(
                "Lesson description", value=lesson_record.get("description", ""),
                key=f"lesson_description_{course_id}_{selected_unit}_{selected_lesson}",
            )
            save_lesson_button = st.form_submit_button(
                "Create lesson" if selected_lesson == "new" else "Save lesson"
            )
        if save_lesson_button:
            try:
                save_lesson(
                    db_path, actor_id, course_id, selected_unit,
                    lesson_title, lesson_description,
                    lesson_id=None if selected_lesson == "new" else selected_lesson,
                )
                toast("Lesson saved.", variant="success")
                st.rerun()
            except Exception as error:
                st.error(f"Could not save lesson: {error}")

        lesson_order = [lesson["lesson_id"] for lesson in lessons]
        for index, lesson in enumerate(lessons):
            controls = st.columns([5, 1, 1])
            controls[0].markdown(f"- {lesson['title']}")
            if controls[1].button(
                "Move up",
                key=f"lesson_up_{lesson['lesson_id']}",
                disabled=index == 0,
            ):
                reordered = lesson_order[:]
                reordered[index - 1], reordered[index] = reordered[index], reordered[index - 1]
                try:
                    reorder_lessons(
                        db_path, actor_id, course_id, selected_unit, reordered,
                    )
                    st.rerun()
                except Exception as error:
                    st.error(f"Could not reorder lessons: {error}")
            if controls[2].button(
                "Move down",
                key=f"lesson_down_{lesson['lesson_id']}",
                disabled=index == len(lesson_order) - 1,
            ):
                reordered = lesson_order[:]
                reordered[index], reordered[index + 1] = reordered[index + 1], reordered[index]
                try:
                    reorder_lessons(
                        db_path, actor_id, course_id, selected_unit, reordered,
                    )
                    st.rerun()
                except Exception as error:
                    st.error(f"Could not reorder lessons: {error}")

        if lessons:
            lesson_to_delete = st.selectbox(
                "Lesson to delete",
                options=[lesson["lesson_id"] for lesson in lessons],
                format_func=lambda lesson_id: next(
                    lesson["title"] for lesson in lessons
                    if lesson["lesson_id"] == lesson_id
                ),
                key=f"course_lesson_delete_select_{course_id}_{selected_unit}",
            )
            confirm_delete_lesson = st.checkbox(
                "Confirm deleting the selected lesson",
                key=f"confirm_delete_lesson_{course_id}_{selected_unit}",
            )
            if st.button(
                "Delete lesson",
                key=f"delete_lesson_{course_id}_{selected_unit}",
                disabled=not confirm_delete_lesson,
            ):
                try:
                    delete_lesson(db_path, actor_id, course_id, lesson_to_delete)
                    toast("Lesson deleted.", variant="info")
                    st.rerun()
                except Exception as error:
                    st.error(f"Could not delete the lesson: {error}")

        confirm_delete_unit = st.checkbox(
            "Confirm deleting this empty unit",
            key=f"confirm_delete_unit_{course_id}_{selected_unit}",
        )
        if st.button(
            "Delete selected unit",
            key=f"delete_unit_{course_id}_{selected_unit}",
            disabled=not confirm_delete_unit,
        ):
            try:
                delete_unit(db_path, actor_id, course_id, selected_unit)
                toast("Unit deleted.", variant="info")
                st.rerun()
            except Exception as error:
                st.error(f"Could not delete the unit: {error}")

    st.divider()
    st.markdown("### Place materials in the course structure")
    if not documents:
        st.info("Upload and process a material before placing it in a unit or lesson.")
        return

    document_ids = [document["doc_id"] for document in documents]
    selected_doc_id = st.selectbox(
        "Material",
        options=document_ids,
        format_func=lambda doc_id: next(
            document["filename"] for document in documents
            if document["doc_id"] == doc_id
        ),
        key=f"material_place_doc_{course_id}",
    )
    existing_link = material_links.get(selected_doc_id, {})
    unit_options = [None] + [unit["unit_id"] for unit in structure]
    current_unit_id = existing_link.get("unit_id")
    if current_unit_id not in unit_options:
        current_unit_id = None
    selected_place_unit = st.selectbox(
        "Unit",
        options=unit_options,
        index=unit_options.index(current_unit_id),
        format_func=lambda unit_id: (
            "Not assigned" if unit_id is None else
            next(unit["title"] for unit in structure if unit["unit_id"] == unit_id)
        ),
        key=f"material_place_unit_{course_id}",
    )
    selected_unit_lessons = next(
        (unit["lessons"] for unit in structure if unit["unit_id"] == selected_place_unit),
        [],
    )
    lesson_options = [None] + [lesson["lesson_id"] for lesson in selected_unit_lessons]
    current_lesson_id = existing_link.get("lesson_id")
    if current_lesson_id not in lesson_options:
        current_lesson_id = None
    selected_place_lesson = st.selectbox(
        "Lesson",
        options=lesson_options,
        index=lesson_options.index(current_lesson_id),
        format_func=lambda lesson_id: (
            "Not assigned" if lesson_id is None else
            next(
                lesson["title"] for lesson in selected_unit_lessons
                if lesson["lesson_id"] == lesson_id
            )
        ),
        key=f"material_place_lesson_{course_id}_{selected_place_unit}",
    )
    from src.assessment.concept_map_service import list_concepts
    concepts = list_concepts(db_path, course_id)
    concept_options = [None] + [concept["concept_id"] for concept in concepts]
    current_concept_id = existing_link.get("concept_id")
    if current_concept_id not in concept_options:
        current_concept_id = None
    selected_concept = st.selectbox(
        "Related concept",
        options=concept_options,
        index=concept_options.index(current_concept_id),
        format_func=lambda concept_id: (
            "Not assigned" if concept_id is None else
            next(
                concept["concept_name"] for concept in concepts
                if concept["concept_id"] == concept_id
            )
        ),
        key=f"material_place_concept_{course_id}",
    )
    document_name = next(
        document["filename"] for document in documents
        if document["doc_id"] == selected_doc_id
    )
    display_name = st.text_input(
        "Display name (optional)",
        value=existing_link.get("display_name") or document_name,
        key=f"material_place_name_{course_id}_{selected_doc_id}",
        max_chars=200,
    )
    if st.button("Save material placement", key=f"save_material_place_{course_id}"):
        try:
            save_material_link(
                db_path, actor_id, course_id, selected_doc_id,
                unit_id=selected_place_unit,
                lesson_id=selected_place_lesson,
                concept_id=selected_concept,
                display_name=display_name,
            )
            toast("Material placement saved.", variant="success")
            st.rerun()
        except Exception as error:
            st.error(f"Could not save material placement: {error}")
    if selected_doc_id in material_links and st.button(
        "Remove material placement",
        key=f"remove_material_place_{course_id}",
    ):
        try:
            remove_material_link(db_path, actor_id, course_id, selected_doc_id)
            toast("Material placement removed.", variant="info")
            st.rerun()
        except Exception as error:
            st.error(f"Could not remove material placement: {error}")


def _render_course_package(
    service: Any,
    course_id: str,
    course_title: str,
) -> None:
    """Read-only inventory of the course's Teaching and Methodological Package.

    Reports which required content categories are present and which are
    missing. Every number comes from stored materials; no content is
    generated, inferred, or marked complete without an actual material.
    """
    heading("Teaching Package Inventory (УМК)", level=2)
    caption(
        "Coverage of the required content categories for this course. "
        "Counts are read from the stored materials only — nothing is "
        "created here, and a category without materials is always reported "
        "as missing."
    )
    try:
        inventory = service.course_material_inventory(
            course_id, course_title=course_title
        )
    except Exception as error:
        st.error(f"Could not build the course package inventory: {error}")
        return

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        metric_card(
            "Materials",
            str(inventory["material_count"]),
            subtitle="registered in this course",
            key="pkg_metric_materials",
        )
    with m2:
        metric_card(
            "Visible to students",
            str(inventory["student_visible_count"]),
            subtitle="approved, published, file present",
            variant="success",
            key="pkg_metric_visible",
        )
    with m3:
        metric_card(
            "Categories covered",
            f"{inventory['covered_required_count']}/{inventory['required_category_count']}",
            subtitle="required package categories",
            variant="primary",
            key="pkg_metric_covered",
        )
    with m4:
        metric_card(
            "Modules / topics",
            f"{inventory['module_count']} / {inventory['topic_count']}",
            subtitle="units and lessons defined",
            variant="secondary",
            key="pkg_metric_structure",
        )

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

    rows = []
    for record in inventory["categories"]:
        sessions = ", ".join(
            f"{session_type_label(key)}: {value}"
            for key, value in record["by_session"].items()
            if value
        )
        rows.append(
            [
                record["label"],
                "Missing" if record["missing"] else "Available",
                str(record["total"]),
                str(record["student_visible"]),
                sessions or "—",
            ]
        )
    table(
        [
            "Content category",
            "Status",
            "Materials",
            "Student-visible",
            "By session",
        ],
        rows,
        key_prefix=f"pkg_categories_{course_id}",
    )

    missing = inventory["missing_categories"]
    if missing:
        notice(
            "Missing content categories: "
            + ", ".join(category_label(key) for key in missing)
            + ". Upload and publish at least one material for each of them "
            "before the package can be considered complete.",
            variant="warning",
        )
    else:
        notice(
            "Every required content category has at least one material.",
            variant="success",
        )

    if inventory["publication_gaps"]:
        notice(
            "Categories with materials that are not visible to students yet "
            "(approve and publish them): "
            + ", ".join(
                category_label(key) for key in inventory["publication_gaps"]
            ),
            variant="info",
        )

    caption(
        f"{inventory['placed_count']} of {inventory['material_count']} "
        f"material(s) are placed in a module/topic; "
        f"{inventory['unplaced_count']} are not placed yet."
    )

    if inventory["uncategorized_count"]:
        with st.expander(
            f"Materials without a category ({inventory['uncategorized_count']})"
        ):
            st.caption(
                "These materials are not counted towards any package "
                "category. Classify them in Sources & Materials."
            )
            for entry in inventory["uncategorized_materials"]:
                st.markdown(
                    f"- {html.escape(entry['filename'])} "
                    f"({html.escape(entry['state'].replace('_', ' '))})"
                )

    if inventory["unrecognized_categories"]:
        st.warning(
            "Some materials carry a category that is not part of the "
            "package catalogue: "
            + ", ".join(
                sorted(inventory["unrecognized_categories"])
            )
            + "."
        )

    for record in inventory["categories"]:
        if not record["materials"]:
            continue
        with st.expander(
            f"{record['label']} ({record['total']} material(s))",
            expanded=False,
        ):
            st.caption(record["description"])
            for entry in record["materials"]:
                placement = (
                    "placed in module/topic" if entry["placed"] else "not placed"
                )
                visibility = (
                    "visible to students"
                    if entry["student_visible"]
                    else "not visible to students"
                )
                st.markdown(
                    f"- {html.escape(entry['filename'])} — "
                    f"{html.escape(entry['session_type_label'])} · "
                    f"{html.escape(entry['state'].replace('_', ' '))} · "
                    f"{visibility} · {placement}"
                )


def render(pipeline: Optional[Dict[str, Any]] = None) -> None:
    if not require_role(["teacher", "administrator"]):
        return
    inject_design_system()
    page_container()
    heading("Course Management", level=1)
    caption("Manage course materials, review extracted evidence, and control publication.")
    if not pipeline:
        notice("Course management backend is unavailable.", variant="critical")
        page_close()
        return

    vector_store = pipeline["vector_db"]
    service = pipeline["course_material_service"]
    course_service = _get_course_service(pipeline)
    _create_course(course_service)
    courses = vector_store.list_courses()
    if current_role() == "teacher":
        teacher_id = current_auth_user().get("id")
        courses = [
            course for course in courses
            if course.get("owner_user_id") == teacher_id
        ]
    if not courses:
        st.info("Create a course before adding learning materials.")
        page_close()
        return

    course_ids = [course["course_id"] for course in courses]
    saved_course = st.session_state.get("course_management_selected_course")
    if saved_course not in course_ids:
        saved_course = course_ids[0]
    selected_course = st.selectbox(
        "Manage course",
        course_ids,
        index=course_ids.index(saved_course),
        format_func=lambda course_id: next(
            course["title"] for course in courses if course["course_id"] == course_id
        ),
        key="course_management_selector",
    )
    st.session_state["course_management_selected_course"] = selected_course
    course_title = next(
        course["title"] for course in courses
        if course["course_id"] == selected_course
    )
    st.caption("Currently editing: " + course_title)
    _render_course_settings(course_service, selected_course)

    db_path = str(vector_store.meta_db_path)

    (
        materials_tab,
        structure_tab,
        package_tab,
        students_tab,
        ai_tab,
        concept_tab,
    ) = st.tabs(
        [
            "Sources & Materials",
            "Units & Lessons",
            "Course Package",
            "Students",
            "AI Guidance",
            "Concept Map",
        ]
    )
    with materials_tab:
        _render_materials(service, selected_course)
    with structure_tab:
        _render_course_structure(service, selected_course, db_path)
    with package_tab:
        _render_course_package(service, selected_course, course_title)
    with students_tab:
        _render_enrollment(course_service, selected_course)
    with ai_tab:
        _render_ai_guidance(course_service, selected_course, db_path, pipeline)
    with concept_tab:
        heading("Course Concept Map", level=2)
        caption(
            "Define the concepts of this course (grouped by lecture) so the "
            "diagnostic service can map student evidence to individual concepts."
        )
        render_concept_map_panel(selected_course, db_path)
    page_close()
