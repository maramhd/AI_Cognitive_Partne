"""AI Cognitive Partner Workspace screen.

Three-panel structure: Sources | Conversation | Studio.
Integrates with the existing backend pipeline (RAG, vector DB, LLM).
Conversation persists to the active database with student/course isolation.
Supports course introduction generated from approved materials.
Source selection actually affects RAG retrieval (not decorative).
"""

"""AI Cognitive Partner Workspace screen.

Three-panel structure: Sources | Conversation | Studio.
Integrates with the existing backend pipeline (RAG, vector DB, LLM).
Conversation persists to the active database with student/course isolation.
Supports course introduction generated from approved materials.
Source selection actually affects RAG retrieval (not decorative).

Conversation data access is delegated to ConversationService
(src.conversations.conversation_service), keeping database logic out of
the UI layer.
"""

import datetime as _dt
import html
import json
import uuid as _uuid
from typing import Optional

import streamlit as st

from ui.components import (
    audio_player_component,
    audio_recorder_component,
    badge,
    button,
    caption,
    card,
    divider,
    heading,
    inject_design_system,
    notice,
    page_container,
    page_close,
    status_pill,
)
from ui.design_tokens import SPACE_3, SPACE_4, SPACE_8
from ui.navigation import (
    current_role,
    current_user,
    current_auth_user,
    is_demo_mode,
    require_role,
)
from src.security.user_manager import has_course_access
from src.conversations.conversation_service import ConversationService
from src.analytics.activity_service import record_activity
from src.courses.audio_recording_service import (
    ensure_audio_tables,
    store_audio_recording,
    list_audio_recordings,
    read_audio_file,
    delete_audio_recording,
)


def _init_workspace_state() -> None:
    if "ws_collapsed_sources" not in st.session_state:
        st.session_state["ws_collapsed_sources"] = False
    if "ws_collapsed_studio" not in st.session_state:
        st.session_state["ws_collapsed_studio"] = False
    if "ws_conversations" not in st.session_state:
        st.session_state["ws_conversations"] = []
    if "ws_active_conversation_id" not in st.session_state:
        st.session_state["ws_active_conversation_id"] = None
    if "ws_course_intro_shown" not in st.session_state:
        st.session_state["ws_course_intro_shown"] = set()
    if "ws_logged_sources" not in st.session_state:
        st.session_state["ws_logged_sources"] = set()


def _get_db_path() -> str:
    if is_demo_mode():
        from demo_db_manager import DEMO_DB_PATH
        return str(DEMO_DB_PATH)
    from pathlib import Path
    return str(Path(__file__).resolve().parents[2] / "data" / "local_memory.db")


def _get_conversation_service(db_path: str) -> ConversationService:
    """Return a ConversationService for the given database path."""
    return ConversationService(db_path)


def _record_workspace_activity(db_path: str, student_id: str, course_id: str,
                               activity_type: str, activity_data: Optional[dict] = None) -> None:
    """Record workspace activity best-effort; analytics never blocks the chat."""
    if not student_id or not course_id or not db_path:
        return
    try:
        record_activity(db_path, student_id, course_id, activity_type, activity_data)
    except Exception:
        pass


def _load_conversations(
    conversation_service: ConversationService,
    student_id: str,
    course_id: str,
) -> list:
    """Load conversations for a student in a course."""
    return conversation_service.list_conversations(student_id, course_id)


def _create_conversation(
    conversation_service: ConversationService,
    student_id: str,
    course_id: str,
    title: str,
    role: str,
) -> str:
    """Create a new conversation in the database."""
    return conversation_service.create_conversation(
        student_id=student_id,
        course_id=course_id,
        title=title,
        role=role,
    )


def _save_message(
    conversation_service: ConversationService,
    conversation_id: str,
    role: str,
    content: str,
    sources_used: list,
    student_id: str,
    course_id: str,
    metadata: dict = None,
) -> str:
    """Save a conversation message to the database."""
    return conversation_service.save_message(
        conversation_id=conversation_id,
        role=role,
        content=content,
        sources_used=sources_used,
        student_id=student_id,
        course_id=course_id,
        metadata=metadata,
    )


def _get_conversation_messages(
    conversation_service: ConversationService,
    conversation_id: str,
    student_id: str,
    course_id: str,
) -> list:
    """Get messages for a conversation."""
    return conversation_service.get_messages(conversation_id, student_id, course_id)


def _conversation_belongs_to(
    conversation_service: ConversationService,
    conversation_id: str,
    student_id: str,
    course_id: str,
) -> bool:
    return conversation_service.conversation_belongs_to(
        conversation_id, student_id, course_id
    )


def _get_course_intro(student_id: str, course_id: str, db_path: str,
                      pipeline) -> str:
    """Generate a course introduction from approved materials."""
    # Check if intro was already shown for this conversation
    conv_id = st.session_state.get("ws_active_conversation_id")
    if conv_id and conv_id in st.session_state.get("ws_course_intro_shown", set()):
        return ""

    service = pipeline["course_material_service"]
    materials = service.list_student_materials(student_id, course_id)
    if not materials:
        return ""

    # Build context from material previews
    context_parts = []
    for m in materials[:5]:
        preview = m.get("metadata", {}).get("text_preview", "")
        if preview:
            context_parts.append(f"From {m['filename']}:\n{preview[:300]}")

    if not context_parts:
        return ""

    context = "\n\n".join(context_parts)

    # Generate introduction via LLM
    llm = pipeline["llm"]
    intro_prompt = (
        f"Based on the following course materials, write a brief introduction "
        f"for a student starting this course. Explain:\n"
        f"1. What the course is about\n"
        f"2. Its main topics\n"
        f"3. Important concepts\n"
        f"4. Available learning resources\n"
        f"5. How the student can use the AI Cognitive Partner\n\n"
        f"COURSE MATERIALS:\n{context}\n\n"
        f"Write in a welcoming, academic tone. Do not invent course objectives "
        f"not present in the materials. Keep it under 300 words."
    )

    response = llm.generate(
        prompt=intro_prompt,
        max_tokens=500,
        temperature=0.3,
        system_prompt="You are an academic assistant helping students understand their course.",
    )

    if response.success:
        intro = response.content.strip()
        # Mark intro as shown
        st.session_state.setdefault("ws_course_intro_shown", set()).add(conv_id)
        return intro
    return ""


def render_sources_panel(pipeline, process_files_fn=None, remove_source_fn=None) -> None:
    """Show materials authorized for the current role and course."""
    from ui.navigation import current_role, current_user

    vdb = pipeline["vector_db"]
    role = current_role()
    user = current_user()
    service = pipeline["course_material_service"]
    db_path = pipeline.get("db_path", "")

    if role == "student":
        auth_user = current_auth_user()
        student_id = auth_user.get("id", "")
        courses = service.list_student_courses(student_id)
    else:
        courses = vdb.list_courses()
        student_id = user.get("name", "")

    course_ids = [course["course_id"] for course in courses]
    if not course_ids:
        st.session_state["sources"] = []
        st.session_state["selected_sources"] = set()
        st.info("No enrolled course materials are available.")
        return

    if st.session_state.get("selected_course") not in course_ids:
        st.session_state["selected_course"] = course_ids[0]
    st.session_state["selected_course"] = st.selectbox(
        "Course", course_ids,
        index=course_ids.index(st.session_state["selected_course"]),
        format_func=lambda key: next(
            course["title"] for course in courses if course["course_id"] == key
        ),
        key="ws_course",
    )

    selected_course = st.session_state["selected_course"]

    if role == "student":
        documents = service.list_student_materials(student_id, selected_course)
        st.session_state["sources"] = [
            {
                "name": document["filename"],
                "type": document["source_type"].upper(),
                "size": f"{document['file_size'] / 1024:.1f} KB",
                "chunks": document.get("chunk_count", 0),
                "status": "published",
                "doc_id": document["doc_id"],
            }
            for document in documents
        ]
        if st.session_state.get("ws_active_course") != selected_course:
            st.session_state["selected_sources"] = {
                source["name"] for source in st.session_state["sources"]
            }
            st.session_state["ws_active_course"] = selected_course
    else:
        # Existing course materials must be visible to teachers as well,
        # otherwise only files uploaded in the current session can be discussed.
        teacher_documents = [
            document
            for document in vdb.list_documents()
            if document.get("course_id") == selected_course
            and document.get("status") == "ready"
            and document.get("enabled")
            and document.get("governance_status") == "approved"
            and service._is_published(document)
        ]
        st.session_state["sources"] = [
            {
                "name": document["filename"],
                "type": str(document.get("source_type", "")).upper(),
                "size": f"{document.get('file_size', 0) / 1024:.1f} KB",
                "chunks": document.get("chunk_count", 0),
                "status": "published",
                "doc_id": document["doc_id"],
            }
            for document in teacher_documents
        ]
        if st.session_state.get("ws_active_course") != selected_course:
            st.session_state["selected_sources"] = {
                source["name"] for source in st.session_state["sources"]
            }
            st.session_state["ws_active_course"] = selected_course

        uploaded_files = st.file_uploader(
            "Add course sources",
            accept_multiple_files=True,
            type=[
                "pdf", "docx", "pptx", "xlsx",
                "png", "jpg", "jpeg", "webp", "bmp",
                "mp4", "mov", "avi", "mkv", "m4v", "webm",
                "mp3", "wav", "m4a", "flac", "ogg",
            ],
            label_visibility="collapsed",
            key="ws_uploader",
        )
        if uploaded_files and button(
            "Process Files", key="ws_process", variant="primary", full_width=True
        ):
            if process_files_fn:
                process_files_fn(uploaded_files)
                st.rerun()
            else:
                notice("File processing backend unavailable.", variant="warning")

    st.markdown('<div style="height:0.5rem;"></div>', unsafe_allow_html=True)
    sources = st.session_state.get("sources", [])
    st.markdown(
        f"<div style='font-weight:600;font-size:0.8125rem;color:var(--acp-text);margin-bottom:0.5rem;'>"
        f"{len(sources)} source(s)</div>", unsafe_allow_html=True,
    )

    if sources:
        for i, source in enumerate(sources):
            status = source.get("status", "ready")
            is_selected = source["name"] in st.session_state.get("selected_sources", set())
            col_check, col_info, col_btn = st.columns([0.5, 4, 1])
            with col_check:
                checked = st.checkbox(
                    f"Select source: {source['name']}",
                    value=is_selected,
                    key=f"ws_sel_{i}",
                    label_visibility="collapsed",
                )
                if checked:
                    st.session_state.setdefault("selected_sources", set()).add(source["name"])
                    log_key = f"{selected_course}:{source['name']}"
                    logged = st.session_state.setdefault("ws_logged_sources", set())
                    if role == "student" and log_key not in logged:
                        _record_workspace_activity(
                            db_path, student_id, selected_course, "source_selected",
                            {
                                "doc_id": source.get("doc_id"),
                                "source_name": source["name"],
                            },
                        )
                        logged.add(log_key)
                else:
                    st.session_state.get("selected_sources", set()).discard(source["name"])
            with col_info:
                status_cls = "acp-badge--secondary" if status == "ready" else "acp-badge--outline"
                st.markdown(
                    f"<div style='font-weight:600;font-size:0.8125rem;'>{source['name']}</div>"
                    f"<div style='font-size:0.7rem;color:var(--acp-text-secondary);'>{source.get('type','Document')} &bull; {source.get('size','')} &bull; {source.get('chunks',0)} chunks</div>"
                    f"<span class='acp-badge {status_cls}' style='font-size:0.65rem;'>{status.upper()}</span>",
                    unsafe_allow_html=True,
                )
            with col_btn:
                if role != "student" and button(
                    "Remove", key=f"ws_rm_{i}", variant="secondary"
                ):
                    if remove_source_fn:
                        remove_source_fn(source["name"], source.get("doc_id"))
                        st.rerun()
                    else:
                        notice("Remove backend unavailable.", variant="warning")
            divider()
    else:
        st.markdown(
            "<div style='padding:2rem 1rem;text-align:center;color:var(--acp-text-secondary);'>"
            "<div style='font-weight:600;color:var(--acp-text);'>No sources yet</div>"
            "<div style='font-size:0.8125rem;'>Upload documents to get started.</div></div>",
            unsafe_allow_html=True,
        )

    st.markdown('<div style="height:1rem;"></div>', unsafe_allow_html=True)
    st.markdown("---", unsafe_allow_html=True)
    st.markdown('<div style="font-size:0.7rem;color:var(--acp-text-secondary);">System Status</div>', unsafe_allow_html=True)
    llm = pipeline.get("llm")
    if llm:
        try:
            status = llm.status()
            backend = status.get("backend", "none")
            if backend == "none":
                notice("LLM not available. Install Ollama and pull a model.", variant="warning")
            else:
                status_pill(f"LLM: {backend}", variant="success")
        except Exception as e:
            notice(f"LLM status error: {e}", variant="critical")
    emb = pipeline.get("embedding_generator")
    if emb:
        try:
            caption(f"Embeddings: {emb.get_model_name()}")
        except Exception:
            pass


def _render_message(message: dict) -> None:
    role = message["role"]
    if role == "user":
        content = html.escape(message["content"])
        st.markdown(
            "<div style='display:flex;justify-content:flex-end;margin:1rem 0;'><div style='max-width:72%;background:var(--acp-primary);color:var(--acp-text-inverse);border-radius:0 10px 10px 10px;padding:0.75rem 1rem;font-size:0.9rem;line-height:1.5;'>" + content + "</div></div>",
            unsafe_allow_html=True,
        )
    else:
        content = message.get(
            "interactive_content", html.escape(message["content"])
        )
        st.markdown(
            "<div style='display:flex;justify-content:flex-start;margin:1rem 0;'><div style='max-width:78%;background:var(--acp-surface);border:1px solid var(--acp-border);border-radius:10px;padding:0.875rem 1.125rem;font-size:0.9rem;line-height:1.6;color:var(--acp-text);box-shadow:var(--acp-shadow);'>" + content + "</div></div>",
            unsafe_allow_html=True,
        )
        if message.get("citations"):
            with st.expander("Source References", expanded=False):
                for cite in message["citations"]:
                    st.markdown(
                        "<div style='font-size:0.8125rem;color:var(--acp-text-secondary);"
                        f"margin:0.25rem 0;'>{html.escape(cite)}</div>",
                        unsafe_allow_html=True,
                    )
        if message.get("invalid_citations"):
            notice(
                "Some citation references are invalid or unsupported: " + ", ".join(f"[{n}]" for n in message["invalid_citations"]),
                variant="warning",
            )


def _citations_from_sources(sources: list) -> list:
    """Build human-readable citation strings from RAG source metadata."""
    citations = []
    for src in sources or []:
        if isinstance(src, str):
            citations.append(f"Source: {src}")
            continue
        if not isinstance(src, dict):
            continue
        cite = f"Source: {src.get('source_file', 'Unknown')}"
        meta = src.get("metadata") or {}
        timestamp = src.get("timestamp") or meta.get("timestamp_display")
        location = src.get("location")
        if location and location != "Source":
            cite += f" | {location}"
        elif src.get("page_number"):
            cite += f", Page: {src['page_number']}"
        if timestamp:
            cite += f" | Time: {timestamp}"
        excerpt = src.get("excerpt")
        if excerpt:
            cite += f" | Evidence: {excerpt[:240]}"
        visual = src.get("visual_analysis")
        if visual:
            cite += f" | Visual: {visual[:240]}"
        citations.append(cite)
    return citations


def _generate_conversation_title(first_message: str) -> str:
    """Generate a short conversation title from the first user message."""
    if not first_message or not first_message.strip():
        return "New Conversation"
    text = first_message.strip()
    # Take the first sentence or up to 60 characters.
    for end_char in (".", "!", "?", "\n"):
        idx = text.find(end_char)
        if idx != -1:
            text = text[:idx + 1]
            break
    title = text[:60].strip()
    if len(first_message.strip()) > 60:
        title += "..."
    return title or "New Conversation"


def _render_conversation_list(
    conversation_service: ConversationService,
    student_id: str,
    course_id: str,
    active_conv_id: Optional[str],
) -> None:
    """Render the list of previous conversations with reopen/delete actions."""
    conversations = conversation_service.list_conversations(student_id, course_id)
    if not conversations:
        notice("No previous conversations. Start by sending a message.", variant="info")
        return

    st.markdown(
        "<div style='font-weight:600;font-size:0.875rem;color:var(--acp-text);margin-bottom:0.5rem;'>"
        "Conversation History</div>",
        unsafe_allow_html=True,
    )

    for conv in conversations:
        conv_id = conv["conversation_id"]
        is_active = conv_id == active_conv_id
        title = conv.get("title") or "Untitled Conversation"
        updated = conv.get("updated_at", "")
        if updated:
            try:
                from datetime import datetime
                updated_display = datetime.fromisoformat(updated).strftime("%b %d, %H:%M")
            except Exception:
                updated_display = updated[:16]
        else:
            updated_display = ""

        with st.container(border=True):
            col_open, col_actions = st.columns([5, 1])
            with col_open:
                if st.button(
                    title,
                    key=f"open_conv_{conv_id}",
                    type="primary" if is_active else "secondary",
                    use_container_width=True,
                    help=f"Updated {updated_display}" if updated_display else None,
                ):
                    if not is_active:
                        st.session_state["ws_active_conversation_id"] = conv_id
                        st.session_state["chat_history"] = []
                        st.session_state["ws_course_intro_shown"] = set()
                        st.rerun()
            with col_actions:
                if st.button("🗑", key=f"delete_conv_{conv_id}", help="Delete conversation"):
                    try:
                        conversation_service.delete_conversation(conv_id, student_id, course_id)
                        if st.session_state.get("ws_active_conversation_id") == conv_id:
                            st.session_state["ws_active_conversation_id"] = None
                            st.session_state["chat_history"] = []
                        st.success("Conversation deleted.")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Could not delete conversation: {e}")
            st.caption(f"Updated: {updated_display}" if updated_display else "")


def _read_material_bytes(pipeline, role, student_id, course_id, doc_id, source_file):
    """Authorized file reader used by multimodal RAG.

    The course filter is applied on every read so a chunk from another course
    can never expose its original file, even if a filename is duplicated.
    """
    service = pipeline.get("course_material_service")
    if service is None:
        raise FileNotFoundError("Course material service is unavailable.")
    if not course_id:
        raise PermissionError("Select a course before reading source files.")

    if role == "student":
        # list_student_materials() enforces enrollment, approval, publication
        # and the active course in one place.
        document = next(
            (
                item
                for item in service.list_student_materials(student_id, course_id)
                if (doc_id and item["doc_id"] == doc_id)
                or (not doc_id and item["filename"] == source_file)
            ),
            None,
        )
        if document is None:
            raise PermissionError(
                "This material is not available in the selected course."
            )
    else:
        document = next(
            (
                item
                for item in service.vector_store.list_documents()
                if item.get("course_id") == course_id
                and (
                    (doc_id and item.get("doc_id") == doc_id)
                    or (not doc_id and item.get("filename") == source_file)
                )
            ),
            None,
        )
        if document is None:
            raise PermissionError(
                "This material does not belong to the selected course."
            )

    resolved = service._resolve_file_path(document)
    if resolved is None or not resolved.is_file():
        raise FileNotFoundError(f"Original file is unavailable: {source_file}")
    return resolved.read_bytes()


def _render_image_explainer(
    pipeline, conversation_service, conv_id, student_id, course_id, role
) -> None:
    """Optional tool: attach an image and ask the AI about it.

    This does not replace teacher-provided sources: the Sources panel and
    citations remain the basis of every course-related answer.
    """
    st.markdown('<div style="height:0.75rem;"></div>', unsafe_allow_html=True)
    st.caption("Optional: attach an image to ask about it directly")
    image_file = st.file_uploader(
        "Attach an image",
        type=["png", "jpg", "jpeg", "webp", "bmp", "tiff"],
        key="ws_explain_img_uploader",
        label_visibility="collapsed",
        accept_multiple_files=False,
    )
    question_col, button_col = st.columns([5, 1])
    with question_col:
        image_question = st.text_input(
            "Question about the image",
            placeholder="اشرح الصورة / Describe this image...",
            key="ws_explain_img_q",
            label_visibility="collapsed",
        )
    with button_col:
        explain = button(
            "Explain", key="ws_explain_img", variant="primary", full_width=True
        )

    if not (explain and image_file is not None and pipeline):
        return

    import os
    import tempfile

    from src.llm.local_llm import LocalLLM

    llm = pipeline.get("llm") or LocalLLM()
    if not llm.is_vision_available():
        try:
            from src.llm.ollama_manager import ensure_vision_ready

            ensure_vision_ready(llm)
        except Exception:
            pass
    if not llm.is_vision_available():
        notice(
            "No vision model is installed. Run `ollama pull moondream` "
            "(models are stored on the H: drive).",
            variant="warning",
        )
        return

    suffix = os.path.splitext(image_file.name)[1] or ".png"
    question = image_question.strip()
    prompt = question or (
        "Describe this image in detail. What does it show? List visible text, "
        "charts, diagrams and their meaning. Answer in Arabic if the question "
        "is in Arabic, otherwise in English."
    )
    if any("\u0600" <= ch <= "\u06ff" for ch in question):
        prompt += " Answer in Arabic."

    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
            handle.write(image_file.read())
            temporary_path = handle.name
        with st.spinner("Understanding the image..."):
            response = llm.generate_with_image(
                prompt=prompt,
                image_path=temporary_path,
                max_tokens=400,
                temperature=0.1,
            )
    finally:
        if temporary_path and os.path.exists(temporary_path):
            try:
                os.unlink(temporary_path)
            except OSError:
                pass

    if not response.success:
        st.error(f"Image understanding failed: {response.error}")
        return

    user_text = f"[Image: {image_file.name}] {question or 'Describe this image'}"
    if conv_id:
        try:
            _save_message(
                conversation_service, conv_id, "user", user_text,
                [], student_id, course_id,
            )
            _save_message(
                conversation_service, conv_id, "assistant", response.content,
                [], student_id, course_id,
                {"image": image_file.name, "vision": True},
            )
        except Exception as save_error:
            import logging
            logging.getLogger(__name__).warning(
                "Could not persist image explanation: %s", save_error
            )
        st.rerun()
    else:
        st.markdown(f"**You:** {user_text}")
        st.markdown(f"**AI:** {response.content}")


def render_chat_panel(pipeline) -> None:
    """Conversation panel: AI interaction with source-derived evidence.

    The conversation panel is ALWAYS visible. When no sources are selected,
    the user can still browse conversation history; sending new messages
    requires selecting at least one source. This ensures the conversation
    never disappears when the Sources or Studio panels are open.
    """
    sources = st.session_state.get("sources", [])
    selected_sources = st.session_state.get("selected_sources", set())

    if not sources:
        st.info(
            "No sources available for this course. "
            "Add materials in Course Management, then return here to start a conversation."
        )
    elif not selected_sources:
        st.info(
            f"{len(sources)} source(s) available. "
            "Select at least one source in the left panel to ask questions."
        )
    else:
        st.caption(
            f"Source-scoped retrieval: searching within {len(selected_sources)} selected source(s) only."
        )

    # Lesson focus (optional): teacher-defined lesson guidance will be applied
    # if a lesson ID is selected.
    lesson_options = st.session_state.get("ws_lesson_options", [])
    if lesson_options:
        st.selectbox(
            "Lesson focus (optional)",
            options=[""] + lesson_options,
            format_func=lambda x: "Course-level guidance" if x == "" else x,
            key="ws_selected_lesson",
            help="Select a lesson to apply the teacher's specific AI guidance for that lesson.",
        )

    # Load conversation messages from database
    db_path = pipeline.get("db_path", "")
    conversation_service = ConversationService(db_path)
    auth_user = current_auth_user()
    student_id = auth_user.get("id", "")
    role = current_role()
    course_id = st.session_state.get("selected_course")
    if not course_id:
        notice("Select a course before starting a conversation.", variant="warning")
        return
    if role == "student" and not has_course_access(db_path, student_id, course_id):
        st.session_state["ws_active_conversation_id"] = None
        st.session_state["chat_history"] = []
        notice(
            "You can use the assistant only within a course you are enrolled in."
            if student_id
            else "Please sign in with a student account to access a course.",
            variant="critical",
        )
        return

    # Load available lesson options for this course (from teacher-defined guidance)
    try:
        from src.courses.course_ai_prompt_service import list_course_ai_prompts
        _prompts = list_course_ai_prompts(db_path, course_id, include_inactive=False)
        _lesson_options = sorted({p.get("lesson_id") for p in _prompts if p.get("lesson_id")})
        st.session_state["ws_lesson_options"] = _lesson_options
    except Exception:
        st.session_state["ws_lesson_options"] = []

    conv_id = st.session_state.get("ws_active_conversation_id")
    if conv_id and not _conversation_belongs_to(
        conversation_service, conv_id, student_id, course_id
    ):
        conv_id = None
        st.session_state["ws_active_conversation_id"] = None
        st.session_state["chat_history"] = []

    # Conversation history list (always visible)
    _render_conversation_list(conversation_service, student_id, course_id, conv_id)

    st.markdown('<div style="height:1rem;"></div>', unsafe_allow_html=True)

    # New conversation button
    col_new, col_title = st.columns([3, 2])
    with col_new:
        if button("New Conversation", key="ws_new_conv", variant="secondary", full_width=True):
            title = f"Conversation {_dt.datetime.now().strftime('%Y-%m-%d %H:%M')}"
            new_conv_id = _create_conversation(
                conversation_service, student_id, course_id, title, role
            )
            st.session_state["ws_active_conversation_id"] = new_conv_id
            st.session_state["chat_history"] = []
            st.session_state["ws_course_intro_shown"] = set()
            st.rerun()

    # Show course introduction for new conversations
    if conv_id and not st.session_state.get("ws_course_intro_shown", set()).__contains__(conv_id):
        intro = _get_course_intro(student_id, course_id, db_path, pipeline)
        if intro:
            st.info(intro)

    # Optional image tool stays visible; teacher sources remain the basis of
    # grounded, cited answers in the conversation below.
    _render_image_explainer(
        pipeline, conversation_service, conv_id, student_id, course_id, role
    )

    # Only show the chat input if there is an active conversation
    if not conv_id:
        st.info("Select a previous conversation above or start a new one to begin chatting.")
        return

    # Display conversation messages
    messages = _get_conversation_messages(
        conversation_service, conv_id, student_id, course_id
    )
    st.session_state["chat_history"] = []
    for m in messages:
        # m["sources_used"] comes from ConversationService.get_messages() which
        # already deserializes the stored JSON string into a Python list.
        # Do NOT call json.loads() again — that raises TypeError on a list.
        raw_sources = m.get("sources_used")
        if isinstance(raw_sources, str):
            try:
                parsed_sources = json.loads(raw_sources) if raw_sources else []
            except (json.JSONDecodeError, TypeError):
                parsed_sources = []
        elif isinstance(raw_sources, list):
            parsed_sources = raw_sources
        elif isinstance(raw_sources, dict):
            parsed_sources = [raw_sources]
        else:
            parsed_sources = []
        st.session_state["chat_history"].append({
            "role": m["role"],
            "content": m["content"],
            "citations": _citations_from_sources(parsed_sources),
            "sources_used": parsed_sources,
            "invalid_citations": [],
        })

    for msg in st.session_state.get("chat_history", []):
        _render_message(msg)

    st.markdown('<div style="height:1rem;"></div>', unsafe_allow_html=True)

    query = st.text_input(
        "Ask a question",
        placeholder="Ask about your sources...",
        key="ws_chat_input",
        label_visibility="collapsed",
    )
    c1, c2 = st.columns([5, 1])
    with c1:
        send = button("Send", key="ws_send", variant="primary", full_width=True)
    with c2:
        st.write("")  # spacer

    if send and query.strip() and pipeline:
        # Auto-generate title from the first message if this is the first user message
        existing_messages = st.session_state.get("chat_history", [])
        user_messages = [m for m in existing_messages if m["role"] == "user"]
        if not user_messages:
            auto_title = _generate_conversation_title(query)
            try:
                conversation_service.update_conversation_title(
                    conv_id, student_id, course_id, auto_title
                )
            except Exception:
                pass  # Title update is non-critical

        with st.spinner("Thinking..."):
            try:
                enabled = list(st.session_state.get("selected_sources", []))
                # Source-scoped: only selected sources are searched.
                # Teacher guidance: course/lesson prompt is applied inside RAG.
                result = pipeline["rag_generator"].generate_response(
                    query,
                    enabled_sources=enabled,
                    course_id=course_id,
                    student_id=student_id if role == "student" else None,
                    lesson_id=st.session_state.get("ws_selected_lesson"),
                    db_path=pipeline.get("db_path", ""),
                    # Authorized reader for teacher-attached images/videos.
                    file_reader=lambda doc_id, source_file: _read_material_bytes(
                        pipeline, role, student_id, course_id, doc_id, source_file
                    ),
                )
                st.session_state["chat_history"].append({"role": "user", "content": query})

                interactive = None
                if result.sources_used:
                    try:
                        from app_helpers import create_interactive_citations
                        interactive = create_interactive_citations(
                            html.escape(result.response), result.sources_used
                        )
                    except Exception:
                        pass

                citations = _citations_from_sources(result.sources_used)

                assistant_msg = {
                    "role": "assistant",
                    "content": result.response,
                    "interactive_content": interactive,
                    "citations": citations,
                    "sources_used": result.sources_used,
                    "invalid_citations": getattr(result, "invalid_citations", []),
                }
                st.session_state["chat_history"].append(assistant_msg)

                # Save to database
                _save_message(
                    conversation_service, conv_id, "user", query, enabled,
                    student_id, course_id,
                )
                _save_message(
                    conversation_service, conv_id, "assistant", result.response,
                    result.sources_used, student_id, course_id,
                    {"citations": citations},
                )

                if role == "student":
                    _record_workspace_activity(
                        db_path, student_id, course_id, "chat_query",
                        {
                            "query_length": len(query.strip()),
                            "source_count": len(enabled),
                            "sources": enabled,
                        },
                    )

                st.rerun()
            except Exception as e:
                st.error(f"Error: {e}")
                import logging
                logging.getLogger(__name__).error(f"Chat error: {e}", exc_info=True)


STUDIO_PROMPTS = {
    "Study Guide": (
        "Create a concise study guide with learning objectives, key takeaways, "
        "and a milestone review."
    ),
    "Key Concepts": (
        "Create a glossary of the key concepts and formulas found in the sources, "
        "with a one-sentence explanation for each."
    ),
    "Flashcards": (
        "Create 10 recall flashcards as Question / Answer pairs. Do not add facts "
        "that are not in the sources."
    ),
    "Practice Quiz": (
        "Create a 10-question practice quiz with answers and citations, based only "
        "on the approved course sources."
    ),
    "Cohort FAQs": (
        "List common learner questions answered by the sources, with concise "
        "cited answers."
    ),
    "Learning Summary": (
        "Create an executive synthesis of the course materials: main themes, "
        "practical implications, and open questions."
    ),
}


def render_studio_panel(pipeline) -> None:
    """Generate real study outputs from the selected course sources."""
    if not st.session_state.get("sources"):
        st.markdown(
            "<div style='padding:3rem 1rem;text-align:center;color:var(--acp-text-secondary);'>"
            "<div style='font-weight:600;color:var(--acp-text);'>Studio</div>"
            "<div style='font-size:0.8125rem;'>Add sources to generate study materials.</div></div>",
            unsafe_allow_html=True,
        )
        return

    output = st.session_state.get("studio_output")
    if output:
        with card():
            st.markdown(
                f"<div style='font-weight:600;font-size:0.875rem;color:var(--acp-text);'>"
                f"{html.escape(output.get('title', 'Studio output'))}</div>",
                unsafe_allow_html=True,
            )
            st.markdown(output.get("content", ""))
            sources = output.get("sources_used") or []
            if sources:
                st.caption(f"Grounded in {len(sources)} approved source(s).")
            if button("Clear output", key="ws_studio_clear", variant="secondary", full_width=True):
                st.session_state.pop("studio_output", None)
                st.rerun()
        st.markdown('<div style="height:1rem;"></div>', unsafe_allow_html=True)

    st.markdown("<div style='font-size:0.8125rem;color:var(--acp-text-secondary);margin-bottom:0.75rem;'>Generate study materials from your sources:</div>", unsafe_allow_html=True)
    features = [
        ("Study Guide", "Lecture takeaways & milestone review", "Generate"),
        ("Key Concepts", "Glossary with syllabus formulas", "View"),
        ("Flashcards", "Recall cards on BMC quadrants", "Practice"),
        ("Practice Quiz", "10-question rubric check", "Start"),
        ("Cohort FAQs", "Peer questions resolved by rubric", "Browse"),
        ("Learning Summary", "Midterm executive synthesis", "Generate"),
    ]
    for title, desc, action in features:
        with card():
            st.markdown(
                f"<div style='font-weight:600;font-size:0.875rem;color:var(--acp-text);margin-bottom:0.25rem;'>{title}</div>"
                f"<div style='font-size:0.75rem;color:var(--acp-text-secondary);margin-bottom:0.5rem;'>{desc}</div>",
                unsafe_allow_html=True,
            )
            if button(action, key=f"ws_gen_{title}", variant="primary", full_width=True):
                rag = pipeline.get("rag_generator") if pipeline else None
                if not rag:
                    notice("The RAG pipeline is not ready.", variant="warning")
                    continue
                auth_user = current_auth_user()
                role = current_role()
                student_id = auth_user.get("id", "") if role == "student" else ""
                course_id = st.session_state.get("selected_course")
                enabled = list(st.session_state.get("selected_sources", set()))
                query = (
                    f"{STUDIO_PROMPTS[title]} Respond entirely in English. Use only "
                    "the retrieved course sources and cite each factual claim with "
                    "[1], [2], etc. If the sources are insufficient, say so clearly."
                )
                try:
                    with st.spinner(f"Generating {title}..."):
                        result = rag.generate_response(
                            query,
                            enabled_sources=enabled or None,
                            course_id=course_id,
                            student_id=student_id or None,
                            lesson_id=st.session_state.get("ws_selected_lesson"),
                            db_path=pipeline.get("db_path", ""),
                            max_tokens=384,
                        )
                    st.session_state["studio_output"] = {
                        "title": title,
                        "content": result.response,
                        "sources_used": result.sources_used,
                    }
                    if role == "student" and student_id and course_id:
                        activity_type = (
                            "quiz_attempt" if title == "Practice Quiz" else "chat_query"
                        )
                        _record_workspace_activity(
                            pipeline.get("db_path", ""), student_id, course_id,
                            activity_type,
                            {"studio_tool": title, "source_count": len(enabled)},
                        )
                    st.rerun()
                except Exception as error:
                    notice(f"{title} generation failed: {error}", variant="critical")


def _render_audio_recorder_panel(pipeline) -> None:
    """Audio recorder panel for students to record voice notes (NotebookLM style)."""
    auth_user = current_auth_user()
    student_id = auth_user.get("id", "")
    role = current_role()
    course_id = st.session_state.get("selected_course")
    db_path = pipeline.get("db_path", "") if pipeline else ""

    if not student_id or not course_id:
        notice("Please select a course first to record an audio note.", variant="warning")
        return

    # Ensure audio tables exist
    try:
        ensure_audio_tables(db_path)
    except Exception as e:
        notice(f"Could not initialize the audio recordings tables: {e}", variant="critical")
        return

    st.markdown(
        f"<div style='font-weight:600;font-size:0.875rem;color:var(--acp-text);margin-bottom:{SPACE_3};'>"
        "New audio recording</div>",
        unsafe_allow_html=True,
    )

    recorder_key = f"audio_rec_{course_id}"
    is_recording = st.session_state.get(f"acp_is_recording_{course_id}", False)
    recorded = audio_recorder_component(key=recorder_key, is_recording=is_recording)

    if recorded:
        st.session_state[f"acp_is_recording_{course_id}"] = False
        st.rerun()

    # Handle file upload from recorder (the recorder populates a hidden file input)
    # We check session state for a pending audio file
    pending_audio = st.session_state.get(f"acp_pending_audio_{course_id}")
    if pending_audio:
        filename = pending_audio["name"]
        content = pending_audio["content"]
        try:
            recording_id = store_audio_recording(
                db_path=db_path,
                course_id=course_id,
                student_id=student_id,
                filename=filename,
                content=content,
                mime_type=pending_audio.get("mime_type", "audio/webm"),
                duration_seconds=pending_audio.get("duration_seconds"),
            )
            st.session_state.pop(f"acp_pending_audio_{course_id}", None)
            st.success(f"Audio recording saved: {filename}")
            st.rerun()
        except Exception as e:
            st.error(f"Failed to save the recording: {e}")

    st.markdown(f"<div style='height:{SPACE_4};'></div>", unsafe_allow_html=True)
    st.markdown(
        f"<div style='font-weight:600;font-size:0.875rem;color:var(--acp-text);margin-bottom:{SPACE_3};'>"
        "Saved recordings</div>",
        unsafe_allow_html=True,
    )

    try:
        recordings = list_audio_recordings(db_path, course_id, student_id)
    except Exception as e:
        recordings = []
        notice(f"Could not load recordings: {e}", variant="warning")

    if not recordings:
        notice("No audio recordings yet.", variant="info")
        return

    for rec in recordings[:10]:
        with st.container(border=True):
            col1, col2, col3 = st.columns([3, 2, 1])
            with col1:
                st.markdown(f"**{rec['filename']}**")
                st.caption(
                    f"{rec.get('duration_display', 'N/A')} · "
                    f"{rec.get('file_size', 0) / 1024:.1f} KB · "
                    f"{rec.get('status', 'uploaded')}"
                )
            with col2:
                audio_bytes = read_audio_file(db_path, rec["recording_id"], student_id, course_id)
                if audio_bytes:
                    audio_player_component(audio_bytes, rec["filename"], key=f"audio_play_{rec['recording_id']}")
            with col3:
                if st.button("Delete", key=f"del_audio_{rec['recording_id']}", variant="secondary"):
                    try:
                        delete_audio_recording(db_path, rec["recording_id"], student_id, course_id)
                        st.success("Recording deleted.")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Failed to delete: {e}")


def render(pipeline=None, process_files_fn=None, remove_source_fn=None) -> None:
    """Render the three-column workspace. `pipeline` is injected by app.py."""
    if not require_role(["student", "teacher"]):
        return

    inject_design_system()
    _init_workspace_state()
    role = current_role()

    heading("AI Cognitive Partner Workspace", level=1)
    caption("Sources &bull; Conversation &bull; Studio")

    # Pipeline required
    if pipeline is None:
        notice(
            "AI workspace backend is not available. This panel runs in demo mode "
            "until the RAG pipeline initializes.",
            variant="warning",
        )
        page_close()
        return

    # Collapsible side panels layout
    left_collapsed = st.session_state["ws_collapsed_sources"]
    right_collapsed = st.session_state["ws_collapsed_studio"]

    if left_collapsed and right_collapsed:
        col_w = [1, 4]
        two_cols = True
    elif left_collapsed or right_collapsed:
        col_w = [0.5, 4, 1]
        two_cols = False
    else:
        col_w = [1, 2, 1]
        two_cols = False

    if two_cols:
        left, center = st.columns(col_w)
        right = None
    else:
        left, center, right = st.columns(col_w)

    with left:
        top = st.columns([3, 2])
        with top[0]:
            heading("Sources", level=3)
        with top[1]:
            if button("Expand" if left_collapsed else "Collapse", key="ws_toggle_left", variant="secondary"):
                st.session_state["ws_collapsed_sources"] = not left_collapsed
                st.rerun()
        if not left_collapsed:
            render_sources_panel(pipeline, process_files_fn=process_files_fn, remove_source_fn=remove_source_fn)
            # Audio recorder panel for students (NotebookLM style voice notes)
            if role == "student":
                st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)
                _render_audio_recorder_panel(pipeline)

    with center:
        heading("Conversation", level=3)
        render_chat_panel(pipeline)

    if right is not None:
        with right:
            top = st.columns([3, 2])
            with top[0]:
                heading("Studio", level=3)
            with top[1]:
                if button("Expand" if right_collapsed else "Collapse", key="ws_toggle_right", variant="secondary"):
                    st.session_state["ws_collapsed_studio"] = not right_collapsed
                    st.rerun()
            if not right_collapsed:
                render_studio_panel(pipeline)

    page_close()
