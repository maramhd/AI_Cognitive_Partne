"""AI Cognitive Partner Workspace screen.

Three-panel structure: Sources | Conversation | Studio.
Integrates with the existing backend pipeline (RAG, vector DB, LLM).
Conversation persists to the active database with student/course isolation.
Shows an exact excerpt from approved course materials when a conversation starts.
Source selection actually affects RAG retrieval (not decorative).
"""

"""AI Cognitive Partner Workspace screen.

Three-panel structure: Sources | Conversation | Studio.
Integrates with the existing backend pipeline (RAG, vector DB, LLM).
Conversation persists to the active database with student/course isolation.
Shows an exact excerpt from approved course materials when a conversation starts.
Source selection actually affects RAG retrieval (not decorative).

Conversation data access is delegated to ConversationService
(src.conversations.conversation_service), keeping database logic out of
the UI layer.
"""

import datetime as _dt
import html
import json
import uuid as _uuid
from typing import Any, Dict, Optional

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
    toast,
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
    from src.core.config import production_db_path
    return production_db_path()


def _get_conversation_service(db_path: str) -> ConversationService:
    """Return a ConversationService for the given database path."""
    return ConversationService(db_path)


def _reset_pipeline_state() -> None:
    """Allow the app shell to retry pipeline initialization on the next rerun."""
    st.session_state["pipeline"] = None
    st.session_state["pipeline_initialized"] = False
    st.session_state["pipeline_error"] = None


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
    selected_source_ids: Optional[list] = None,
) -> str:
    """Create a new conversation in the database."""
    return conversation_service.create_conversation(
        student_id=student_id,
        course_id=course_id,
        title=title,
        role=role,
        selected_source_ids=selected_source_ids,
    )


def _persist_conversation_sources(
    pipeline,
    role: str,
    student_id: str,
    course_id: str,
    selected_sources,
) -> None:
    """Best-effort: remember which sources the active conversation discusses."""
    conv_id = st.session_state.get("ws_active_conversation_id")
    if not conv_id or not student_id or not course_id:
        return
    try:
        db_path = pipeline.get("db_path", "") if pipeline else ""
        if not db_path:
            return
        ConversationService(db_path).update_conversation_sources(
            conv_id, student_id, course_id, sorted(selected_sources or [])
        )
    except Exception:
        # Selection persistence must never block the chat UI.
        logger.debug("Could not persist conversation sources", exc_info=True)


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
    """Show a quoted source excerpt; never invent an unsolicited AI summary."""
    # Check if intro was already shown for this conversation
    conv_id = st.session_state.get("ws_active_conversation_id")
    if conv_id and conv_id in st.session_state.get("ws_course_intro_shown", set()):
        return ""

    service = pipeline["course_material_service"]
    materials = service.list_student_materials(student_id, course_id)
    if not materials:
        return ""

    # Keep welcome content verbatim so it cannot invent course resources or
    # learning objectives. Actual AI generation happens only after a learner
    # submits a question to the source-grounded RAG flow.
    context_parts = []
    for m in materials[:5]:
        preview = m.get("metadata", {}).get("text_preview", "")
        if preview:
            context_parts.append(f"Source: {m['filename']}\n{preview[:300]}")

    if not context_parts:
        return ""

    intro = "Course-material excerpt (verbatim; not an AI-generated summary):\n\n"
    intro += "\n\n".join(context_parts)
    st.session_state.setdefault("ws_course_intro_shown", set()).add(conv_id)
    return intro


def _overview_from_titles(count: int, titles: list) -> str:
    """Cheap fallback overview built from material names (no LLM needed)."""
    import re as _re

    topics = []
    seen = set()
    for title in titles:
        name = _re.sub(r"\.[A-Za-z0-9]{1,5}$", "", str(title).strip())
        name = _re.sub(r"[_\-]+", " ", name)
        name = _re.sub(r"\s+", " ", name).strip()
        if len(name) < 3:
            continue
        # Skip hash-like generated names.
        if _re.fullmatch(r"[0-9a-fA-F\s]{12,}", name):
            continue
        if name.lower() in seen:
            continue
        seen.add(name.lower())
        topics.append(name[:60])
        if len(topics) >= 5:
            break
    if topics:
        return (
            f"This course includes {count} learning materials covering: "
            + ", ".join(topics) + "."
        )
    return f"This course includes {count} learning materials."


def _course_overview_text(pipeline, course_id: str, materials: list) -> str:
    """Brief, natural overview of course content — never a raw file list.

    Scales to hundreds of materials: only a short summary is produced,
    cached per course so the local LLM runs at most once per session.
    """
    if not materials:
        return (
            "This course has no published materials yet. "
            "Your instructor can add them from Course Management."
        )

    titles, previews = [], []
    for m in materials:
        name = str(m.get("filename") or m.get("title") or "").strip()
        if name:
            titles.append(name)
        preview = str((m.get("metadata") or {}).get("text_preview") or "").strip()
        if preview:
            previews.append(preview)

    sig = f"{course_id}:{len(materials)}:{'|'.join(sorted(titles))[:500]}"
    cache = st.session_state.setdefault("ws_course_overview_cache", {})
    if sig in cache:
        return cache[sig]

    text = _overview_from_titles(len(titles), titles)

    llm = (pipeline or {}).get("llm")
    try:
        if llm is not None and llm.is_available():
            items = []
            for i, title in enumerate(titles[:15]):
                line = f"- {title}"
                if i < len(previews):
                    line += f": {previews[i][:160]}"
                items.append(line)
            prompt = (
                "A student just opened the chat for a course. Here are its "
                "learning materials (file names and short excerpts):\n"
                + "\n".join(items)
                + "\n\nWrite 2-3 natural sentences (max 55 words) describing "
                "what this course covers. Do not list file names, do not use "
                "bullets or headings, and do not invent topics that are not "
                "in the data. If the material names are Arabic, answer in "
                "Arabic; otherwise answer in English."
            )
            with st.spinner("Preparing your course overview..."):
                resp = llm.generate(prompt, max_tokens=220, temperature=0.4)
            content = str(getattr(resp, "content", "") or "").strip()
            if content and not getattr(resp, "error", None):
                text = content
    except Exception:
        pass

    cache[sig] = text
    return text


def _render_course_welcome(pipeline, course_id: str, student_name: str,
                           materials: list, sources: list,
                           selected_sources) -> None:
    """Notebook-style empty state: greeting + brief content overview.

    Shows a short natural-language glimpse of the course instead of
    listing every material (which would not scale to hundreds of files).
    """
    overview = _course_overview_text(pipeline, course_id, materials)
    name = html.escape(student_name or "there")
    overview_html = html.escape(overview).replace("\n", "<br>")

    if not sources:
        hint = (
            "No materials are available yet — ask your instructor to add "
            "them from Course Management."
        )
    elif not selected_sources:
        hint = (
            "Select at least one source in the panel on the left, then ask "
            "anything about it."
        )
    else:
        hint = (
            "Ask anything about the course, attach an image with ➕ to "
            "analyze it, or send your work for feedback."
        )

    st.markdown(
        "<div style='max-width:760px;margin:1.5rem auto 1rem auto;text-align:center;"
        "padding:1.75rem 1.75rem 1.5rem 1.75rem;background:var(--acp-surface);"
        "border:1px solid var(--acp-border);border-radius:14px;"
        "box-shadow:var(--acp-shadow);'>"
        "<div style='font-size:1.5rem;line-height:1;'>&#10022;</div>"
        f"<div style='font-size:1.125rem;font-weight:600;color:var(--acp-text);"
        f"margin:0.5rem 0 0.5rem 0;'>Welcome back, {name}</div>"
        f"<div style='font-size:0.9rem;line-height:1.65;"
        f"color:var(--acp-text-secondary);margin-bottom:0.85rem;'>"
        f"{overview_html}</div>"
        f"<div style='font-size:0.8125rem;line-height:1.5;"
        f"color:var(--acp-text-secondary);'>{html.escape(hint)}</div>"
        "</div>",
        unsafe_allow_html=True,
    )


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
                "mp4", "mov", "avi", "mkv", "m4v", "mpeg", "mpg", "webm",
                "mp3", "wav", "m4a", "flac", "ogg", "aac", "opus", "wma",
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

    # Voice notes sit directly above the file list so a student can record
    # without scrolling past their materials. Teachers never record here.
    if role == "student":
        _render_audio_recorder_panel(pipeline)
        st.markdown('<div style="height:0.75rem;"></div>', unsafe_allow_html=True)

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
                # Detect a real selection change so the database is only
                # written when the user actually toggles a checkbox.
                _before = source["name"] in st.session_state.get("selected_sources", set())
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
                if checked != _before:
                    _persist_conversation_sources(
                        pipeline, role, student_id, selected_course,
                        st.session_state.get("selected_sources", set()),
                    )
            with col_info:
                status_cls = "acp-badge--secondary" if status == "ready" else "acp-badge--outline"
                st.markdown(
                    f"<div style='font-weight:600;font-size:0.8125rem;'>{source['name']}</div>"
                    f"<div style='font-size:0.7rem;color:var(--acp-text-secondary);'>{source.get('type','Document')} &bull; {source.get('size','')} &bull; {source.get('chunks',0)} chunks</div>"
                    f"<span class='acp-badge {status_cls}' style='font-size:0.65rem;'>{status.upper()}</span>",
                    unsafe_allow_html=True,
                )
                if source.get("type", "").lower() in {
                    "image", "png", "jpg", "jpeg", "webp", "bmp", "tiff"
                }:
                    try:
                        document = service._get_document(source["doc_id"])
                        image_path = service._resolve_file_path(document)
                        if image_path and image_path.is_file():
                            st.image(
                                str(image_path),
                                use_container_width=True,
                                caption=source["name"],
                            )
                        image_chunks = vdb.get_chunks_for_document(source["doc_id"])
                        if image_chunks:
                            with st.expander("Open Source Guide", expanded=False):
                                from ui.image_source_guide import render_student_image_guide

                                guide_metadata = dict(
                                    (image_chunks[0].get("metadata") or {})
                                    if image_chunks else {}
                                )
                                embedded_analysis = guide_metadata.get("image_analysis")
                                if isinstance(embedded_analysis, dict):
                                    guide_metadata = {
                                        **embedded_analysis,
                                        **guide_metadata,
                                    }
                                render_student_image_guide(
                                    source_filename=source["name"],
                                    metadata=guide_metadata,
                                    pipeline=pipeline,
                                    doc_id=source["doc_id"],
                                    enabled_sources=[source["name"]],
                                    course_id=selected_course,
                                    student_id=student_id,
                                    role=role,
                                    file_reader=lambda doc_id, source_file: _read_material_bytes(
                                        pipeline, role, student_id, selected_course,
                                        doc_id, source_file
                                    ),
                                )
                        else:
                            st.caption(
                                "The image is stored. Its OCR and analysis will appear "
                                "when processing is complete."
                            )
                    except Exception as error:
                        st.warning(
                            f"Image source guide is temporarily unavailable: {error}"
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


def _assistant_html(text: str, sources: Optional[list] = None) -> str:
    """Turn raw assistant text into clean display HTML.

    Escapes the text, converts the few harmless markdown constructs the
    model may still emit (bold, italic, headings, bullets, inline code)
    into real HTML, and finally replaces [1] style references with
    NotebookLM-like interactive citation pills. Anything else the model
    prints (JSON, hashes, symbols) stays as plain visible text — never
    raw markdown characters like ** or #.
    """
    import re as _re

    out = html.escape(text or "")
    if not out:
        return ""
    # Headings → bold lines (no # characters left on screen).
    out = _re.sub(r"(?m)^#{1,6}[ \t]*(.+)$", r"<strong>\1</strong>", out)
    # Horizontal rules → remove.
    out = _re.sub(r"(?m)^[ \t]*[-*_]{3,}[ \t]*$", "", out)
    # Bold **x** and italic *x* / _x_.
    out = _re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", out)
    out = _re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"<em>\1</em>", out)
    out = _re.sub(r"(?<![\w])_([^_\n]+)_(?![\w])", r"<em>\1</em>", out)
    # Inline code `x`.
    out = _re.sub(r"`([^`\n]+)`", r"<code>\1</code>", out)
    # Bullet lines → visible bullet (safe inside a div, no list nesting).
    out = _re.sub(r"(?m)^[ \t]*[-*][ \t]+", "&bull; ", out)
    # Line breaks.
    out = out.replace("\n\n", "<br><br>").replace("\n", "<br>")

    if sources:
        try:
            from app_helpers import create_interactive_citations
            out = create_interactive_citations(out, sources)
        except Exception:
            pass
    return out


def _render_message(message: dict) -> None:
    role = message["role"]
    if role == "user":
        content = html.escape(message["content"])
        st.markdown(
            "<div style='display:flex;justify-content:flex-end;margin:1rem 0;'><div style='max-width:72%;background:var(--acp-primary);color:var(--acp-text-inverse);border-radius:0 10px 10px 10px;padding:0.75rem 1rem;font-size:0.9rem;line-height:1.5;'>" + content + "</div></div>",
            unsafe_allow_html=True,
        )
    else:
        # Rebuild from the stored text every render so markdown never
        # leaks as raw symbols and citations always match the sources.
        content = _assistant_html(
            message.get("content") or "", message.get("sources_used") or []
        )
        if not content:
            # Legacy fallback (e.g. messages stored only as HTML).
            content = message.get("interactive_content") or ""
        # Notebook-style assistant row: ✦ avatar on the left, answer card
        # beside it so the assistant's place is visually distinct from the
        # learner's right-aligned bubble.
        st.markdown(
            "<div style='display:flex;justify-content:flex-start;align-items:flex-start;"
            "gap:0.625rem;margin:1rem 0;'>"
            "<div style='flex:0 0 auto;width:2rem;height:2rem;border-radius:50%;"
            "background:var(--acp-primary);color:var(--acp-text-inverse);"
            "display:flex;align-items:center;justify-content:center;"
            "font-size:0.9rem;font-weight:600;box-shadow:var(--acp-shadow);'>&#10022;</div>"
            "<div style='flex:1 1 auto;min-width:0;max-width:78%;background:var(--acp-surface);"
            "border:1px solid var(--acp-border);border-radius:0 10px 10px 10px;"
            "padding:0.875rem 1.125rem;font-size:0.9rem;line-height:1.6;"
            "color:var(--acp-text);box-shadow:var(--acp-shadow);'>" + content + "</div>"
            "</div>",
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
    """Build human-readable citation strings from RAG source metadata.

    Media sources (video/audio) get time ranges in the citation, like
    Google NotebookLM: "Source: video.mp4 | Time: 00:00:08 - 00:00:29".
    """
    citations = []
    for index, src in enumerate(sources or [], start=1):
        if isinstance(src, str):
            citations.append(f"[{index}] Source: {src}")
            continue
        if not isinstance(src, dict):
            continue
        meta = src.get("metadata") or {}
        reference = src.get("reference") or f"[{index}]"
        cite = f"{reference} Source: {src.get('source_file', 'Unknown')}"
        if src.get("source_type") in ("video", "audio"):
            ts = meta.get("timestamp_display") or src.get("timestamp")
            start = meta.get("video_timestamp_start") or meta.get("audio_timestamp_start")
            end = meta.get("video_timestamp_end") or meta.get("audio_timestamp_end")
            if ts:
                cite += f" | Time: {ts}"
            elif start is not None or end is not None:
                cite += f" | Time: {start} - {end}"
        elif src.get("page_number"):
            cite += f", Page: {src['page_number']}"
        elif meta.get("page_number"):
            cite += f", Page: {meta['page_number']}"
        timestamp = src.get("timestamp") or meta.get("timestamp_display")
        if timestamp and "Time:" not in cite:
            cite += f" | Time: {timestamp}"
        excerpt = src.get("excerpt") or meta.get("transcript_text")
        if excerpt:
            cite += f" | Evidence: {str(excerpt)[:240]}"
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
                        # Restore the source selection saved with this
                        # conversation so each thread keeps discussing the
                        # same sources (NotebookLM-style scoping).
                        raw_sel = conv.get("selected_source_ids")
                        if isinstance(raw_sel, str):
                            try:
                                raw_sel = json.loads(raw_sel) if raw_sel else []
                            except (json.JSONDecodeError, TypeError):
                                raw_sel = []
                        if not isinstance(raw_sel, list):
                            raw_sel = []
                        available = {s.get("name") for s in st.session_state.get("sources", [])}
                        restored = {s for s in raw_sel if s in available}
                        if raw_sel and restored:
                            st.session_state["selected_sources"] = restored
                        elif raw_sel and not restored:
                            # Stored sources are gone (unpublished/removed):
                            # keep everything available selected instead of an
                            # empty set that would silently block retrieval.
                            st.session_state["selected_sources"] = available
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
    pipeline, conversation_service, conv_id, student_id, course_id, role,
    process_files_fn=None,
) -> None:
    """Attach an image or course file for immediate explanation or correction."""
    st.markdown('<div style="height:0.75rem;"></div>', unsafe_allow_html=True)
    st.caption("+ Attach an image or file")
    image_file = st.file_uploader(
        "Attach an image or file",
        type=[
            "png", "jpg", "jpeg", "webp", "bmp", "tiff",
            "pdf", "docx", "pptx", "xlsx", "txt",
            "mp3", "wav", "m4a", "flac", "ogg", "aac", "opus",
            "mp4", "mov", "avi", "mkv", "m4v", "mpeg", "mpg", "webm",
        ],
        key="ws_explain_img_uploader_exp",
        label_visibility="collapsed",
        accept_multiple_files=False,
    )
    question_col, button_col = st.columns([5, 1])
    with question_col:
        image_question = st.text_input(
            "Question about the image",
            placeholder="Describe this image...",
            key="ws_explain_img_q",
            label_visibility="collapsed",
        )
    with button_col:
        explain = button(
            "Explain", key="ws_explain_img", variant="primary", full_width=True
        )

    if not (explain and image_file is not None):
        return

    suffix = (image_file.name.rsplit(".", 1)[-1] if "." in image_file.name else "").lower()
    image_suffixes = {"png", "jpg", "jpeg", "webp", "bmp", "tiff"}
    if suffix not in image_suffixes:
        if process_files_fn:
            process_files_fn([image_file])
            notice("File attached and added to the course sources for review.", variant="success")
            st.rerun()
        else:
            notice("The file processor is unavailable. Upload it from Course Management.", variant="warning")
        return

    if not pipeline:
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
            "No vision model is installed. Run `ollama pull moondream`.",
            variant="warning",
        )
        return

    suffix = os.path.splitext(image_file.name)[1] or ".png"
    question = image_question.strip()
    prompt = question or (
        "Describe this image in detail. What does it show? List visible text, "
        "charts, diagrams and their meaning. Respond entirely in English."
    )
    if question:
        prompt += (" Respond in the same language as the question; keep the "
                   "answer academically precise.")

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


def _render_sidebar_conversation_history(
    conversation_service: Any,
    student_id: str,
    course_id: str,
    active_conv_id: Optional[str],
) -> Optional[str]:
    """Render conversation history in a sidebar-style column.

    Returns the active conversation ID (or None if no conversations).
    """
    conversations = conversation_service.list_conversations(student_id, course_id) if conversation_service else []
    if not conversations:
        st.caption("No previous conversations.")
        return None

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
            from datetime import datetime
            try:
                updated_display = datetime.fromisoformat(updated).strftime("%b %d, %H:%M")
            except Exception:
                updated_display = ""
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
                        raw_sel = conv.get("selected_source_ids")
                        if isinstance(raw_sel, str):
                            try:
                                raw_sel = json.loads(raw_sel) if raw_sel else []
                            except (json.JSONDecodeError, TypeError):
                                raw_sel = []
                        if not isinstance(raw_sel, list):
                            raw_sel = []
                        available = {s.get("name") for s in st.session_state.get("sources", [])}
                        restored = {s for s in raw_sel if s in available}
                        if raw_sel and restored:
                            st.session_state["selected_sources"] = restored
                        elif raw_sel and not restored:
                            st.session_state["selected_sources"] = available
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

    return active_conv_id


def _strip_json_noise(text: str) -> str:
    """Best-effort: pull readable sentences out of JSON-ish vision output."""
    import json as _json

    text = (text or "").strip()
    if not text:
        return ""
    candidates = [text]
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start:end + 1])
    for cand in candidates:
        try:
            data = _json.loads(cand)
        except Exception:
            continue
        strings = []

        def _walk(value):
            if isinstance(value, str):
                s = value.strip()
                if len(s) >= 25:
                    strings.append(s)
            elif isinstance(value, dict):
                for v in value.values():
                    _walk(v)
            elif isinstance(value, list):
                for v in value:
                    _walk(v)

        _walk(data)
        if strings:
            strings.sort(key=len, reverse=True)
            return " ".join(strings[:3])
    # Not JSON: drop fences/headings and join the remaining lines.
    lines = [
        line.strip() for line in text.splitlines()
        if line.strip() and not line.strip().startswith(("```", "#"))
    ]
    return " ".join(lines)[:600]


def _plain_language_fallback(pretty_type: str, raw_vision: str,
                             visual_desc: str, ocr_text: str) -> str:
    """Plain-language description used when the local LLM is unavailable."""
    for candidate in (raw_vision, visual_desc):
        cleaned = _strip_json_noise(candidate)
        if len(cleaned) >= 40:
            return cleaned[:700]
    summary = f"The image appears to be a {pretty_type.lower()}."
    if ocr_text:
        summary += " It contains readable text, which is listed below."
    return summary


def _natural_image_summary(pipeline, category: str, ocr_text: str,
                           raw_vision: str, visual_desc: str) -> str:
    """Rewrite raw image-analysis data into natural, human phrasing.

    Uses the local LLM when available and falls back to a plain-language
    description built from the vision output. Never invents facts.
    """
    pretty_type = (category or "image").replace("_", " ").strip() or "image"
    fallback = _plain_language_fallback(pretty_type, raw_vision, visual_desc, ocr_text)

    llm = (pipeline or {}).get("llm")
    if llm is None:
        return fallback
    try:
        if not llm.is_available():
            return fallback
    except Exception:
        return fallback

    data = (raw_vision or visual_desc or "")[:3000]
    prompt = (
        "Rewrite the raw image-analysis data below into short, natural, "
        "human language a student can easily understand.\n\n"
        f"Automatic image type: {pretty_type}\n\n"
        "OCR text found in the image (may contain recognition errors):\n"
        f"---\n{(ocr_text or '(none)')[:1200]}\n---\n\n"
        f"Raw vision-model output:\n---\n{data}\n---\n\n"
        "Rules:\n"
        "1. Write 2-4 plain sentences describing what the image shows and "
        "what it is for.\n"
        "2. Do not use JSON, code, hashes, numbered sections, or labels.\n"
        "3. Do not invent details that are not present in the data.\n"
        "4. If the OCR text contains Arabic, write in Arabic; otherwise "
        "write in English.\n"
        "5. If the raw output is unreadable, describe only the image type "
        "and the OCR text."
    )
    try:
        with st.spinner("Writing a natural summary..."):
            resp = llm.generate(prompt, max_tokens=500, temperature=0.3)
        content = str(getattr(resp, "content", "") or "").strip()
        if getattr(resp, "error", None) or not content:
            return fallback
        # Drop accidental code fences the model may add.
        if content.startswith("```"):
            content = "\n".join(
                line for line in content.splitlines()
                if not line.strip().startswith("```")
            ).strip()
        return content or fallback
    except Exception:
        return fallback


def _handle_image_analysis(
    pipeline,
    conversation_service,
    conv_id,
    student_id,
    course_id,
    role,
    db_path,
    uploaded_file,
    question: str,
) -> None:
    """Run a manual image analysis (OCR + vision) and store it in the chat.

    Nothing runs automatically: the learner clicks Analyze. The result is
    saved into the active conversation so it stays linked to the student's
    activity record used by the evaluation pipeline.
    """
    import os
    import tempfile

    suffix = (
        uploaded_file.name.rsplit(".", 1)[-1] if "." in uploaded_file.name else "png"
    ).lower()
    suffix_map = {
        "png": ".png", "jpg": ".jpg", "jpeg": ".jpg",
        "webp": ".webp", "bmp": ".bmp", "tiff": ".tiff",
    }

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix_map.get(suffix, ".png")) as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    try:
        with st.spinner("Analyzing image..."):
            from src.image_processing.ocr_processor import OCRProcessor
            chunks = OCRProcessor().process_image(tmp_path)

        if not chunks:
            st.warning("No text could be extracted from this image.")
            return

        meta = chunks[0].metadata or {}
        ocr_text = str(meta.get("ocr_text") or "").strip()
        visual_desc = str(meta.get("visual_description") or "").strip()
        raw_vision = str(meta.get("raw_vision_output") or "").strip()
        cat_meta = meta.get("preliminary_image_type")
        category = (
            cat_meta.get("category")
            if isinstance(cat_meta, dict) and cat_meta.get("category")
            else "general"
        )

        if not ocr_text and not visual_desc and not raw_vision:
            st.warning("No readable content was found in this image.")
            return

        # Natural, human phrasing instead of raw JSON dumps.
        natural_summary = _natural_image_summary(
            pipeline, category, ocr_text, raw_vision, visual_desc,
        )

        pretty_type = (category or "image").replace("_", " ").strip()
        parts = [f"{natural_summary} [1]"]
        if ocr_text:
            text_block = (
                ocr_text[:1500] + ("…" if len(ocr_text) > 1500 else "")
            )
            parts.append(f"**Text found in the image** [1]\n\n{text_block}")
        parts.append(f"*Image type: {pretty_type}*")
        analysis_text = "\n\n".join(parts)

        # NotebookLM-style citation: the image itself is the source.
        evidence = (ocr_text or natural_summary)[:300]
        image_source = {
            "source_file": uploaded_file.name,
            "source_type": "image",
            "reference": "[1]",
            "content": (ocr_text or natural_summary)[:600],
            "excerpt": evidence,
        }
        citations = _citations_from_sources([image_source])

        user_text = (question or "").strip() or "What can you tell me about this image?"

        if conversation_service and conv_id:
            _save_message(
                conversation_service, conv_id, "user", user_text, [],
                student_id, course_id, {"activity_only": True},
            )
            _save_message(
                conversation_service, conv_id, "assistant", analysis_text,
                [image_source], student_id, course_id,
                {
                    "citations": citations,
                    "image_analysis": True,
                    "image_category": category,
                },
            )

        st.session_state["chat_history"].extend([
            {"role": "user", "content": user_text},
            {
                "role": "assistant",
                "content": analysis_text,
                "sources_used": [image_source],
                "citations": citations,
            },
        ])

        if role == "student":
            _record_workspace_activity(
                db_path, student_id, course_id, "image_analysis",
                {"category": category, "has_ocr": bool(ocr_text)},
            )

        st.rerun()
    except Exception as error:
        st.error(f"Analysis failed: {str(error)[:200]}")
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def render_chat_panel(pipeline, process_files_fn=None) -> None:
    """Conversation panel: AI interaction with source-derived evidence.

    Layout:
    - Left column: conversation history sidebar
    - Center column: chat window with messages
    - Right column: image upload + controls
    - Top bar (on new conversation): course/file overview
    """
    from ui.navigation import current_role, current_auth_user

    sources = st.session_state.get("sources", [])
    selected_sources = st.session_state.get("selected_sources", set())

    # ------------------------------------------------------------------
    # Determine role / course / student id
    # ------------------------------------------------------------------
    db_path = pipeline.get("db_path", "") if pipeline else ""
    conversation_service = ConversationService(db_path) if db_path else None
    auth_user = current_auth_user()
    student_id = auth_user.get("id", "") if auth_user else ""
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

    # ------------------------------------------------------------------
    # Prompt contexts (teacher guidance)
    # ------------------------------------------------------------------
    try:
        from src.courses.course_ai_prompt_service import (
            ensure_course_ai_prompt_tables,
            list_course_ai_prompts,
        )
        ensure_course_ai_prompt_tables(db_path)
        _prompts = list_course_ai_prompts(db_path, course_id, include_inactive=False)
    except Exception as error:
        st.error(f"Could not load teacher prompt scopes: {error}")
        _prompts = []

    prompt_contexts = {
        prompt["prompt_id"]: prompt
        for prompt in _prompts
        if prompt.get("unit_id") or prompt.get("lesson_id") or prompt.get("task_id")
    }
    context_options = ["course"] + list(prompt_contexts)
    if st.session_state.get("ws_prompt_context") not in context_options:
        st.session_state["ws_prompt_context"] = "course"
    selected_context = st.selectbox(
        "Teaching context (optional)",
        options=context_options,
        format_func=lambda prompt_id: (
            "Course-level guidance"
            if prompt_id == "course"
            else (
                f"Unit: {prompt_contexts[prompt_id]['title']}"
                if prompt_contexts[prompt_id].get("unit_id")
                else f"Lesson: {prompt_contexts[prompt_id]['title']}"
                if prompt_contexts[prompt_id].get("lesson_id")
                else f"Educational task: {prompt_contexts[prompt_id]['title']}"
            )
        ),
        key="ws_prompt_context",
        help="Choose the unit, lesson, or task context whose teacher prompt should apply.",
    )
    selected_prompt = prompt_contexts.get(selected_context, {})
    st.session_state["ws_selected_unit"] = selected_prompt.get("unit_id")
    st.session_state["ws_selected_lesson"] = selected_prompt.get("lesson_id")
    st.session_state["ws_selected_task"] = selected_prompt.get("task_id")

    # ------------------------------------------------------------------
    # Conversation lifecycle
    # ------------------------------------------------------------------
    conv_id = st.session_state.get("ws_active_conversation_id")
    if conv_id and conversation_service and not _conversation_belongs_to(
        conversation_service, conv_id, student_id, course_id
    ):
        conv_id = None
        st.session_state["ws_active_conversation_id"] = None
        st.session_state["chat_history"] = []

    # Open a chat immediately when the workspace loads. The first real
    # conversation is created only once and remains active across reruns.
    if not conv_id:
        title = f"Conversation {_dt.datetime.now().strftime('%Y-%m-%d %H:%M')}"
        conv_id = _create_conversation(
            conversation_service,
            student_id,
            course_id,
            title,
            role,
            selected_source_ids=sorted(st.session_state.get("selected_sources", set())),
        )
        st.session_state["ws_active_conversation_id"] = conv_id
        st.session_state["chat_history"] = []

    # ------------------------------------------------------------------
    # Render conversation history sidebar (left column)
    # ------------------------------------------------------------------
    st.markdown('<div style="height:0.5rem;"></div>', unsafe_allow_html=True)
    active_conv_id = _render_sidebar_conversation_history(
        conversation_service, student_id, course_id, conv_id,
    )

    # Notebook-style "+ New chat" control kept beside the history list.
    if button("+ New chat", key="ws_new_conv", variant="secondary", full_width=True):
        title = f"Conversation {_dt.datetime.now().strftime('%Y-%m-%d %H:%M')}"
        new_conv_id = _create_conversation(
            conversation_service, student_id, course_id, title, role,
            selected_source_ids=sorted(st.session_state.get("selected_sources", set())),
        )
        st.session_state["ws_active_conversation_id"] = new_conv_id
        st.session_state["chat_history"] = []
        st.session_state["ws_course_intro_shown"] = set()
        st.rerun()

    # ------------------------------------------------------------------
    # Main area: chat window + image upload (center column)
    # ------------------------------------------------------------------
    # Course / file overview shown only for new conversations (no prior messages)
    conv_messages = []
    if conv_id and conversation_service:
        try:
            conv_messages = conversation_service.get_messages(
                conv_id, student_id, course_id,
            )
        except Exception:
            conv_messages = []

    # ------------------------------------------------------------------
    # Chat message area
    # ------------------------------------------------------------------
    st.markdown('<div style="height:0.5rem;"></div>', unsafe_allow_html=True)

    # Display existing conversation messages. The chat history is rebuilt
    # from the database on every rerun so messages are never rendered twice.
    st.session_state["chat_history"] = []
    if conv_messages:
        for m in conv_messages:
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
            msg_meta = m.get("metadata")
            if isinstance(msg_meta, str):
                try:
                    msg_meta = json.loads(msg_meta) if msg_meta else {}
                except (json.JSONDecodeError, TypeError):
                    msg_meta = {}
            if not isinstance(msg_meta, dict):
                msg_meta = {}
            # Rebuild interactive citation markup
            interactive = None
            if m["role"] == "assistant" and parsed_sources:
                try:
                    from app_helpers import create_interactive_citations
                    interactive = create_interactive_citations(
                        html.escape(m["content"]), parsed_sources
                    )
                except Exception:
                    interactive = None
            stored_citations = msg_meta.get("citations")
            citations = (
                stored_citations
                if isinstance(stored_citations, list) and stored_citations
                else _citations_from_sources(parsed_sources)
            )
            st.session_state["chat_history"].append({
                "role": m["role"],
                "content": m["content"],
                "interactive_content": interactive,
                "citations": citations,
                "sources_used": parsed_sources,
                "invalid_citations": msg_meta.get("invalid_citations") or [],
            })

        for msg in st.session_state.get("chat_history", []):
            _render_message(msg)
    else:
        # Notebook-style welcome: greeting + a brief natural-language
        # glimpse of the course content (never a raw file list, so it
        # scales to hundreds of materials).
        materials = []
        if role == "student":
            svc = pipeline.get("course_material_service") if pipeline else None
            if svc:
                try:
                    materials = svc.list_student_materials(
                        student_id, course_id
                    ) or []
                except Exception:
                    materials = []
        else:
            vdb = pipeline.get("vector_db") if pipeline else None
            if vdb:
                try:
                    materials = [
                        d for d in vdb.list_documents()
                        if d.get("course_id") == course_id
                        and d.get("status", "ready") == "ready"
                    ] or []
                except Exception:
                    materials = []
        display_name = (
            (auth_user or {}).get("display_name")
            or (auth_user or {}).get("username")
            or ""
        )
        _render_course_welcome(
            pipeline, course_id, display_name, materials,
            sources, selected_sources,
        )

    # ------------------------------------------------------------------
    # Source-scoped retrieval status (only alongside real messages —
    # the welcome card carries its own hint on an empty conversation).
    # ------------------------------------------------------------------
    if conv_messages:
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

    # ------------------------------------------------------------------
    # "+" attach: upload an image and analyze it manually from the chat.
    # Nothing runs automatically - the learner clicks Analyze.
    # ------------------------------------------------------------------
    st.markdown('<div style="height:0.5rem;"></div>', unsafe_allow_html=True)
    with st.expander("➕ Attach an image or file", expanded=False):
        uploaded_file = st.file_uploader(
            "Attach an image or file",
            type=["png", "jpg", "jpeg", "webp", "bmp", "tiff"],
            key="ws_attach_uploader",
            label_visibility="collapsed",
            accept_multiple_files=False,
        )
        attach_question = st.text_input(
            "Question about the image (optional)",
            placeholder="What do you want to know about this image?",
            key="ws_attach_question",
            label_visibility="collapsed",
        )
        analyze_clicked = st.button("Analyze", key="ws_attach_analyze", type="primary")

    if analyze_clicked:
        if uploaded_file is None:
            st.warning("Attach an image first, then click Analyze.")
        else:
            _handle_image_analysis(
                pipeline, conversation_service, conv_id,
                student_id, course_id, role, db_path,
                uploaded_file, attach_question,
            )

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

    if send and query.strip() and not pipeline:
        st.error("The learning assistant is not initialized. Reload the page or contact your instructor.")
    elif send and query.strip() and pipeline:
        llm = pipeline.get("llm")
        if llm is not None:
            try:
                if not llm.is_available():
                    load_error = llm.get_load_error() or "No local language model is available."
                    st.error(
                        f"The assistant could not answer because the configured local model is unavailable. "
                        f"{load_error}"
                    )
                    return
            except Exception as status_error:
                st.error(f"The assistant could not check its local model: {status_error}")
                return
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
                # Teacher guidance for the selected context is applied inside RAG.
                # Guided (Socratic) learning is applied for students only.
                result = pipeline["rag_generator"].generate_response(
                    query,
                    enabled_sources=enabled,
                    course_id=course_id,
                    student_id=student_id if role == "student" else None,
                    lesson_id=st.session_state.get("ws_selected_lesson"),
                    unit_id=st.session_state.get("ws_selected_unit"),
                    task_id=st.session_state.get("ws_selected_task"),
                    db_path=pipeline.get("db_path", ""),
                    guided_learning=(role == "student"),
                    # Authorized reader for teacher-attached images/videos.
                    file_reader=lambda doc_id, source_file: _read_material_bytes(
                        pipeline, role, student_id, course_id, doc_id, source_file
                    ),
                )
                if getattr(result, "error", None) or not str(getattr(result, "response", "")).strip():
                    error_message = str(getattr(result, "response", "")).strip()
                    if not error_message:
                        error_message = (
                            "The language model returned no answer. Nothing was saved; "
                            "please retry when the local model is available."
                        )
                    st.error(error_message)
                    return
                st.session_state["chat_history"].append({"role": "user", "content": query})

                # Advisory interaction metadata (never mastery evidence).
                user_metadata = None
                assistant_metadata = None
                if role == "student":
                    try:
                        from src.generation.guided_learning import (
                            analyze_student_message,
                            build_chat_metadata,
                        )
                        concepts = []
                        try:
                            from src.assessment.concept_map_service import list_concepts
                            concepts = list_concepts(pipeline.get("db_path", ""), course_id) or []
                        except Exception:
                            concepts = []
                        flags = analyze_student_message(query)
                        assistant_metadata = build_chat_metadata(
                            query,
                            result.response,
                            concepts,
                            result.sources_used,
                            conversation_id=conv_id,
                            student_message_flags=flags,
                        )
                        user_metadata = {"student_message": flags, "activity_only": True}
                    except Exception:
                        user_metadata = None
                        assistant_metadata = None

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
                    user_metadata,
                )
                _save_message(
                    conversation_service, conv_id, "assistant", result.response,
                    result.sources_used, student_id, course_id,
                    {
                        "citations": citations,
                        "invalid_citations": getattr(result, "invalid_citations", []) or [],
                        **(assistant_metadata or {}),
                    },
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

# Tools rendered as interactive widgets rather than plain markdown.
INTERACTIVE_TOOLS = {"Flashcards", "Practice Quiz", "Cohort FAQs", "Key Concepts"}

# Generation token budget: study materials are longer than chat answers.
STUDIO_MAX_TOKENS = 700


def _studio_context(pipeline) -> Dict[str, Any]:
    """Shared context for every studio tool (identity, sources, services)."""
    auth_user = current_auth_user()
    role = current_role()
    course_id = st.session_state.get("selected_course")
    return {
        "rag": pipeline.get("rag_generator") if pipeline else None,
        "role": role,
        "student_id": auth_user.get("id", "") if role == "student" else "",
        "course_id": course_id,
        "db_path": (pipeline or {}).get("db_path", ""),
        "enabled": list(st.session_state.get("selected_sources", set())),
        "lesson_id": st.session_state.get("ws_selected_lesson"),
        "unit_id": st.session_state.get("ws_selected_unit"),
        "task_id": st.session_state.get("ws_selected_task"),
    }


def _run_studio_generation(pipeline, tool: str, extra: str = "") -> Optional[Dict[str, Any]]:
    """Run one studio tool through the existing RAG pipeline.

    Returns the stored output dict, or None on failure (a notice is shown).
    """
    from src.studio.study_tools import build_studio_query

    ctx = _studio_context(pipeline)
    if not ctx["rag"]:
        notice("The RAG pipeline is not ready.", variant="warning")
        return None
    try:
        with st.spinner(f"Generating {tool}..."):
            result = ctx["rag"].generate_response(
                build_studio_query(tool, extra),
                enabled_sources=ctx["enabled"] or None,
                course_id=ctx["course_id"],
                student_id=ctx["student_id"] or None,
                lesson_id=ctx["lesson_id"],
                unit_id=ctx["unit_id"],
                task_id=ctx["task_id"],
                db_path=ctx["db_path"],
                max_tokens=STUDIO_MAX_TOKENS,
            )
        output = {
            "title": tool,
            "content": result.response,
            "sources_used": result.sources_used,
        }
        st.session_state["studio_output"] = output
        if ctx["role"] == "student" and ctx["student_id"] and ctx["course_id"]:
            _record_workspace_activity(
                ctx["db_path"], ctx["student_id"], ctx["course_id"], "studio_tool",
                {"studio_tool": tool, "source_count": len(ctx["enabled"])},
            )
        return output
    except Exception as error:
        notice(f"{tool} generation failed: {error}", variant="critical")
        return None


def _render_studio_output() -> None:
    """Render (and allow clearing) the last generated studio output."""
    output = st.session_state.get("studio_output")
    if not output:
        return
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


def _render_flashcards(pipeline) -> None:
    """Interactive flashcard deck: flip, navigate, shuffle, mark difficult."""
    from src.studio.study_tools import parse_flashcards

    ctx = _studio_context(pipeline)
    state_key = f"studio_flashcards_{ctx['course_id']}"
    state = st.session_state.get(state_key) or {}

    if not state.get("cards"):
        st.caption(
            "Generate a deck from your selected sources, then flip through the cards."
        )
        if button("Generate flashcards", key="ws_fc_generate", full_width=True):
            output = _run_studio_generation(pipeline, "Flashcards")
            if output:
                cards = parse_flashcards(output.get("content", ""))
                st.session_state[state_key] = {
                    "cards": cards,
                    "order": list(range(len(cards))),
                    "index": 0,
                    "revealed": False,
                    "difficult": [],
                }
                st.rerun()
        return

    cards = state["cards"]
    order = state.get("order") or list(range(len(cards)))
    index = min(state.get("index", 0), len(order) - 1)
    position = order[index]
    card_item = cards[position]

    with card():
        st.caption(
            f"Card {index + 1} of {len(order)}"
            + (f" · {len(state.get('difficult', []))} marked difficult"
               if state.get("difficult") else "")
        )
        st.markdown(f"**{card_item['front']}**")
        if state.get("revealed"):
            st.write(card_item["back"])
        else:
            st.caption("Think of your answer, then reveal it.")

        nav1, nav2, nav3, nav4 = st.columns(4)
        if nav1.button(
            "Reveal" if not state.get("revealed") else "Hide",
            key="ws_fc_reveal", use_container_width=True,
        ):
            state["revealed"] = not state.get("revealed")
            if state["revealed"] and ctx["role"] == "student" and ctx["student_id"]:
                _record_workspace_activity(
                    ctx["db_path"], ctx["student_id"], ctx["course_id"],
                    "flashcard_review",
                    {"card_index": position, "revealed": True},
                )
            st.session_state[state_key] = state
            st.rerun()
        if nav2.button(
            "Previous", key="ws_fc_prev", use_container_width=True,
            disabled=index <= 0,
        ):
            state["index"] = index - 1
            state["revealed"] = False
            st.session_state[state_key] = state
            st.rerun()
        if nav3.button(
            "Next", key="ws_fc_next", use_container_width=True,
            disabled=index >= len(order) - 1,
        ):
            state["index"] = index + 1
            state["revealed"] = False
            st.session_state[state_key] = state
            st.rerun()
        if nav4.button("Shuffle", key="ws_fc_shuffle", use_container_width=True):
            import random
            random.shuffle(order)
            state["order"] = order
            state["index"] = 0
            state["revealed"] = False
            st.session_state[state_key] = state
            st.rerun()

        marked = position in state.get("difficult", [])
        if button(
            "Mark as difficult" if not marked else "Unmark difficult",
            key="ws_fc_difficult", variant="secondary", full_width=True,
        ):
            difficult = list(state.get("difficult", []))
            if marked:
                difficult = [d for d in difficult if d != position]
            else:
                difficult.append(position)
            state["difficult"] = difficult
            st.session_state[state_key] = state
            st.rerun()

    if button("New deck", key="ws_fc_reset", variant="secondary", full_width=True):
        st.session_state.pop(state_key, None)
        st.session_state.pop("studio_output", None)
        st.rerun()


def _render_quiz(pipeline) -> None:
    """Interactive practice quiz: answer, grade, review, retry."""
    from src.studio.study_tools import grade_mcq, grade_short, parse_quiz
    from src.studio.quiz_service import record_quiz_attempt

    ctx = _studio_context(pipeline)
    state_key = f"studio_quiz_{ctx['course_id']}"
    state = st.session_state.get(state_key) or {}

    if not state.get("questions"):
        st.caption(
            "Answer questions grounded in your sources. Results are practice "
            "feedback - not an official grade."
        )
        if button("Start practice quiz", key="ws_quiz_start", full_width=True):
            output = _run_studio_generation(pipeline, "Practice Quiz")
            if output:
                questions = parse_quiz(output.get("content", ""))
                st.session_state[state_key] = {
                    "questions": questions,
                    "answers": {},
                    "results": None,
                    "title": output.get("title", "Practice Quiz"),
                }
                st.rerun()
        return

    questions = state["questions"]
    answers = dict(state.get("answers") or {})
    graded = state.get("results") is not None
    results = state.get("results") or []

    for idx, question in enumerate(questions):
        with st.container(border=True):
            concept = question.get("concept") or ""
            st.markdown(
                f"**{idx + 1}. {question['question']}**"
                + (f"  \n`{concept}`" if concept else "")
            )
            if question["kind"] == "mcq" and question.get("options"):
                labels = [
                    f"{opt['letter']}) {opt['text']}" for opt in question["options"]
                ]
                selected = st.radio(
                    "Your answer",
                    options=labels,
                    key=f"ws_quiz_opt_{idx}",
                    index=None,
                    disabled=graded,
                    label_visibility="collapsed",
                )
                answers[idx] = selected[:1] if selected else ""
            else:
                answers[idx] = st.text_input(
                    "Your answer",
                    key=f"ws_quiz_txt_{idx}",
                    disabled=graded,
                    label_visibility="collapsed",
                    placeholder="Type your answer...",
                )
            if graded and idx < len(results):
                result = results[idx]
                if result["is_correct"] is True:
                    st.success("Correct")
                elif result["is_correct"] is False:
                    st.error("Not quite")
                else:
                    st.info("Submitted - no automatic grading for this question.")
                if question.get("answer"):
                    st.caption(f"Expected: {question['answer']}")
                if question.get("explanation"):
                    st.caption(question["explanation"])

    if not graded:
        if button("Submit answers", key="ws_quiz_submit", full_width=True):
            results = []
            responses = []
            for idx, question in enumerate(questions):
                given = (answers.get(idx) or "").strip()
                if question["kind"] == "mcq":
                    is_correct = grade_mcq(question, given) if given else None
                else:
                    is_correct = grade_short(question, given) if given else None
                if is_correct is None and not given:
                    is_correct = None
                results.append({
                    "is_correct": is_correct,
                    "answer": given,
                })
                responses.append({
                    "question": question["question"],
                    "concept": question.get("concept", ""),
                    "student_answer": given,
                    "is_correct": is_correct,
                    "feedback": question.get("explanation", ""),
                    "source_refs": [],
                })
            state["answers"] = answers
            state["results"] = results
            st.session_state[state_key] = state

            if ctx["role"] == "student" and ctx["student_id"] and ctx["course_id"]:
                try:
                    record_quiz_attempt(
                        ctx["db_path"], ctx["student_id"], ctx["course_id"],
                        state.get("title", "Practice Quiz"), responses,
                    )
                except Exception as error:
                    notice(f"Could not save the attempt: {error}", variant="warning")
                _record_workspace_activity(
                    ctx["db_path"], ctx["student_id"], ctx["course_id"],
                    "quiz_attempt",
                    {"studio_tool": "Practice Quiz",
                     "question_count": len(questions)},
                )
            st.rerun()
    else:
        graded_count = sum(
            1 for r in results if r["is_correct"] is not None
        )
        correct_count = sum(1 for r in results if r["is_correct"] is True)
        if graded_count:
            st.caption(
                f"Practice result: {correct_count} of {graded_count} auto-graded "
                f"answer(s) correct. This is practice feedback, not a course grade."
            )
        else:
            st.caption(
                "Answers submitted. No automatic grading was possible for this quiz."
            )
        if button("Retry quiz", key="ws_quiz_retry", variant="secondary",
                  full_width=True):
            state["answers"] = {}
            state["results"] = None
            st.session_state[state_key] = state
            st.rerun()


def _render_cohort_faqs(pipeline) -> None:
    """Anonymized cohort questions (course-level) plus sourced answers."""
    from src.studio.study_tools import collect_cohort_questions

    ctx = _studio_context(pipeline)
    questions = collect_cohort_questions(ctx["db_path"], ctx["course_id"])

    st.caption(
        "Questions asked in this course, anonymized and aggregated. "
        "Individual students and conversations are never shown."
    )
    if not questions:
        st.info("No student questions have been recorded for this course yet.")
    else:
        for item in questions[:15]:
            with st.container(border=True):
                st.markdown(f"**{item['question']}**")
                if item["asked_count"] > 1:
                    st.caption(f"Asked {item['asked_count']} times")

    if button("Answer these questions from the sources", key="ws_faq_answer",
              variant="secondary", full_width=True):
        extra = ""
        if questions:
            listed = "\n".join(
                f"- {item['question']}" for item in questions[:10]
            )
            extra = (
                "Answer these common student questions concisely:\n" + listed
            )
        _run_studio_generation(pipeline, "Cohort FAQs", extra)


def _render_key_concepts(pipeline) -> None:
    """Teacher's concept map first, then an optional sourced glossary."""
    ctx = _studio_context(pipeline)
    concepts = []
    try:
        from src.assessment.concept_map_service import list_concepts
        concepts = list_concepts(ctx["db_path"], ctx["course_id"]) or []
    except Exception:
        concepts = []

    if concepts:
        st.caption("Concepts defined by your teacher for this course:")
        for concept in concepts:
            keywords = ", ".join(concept.get("keywords") or [])
            st.markdown(
                f"**{concept.get('concept_name', 'Unnamed')}**"
                + (f" — {concept.get('lecture_label')}" if concept.get("lecture_label") else "")
            )
            if keywords:
                st.caption(f"Keywords: {keywords}")
    else:
        st.caption("No teacher concept map is available for this course yet.")

    if button("Generate glossary from sources", key="ws_concepts_glossary",
              variant="secondary", full_width=True):
        _run_studio_generation(pipeline, "Key Concepts")


def render_studio_panel(pipeline) -> None:
    """Interactive study tools built on the existing RAG pipeline."""
    if not st.session_state.get("sources"):
        st.markdown(
            "<div style='padding:3rem 1rem;text-align:center;color:var(--acp-text-secondary);'>"
            "<div style='font-weight:600;color:var(--acp-text);'>Studio</div>"
            "<div style='font-size:0.8125rem;'>Add sources to generate study materials.</div></div>",
            unsafe_allow_html=True,
        )
        return

    _render_studio_output()

    st.markdown(
        "<div style='font-size:0.8125rem;color:var(--acp-text-secondary);margin-bottom:0.75rem;'>"
        "Study tools built from your sources:</div>",
        unsafe_allow_html=True,
    )
    features = [
        ("Study Guide", "Lecture takeaways & milestone review", "Generate"),
        ("Key Concepts", "Teacher glossary + generated definitions", "Open"),
        ("Flashcards", "Flip through recall cards", "Practice"),
        ("Practice Quiz", "Answer and check yourself", "Start"),
        ("Cohort FAQs", "Anonymized peer questions", "Browse"),
        ("Learning Summary", "Executive synthesis", "Generate"),
    ]
    active_tool = st.session_state.get("ws_studio_active_tool")
    for title, desc, action in features:
        with card():
            st.markdown(
                f"<div style='font-weight:600;font-size:0.875rem;color:var(--acp-text);margin-bottom:0.25rem;'>{title}</div>"
                f"<div style='font-size:0.75rem;color:var(--acp-text-secondary);margin-bottom:0.5rem;'>{desc}</div>",
                unsafe_allow_html=True,
            )
            label = "Close" if active_tool == title else action
            if button(label, key=f"ws_gen_{title}", variant="primary",
                      full_width=True):
                if active_tool == title:
                    st.session_state["ws_studio_active_tool"] = None
                    st.rerun()
                if title in INTERACTIVE_TOOLS:
                    st.session_state["ws_studio_active_tool"] = title
                    st.session_state.pop("studio_output", None)
                    st.rerun()
                else:
                    _run_studio_generation(pipeline, title)

            if active_tool == title:
                st.markdown('<div style="height:0.5rem;"></div>',
                            unsafe_allow_html=True)
                if title == "Flashcards":
                    _render_flashcards(pipeline)
                elif title == "Practice Quiz":
                    _render_quiz(pipeline)
                elif title == "Cohort FAQs":
                    _render_cohort_faqs(pipeline)
                elif title == "Key Concepts":
                    _render_key_concepts(pipeline)


def _render_audio_recorder_panel(pipeline) -> None:
    """Audio recorder panel: record -> transcribe -> map to concept -> feedback.

    The recording is structured learning evidence (participation), never a
    grade. Transcripts and feedback are shown only when they really exist.
    """
    auth_user = current_auth_user()
    student_id = auth_user.get("id", "")
    course_id = st.session_state.get("selected_course")
    db_path = pipeline.get("db_path", "") if pipeline else ""

    if not student_id or not course_id:
        notice("Please select a course first to record an audio note.", variant="warning")
        return

    try:
        ensure_audio_tables(db_path)
    except Exception as e:
        notice(f"Could not initialize the audio recordings tables: {e}", variant="critical")
        return

    # --- Activity type + target concept (chosen before recording) ---
    try:
        from src.courses.audio_learning_service import ACTIVITY_KINDS
        activity_kinds = ACTIVITY_KINDS
    except Exception:
        activity_kinds = {"explain_concept": "Explain a concept"}
    activity_kind = st.selectbox(
        "Recording purpose",
        options=list(activity_kinds.keys()),
        format_func=lambda k: activity_kinds[k],
        key=f"audio_kind_{course_id}",
        help="What you are practising. This is recorded as participation, not as a grade.",
    )

    concepts: list = []
    try:
        from src.assessment.concept_map_service import list_concepts
        concepts = list_concepts(db_path, course_id) or []
    except Exception:
        concepts = []
    concept_options = [""] + [c.get("concept_id", "") for c in concepts]
    concept_labels = {"": "Auto-detect from my answer"}
    for c in concepts:
        concept_labels[c.get("concept_id", "")] = c.get("concept_name", "Unnamed concept")
    selected_concept_id = st.selectbox(
        "Course concept",
        options=concept_options,
        format_func=lambda cid: concept_labels.get(cid, cid or "Auto-detect"),
        key=f"audio_concept_{course_id}",
        help="Pick the concept this recording is about, or let it be detected from your words.",
    )

    st.markdown(
        f"<div style='font-weight:600;font-size:0.875rem;color:var(--acp-text);margin-bottom:{SPACE_3};'>"
        "New audio recording</div>",
        unsafe_allow_html=True,
    )

    recorder_key = f"audio_rec_{course_id}"
    is_recording = st.session_state.get(f"acp_is_recording_{course_id}", False)
    audio_recorder_component(key=recorder_key, is_recording=is_recording)

    # Handle file upload from recorder (the recorder populates session state
    # under acp_pending_audio_<recorder_key>).
    pending_audio = st.session_state.get(f"acp_pending_audio_{recorder_key}")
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
            st.session_state.pop(f"acp_pending_audio_{recorder_key}", None)
            with st.spinner("Transcribing and preparing feedback..."):
                try:
                    from src.courses.audio_learning_service import (
                        process_student_recording,
                    )
                    result = process_student_recording(
                        db_path=db_path,
                        recording_id=recording_id,
                        course_id=course_id,
                        student_id=student_id,
                        activity_kind=activity_kind,
                        selected_concept_id=selected_concept_id or None,
                    )
                except Exception as pipeline_error:
                    result = {
                        "transcript_status": "failed",
                        "transcript": "",
                        "concept": {"concept_id": "", "concept_name": ""},
                        "feedback": "",
                        "error": f"Processing failed: {pipeline_error}",
                    }
            if result.get("transcript_status") == "transcribed":
                toast("Recording saved and transcribed.", variant="success")
            else:
                notice(
                    result.get("error")
                    or "Recording saved. No transcript could be created yet.",
                    variant="warning",
                )
            st.rerun()
        except Exception as e:
            st.session_state.pop(f"acp_pending_audio_{recorder_key}", None)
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
        duration_seconds = rec.get("duration_seconds")
        duration_display = (
            f"{int(duration_seconds)}s" if duration_seconds else "duration unknown"
        )
        transcript_status = rec.get("transcript_status") or ""
        status_label = rec.get("status", "uploaded")
        with st.container(border=True):
            col1, col2, col3 = st.columns([3, 2, 1])
            with col1:
                st.markdown(f"**{rec['filename']}**")
                meta_bits = [
                    duration_display,
                    f"{rec.get('file_size', 0) / 1024:.1f} KB",
                    status_label,
                ]
                if rec.get("concept_name"):
                    meta_bits.append(f"Concept: {rec['concept_name']}")
                if rec.get("activity_kind"):
                    label = activity_kinds.get(
                        rec["activity_kind"], rec["activity_kind"]
                    )
                    meta_bits.append(label)
                st.caption(" · ".join(meta_bits))
            with col2:
                audio_bytes = read_audio_file(
                    db_path, rec["recording_id"], student_id, course_id
                )
                if audio_bytes:
                    audio_player_component(
                        audio_bytes,
                        rec["filename"],
                        key=f"audio_play_{rec['recording_id']}",
                    )
            with col3:
                if st.button(
                    "🗑",
                    key=f"del_audio_{rec['recording_id']}",
                    help="Delete recording",
                    type="secondary",
                ):
                    try:
                        delete_audio_recording(
                            db_path, rec["recording_id"], student_id, course_id
                        )
                        st.success("Recording deleted.")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Failed to delete: {e}")

            # Transcript: shown only when one really exists.
            transcript = (rec.get("transcript") or "").strip()
            if transcript:
                with st.expander("Transcript"):
                    st.write(transcript)
                    if transcript_status == "failed":
                        st.caption(
                            "Stored transcript could not be verified as complete."
                        )
            elif transcript_status in {"failed", "unavailable"}:
                st.caption(
                    "No transcript: speech transcription is unavailable or no "
                    "speech was detected. The recording is kept."
                )

            # Preliminary feedback: advisory only, never a grade.
            feedback = (rec.get("feedback") or "").strip()
            if feedback:
                with st.expander("Preliminary feedback (not a grade)"):
                    st.write(feedback)
                    st.caption(
                        "AI-generated preliminary feedback based only on the "
                        "transcript. Your teacher's assessment is the authority."
                    )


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
            "The AI workspace is currently unavailable. Your question was not "
            "sent and has not been answered. Check that the configured embedding "
            "service and Ollama model are available, then retry.",
            variant="warning",
        )
        if st.session_state.get("pipeline_error"):
            caption(
                "Initialization failed. The application log contains technical "
                "details; no generated answer was stored."
            )
        if button("Retry AI setup", key="ws_retry_pipeline", variant="primary"):
            _reset_pipeline_state()
            st.rerun()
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
        st.markdown(
            '<span class="acp-workspace-panel-marker"></span>',
            unsafe_allow_html=True,
        )
        top = st.columns([3, 2])
        with top[0]:
            heading("Sources", level=3)
        with top[1]:
            if button("Expand" if left_collapsed else "Collapse", key="ws_toggle_left", variant="secondary"):
                st.session_state["ws_collapsed_sources"] = not left_collapsed
                st.rerun()
        if not left_collapsed:
            render_sources_panel(pipeline, process_files_fn=process_files_fn, remove_source_fn=remove_source_fn)

    with center:
        st.markdown(
            '<span class="acp-workspace-panel-marker"></span>',
            unsafe_allow_html=True,
        )
        heading("Conversation", level=3)
        render_chat_panel(pipeline, process_files_fn=process_files_fn)

    if right is not None:
        with right:
            st.markdown(
                '<span class="acp-workspace-panel-marker"></span>',
                unsafe_allow_html=True,
            )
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
