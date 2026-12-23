"""NotebookLM-style student presentation for analyzed image sources."""

import html
from typing import Any, Dict, Optional

import streamlit as st

from src.image_processing.diagram_analysis import format_student_image_guide


def _safe_text(value: Any) -> str:
    return str(value or "").strip()


def format_legacy_image_report(
    source_filename: str, metadata: Dict[str, Any]
) -> str:
    """Format the earlier OCR and vision report used in material review."""
    nested = metadata.get("image_analysis")
    values = {**nested, **metadata} if isinstance(nested, dict) else metadata

    width = values.get("image_width") or values.get("width")
    height = values.get("image_height") or values.get("height")
    mode = _safe_text(values.get("image_mode") or values.get("mode"))
    if not (width and height):
        layout = values.get("layout")
        if isinstance(layout, dict):
            width = width or layout.get("width")
            height = height or layout.get("height")
    dimensions = (
        f"{width}x{height}, Mode: {mode or 'Unavailable'}"
        if width and height
        else f"Unavailable, Mode: {mode or 'Unavailable'}"
    )
    ocr_text = _safe_text(
        values.get("ocr_text")
        or values.get("processed_ocr_text")
        or values.get("raw_ocr_text")
    )
    visual_description = _safe_text(
        values.get("raw_vision_output")
        or values.get("visual_description")
        or values.get("general_description")
    )

    return "\n".join((
        f"[Image: {source_filename}]",
        f"Dimensions: {dimensions}",
        "OCR Text:",
        ocr_text or "No text detected via OCR.",
        "Visual Description:",
        visual_description or "Vision description unavailable.",
    ))


def render_legacy_image_report(
    *, source_filename: str, metadata: Dict[str, Any]
) -> None:
    report = html.escape(format_legacy_image_report(source_filename, metadata))
    st.markdown(
        "<div style='border:1px solid rgba(148,163,184,.35);"
        "border-radius:8px;padding:1rem;background:rgba(248,250,252,.8);'>"
        f"<pre style='margin:0;white-space:pre-wrap;overflow-wrap:anywhere;"
        f"font:inherit;line-height:1.55;'>{report}</pre></div>",
        unsafe_allow_html=True,
    )


def render_student_image_guide(
    *,
    source_filename: str,
    metadata: Dict[str, Any],
    pipeline: Optional[Dict[str, Any]] = None,
    doc_id: Optional[str] = None,
    enabled_sources: Optional[list] = None,
    course_id: Optional[str] = None,
    student_id: Optional[str] = None,
    role: Optional[str] = None,
    file_reader: Optional[Any] = None,
) -> None:
    """Render the seven student-facing image sections without technical noise."""
    guide = format_student_image_guide(source_filename, metadata)

    st.markdown("## 1. SOURCE GUIDE")
    st.markdown(
        "<div style='border:1px solid rgba(148,163,184,.28);"
        "border-radius:18px;padding:1.25rem 1.35rem;"
        "background:rgba(255,255,255,.78);box-shadow:0 8px 24px rgba(15,23,42,.04);'>"
        "<p style='margin:0 0 .35rem 0;color:#64748b;font-size:.78rem;"
        "font-weight:700;letter-spacing:.08em;'>SOURCE GUIDE</p>"
        f"<h2 style='margin:.1rem 0 .45rem 0;'>{html.escape(source_filename)}</h2>"
        f"<p style='margin:.2rem 0;line-height:1.65;'>"
        f"{html.escape(guide['overview'])}</p>"
        f"<p style='margin:.65rem 0 0 0;color:#475569;'>"
        f"<strong>Main topic:</strong> {html.escape(guide['topic'])}<br>"
        f"<strong>Educational purpose:</strong> "
        f"{html.escape(guide['purpose'])}</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown("## 2. EXTRACTED TEXT")
    if guide["extracted_paragraphs"]:
        with st.container(border=True):
            for paragraph in guide["extracted_paragraphs"]:
                st.markdown(html.escape(paragraph).replace("\n", "<br>"),
                            unsafe_allow_html=True)
    else:
        st.info("No readable text was extracted from this image.")

    if guide["uncertain_text"]:
        with st.expander("Uncertain or unreadable text", expanded=False):
            for item in guide["uncertain_text"]:
                st.markdown(
                    f"- **{html.escape(item['text'])}** - marked uncertain."
                )

    st.markdown("## 3. DIAGRAM BREAKDOWN")
    if guide["components"]:
        columns = st.columns(2)
        for index, component in enumerate(guide["components"]):
            with columns[index % 2]:
                with st.container(border=True):
                    st.markdown(
                        f"<strong style='font-size:1rem;'>"
                        f"{html.escape(component['label'])}</strong>",
                        unsafe_allow_html=True,
                    )
                    st.caption(component["status"])
                    st.write(component["role"])
    else:
        st.info(
            "No diagram components could be identified with the available evidence."
        )

    if guide["relationships"]:
        st.markdown("#### Arrows and relationships")
        for relationship in guide["relationships"]:
            with st.container(border=True):
                st.markdown(
                    f"**{html.escape(relationship['relationship'])}**"
                )
                st.caption(relationship["status"])
                st.write(relationship["evidence"])
    else:
        st.info(
            "No verified arrow or directional relationship could be identified."
        )

    if guide["uncertain_elements"]:
        with st.expander("Uncertain diagram elements"):
            for item in guide["uncertain_elements"]:
                st.markdown(
                    "- "
                    + html.escape(
                        str(
                            item.get("candidate_label")
                            or item.get("label")
                            or "Unidentified element"
                        )
                    )
                    + " - the label is not fully verified."
                )

    st.markdown("## 4. UNDERSTANDING THE IMAGE")
    with st.container(border=True):
        st.write(guide["understanding"])
        if guide["interpretation"]:
            st.caption(f"Interpretive summary: {guide['interpretation']}")
        if guide["verified_observations"]:
            with st.expander("Evidence from the source"):
                for observation in guide["verified_observations"]:
                    text = _safe_text(observation.get("observation"))
                    evidence = _safe_text(observation.get("evidence"))
                    if text:
                        st.markdown(
                            f"- **{html.escape(text)}**"
                            + (
                                f" Evidence: {html.escape(evidence)}"
                                if evidence
                                else ""
                            )
                        )

    st.markdown("## 5. KEY TAKEAWAYS")
    if guide["key_takeaways"]:
        for takeaway in guide["key_takeaways"]:
            with st.container(border=True):
                st.markdown(
                    f"- **{html.escape(takeaway['point'])}**"
                )
                if takeaway["evidence"]:
                    st.caption(takeaway["evidence"])
    else:
        st.info("No key takeaways could be established without stronger evidence.")

    st.markdown("## 6. STUDY AND DISCUSSION")
    if guide["study_questions"]:
        for index, question in enumerate(guide["study_questions"], 1):
            with st.expander(
                f"{index}. {question['type']}: {question['question']}",
                expanded=(index == 1),
            ):
                st.markdown("**Answer**")
                st.write(question["answer"] or "No evidence-based answer is available.")
                if question["evidence"]:
                    st.caption(f"Evidence: {question['evidence']}")
    else:
        st.info("No study questions could be generated from the available evidence.")

    st.markdown("## 7. ASK ABOUT THIS IMAGE")
    history_key = f"image_follow_up_{doc_id or source_filename}"
    history = st.session_state.setdefault(history_key, [])

    with st.container(border=True):
        for turn in history[-6:]:
            role_name = "You" if turn["role"] == "user" else "Learning assistant"
            st.markdown(f"**{role_name}:** {html.escape(turn['content'])}")
            if turn["role"] == "assistant":
                citations = turn.get("sources_used") or []
                source_labels = [
                    _safe_text(source.get("location"))
                    or _safe_text(source.get("source_file"))
                    for source in citations
                    if isinstance(source, dict)
                ]
                if source_labels:
                    st.caption("Sources: " + "; ".join(source_labels))

        follow_up = st.text_input(
            "Ask a follow-up question",
            placeholder="For example: How do the arrows connect the stages?",
            key=f"{history_key}_input",
        )
        ask = st.button(
            "Ask",
            key=f"{history_key}_ask",
            use_container_width=True,
        )
        if ask:
            question = follow_up.strip()
            if not question:
                st.warning("Enter a question about the image.")
            elif pipeline and course_id:
                try:
                    rag = pipeline["rag_generator"]
                    result = rag.generate_response(
                        question,
                        enabled_sources=enabled_sources or [source_filename],
                        course_id=course_id,
                        student_id=student_id,
                        guided_learning=(role == "student"),
                        file_reader=file_reader,
                        db_path=pipeline.get("db_path", ""),
                    )
                    if getattr(result, "error", None) or not result.response.strip():
                        st.error(
                            getattr(result, "error", None)
                            or "The local model could not answer this question."
                        )
                    else:
                        history.append({"role": "user", "content": question})
                        history.append({
                            "role": "assistant",
                            "content": result.response,
                            "sources_used": result.sources_used,
                        })
                        st.session_state[history_key] = history
                        st.rerun()
                except Exception as exc:
                    st.error(f"Follow-up unavailable: {exc}")
            else:
                st.info(
                    "Image context is unavailable in this view. "
                    "Return to the course source workspace to ask this question."
                )
