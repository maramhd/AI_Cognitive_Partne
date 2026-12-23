"""AI Lesson Generator (teacher interface).

Generates a structured lesson from a course's approved materials, previews it
for editing, and saves it through the existing course-material workflow as a
draft that still requires teacher approval before publication.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import streamlit as st

from src.generation.lesson_generator import (
    AI_SUGGESTION_MARKER,
    LESSON_SECTIONS,
    SECTION_TITLES,
    LessonGenerator,
    LessonPlan,
)
from ui.components import (
    badge,
    caption,
    heading,
    inject_design_system,
    notice,
    page_close,
    page_container,
    status_pill,
    toast,
)
from ui.navigation import (
    current_auth_user,
    current_role,
    navigate,
    require_role,
)

logger = logging.getLogger(__name__)

PLAN_KEY = "lesson_generator_plan"
SAVED_KEY = "lesson_generator_saved"
COUNTER_KEY = "lesson_generator_counter"
COURSE_KEY = "lesson_generator_course"


def _teacher_courses(vector_store: Any) -> list:
    """Return the courses this teacher may edit (same rule as Course Management)."""
    courses = vector_store.list_courses()
    if current_role() == "teacher":
        teacher_id = current_auth_user().get("id")
        courses = [
            course
            for course in courses
            if course.get("owner_user_id") == teacher_id
        ]
    return courses


def _refresh_document(service: Any, course_id: str, doc_id: str) -> Optional[Dict[str, Any]]:
    """Re-read a material through the public course-material workflow."""
    try:
        return next(
            (
                document
                for document in service.list_course_materials(course_id)
                if document.get("doc_id") == doc_id
            ),
            None,
        )
    except Exception as error:  # pragma: no cover - defensive
        logger.warning("Could not refresh material %s: %s", doc_id, error)
        return None


def _sync_edits(plan: LessonPlan, generation_id: int) -> LessonPlan:
    """Copy the teacher's edits from the widgets back into the plan."""
    title_key = f"lesson_generator_title_{generation_id}"
    if title_key in st.session_state:
        plan.title = str(st.session_state[title_key] or "").strip() or plan.title
    for section_key in LESSON_SECTIONS:
        widget_key = f"lesson_generator_section_{generation_id}_{section_key}"
        if widget_key in st.session_state:
            plan.sections[section_key] = str(st.session_state[widget_key])
    return plan


def _render_provenance(plan: LessonPlan) -> None:
    references = plan.references()
    source_used = plan.source_citations
    badge(
        f"Source-supported citations: {len(source_used)} of {len(references)} retrieved source(s)",
        variant="success",
    )
    badge(f"AI suggestions marked: {plan.ai_suggestion_count}", variant="attention")
    st.caption(
        f"`[n]` = statement supported by approved course material n (see "
        f"References). `{AI_SUGGESTION_MARKER}` = written by the AI and not "
        f"present in the sources. Citation numbers that do not exist in the "
        f"retrieved sources are removed before saving."
    )
    if plan.invalid_citations:
        st.warning(
            "Invented citation reference(s) detected and removed: "
            + ", ".join(f"[{n}]" for n in plan.invalid_citations)
        )
    if plan.missing_sections:
        st.warning(
            "The model did not produce: "
            + ", ".join(
                SECTION_TITLES.get(key, key) for key in plan.missing_sections
            )
            + ". Add that content manually before saving."
        )
    if plan.truncated_sections:
        st.warning(
            "These sections look cut off mid-sentence and need editing: "
            + ", ".join(
                SECTION_TITLES.get(key, key)
                for key in plan.truncated_sections
            )
            + "."
        )


def _render_references(plan: LessonPlan) -> None:
    with st.expander("References (source materials used)"):
        references = plan.references()
        if not references:
            st.caption("No approved source material was retrieved for this topic.")
            return
        for number, source in enumerate(references, start=1):
            location = str(source.get("location") or "").strip()
            line = f"[{number}] {source.get('source_file', 'Unknown source')}"
            source_type = str(source.get("source_type") or "").strip()
            if source_type:
                line += f" ({source_type})"
            if location and location not in {"Source", "Document"}:
                line += f" — {location}"
            st.markdown(line)


def _render_preview(plan: LessonPlan, generation_id: int) -> None:
    heading("Lesson preview", level=2)
    caption("Edit any section below. The saved draft keeps exactly what you see here.")
    _render_provenance(plan)

    st.text_input(
        "Lesson title",
        value=plan.title,
        key=f"lesson_generator_title_{generation_id}",
    )

    for section_key in LESSON_SECTIONS:
        st.markdown(f"**{SECTION_TITLES[section_key]}**")
        st.text_area(
            SECTION_TITLES[section_key],
            value=plan.sections.get(section_key, ""),
            key=f"lesson_generator_section_{generation_id}_{section_key}",
            height=110,
            label_visibility="collapsed",
        )

    _render_references(plan)


def _render_workflow(
    plan: LessonPlan,
    course_id: str,
    generation_id: int,
    generator: LessonGenerator,
    service: Any,
) -> None:
    saved = st.session_state.get(SAVED_KEY)

    if saved and saved.get("course_id") == course_id:
        document = saved.get("document")
        if not document and service:
            document = _refresh_document(
                service, course_id, saved.get("doc_id", "")
            )
            saved["document"] = document
            st.session_state[SAVED_KEY] = saved
        if not document:
            notice("The saved draft could not be re-read.", variant="warning")
            return

        doc_id = document.get("doc_id")
        heading("Draft status", level=2)

        governance = str(document.get("governance_status") or "pending_review")
        publication = str(document.get("publication_status") or "draft")
        if publication == "published":
            status_pill("Published to enrolled students", variant="success")
        elif governance == "approved":
            status_pill("Approved — not published yet", variant="info")
        elif governance == "rejected":
            status_pill("Rejected", variant="critical")
        else:
            status_pill("Pending review (draft)", variant="warning")

        st.caption(
            f"File: `{document.get('filename')}` · Processing: "
            f"`{document.get('status')}` · Chunks: "
            f"{document.get('chunk_count', 0)} · Governance: `{governance}` · "
            f"Publication: `{publication}`"
        )
        notice(
            "The lesson is stored as a draft and is <b>not</b> visible to "
            "students. Publication stays blocked until a teacher approves it.",
            variant="info",
        )

        if not service:
            return

        reviewed = st.checkbox(
            "I reviewed the generated lesson and its source references.",
            key="lesson_generator_reviewed",
        )
        actions = st.columns(3)

        can_approve = (
            document.get("status") == "ready"
            and int(document.get("chunk_count") or 0) > 0
            and governance in {"pending_review", "rejected"}
        )
        if actions[0].button(
            "Approve",
            key="lesson_generator_approve",
            disabled=not (can_approve and reviewed),
            help="Teacher review step of the existing approval workflow.",
        ):
            try:
                service.approve(doc_id)
                toast(
                    "Lesson approved. Publish it to grant student access.",
                    variant="success",
                )
                saved["document"] = _refresh_document(service, course_id, doc_id)
                st.session_state[SAVED_KEY] = saved
                st.rerun()
            except Exception as error:
                st.error(f"Approval failed: {error}")

        can_publish = governance == "approved" and publication != "published"
        if actions[1].button(
            "Publish",
            key="lesson_generator_publish",
            disabled=not can_publish,
            help="Makes the lesson visible to enrolled students.",
        ):
            try:
                service.publish(doc_id)
                toast("Lesson published to enrolled students.", variant="success")
                saved["document"] = _refresh_document(service, course_id, doc_id)
                st.session_state[SAVED_KEY] = saved
                st.rerun()
            except Exception as error:
                st.error(f"Publication failed: {error}")

        if actions[2].button(
            "Open in Course Management",
            key="lesson_generator_open_cm",
        ):
            navigate("course_management")
            st.rerun()
        return

    heading("Save as draft", level=2)
    caption(
        "Saving registers the lesson in the course material workflow as "
        "Pending review. Nothing is published automatically."
    )
    if not service:
        notice("The course material service is unavailable.", variant="warning")
        return

    if st.button(
        "Save lesson as draft",
        key="lesson_generator_save",
        type="primary",
        disabled=not plan.success,
        help="Stores the lesson in the course material workflow as Pending review.",
    ):
        _sync_edits(plan, generation_id)
        try:
            result = generator.save_draft(plan, course_id=course_id)
        except Exception as error:
            st.error(f"Could not save the lesson draft: {error}")
            logger.error("Lesson draft save failed: %s", error, exc_info=True)
            return

        status = result.get("status")
        if status == "duplicate":
            st.info(
                "An identical lesson draft is already saved in this course. "
                "Edit the lesson and save again to create a new version."
            )
            return
        if status not in {"ready", "processing"}:
            st.error(
                "The lesson draft was not saved: "
                f"{result.get('message', 'unknown status')}"
            )
            return

        st.session_state[SAVED_KEY] = {
            "course_id": course_id,
            "doc_id": (result.get("document") or {}).get("doc_id"),
            "document": result.get("document"),
        }
        toast("Lesson saved as a draft awaiting teacher review.", variant="success")
        st.rerun()


def render(pipeline: Optional[Dict[str, Any]] = None) -> None:
    if not require_role(["teacher"]):
        return
    inject_design_system()
    page_container()
    heading("AI Lesson Generator", level=1)
    caption(
        "Generate a structured lesson from this course's approved materials, "
        "edit it, then save it as a draft for the normal approval workflow."
    )

    if not pipeline:
        notice("Lesson generation backend is unavailable.", variant="critical")
        page_close()
        return

    service = pipeline.get("course_material_service")
    generator = LessonGenerator(
        rag=pipeline["rag_generator"], material_service=service
    )

    courses = _teacher_courses(pipeline["vector_db"])
    if not courses:
        notice("Create a course before generating a lesson.", variant="warning")
        page_close()
        return

    course_ids = [course["course_id"] for course in courses]
    title_by_id = {
        course["course_id"]: course.get("title") or course["course_id"]
        for course in courses
    }
    saved_course = st.session_state.get(COURSE_KEY)
    if saved_course not in course_ids:
        saved_course = course_ids[0]
    course_id = st.selectbox(
        "Course",
        course_ids,
        index=course_ids.index(saved_course),
        format_func=lambda value: title_by_id[value],
        key="lesson_generator_course_select",
    )
    if course_id != saved_course:
        # A different course invalidates the previous generation and draft view.
        st.session_state.pop(PLAN_KEY, None)
        st.session_state.pop(SAVED_KEY, None)
    st.session_state[COURSE_KEY] = course_id

    st.caption(
        f"Generating for: **{title_by_id[course_id]}**. Retrieval is limited to "
        "materials that are approved and published in this course."
    )

    with st.form("lesson_generator_form"):
        topic = st.text_input(
            "Lesson title / topic",
            key="lesson_generator_topic",
            placeholder="e.g. Market segmentation",
        )
        objectives = st.text_area(
            "Learning objectives (optional)",
            key="lesson_generator_objectives",
            height=80,
            placeholder="What learners should be able to do after the lesson.",
        )
        instructions = st.text_area(
            "Additional teacher instructions (optional)",
            key="lesson_generator_instructions",
            height=80,
            placeholder="Emphasis, examples to avoid, lesson length, terminology...",
        )
        generate_clicked = st.form_submit_button("Generate lesson")

    plan: Optional[LessonPlan] = st.session_state.get(PLAN_KEY)
    generation_failed = False

    if generate_clicked:
        if not topic.strip():
            st.warning("Enter a lesson title or topic first.")
            generation_failed = True
        else:
            st.session_state.pop(SAVED_KEY, None)
            with st.spinner(
                "Retrieving approved materials and generating the lesson..."
            ):
                generated = generator.generate(
                    course_id=course_id,
                    topic=topic.strip(),
                    learning_objectives=objectives,
                    teacher_instructions=instructions,
                )
            if generated.success:
                counter = int(st.session_state.get(COUNTER_KEY, 0)) + 1
                st.session_state[COUNTER_KEY] = counter
                st.session_state[PLAN_KEY] = generated
                plan = generated
                toast("Lesson generated. Review and edit it below.", variant="success")
                st.rerun()
            else:
                st.session_state.pop(PLAN_KEY, None)
                plan = None
                generation_failed = True
                notice(generated.error or "Lesson generation failed.",
                       variant="critical")

    if plan is None or not plan.success:
        if not generation_failed:
            st.info(
                "Fill in the lesson topic and press **Generate lesson** to start."
            )
        page_close()
        return

    if plan.course_id != course_id:
        notice(
            "This lesson was generated for a different course. Generate it "
            "again for the selected course.",
            variant="warning",
        )
        page_close()
        return

    generation_id = int(st.session_state.get(COUNTER_KEY, 1))
    _render_preview(plan, generation_id)
    st.divider()
    _render_workflow(plan, course_id, generation_id, generator, service)
    page_close()
