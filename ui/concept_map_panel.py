"""Shared teacher UI for editing a course concept map.

Used by Course Management (full tab) and the Student Diagnostic Report page
(quick access), so both screens edit exactly the same ``course_concepts``
table.
"""

from __future__ import annotations

import html

import streamlit as st

from ui.components import caption, notice, table, toast
from src.assessment.concept_map_service import (
    delete_concept,
    ensure_concept_map_tables,
    list_concepts,
    set_concept,
)


def render_concept_map_panel(course_id: str, db_path: str) -> None:
    """Render list + add + remove controls for one course's concept map."""
    ensure_concept_map_tables(db_path)
    concepts = list_concepts(db_path, course_id)

    if concepts:
        rows = [
            [
                html.escape(str(c.get("lecture_label") or "")),
                html.escape(str(c.get("concept_name") or "")),
                html.escape(str(c.get("learning_criterion") or "")),
                html.escape(", ".join(c.get("keywords") or [])),
            ]
            for c in concepts
        ]
        table(
            ["Lecture", "Concept", "Learning criterion", "Keywords"],
            rows,
            key_prefix="concept_map",
        )
        cols = st.columns([4, 1])
        target = cols[0].selectbox(
            "Concept to remove",
            options=[c["concept_id"] for c in concepts],
            format_func=lambda cid: next(
                f"{c['lecture_label']} / {c['concept_name']}"
                for c in concepts if c["concept_id"] == cid
            ),
            key="concept_map_remove",
        )
        if cols[1].button("Remove", key="concept_map_remove_btn"):
            delete_concept(db_path, course_id, target)
            toast("Concept removed")
            st.rerun()
    else:
        notice(
            "No concepts defined yet. A small concept map (lecture + concept + "
            "keywords) is required before concept-level diagnostics can run.",
            variant="warning",
        )

    concept_ids = ["new"] + [c["concept_id"] for c in concepts]
    selected_id = st.selectbox(
        "Concept to add or edit",
        options=concept_ids,
        format_func=lambda cid: (
            "Add a new concept"
            if cid == "new"
            else next(
                f"{c['lecture_label']} / {c['concept_name']}"
                for c in concepts if c["concept_id"] == cid
            )
        ),
        key=f"concept_map_edit_select_{course_id}",
    )
    selected = next((c for c in concepts if c["concept_id"] == selected_id), {})

    with st.form(f"concept_map_add_form_{course_id}"):
        c1, c2 = st.columns(2)
        lecture = c1.text_input(
            "Lecture / material label",
            value=selected.get("lecture_label", ""),
            placeholder="Lecture 3",
        )
        name = c2.text_input(
            "Concept name",
            value=selected.get("concept_name", ""),
            placeholder="Financial Planning",
        )
        criterion = st.text_area(
            "Learning criterion or definition",
            value=selected.get("learning_criterion", ""),
            placeholder="What should a learner be able to explain or demonstrate?",
            max_chars=2000,
        )
        keywords = st.text_input(
            "Keywords (comma separated)",
            value=", ".join(selected.get("keywords", [])),
            placeholder="budget, cash flow, forecast, break-even",
            help="Used to match this concept against the student's existing evidence.",
        )
        submitted = st.form_submit_button(
            "Add concept" if selected_id == "new" else "Save concept"
        )

    if submitted:
        try:
            set_concept(
                db_path,
                course_id=course_id,
                lecture_label=lecture,
                concept_name=name,
                keywords=[k for k in keywords.split(",")],
                concept_id=None if selected_id == "new" else selected_id,
                learning_criterion=criterion,
            )
            toast("Concept saved")
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))

    caption(
        "Concept maps are teacher-defined and stored per course. They are the "
        "anchor that links student evidence to individual concepts."
    )
