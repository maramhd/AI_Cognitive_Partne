"""Assignments & Evaluations screen.

Teacher interface for creating assignments, viewing student submissions,
reviewing work, and managing the AI-assisted assessment workflow.

AI-generated evaluations are preliminary. The instructor must review and
approve the final grade. Never automatically publish an AI-generated grade
as the final grade.
"""

import streamlit as st
from pathlib import Path

from ui.components import (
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
    subheading,
    table,
    text_input,
)
from ui.navigation import (
    is_demo_mode,
    require_role,
    current_auth_user,
    current_role,
)
from src.security.admin_service import AdminService
from src.assignments.assignment_service import AssignmentService
from src.assignments.ai_feedback_service import AiFeedbackService


def _get_db_path() -> str:
    if is_demo_mode():
        from demo_db_manager import DEMO_DATA_DIR, DEMO_DB_PATH
        return str(DEMO_DB_PATH)
    from src.core.config import production_db_path
    return production_db_path()


def _get_data_dir() -> str:
    if is_demo_mode():
        from demo_db_manager import DEMO_DATA_DIR
        return str(DEMO_DATA_DIR)
    from src.core.config import data_dir
    return str(data_dir())


def _get_service() -> AssignmentService:
    """Get or create the assignment service from session state."""
    if "assignment_service" not in st.session_state:
        st.session_state["assignment_service"] = AssignmentService(
            _get_db_path(), _get_data_dir()
        )
    return st.session_state["assignment_service"]


def _status_badge(status: str) -> str:
    mapping = {
        "draft": "acp-badge--outline",
        "published": "acp-badge--secondary",
        "submitted": "acp-badge--attention",
        "under_review": "acp-badge--attention",
        "feedback_provided": "acp-badge--secondary",
        "graded": "acp-badge--primary",
        "returned": "acp-badge--outline",
    }
    cls = mapping.get(status, "acp-badge--outline")
    return f"<span class='acp-badge {cls}'>{status.replace('_', ' ').title()}</span>"


def render() -> None:
    """Render the assignments & evaluations page."""
    if not require_role(["teacher", "administrator"]):
        return

    inject_design_system()
    page_container()

    service = _get_service()
    auth_user = current_auth_user()
    user_id = auth_user.get("id", "")
    user_role = current_role()
    admin_service = AdminService(_get_db_path()) if user_role == "administrator" else None

    # Page header
    st.markdown(
        "<div style='display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:1.5rem;'>"
        "<div>"
        "<div style='font-size:0.875rem;color:var(--acp-text-secondary);'>ASSIGNMENTS & EVALUATIONS</div>"
        "<h1 style='font-weight:700;font-size:1.75rem;color:var(--acp-text);margin:0.25rem 0 0.125rem 0;'>Assignment Management</h1>"
        "<div style='font-size:0.875rem;color:var(--acp-text-secondary);'>Create assignments, review submissions, and manage evaluations.</div>"
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    if is_demo_mode():
        notice(
            "Running in DEMO mode. Data is isolated in the demo database.",
            variant="info",
        )

    # Course selector
    # Try to get courses from the vector store if pipeline is available
    pipeline = st.session_state.get("pipeline")
    courses = []
    if pipeline:
        vdb = pipeline["vector_db"]
        all_courses = vdb.list_courses()
        if user_role == "teacher":
            courses = [c for c in all_courses if c.get("owner_user_id") == user_id]
        else:
            courses = all_courses

    if not courses:
        # Fallback: query database directly
        import sqlite3
        conn = sqlite3.connect(_get_db_path())
        conn.row_factory = sqlite3.Row
        try:
            if user_role == "teacher":
                rows = conn.execute(
                    "SELECT * FROM courses WHERE owner_user_id = ?"
                    " ORDER BY title",
                    (user_id,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM courses ORDER BY title").fetchall()
            courses = [dict(r) for r in rows]
        finally:
            conn.close()

    if not courses:
        st.info("No courses found. Create a course first in Course Management.")
        page_close()
        return

    course_ids = [c["course_id"] for c in courses]
    course_titles = {c["course_id"]: c["title"] for c in courses}

    selected_course_id = st.session_state.get("assignment_selected_course")
    if selected_course_id not in course_ids:
        selected_course_id = course_ids[0]
        st.session_state["assignment_selected_course"] = selected_course_id

    selected_course_id = st.selectbox(
        "Course",
        options=course_ids,
        format_func=lambda cid: course_titles.get(cid, cid),
        key="assignment_course_selector",
    )
    st.session_state["assignment_selected_course"] = selected_course_id

    pending_tab = st.session_state.pop("eval_tab", None)
    if pending_tab in {0, 1, 2}:
        st.session_state["assignment_evaluation_tabs"] = [
            "Assignments", "Submissions", "Evaluation Workspace"
        ][pending_tab]
    tabs = st.tabs(
        ["Assignments", "Submissions", "Evaluation Workspace"],
        default=st.session_state.get("assignment_evaluation_tabs", "Assignments"),
    )

    # ------------------------------------------------------------------
    # Tab 1: Assignments
    # ------------------------------------------------------------------
    with tabs[0]:
        st.markdown(
            "<div style='margin-bottom:1rem;'><div style='font-weight:600;color:var(--acp-text-primary);'>"
            "Course Assignments</div>"
            "<div style='font-size:0.75rem;color:var(--acp-text-secondary);'>Create and manage assignments for this course.</div></div>",
            unsafe_allow_html=True,
        )

        course_concepts = service.list_course_concepts(selected_course_id)
        concept_options = [""] + [item["concept_id"] for item in course_concepts]
        concept_labels = {item["concept_id"]: item["concept_name"] for item in course_concepts}

        # Create assignment form
        with st.form("create_assignment_form", clear_on_submit=True):
            st.markdown("**Create New Assignment**")
            new_title = text_input(
                label_text="Assignment title",
                key="new_asg_title",
                placeholder="Market Analysis",
            )
            new_description = st.text_area(
                "Description",
                key="new_asg_desc",
                placeholder="Describe the assignment...",
            )
            new_requirements = st.text_area(
                "Submission requirements",
                key="new_asg_req",
                placeholder="What should students submit?",
            )
            new_deadline = st.text_input(
                "Deadline (YYYY-MM-DD)",
                key="new_asg_deadline",
                placeholder="2026-12-15",
            )
            new_status = st.selectbox(
                "Initial status",
                ["draft", "published"],
                key="new_asg_status",
            )
            new_concept_id = st.selectbox(
                "Learning concept assessed (optional)",
                options=concept_options,
                format_func=lambda value: "Not linked" if not value else concept_labels[value],
                key="new_asg_concept",
                help="Linking a concept lets the diagnostic report trace graded work to this learning outcome.",
            )
            rubric_criterion = st.text_input(
                "Grading criterion (optional)", key="new_asg_rubric_criterion",
                placeholder="Evidence-based customer segmentation",
            )
            rubric_max_score = st.number_input(
                "Criterion points", min_value=1, max_value=100, value=100,
                key="new_asg_rubric_points",
            )
            rubric_description = st.text_area(
                "Criterion description", key="new_asg_rubric_description",
                placeholder="Describe what a satisfactory response demonstrates.",
            )
            create_submitted = st.form_submit_button("Create Assignment", type="primary")

        if create_submitted:
            if not new_title or not new_description or not new_requirements:
                st.error("Please fill in all fields.")
            else:
                try:
                    aid = service.create_assignment(
                        course_id=selected_course_id,
                        title=new_title,
                        description=new_description,
                        requirements=new_requirements,
                        deadline=new_deadline or None,
                        status=new_status,
                    )
                    service.set_assignment_concept(aid, new_concept_id or None)
                    if rubric_criterion.strip():
                        service.create_rubric_criterion(
                            aid, rubric_criterion.strip(), int(rubric_max_score),
                            rubric_description.strip() or None,
                        )
                    if admin_service:
                        try:
                            admin_service.record_activity(
                                user_id, "assignment.created", "assignment", aid,
                                {
                                    "course_id": selected_course_id,
                                    "status": new_status,
                                    "title": new_title,
                                },
                            )
                        except Exception as error:
                            st.warning(
                                f"Assignment saved, but activity logging failed: {error}"
                            )
                    st.success(f"Assignment '{new_title}' created.")
                    st.rerun()
                except Exception as e:
                    st.error(f"Failed to create assignment: {e}")

        st.markdown('<div style="height:1.5rem;"></div>', unsafe_allow_html=True)

        # List assignments
        assignments = service.list_assignments_for_course(selected_course_id)
        if assignments:
            st.markdown("**Existing Assignments**")
            for asg in assignments:
                with card():
                    cols = st.columns([3, 1, 1, 1])
                    with cols[0]:
                        st.markdown(
                            f"<div style='font-weight:600;'>{asg['title']}</div>"
                            f"<div style='font-size:0.75rem;color:var(--acp-text-secondary);'>{asg['description'][:80] if asg['description'] else ''}...</div>",
                            unsafe_allow_html=True,
                        )
                    with cols[1]:
                        st.markdown(f"<div>{asg['status'].replace('_', ' ').title()}</div>", unsafe_allow_html=True)
                    with cols[2]:
                        st.markdown(f"<div>{asg['deadline'][:10] if asg['deadline'] else '-'}</div>", unsafe_allow_html=True)
                    with cols[3]:
                        if st.button(
                            "View Submissions",
                            key=f"view_subs_{asg['assignment_id']}",
                            type="secondary",
                            use_container_width=True,
                        ):
                            st.session_state["eval_assignment_id"] = asg["assignment_id"]
                            st.session_state["eval_tab"] = 1
                            st.rerun()
                    with st.expander(f"Edit {asg['title']}"):
                        with st.form(f"edit_assignment_{asg['assignment_id']}"):
                            edit_title = st.text_input(
                                "Title", value=asg["title"],
                                key=f"edit_asg_title_{asg['assignment_id']}",
                            )
                            edit_description = st.text_area(
                                "Description", value=asg.get("description") or "",
                                key=f"edit_asg_description_{asg['assignment_id']}",
                            )
                            edit_requirements = st.text_area(
                                "Requirements", value=asg.get("requirements") or "",
                                key=f"edit_asg_requirements_{asg['assignment_id']}",
                            )
                            edit_deadline = st.text_input(
                                "Deadline (YYYY-MM-DD)",
                                value=(asg.get("deadline") or "")[:10],
                                key=f"edit_asg_deadline_{asg['assignment_id']}",
                            )
                            status_options = [
                                "draft", "published", "closed", "archived"
                            ]
                            current_status = asg.get("status") or "draft"
                            if current_status not in status_options:
                                status_options.append(current_status)
                            edit_status = st.selectbox(
                                "Status", status_options,
                                index=status_options.index(current_status),
                                key=f"edit_asg_status_{asg['assignment_id']}",
                            )
                            current_link = service.get_assignment_concept(asg["assignment_id"])
                            current_link_id = (current_link or {}).get("concept_id", "")
                            edit_concept_id = st.selectbox(
                                "Learning concept assessed",
                                options=concept_options,
                                index=concept_options.index(current_link_id) if current_link_id in concept_options else 0,
                                format_func=lambda value: "Not linked" if not value else concept_labels[value],
                                key=f"edit_asg_concept_{asg['assignment_id']}",
                            )
                            save_assignment = st.form_submit_button("Save assignment")
                        if save_assignment:
                            try:
                                service.update_assignment(
                                    asg["assignment_id"],
                                    title=edit_title,
                                    description=edit_description,
                                    requirements=edit_requirements,
                                    deadline=edit_deadline or None,
                                    status=edit_status,
                                )
                                service.set_assignment_concept(
                                    asg["assignment_id"], edit_concept_id or None
                                )
                                if admin_service:
                                    try:
                                        admin_service.record_activity(
                                            user_id, "assignment.updated",
                                            "assignment", asg["assignment_id"],
                                            {"course_id": selected_course_id,
                                             "status": edit_status},
                                        )
                                    except Exception as error:
                                        st.warning(
                                            "Assignment saved, but activity logging "
                                            f"failed: {error}"
                                        )
                                st.success("Assignment updated.")
                                st.rerun()
                            except Exception as error:
                                st.error(f"Could not update assignment: {error}")
                        if st.button(
                            "Delete assignment",
                            key=f"delete_assignment_{asg['assignment_id']}",
                            type="secondary",
                        ):
                            try:
                                service.delete_assignment(asg["assignment_id"])
                                if admin_service:
                                    try:
                                        admin_service.record_activity(
                                            user_id, "assignment.deleted",
                                            "assignment", asg["assignment_id"],
                                            {"course_id": selected_course_id},
                                        )
                                    except Exception as error:
                                        st.warning(
                                            "Assignment deleted, but activity logging "
                                            f"failed: {error}"
                                        )
                                st.success("Assignment deleted.")
                                st.rerun()
                            except Exception as error:
                                st.error(f"Could not delete assignment: {error}")
                    divider()
        else:
            st.info("No assignments for this course yet.")

    # ------------------------------------------------------------------
    # Tab 2: Submissions
    # ------------------------------------------------------------------
    with tabs[1]:
        st.markdown(
            "<div style='margin-bottom:1rem;'><div style='font-weight:600;color:var(--acp-text-primary);'>"
            "Student Submissions</div>"
            "<div style='font-size:0.75rem;color:var(--acp-text-secondary);'>Review and evaluate student work.</div></div>",
            unsafe_allow_html=True,
        )

        # Assignment selector for submissions
        assignments = service.list_assignments_for_course(selected_course_id)
        if not assignments:
            st.info("No assignments found. Create an assignment first.")
            page_close()
            return

        asg_ids = [a["assignment_id"] for a in assignments]
        asg_titles = {a["assignment_id"]: a["title"] for a in assignments}

        default_asg = st.session_state.get("eval_assignment_id")
        if default_asg not in asg_ids:
            default_asg = asg_ids[0]

        selected_asg_id = st.selectbox(
            "Select assignment",
            options=asg_ids,
            format_func=lambda aid: asg_titles.get(aid, aid),
            index=asg_ids.index(default_asg) if default_asg in asg_ids else 0,
            key="eval_submission_asg_selector",
        )
        st.session_state["eval_assignment_id"] = selected_asg_id

        submissions = service.list_submissions_for_assignment(selected_asg_id)

        if submissions:
            headers = ["Student", "Filename", "Submitted", "Status", "Final Grade", "Action"]
            rows = []
            for s in submissions:
                grade_info = service.get_final_grade(s["submission_id"])
                grade = f"{grade_info['final_score']} ({grade_info['final_letter_grade']})" if grade_info else "Pending"
                rows.append([
                    s["student_name"] or s["student_username"],
                    s["filename"],
                    s["submitted_at"][:16] if s["submitted_at"] else "",
                    s["status"].replace("_", " ").title(),
                    grade,
                    s["submission_id"],
                ])
            table(headers, rows)

            st.markdown('<div style="height:1rem;"></div>', unsafe_allow_html=True)

            # Select submission to evaluate
            sub_ids = [s["submission_id"] for s in submissions]
            sub_names = {s["submission_id"]: (s["student_name"] or s["student_username"]) for s in submissions}
            selected_sub_id = st.session_state.get("eval_selected_submission")
            if selected_sub_id not in sub_ids:
                selected_sub_id = sub_ids[0]

            selected_sub_id = st.selectbox(
                "Select submission to evaluate",
                options=sub_ids,
                format_func=lambda sid: sub_names.get(sid, sid),
                key="eval_submission_selector",
            )
            st.session_state["eval_selected_submission"] = selected_sub_id

            if st.button(
                "Open Evaluation Workspace",
                key="open_eval_ws",
                type="primary",
                use_container_width=True,
            ):
                st.session_state["eval_tab"] = 2
                st.rerun()
        else:
            st.info("No submissions for this assignment yet.")

    # ------------------------------------------------------------------
    # Tab 3: Evaluation Workspace
    # ------------------------------------------------------------------
    with tabs[2]:
        selected_sub_id = st.session_state.get("eval_selected_submission")
        selected_asg_id = st.session_state.get("eval_assignment_id")

        if not selected_sub_id or not selected_asg_id:
            st.info("Select a submission from the Submissions tab to evaluate.")
            page_close()
            return

        submission = service.get_submission(selected_sub_id)
        assignment = service.get_assignment(selected_asg_id)
        ai_assessment = service.get_ai_preliminary_assessment(selected_sub_id)
        final_grade = service.get_final_grade(selected_sub_id)

        if not submission or not assignment:
            st.error("Submission or assignment not found.")
            page_close()
            return

        # Verify teacher owns this assignment
        if user_role != "teacher" or not service.teacher_owns_assignment(user_id, selected_asg_id):
            st.error("You do not have permission to evaluate this assignment.")
            page_close()
            return

        st.markdown(
            f"<div style='margin-bottom:1rem;'><div style='font-weight:600;color:var(--acp-text-primary);'>"
            f"Evaluation: {assignment['title']}</div>"
            f"<div style='font-size:0.75rem;color:var(--acp-text-secondary);'>"
            f"Student: {submission.get('student_name') or submission.get('student_username') or submission['student_id']}"
            f"</div></div>",
            unsafe_allow_html=True,
        )

        rubric_criteria = service.list_rubric_criteria(selected_asg_id)
        linked_concept = service.get_assignment_concept(selected_asg_id)
        if linked_concept:
            caption(
                "Assessed learning concept: "
                f"{linked_concept['concept_name']} — "
                f"{linked_concept.get('learning_criterion') or 'no criterion defined'}"
            )
        if rubric_criteria:
            subheading("Grading criteria")
            table(
                ["Criterion", "Points", "Description"],
                [[item["criterion"], str(item["max_score"]), item.get("description") or ""]
                 for item in rubric_criteria],
                key_prefix="assignment_rubric",
            )

        left, right = st.columns([2, 1])

        with left:
            # Submission file viewer
            file_info = service.get_submission_file(selected_sub_id)
            if file_info:
                fname, content = file_info
                with card():
                    st.markdown(
                        f"<div style='border:1px solid var(--acp-border);border-radius:8px;padding:0.75rem;"
                        f"background:var(--acp-surface);margin-bottom:0.75rem;'>"
                        f"<div style='display:flex;align-items:center;gap:6px;margin-bottom:0.25rem;'>"
                        f"<span style='font-weight:600;font-size:0.875rem;'>{fname}</span>"
                        f"<span style='font-size:0.75rem;color:var(--acp-text-secondary);'> &bull; {len(content) / 1024:.1f} KB</span>"
                        f"</div>"
                        f"<div style='font-size:0.75rem;color:var(--acp-text-secondary);margin-right:auto;'>Submission ID: {selected_sub_id[:8]}...</div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                    st.download_button(
                        "Download Submission File",
                        data=content,
                        file_name=fname,
                        key=f"download_sub_{selected_sub_id}",
                    )

            # Submission metadata
            st.markdown(
                f"<div style='font-size:0.75rem;color:var(--acp-text-secondary);'>"
                f"Status: {submission['status'].replace('_', ' ').title()} &bull; "
                f"Submitted: {submission['submitted_at'][:16] if submission['submitted_at'] else 'N/A'}</div>",
                unsafe_allow_html=True,
            )

        with right:
            # Current status
            st.markdown(
                f"<div style='border:1px solid var(--acp-border);border-radius:12px;overflow:hidden;box-shadow:var(--acp-shadow);'>"
                f"<div style='background:var(--acp-primary);color:var(--acp-text-inverse);padding:0.75rem 1rem;'>"
                f"<div style='font-weight:600;'>Submission Status</div></div>"
                f"<div style='padding:1rem;'>{_status_badge(submission['status'])}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

            if final_grade:
                st.markdown('<div style="height:0.5rem;"></div>', unsafe_allow_html=True)
                st.markdown(
                    f"<div style='border:1px solid var(--acp-border);border-radius:12px;overflow:hidden;box-shadow:var(--acp-shadow);'>"
                    f"<div style='background:var(--acp-secondary);color:var(--acp-text);padding:0.75rem 1rem;'>"
                    f"<div style='font-weight:600;'>Final Grade</div></div>"
                    f"<div style='padding:1rem;text-align:center;'><div style='font-size:2rem;font-weight:700;color:var(--acp-text);'>{final_grade['final_score']}</div>"
                    f"<div style='background:var(--acp-primary);color:var(--acp-text-inverse);display:inline-block;padding:2px 8px;border-radius:4px;font-weight:700;font-size:0.875rem;margin-top:0.25rem;'>{final_grade['final_letter_grade']}</div></div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

        st.markdown('<div style="height:1.5rem;"></div>', unsafe_allow_html=True)

        # AI Preliminary Assessment section
        st.markdown("**AI Preliminary Assessment**")
        caption("AI-generated observations are preliminary and non-binding. The instructor must review and approve the final grade.")

        if ai_assessment:
            with card():
                st.markdown(f"<div style='font-weight:600;margin-bottom:0.5rem;'>AI Summary</div>", unsafe_allow_html=True)
                st.write(ai_assessment["ai_summary"] or "No summary provided.")
                st.markdown(f"<div style='font-weight:600;margin-top:0.75rem;margin-bottom:0.5rem;'>Strengths</div>", unsafe_allow_html=True)
                st.write(ai_assessment["ai_strengths"] or "No strengths identified.")
                st.markdown(f"<div style='font-weight:600;margin-top:0.75rem;margin-bottom:0.5rem;'>Weaknesses</div>", unsafe_allow_html=True)
                st.write(ai_assessment["ai_weaknesses"] or "No weaknesses identified.")
                st.markdown(f"<div style='font-weight:600;margin-top:0.75rem;margin-bottom:0.5rem;'>Requirements Comparison</div>", unsafe_allow_html=True)
                st.write(ai_assessment["ai_requirements_comparison"] or "No comparison provided.")
                st.markdown(f"<div style='font-weight:600;margin-top:0.75rem;margin-bottom:0.5rem;'>Improvements</div>", unsafe_allow_html=True)
                st.write(ai_assessment["ai_improvements"] or "No improvements suggested.")
                st.markdown(f"<div style='font-weight:600;margin-top:0.75rem;margin-bottom:0.5rem;'>Rubric Observations</div>", unsafe_allow_html=True)
                st.write(ai_assessment["ai_rubric_observations"] or "No rubric observations.")
                if ai_assessment["ai_preliminary_score"] is not None:
                    st.markdown(
                        f"<div style='font-weight:600;margin-top:0.75rem;'>AI Preliminary Score: {ai_assessment['ai_preliminary_score']}</div>",
                        unsafe_allow_html=True,
                    )
                notice(
                    "This is a PRELIMINARY AI assessment. It is advisory only and "
                    "must not be published as the final grade without instructor review.",
                    variant="warning",
                )
        else:
            st.info("No AI preliminary assessment available yet.")
            if st.button(
                "Generate AI Preliminary Assessment",
                key="gen_ai_assessment",
                type="primary",
                use_container_width=True,
            ):
                pipeline = st.session_state.get("pipeline")
                if not pipeline or not pipeline.get("rag_generator"):
                    notice(
                        "The RAG pipeline is not ready. Initialize the application "
                        "backend before generating an AI assessment.",
                        variant="warning",
                    )
                else:
                    try:
                        feedback_service = AiFeedbackService(
                            assignment_service=service,
                            rag_generator=pipeline["rag_generator"],
                            db_path=pipeline.get("db_path", _get_db_path()),
                        )
                        with st.spinner("Reviewing against course materials..."):
                            result = feedback_service.generate_and_store(
                                submission_id=selected_sub_id,
                                assignment_id=selected_asg_id,
                                course_id=selected_course_id,
                                student_id=submission.get("student_id"),
                            )
                        notice(
                            "Preliminary AI assessment saved. It is advisory only; "
                            "the instructor remains responsible for the final grade.",
                            variant="success",
                        )
                        if result.suggested_paths:
                            st.markdown("**Suggested paths**")
                            for path in result.suggested_paths:
                                st.markdown(f"- {path}")
                        if result.sources_used:
                            st.caption(
                                f"Grounded in {len(result.sources_used)} approved "
                                "course source(s)."
                            )
                        st.rerun()
                    except Exception as error:
                        notice(f"AI assessment failed: {error}", variant="critical")

        st.markdown('<div style="height:1.5rem;"></div>', unsafe_allow_html=True)

        # Instructor Final Evaluation section
        st.markdown("**Instructor Final Evaluation**")
        caption("AI-generated evaluations must remain preliminary. The instructor must review and approve the final grade.")

        with card():
            final_score = st.number_input(
                "Final Score (0-100)",
                min_value=0,
                max_value=100,
                value=final_grade["final_score"] if final_grade else 70,
                key="eval_final_score",
            )
            final_letter = text_input(
                label_text="Letter Grade",
                key="eval_final_letter",
                value=final_grade["final_letter_grade"] if final_grade else "B",
                placeholder="A",
            )
            written_feedback = st.text_area(
                "Written Feedback",
                key="eval_feedback",
                value=final_grade["written_feedback"] if final_grade else "",
                height=150,
                placeholder="Provide detailed feedback for the student...",
            )

            b1, b2, b3 = st.columns(3)
            with b1:
                if button("Save Draft", key="eval_save_draft", variant="secondary", full_width=True):
                    try:
                        service.create_or_update_final_grade(
                            submission_id=selected_sub_id,
                            instructor_id=user_id,
                            final_score=final_score,
                            final_letter_grade=final_letter,
                            written_feedback=written_feedback,
                            status="draft",
                        )
                        service.update_submission_status(selected_sub_id, "feedback_provided")
                        st.success("Evaluation draft saved.")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Failed to save: {e}")
            with b2:
                if button("Return for Revision", key="eval_return", variant="secondary", full_width=True):
                    try:
                        service.create_or_update_final_grade(
                            submission_id=selected_sub_id,
                            instructor_id=user_id,
                            final_score=final_score,
                            final_letter_grade=final_letter,
                            written_feedback=written_feedback,
                            status="returned",
                        )
                        service.update_submission_status(selected_sub_id, "returned")
                        st.success("Submission returned for revision.")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Failed to return: {e}")
            with b3:
                if button("Approve Final Grade", key="eval_approve_final", variant="primary", full_width=True):
                    try:
                        service.create_or_update_final_grade(
                            submission_id=selected_sub_id,
                            instructor_id=user_id,
                            final_score=final_score,
                            final_letter_grade=final_letter,
                            written_feedback=written_feedback,
                            status="approved",
                        )
                        service.update_submission_status(selected_sub_id, "graded")
                        st.success("Final grade approved and published to student.")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Failed to approve grade: {e}")

        page_close()
