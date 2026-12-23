"""Administrator course, enrollment, and learning-material management.

All course business logic is delegated to CourseService
(src.courses.course_service) and AdminService
(src.security.admin_service). UI responsibilities are limited to
collecting input, calling services, and displaying results.
"""

from pathlib import Path

import streamlit as st

from src.security.admin_service import AdminService
from src.security.user_manager import list_users
from src.courses.course_service import CourseService
from ui.components import (
    inject_design_system,
    notice,
    page_close,
    page_container,
    subheading,
    table,
)
from ui.navigation import current_auth_user, is_demo_mode, require_role


def _get_db_path() -> str:
    if is_demo_mode():
        from demo_db_manager import DEMO_DB_PATH
        return str(DEMO_DB_PATH)
    from src.core.config import production_db_path
    return production_db_path()


def _record_admin_activity(
    service: AdminService,
    actor_id: str,
    action: str,
    entity_type: str,
    entity_id: str,
    details: dict,
) -> None:
    try:
        service.record_activity(
            actor_id, action, entity_type, entity_id, details
        )
    except Exception as error:
        st.warning(f"Operation succeeded, but activity logging failed: {error}")


def _render_course_materials(
    actor_id: str, course_id: str, pipeline, admin_service: AdminService
) -> None:
    if not pipeline:
        st.info("Material ingestion is unavailable until the course pipeline is initialized.")
        return

    service = pipeline["course_material_service"]
    st.markdown(
        "Upload PDF, Word, PowerPoint, Excel, CSV, image, video, or audio "
        "materials to extract and index them for this course."
    )
    uploads = st.file_uploader(
        "Course materials",
        type=[
            "pdf", "docx", "pptx", "xlsx", "txt", "md", "csv",
            "png", "jpg", "jpeg", "webp", "bmp", "tiff",
            "mp4", "m4v", "mov", "avi", "mkv", "mpeg", "mpg",
            "mp3", "wav", "m4a", "ogg", "aac", "webm", "flac", "opus", "wma",
        ],
        accept_multiple_files=True,
        key=f"admin_course_upload_{course_id}",
    )
    if st.button("Process selected materials", key=f"admin_process_materials_{course_id}"):
        if not uploads:
            st.info("Select at least one course material first.")
        else:
            for uploaded in uploads:
                try:
                    result = service.import_document(
                        uploaded.name, uploaded.getvalue(), course_id
                    )
                    document = result["document"]
                    if result["status"] == "ready":
                        _record_admin_activity(
                            admin_service,
                            actor_id,
                            "material.ingested",
                            "course_material",
                            document["doc_id"],
                            {"course_id": course_id, "filename": uploaded.name},
                        )
                    if result["status"] == "ready":
                        st.success(result["message"])
                    else:
                        st.info(result["message"])
                except Exception as error:
                    st.error(f"Could not process {uploaded.name}: {error}")
            st.rerun()

    materials = service.list_course_materials(course_id)
    if not materials:
        st.info("No materials are registered for this course.")
        return

    st.markdown(f"**Course materials ({len(materials)})**")
    for material in materials:
        with st.container(border=True):
            st.markdown(f"**{material['filename']}**")
            st.caption(
                f"Processing: {material['status']} · "
                f"Review: {material['governance_status']} · "
                f"Published: {'yes' if material['enabled'] else 'no'} · "
                f"Chunks: {material.get('chunk_count', 0)}"
            )
            with st.expander("Preview extracted text"):
                chunks = pipeline["vector_db"].get_chunks_for_document(
                    material["doc_id"]
                )
                if chunks:
                    for chunk in chunks[:5]:
                        st.write(chunk.get("content", ""))
                else:
                    st.info("No extracted text is available.")

            actions = st.columns(4)
            if (
                material["status"] == "ready"
                and material["governance_status"] in {"pending_review", "rejected"}
            ):
                if actions[0].button(
                    "Approve", key=f"admin_approve_{material['doc_id']}"
                ):
                    try:
                        service.approve(material["doc_id"])
                        _record_admin_activity(
                            admin_service, actor_id, "material.approved",
                            "course_material", material["doc_id"],
                            {"course_id": course_id},
                        )
                        st.success("Material approved.")
                        st.rerun()
                    except Exception as error:
                        st.error(f"Approval failed: {error}")
            if material["governance_status"] == "approved" and not material["enabled"]:
                if actions[1].button(
                    "Publish", key=f"admin_publish_{material['doc_id']}"
                ):
                    try:
                        service.publish(material["doc_id"])
                        _record_admin_activity(
                            admin_service, actor_id, "material.published",
                            "course_material", material["doc_id"],
                            {"course_id": course_id},
                        )
                        st.success("Material published to enrolled students.")
                        st.rerun()
                    except Exception as error:
                        st.error(f"Publication failed: {error}")
            if material["enabled"]:
                if actions[2].button(
                    "Unpublish", key=f"admin_unpublish_{material['doc_id']}"
                ):
                    try:
                        service.unpublish(material["doc_id"])
                        _record_admin_activity(
                            admin_service, actor_id, "material.unpublished",
                            "course_material", material["doc_id"],
                            {"course_id": course_id},
                        )
                        st.success("Material unpublished.")
                        st.rerun()
                    except Exception as error:
                        st.error(f"Unpublish failed: {error}")
            confirm_delete = st.checkbox(
                "Confirm permanent deletion",
                key=f"admin_confirm_delete_{material['doc_id']}",
            )
            if actions[3].button(
                "Delete material",
                key=f"admin_delete_{material['doc_id']}",
                disabled=not confirm_delete,
            ):
                try:
                    service.delete_material(material["doc_id"], course_id)
                    _record_admin_activity(
                        admin_service, actor_id, "material.deleted",
                        "course_material", material["doc_id"],
                        {"course_id": course_id, "filename": material["filename"]},
                    )
                    st.success("Material and stored file deleted.")
                    st.rerun()
                except Exception as error:
                    st.error(f"Could not delete material: {error}")


def render(pipeline=None) -> None:
    """Render administrator-only course operations."""
    if not require_role(["administrator"]):
        return

    inject_design_system()
    page_container()
    db_path = _get_db_path()
    actor_id = current_auth_user().get("id", "")
    admin_service = AdminService(db_path)
    course_service = CourseService(
        db_path=db_path,
        admin_service=admin_service,
    )

    st.markdown(
        "<div style='margin-bottom:1.5rem;'>"
        "<div style='font-size:0.875rem;color:var(--acp-text-secondary);'>COURSE MANAGEMENT</div>"
        "<h1 style='font-weight:700;font-size:1.75rem;color:var(--acp-text);margin:0.25rem 0;'>"
        "Courses & Enrollments</h1>"
        "<div style='font-size:0.875rem;color:var(--acp-text-secondary);'>"
        "Manage course details, teacher assignments, students, and published materials.</div>"
        "</div>",
        unsafe_allow_html=True,
    )
    if is_demo_mode():
        notice("Changes affect the isolated demo database only.", variant="info")

    teachers = list_users(db_path, include_inactive=False, role="teacher")
    teacher_options = [""] + [teacher["id"] for teacher in teachers]
    teacher_names = {
        teacher["id"]: (
            teacher.get("display_name") or teacher["username"]
        )
        for teacher in teachers
    }

    with st.expander("Create course", expanded=False):
        with st.form("admin_create_course_form", clear_on_submit=True):
            title = st.text_input("Course title")
            description = st.text_area("Description")
            owner_id = st.selectbox(
                "Responsible teacher",
                teacher_options,
                format_func=lambda value: (
                    "Unassigned" if not value else teacher_names[value]
                ),
            )
            create_submitted = st.form_submit_button("Create course", type="primary")
        if create_submitted:
            try:
                course_id = course_service.create_course(
                    actor_id, title, description, owner_id or None
                )
                st.session_state["admin_course_selected"] = course_id
                st.success(f"Course '{title.strip()}' created as a draft.")
                st.rerun()
            except Exception as error:
                st.error(f"Could not create course: {error}")

    courses = course_service.list_courses()
    search = st.text_input("Search courses", key="admin_course_search")
    status_filter = st.selectbox(
        "Course status", ["all", "draft", "published", "active", "archived"],
        key="admin_course_status_filter",
    )
    visible_courses = [
        course for course in courses
        if (not search or search.casefold() in (
            f"{course['title']} {course['course_id']} "
            f"{course.get('teacher_name') or ''}"
        ).casefold())
        and (status_filter == "all" or course["status"] == status_filter)
    ]
    if visible_courses:
        table(
            ["Course", "Teacher", "Status", "Students", "Created"],
            [
                [
                    course["title"],
                    course.get("teacher_name") or "Unassigned",
                    course["status"].title(),
                    str(course.get("enrollment_count", 0)),
                    (course.get("created_at") or "")[:10],
                ]
                for course in visible_courses
            ],
        )
    else:
        st.info("No courses match the current filters.")

    if not courses:
        page_close()
        return

    course_ids = [course["course_id"] for course in courses]
    selected_id = st.session_state.get("admin_course_selected")
    if selected_id not in course_ids:
        selected_id = course_ids[0]
    selected_id = st.selectbox(
        "Open course",
        course_ids,
        index=course_ids.index(selected_id),
        format_func=lambda course_id: next(
            course["title"] for course in courses if course["course_id"] == course_id
        ),
        key="admin_course_detail_selector",
    )
    st.session_state["admin_course_selected"] = selected_id
    selected_course = next(
        course for course in courses if course["course_id"] == selected_id
    )

    details_tab, students_tab, materials_tab = st.tabs(
        ["Course details", "Students", "Learning materials"]
    )
    with details_tab:
        subheading("Edit course")
        with st.form(f"admin_edit_course_{selected_id}"):
            edit_title = st.text_input(
                "Title", value=selected_course["title"], key=f"admin_title_{selected_id}"
            )
            edit_description = st.text_area(
                "Description",
                value=selected_course.get("description") or "",
                key=f"admin_description_{selected_id}",
            )
            current_owner = selected_course.get("owner_user_id") or ""
            if current_owner not in teacher_options:
                current_owner = ""
            edit_owner = st.selectbox(
                "Responsible teacher",
                teacher_options,
                index=teacher_options.index(current_owner),
                format_func=lambda value: (
                    "Unassigned" if not value else teacher_names[value]
                ),
                key=f"admin_owner_{selected_id}",
            )
            status_options = ["draft", "published", "active", "archived"]
            course_status = selected_course.get("status") or "active"
            if course_status not in status_options:
                status_options.append(course_status)
            edit_status = st.selectbox(
                "Status",
                status_options,
                index=status_options.index(course_status),
                key=f"admin_status_{selected_id}",
            )
            save_course = st.form_submit_button("Save course")
        if save_course:
            try:
                course_service.update_course(
                    actor_id, selected_id, edit_title, edit_description,
                    edit_owner or None, edit_status,
                )
                st.success("Course changes saved.")
                st.rerun()
            except Exception as error:
                st.error(f"Could not update course: {error}")

    with students_tab:
        active_students = list_users(
            db_path, include_inactive=False, role="student"
        )
        student_names = {
            student["id"]: (
                f"{student.get('display_name') or student['username']} "
                f"({student['username']})"
            )
            for student in active_students
        }
        enrolled = course_service.get_course_students(selected_id)
        enrolled_ids = {student["id"] for student in enrolled}
        candidates = [
            student["id"] for student in active_students
            if student["id"] not in enrolled_ids
        ]
        if candidates:
            with st.form(f"admin_enroll_students_{selected_id}"):
                selected_students = st.multiselect(
                    "Add active students",
                    candidates,
                    format_func=lambda user_id: student_names[user_id],
                )
                add_students = st.form_submit_button("Add selected students")
            if add_students:
                try:
                    added_count = sum(
                        course_service.enroll_student(actor_id, student_id, selected_id)
                        for student_id in selected_students
                    )
                    st.success(
                        f"Added {added_count} student(s); existing enrollments were not duplicated."
                    )
                    st.rerun()
                except Exception as error:
                    st.error(f"Could not add students: {error}")
        else:
            st.info("There are no active student accounts available to add.")

        if enrolled:
            table(
                ["Student", "Username", "Status", "Enrolled"],
                [
                    [
                        student.get("display_name") or student["username"],
                        student["username"],
                        student["status"].title(),
                        (student.get("enrolled_at") or "")[:16],
                    ]
                    for student in enrolled
                ],
            )
            remove_options = [student["id"] for student in enrolled]
            with st.form(f"admin_remove_student_{selected_id}"):
                remove_id = st.selectbox(
                    "Remove student from this course",
                    remove_options,
                    format_func=lambda user_id: student_names.get(
                        user_id, user_id
                    ),
                )
                remove_student = st.form_submit_button("Remove enrollment")
            if remove_student:
                try:
                    if course_service.remove_student(actor_id, remove_id, selected_id):
                        st.success("Student removed from the course.")
                    else:
                        st.info("That student was not enrolled in this course.")
                    st.rerun()
                except Exception as error:
                    st.error(f"Could not remove enrollment: {error}")
        else:
            st.info("No students are enrolled in this course.")

    with materials_tab:
        _render_course_materials(
            actor_id, selected_id, pipeline, admin_service
        )

    page_close()
