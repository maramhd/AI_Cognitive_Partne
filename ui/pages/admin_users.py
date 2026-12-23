"""Admin User Management screen.

Allows the administrator to view, create, and deactivate user accounts
in the active database (demo or production).
"""

import sqlite3
import streamlit as st
from pathlib import Path

from ui.components import (
    badge,
    button,
    caption,
    card,
    heading,
    inject_design_system,
    notice,
    page_container,
    page_close,
    section,
    section_close,
    subheading,
    table,
    text_input,
)
from ui.navigation import (
    current_auth_user,
    is_demo_mode,
    require_role,
)
from src.security.admin_service import AdminService
from src.security.user_manager import (
    create_user,
    get_user_by_username,
    deactivate_user,
    activate_user,
    reset_password,
    list_users,
    update_user,
)


def _get_db_path() -> str:
    if is_demo_mode():
        from demo_db_manager import DEMO_DB_PATH
        return str(DEMO_DB_PATH)
    from src.core.config import production_db_path
    return production_db_path()


def _list_all_users(db_path: str) -> list:
    return list_users(db_path, include_inactive=True)


def _record_admin_activity(
    service: AdminService,
    actor_id: str,
    action: str,
    entity_id: str,
    details: dict = None,
) -> None:
    try:
        service.record_activity(
            actor_id, action, "user", entity_id, details
        )
    except Exception as error:
        st.warning(f"User change was saved, but activity logging failed: {error}")


def render() -> None:
    """Render the admin user management page."""
    if not require_role(["administrator"]):
        return

    inject_design_system()
    page_container()

    db_path = _get_db_path()
    demo = is_demo_mode()
    actor_id = current_auth_user().get("id", "")
    admin_service = AdminService(db_path)

    # Page header
    st.markdown(
        "<div style='display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:1.5rem;'>"
        "<div>"
        "<div style='font-size:0.875rem;color:var(--acp-text-secondary);'>USER MANAGEMENT</div>"
        "<h1 style='font-weight:700;font-size:1.75rem;color:var(--acp-text);margin:0.25rem 0 0.125rem 0;'>User Accounts</h1>"
        "<div style='font-size:0.875rem;color:var(--acp-text-secondary);'>View, create, and manage platform user accounts.</div>"
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    if demo:
        notice(
            "Running in DEMO mode. Changes affect the isolated demo database only.",
            variant="info",
        )

    # Create user form
    subheading("Create New User")
    with st.form("admin_create_user_form", clear_on_submit=True):
        new_username = text_input(
            label_text="Username",
            key="admin_new_username",
            placeholder="demo_teacher",
        )
        new_password = st.text_input(
            "Password",
            type="password",
            key="admin_new_password",
            placeholder="Minimum 8 characters",
        )
        new_display = text_input(
            label_text="Display Name",
            key="admin_new_display",
            placeholder="Dr. Elena Vance",
        )
        new_role = st.selectbox(
            "Role",
            options=["student", "teacher"],
            key="admin_new_role",
        )
        create_submitted = st.form_submit_button("Create User", type="primary")

    if create_submitted:
        if not new_username or not new_password or not new_display:
            st.error("Please fill in all fields.")
        else:
            # Validate password
            if len(new_password) < 8:
                st.error("Password must be at least 8 characters long.")
            elif get_user_by_username(db_path, new_username):
                st.error(f"Username '{new_username}' already exists.")
            else:
                try:
                    uid = create_user(
                        db_path, new_username, new_password, new_role, new_display
                    )
                    _record_admin_activity(
                        admin_service, actor_id, "user.created", uid,
                        {"username": new_username, "role": new_role},
                    )
                    st.success(f"User '{new_username}' created successfully.")
                    st.rerun()
                except Exception as e:
                    st.error(f"Failed to create user: {e}")

    st.markdown('<div style="height:2rem;"></div>', unsafe_allow_html=True)

    # User list
    subheading("All Users")
    search_query = st.text_input("Search by name, username, or ID", key="admin_user_search", placeholder="Type name, username, or ID")
    status_filter = st.selectbox("Filter by status", ["all", "active", "inactive"], index=0, key="admin_user_status_filter")
    role_filter = st.selectbox("Filter by role", ["all", "student", "teacher", "administrator"], index=0, key="admin_user_role_filter")
    course_options = ["all"]
    conn = sqlite3.connect(db_path, timeout=30)
    try:
        table_exists = conn.execute(
            """SELECT 1 FROM sqlite_master
               WHERE type = 'table' AND name = 'courses'"""
        ).fetchone()
        if table_exists:
            course_options.extend(
                row[0] for row in conn.execute(
                    "SELECT course_id FROM courses ORDER BY title"
                ).fetchall()
            )
    finally:
        conn.close()
    course_filter = st.selectbox(
        "Filter students by course",
        course_options,
        format_func=lambda value: (
            "All courses" if value == "all" else value
        ),
        key="admin_user_course_filter",
    )

    users = _list_all_users(db_path)
    filtered_users = []
    for u in users:
        if search_query and not (
            search_query.lower() in (u.get("username") or "").lower()
            or search_query.lower() in (u.get("display_name") or "").lower()
            or search_query.lower() in (u.get("id") or "").lower()
        ):
            continue
        if status_filter != "all" and u.get("status") != status_filter:
            continue
        if role_filter != "all" and u.get("role") != role_filter:
            continue
        if course_filter != "all" and u.get("role") == "student":
            conn = sqlite3.connect(db_path, timeout=30)
            try:
                enrolled = conn.execute(
                    """SELECT 1 FROM course_enrollments
                       WHERE user_id = ? AND course_id = ?""",
                    (u["id"], course_filter),
                ).fetchone()
            finally:
                conn.close()
            if not enrolled:
                continue
        elif course_filter != "all":
            continue
        filtered_users.append(u)

    if filtered_users:
        headers = ["Username", "Display Name", "Role", "Status", "Created"]
        rows = []
        for u in filtered_users:
            rows.append([
                u["username"],
                u["display_name"] or u["username"],
                u["role"].title(),
                u["status"].title(),
                u["created_at"][:10] if u["created_at"] else "",
            ])
        table(headers, rows)
    else:
        st.info("No users match the current filters.")

    if filtered_users:
        profile_ids = [u["id"] for u in filtered_users]
        profile_names = {
            u["id"]: f"{u.get('display_name') or u['username']} ({u['username']})"
            for u in filtered_users
        }
        selected_profile_id = st.selectbox(
            "Open user profile",
            profile_ids,
            format_func=lambda uid: profile_names[uid],
            key="admin_profile_selector",
        )
        profile = next(u for u in filtered_users if u["id"] == selected_profile_id)
        with st.expander("User profile and course memberships"):
            st.write(
                {
                    "ID": profile["id"],
                    "Username": profile["username"],
                    "Role": profile["role"],
                    "Status": profile["status"],
                    "Created": profile["created_at"],
                }
            )
            if profile["role"] == "student":
                conn = sqlite3.connect(db_path, timeout=30)
                try:
                    memberships = conn.execute(
                        """SELECT c.course_id, c.title, ce.enrolled_at
                           FROM course_enrollments ce
                           JOIN courses c ON c.course_id = ce.course_id
                           WHERE ce.user_id = ? ORDER BY c.title""",
                        (profile["id"],),
                    ).fetchall()
                finally:
                    conn.close()
                st.markdown("**Enrolled courses**")
                if memberships:
                    st.table(
                        [
                            {
                                "Course": membership[1],
                                "Course ID": membership[0],
                                "Enrolled": membership[2],
                            }
                            for membership in memberships
                        ]
                    )
                else:
                    st.info("This student is not enrolled in a course.")

            if profile["role"] != "administrator":
                with st.form(f"admin_edit_user_{selected_profile_id}"):
                    display_name = st.text_input(
                        "Display name",
                        value=profile.get("display_name") or "",
                        key=f"admin_display_name_{selected_profile_id}",
                    )
                    role_options = ["student", "teacher"]
                    edit_role = st.selectbox(
                        "Role",
                        role_options,
                        index=role_options.index(profile["role"]),
                        key=f"admin_role_{selected_profile_id}",
                    )
                    save_profile = st.form_submit_button("Save profile")
                if save_profile:
                    try:
                        update_user(
                            db_path, selected_profile_id,
                            display_name=display_name,
                            role=edit_role,
                        )
                        _record_admin_activity(
                            admin_service, actor_id, "user.updated",
                            selected_profile_id,
                            {"display_name": display_name, "role": edit_role},
                        )
                        st.success("User profile updated.")
                        st.rerun()
                    except Exception as error:
                        st.error(f"Could not update profile: {error}")

    st.markdown('<div style="height:1rem;"></div>', unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Activate / Deactivate User**")
        manage_username = text_input(
            label_text="Username",
            key="admin_manage_username",
            placeholder="Enter username",
        )
        if st.button("Activate User", key="admin_activate_btn", type="secondary"):
            if not manage_username:
                st.error("Please enter a username.")
            else:
                user = get_user_by_username(db_path, manage_username)
                if not user:
                    st.error(f"User '{manage_username}' not found.")
                else:
                    try:
                        activate_user(db_path, user["id"])
                        _record_admin_activity(
                            admin_service, actor_id, "user.activated",
                            user["id"], {"username": manage_username},
                        )
                        st.success(f"User '{manage_username}' activated.")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Failed to activate user: {e}")
        if st.button("Deactivate User", key="admin_deactivate_btn", type="secondary"):
            if not manage_username:
                st.error("Please enter a username.")
            else:
                user = get_user_by_username(db_path, manage_username)
                if not user:
                    st.error(f"User '{manage_username}' not found.")
                else:
                    try:
                        deactivate_user(db_path, user["id"])
                        _record_admin_activity(
                            admin_service, actor_id, "user.deactivated",
                            user["id"], {"username": manage_username},
                        )
                        st.success(f"User '{manage_username}' deactivated.")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Failed to deactivate user: {e}")

    with col_b:
        st.markdown("**Reset Password**")
        reset_username = text_input(
            label_text="Username",
            key="admin_reset_username",
            placeholder="Enter username",
        )
        reset_password_value = st.text_input(
            "New password",
            type="password",
            key="admin_reset_password",
            placeholder="Minimum 8 characters",
        )
        if st.button("Reset Password", key="admin_reset_password_btn", type="primary"):
            if not reset_username:
                st.error("Please enter a username.")
            elif not reset_password_value:
                st.error("Please enter a new password.")
            elif len(reset_password_value) < 8:
                st.error("Password must be at least 8 characters long.")
            else:
                user = get_user_by_username(db_path, reset_username)
                if not user:
                    st.error(f"User '{reset_username}' not found.")
                else:
                    try:
                        reset_password(db_path, user["id"], reset_password_value)
                        _record_admin_activity(
                            admin_service, actor_id, "user.password_reset",
                            user["id"], {"username": reset_username},
                        )
                        st.success(f"Password for '{reset_username}' was reset successfully.")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Failed to reset password: {e}")

    page_close()
