"""Admin Dashboard screen.

System overview for the Administrator role. Shows platform-wide metrics
from the active database (demo or production). Read-only oversight.
"""

import streamlit as st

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
)
from ui.navigation import (
    is_demo_mode,
    navigate,
    require_role,
)
from src.security.admin_service import AdminService
from src.security.user_manager import get_user_by_username, authenticate_user


def _get_db_path() -> str:
    if is_demo_mode():
        from demo_db_manager import DEMO_DB_PATH
        return str(DEMO_DB_PATH)
    from pathlib import Path
    from src.core.config import production_db_path
    return production_db_path()


def _count_users(db_path: str) -> int:
    import sqlite3
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute("SELECT COUNT(*) as c FROM users").fetchone()
        return row[0] if row else 0
    finally:
        conn.close()


def _count_courses(db_path: str) -> int:
    import sqlite3
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute("SELECT COUNT(*) as c FROM courses").fetchone()
        return row[0] if row else 0
    finally:
        conn.close()


def _count_enrollments(db_path: str) -> int:
    import sqlite3
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute("SELECT COUNT(*) as c FROM course_enrollments").fetchone()
        return row[0] if row else 0
    finally:
        conn.close()


def _count_materials(db_path: str) -> int:
    import sqlite3
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute("SELECT COUNT(*) as c FROM course_materials").fetchone()
        return row[0] if row else 0
    finally:
        conn.close()


def _count_assignments(db_path: str) -> int:
    import sqlite3
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute("SELECT COUNT(*) as c FROM assignments").fetchone()
        return row[0] if row else 0
    finally:
        conn.close()


def _count_submissions(db_path: str) -> int:
    import sqlite3
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute("SELECT COUNT(*) as c FROM student_submissions").fetchone()
        return row[0] if row else 0
    finally:
        conn.close()


def _count_conversations(db_path: str) -> int:
    import sqlite3
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute("SELECT COUNT(*) as c FROM conversations").fetchone()
        return row[0] if row else 0
    finally:
        conn.close()


def _count_role(db_path: str, role: str) -> int:
    import sqlite3
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute(
            "SELECT COUNT(*) FROM users WHERE role = ?", (role,)
        ).fetchone()
        return int(row[0]) if row else 0
    finally:
        conn.close()


def _table_exists(conn, name: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (name,),
    ).fetchone() is not None


def _count_published_materials(db_path: str) -> int:
    import sqlite3
    conn = sqlite3.connect(db_path)
    try:
        if _table_exists(conn, "source_status"):
            return int(conn.execute(
                """SELECT COUNT(*) FROM source_status
                   WHERE enabled = 1 AND governance_status = 'approved'"""
            ).fetchone()[0])
        if _table_exists(conn, "course_materials"):
            return int(conn.execute(
                """SELECT COUNT(*) FROM course_materials
                   WHERE publication_status = 'published' AND status = 'ready'"""
            ).fetchone()[0])
        return 0
    finally:
        conn.close()


def _count_published_assignments(db_path: str) -> int:
    import sqlite3
    conn = sqlite3.connect(db_path)
    try:
        if not _table_exists(conn, "assignments"):
            return 0
        columns = {row[1] for row in conn.execute("PRAGMA table_info(assignments)")}
        if "status" in columns:
            return int(conn.execute(
                "SELECT COUNT(*) FROM assignments WHERE status = 'published'"
            ).fetchone()[0])
        return int(conn.execute("SELECT COUNT(*) FROM assignments").fetchone()[0])
    finally:
        conn.close()


def _count_pending_enrollment_requests(db_path: str):
    import sqlite3
    conn = sqlite3.connect(db_path)
    try:
        for table_name in ("course_enrollment_requests", "enrollment_requests"):
            if _table_exists(conn, table_name):
                columns = {
                    row[1] for row in conn.execute(
                        f"PRAGMA table_info({table_name})"
                    )
                }
                if "status" not in columns:
                    return None
                return int(conn.execute(
                    f"SELECT COUNT(*) FROM {table_name} WHERE status = 'pending'"
                ).fetchone()[0])
        return None
    finally:
        conn.close()


def _render_metric(column, label: str, value) -> None:
    with column:
        st.metric(label, "N/A" if value is None else value)


def _users_by_role(db_path: str) -> list:
    import sqlite3
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT role, COUNT(*) as c FROM users GROUP BY role"
        ).fetchall()
        return [{"role": r["role"], "count": r["c"]} for r in rows]
    finally:
        conn.close()


def render() -> None:
    """Render the admin dashboard."""
    if not require_role(["administrator"]):
        return

    inject_design_system()
    page_container()

    db_path = _get_db_path()
    demo = is_demo_mode()

    # Page header
    st.markdown(
        "<div style='display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:1.5rem;'>"
        "<div>"
        "<div style='font-size:0.875rem;color:var(--acp-text-secondary);'>SYSTEM OVERVIEW</div>"
        "<h1 style='font-weight:700;font-size:1.75rem;color:var(--acp-text);margin:0.25rem 0 0.125rem 0;'>Admin Dashboard</h1>"
        "<div style='font-size:0.875rem;color:var(--acp-text-secondary);'>Platform-wide metrics and user oversight.</div>"
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    # Demo mode banner
    if demo:
        notice(
            "Running in DEMO mode. Metrics shown are from the isolated demo database. "
            "Production data is not affected.",
            variant="info",
        )

    st.markdown('<div style="height:1rem;"></div>', unsafe_allow_html=True)
    metrics = st.columns(3)
    _render_metric(metrics[0], "Students", _count_role(db_path, "student"))
    _render_metric(metrics[1], "Teachers", _count_role(db_path, "teacher"))
    _render_metric(metrics[2], "Courses under oversight", _count_courses(db_path))
    metrics = st.columns(3)
    _render_metric(metrics[0], "Published lessons", _count_published_materials(db_path))
    _render_metric(metrics[1], "Published assignments", _count_published_assignments(db_path))
    _render_metric(
        metrics[2], "Pending join requests",
        _count_pending_enrollment_requests(db_path),
    )
    if _count_pending_enrollment_requests(db_path) is None:
        st.caption("This installation has no course-join request workflow.")

    st.markdown('<div style="height:2rem;"></div>', unsafe_allow_html=True)

    # Users by role
    section()
    st.markdown(
        "<div style='display:flex;align-items:center;gap:6px;margin-bottom:1rem;'>"
        "<span style='font-size:1rem;'>&bull;</span>"
        "<span style='font-weight:600;font-size:1.125rem;color:var(--acp-text);'>Users by Role</span>"
        "</div>",
        unsafe_allow_html=True,
    )

    role_rows = _users_by_role(db_path)
    if role_rows:
        headers = ["Role", "Count"]
        rows = [[r["role"].title(), str(r["count"])] for r in role_rows]
        table(headers, rows)
    else:
        st.info("No users found in the database.")
    section_close()

    st.markdown('<div style="height:2rem;"></div>', unsafe_allow_html=True)

    section()
    subheading("Recent administrator activity")
    activity = AdminService(db_path).list_recent_activity()
    if activity:
        table(
            ["Action", "Affected item", "Administrator", "Date"],
            [
                [
                    item["action"].replace(".", " ").replace("_", " ").title(),
                    f"{item['entity_type']}: {item['entity_id']}",
                    item.get("display_name") or item.get("username") or "Unknown",
                    (item.get("created_at") or "")[:16],
                ]
                for item in activity
            ],
        )
    else:
        st.info("No administrator operations have been recorded yet.")
    section_close()

    st.markdown('<div style="height:2rem;"></div>', unsafe_allow_html=True)

    # Quick actions
    section()
    st.markdown(
        "<div style='display:flex;align-items:center;gap:6px;margin-bottom:1rem;'>"
        "<span style='font-size:1rem;'>&bull;</span>"
        "<span style='font-weight:600;font-size:1.125rem;color:var(--acp-text);'>Quick Actions</span>"
        "</div>",
        unsafe_allow_html=True,
    )

    action_cols = st.columns(4)
    with action_cols[0]:
        if button("Manage Users", key="admin_manage_users", variant="primary", full_width=True):
            navigate("admin_users")
            st.rerun()
        st.caption("View, create, and deactivate user accounts.")
    with action_cols[1]:
        if button("Courses & Enrollments", key="admin_oversight_courses", variant="secondary", full_width=True):
            navigate("admin_courses")
            st.rerun()
        st.caption("Manage courses, teachers, students, and materials.")
    with action_cols[2]:
        if button("Assignments", key="admin_assignments", variant="secondary", full_width=True):
            navigate("assignments_evaluations")
            st.rerun()
        st.caption("Create, publish, and manage course assignments.")
    with action_cols[3]:
        if button("System Status", key="admin_system_status", variant="secondary", full_width=True):
            navigate("admin_system")
            st.rerun()
        st.caption("Check database and vector index health.")

    section_close()
    page_close()
