"""Shared responsive dashboard shell for the AI Cognitive Partner."""

import html
from typing import Callable, Optional

import streamlit as st

from ui.components import inject_design_system, page_close, render_toasts
from ui.navigation import (
    ROLE_LABELS,
    clear_user,
    current_auth_user,
    current_page,
    current_role,
    current_user,
    nav_for_role,
    navigate,
)

# Sidebar nav icons as Material Symbols names (rendered via st.button's
# ``icon=`` argument). Material glyphs are monochrome and inherit/take the
# design-system color, unlike Unicode box-drawing glyphs which some browsers
# draw as colored emoji.
_NAV_ICONS = {
    "teacher_dashboard": "dashboard",
    "course_management": "menu_book",
    "assignments_evaluations": "assignment",
    "students_analytics": "groups",
    "student_diagnostic_report": "insights",
    "my_learning": "home",
    "student_learning_dashboard": "dashboard",
    "student_dashboard": "school",
    "student_submissions": "upload_file",
    "ai_workspace": "auto_awesome",
    "admin_dashboard": "dashboard",
    "admin_users": "people",
    "admin_courses": "folder",
    "admin_system": "settings",
    "profile_settings": "account_circle",
}


def _name() -> str:
    user, auth = current_user(), current_auth_user()
    return str(
        user.get("display_name") or user.get("name") or
        auth.get("display_name") or auth.get("username") or "User"
    )


def _role_label(role: Optional[str]) -> str:
    return ROLE_LABELS.get(role or "", (role or "").replace("_", " ").title())


def _sidebar(role: str) -> None:
    items = nav_for_role(role)
    active = current_page()
    with st.sidebar:
        st.markdown(
            '<div class="acp-sidebar-brand"><span class="acp-brand-mark">✦</span>'
            '<span><strong>AI Cognitive Partner</strong>'
            '<small>Learning workspace</small></span></div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="acp-sidebar-caption">WORKSPACE</div>', unsafe_allow_html=True)
        for item in items:
            icon_name = _NAV_ICONS.get(item["page"])
            icon_arg = f":material/{icon_name}:" if icon_name else None
            if st.button(
                item["label"],
                key=f"nav_{item['page']}",
                type="primary" if active == item["page"] else "secondary",
                icon=icon_arg,
                width="stretch",
            ):
                navigate(item["page"])
                st.rerun()
        st.markdown('<div class="acp-sidebar-spacer"></div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="acp-sidebar-user"><span class="acp-user-avatar">'
            f'{html.escape(_name()[:1].upper())}</span><span><strong>'
            f'{html.escape(_name())}</strong><small>{html.escape(_role_label(role))}'
            '</small></span></div>',
            unsafe_allow_html=True,
        )
        if st.button("Sign out", key="acp_signout_sidebar", width="stretch"):
            clear_user()
            st.rerun()


def _workspace_results(
    term: str, role: str, items: list
) -> list:
    """Search pages, courses, materials and people from one query."""
    import sqlite3

    from src.core.config import vector_metadata_db
    from src.security.user_manager import list_users

    results = []
    lowered = term.casefold()
    for item in items:
        if lowered in item["label"].casefold():
            results.append({
                "kind": "Page",
                "label": item["label"],
                "detail": "Workspace page",
                "page": item["page"],
            })

    conn = sqlite3.connect(str(vector_metadata_db()), timeout=30)
    try:
        conn.row_factory = sqlite3.Row
        courses = conn.execute(
            "SELECT course_id, title FROM courses ORDER BY title"
        ).fetchall()
        materials = conn.execute(
            """SELECT doc_id, filename, course_id, status, metadata
               FROM documents ORDER BY filename"""
        ).fetchall()
    finally:
        conn.close()

    course_titles = {row["course_id"]: row["title"] or row["course_id"] for row in courses}
    for row in courses:
        if lowered in (row["title"] or "").casefold() or lowered in row["course_id"].casefold():
            results.append({
                "kind": "Course",
                "label": row["title"] or row["course_id"],
                "detail": row["course_id"],
                "page": "course_management",
                "course_id": row["course_id"],
            })
    for row in materials:
        if lowered in (row["filename"] or "").casefold():
            import json
            try:
                meta = json.loads(row["metadata"] or "{}")
            except (TypeError, ValueError):
                meta = {}
            results.append({
                "kind": "Material",
                "label": row["filename"],
                "detail": (
                    f"{course_titles.get(row['course_id'], row['course_id'])} "
                    f"• {row['status']} • {meta.get('chunk_count', 0)} chunks"
                ),
                "page": "course_management",
                "course_id": row["course_id"],
            })

    if role in {"teacher", "administrator"}:
        for user in list_users(str(vector_metadata_db()), include_inactive=True):
            name = str(user.get("display_name") or "")
            username = str(user.get("username") or "")
            if lowered in name.casefold() or lowered in username.casefold():
                results.append({
                    "kind": "Person",
                    "label": name or username,
                    "detail": f"{username} • {user.get('role', '')}",
                    "page": "admin_users" if role == "administrator" else "students_analytics",
                    "user_id": user.get("id", ""),
                })
    return results[:20]


def _topbar(role: str) -> None:
    """Compact header with a functional page finder and profile shortcut."""
    from ui.navigation import page_title_for

    items = nav_for_role(role)
    current = current_page()
    title = page_title_for(current)
    left, finder, profile = st.columns([1.5, 2.4, 1.1], vertical_alignment="center")
    with left:
        st.markdown('<span class="acp-topbar-marker"></span>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="acp-topbar-title"><span>WORKSPACE</span><strong>'
            f'{html.escape(title)}</strong></div>',
            unsafe_allow_html=True,
        )
    with finder:
        with st.form("acp_page_finder", border=False):
            query = st.text_input(
                "Search workspace",
                placeholder="Search pages, materials, courses, people",
                key="acp_page_finder_query",
                label_visibility="collapsed",
            )
            submitted = st.form_submit_button("Search", use_container_width=False)
        if submitted:
            term = (query or "").strip()
            if not term:
                st.session_state["acp_page_finder_message"] = "Enter a name or keyword to search."
                st.session_state.pop("acp_page_finder_results", None)
            else:
                found = _workspace_results(term, role or "", items)
                st.session_state["acp_page_finder_results"] = found
                st.session_state["acp_page_finder_message"] = (
                    f"{len(found)} result(s) for “{term}”."
                    if found else f"No match for “{term}”."
                )
        finder_message = st.session_state.get("acp_page_finder_message")
        if finder_message:
            st.caption(finder_message)
        for index, result in enumerate(st.session_state.get("acp_page_finder_results") or []):
            if st.button(
                f"{result['kind']}: {result['label']} — {result['detail']}",
                key=f"acp_search_result_{index}",
                use_container_width=True,
            ):
                if result.get("course_id"):
                    st.session_state["course_management_selected_course"] = result["course_id"]
                if result.get("user_id"):
                    st.session_state["admin_user_search"] = result["label"]
                navigate(result["page"])
                st.rerun()
    with profile:
        name = _name()
        st.markdown(
            f'<div class="acp-topbar-profile"><span class="acp-user-avatar">'
            f'{html.escape(name[:1].upper())}</span><span><strong>'
            f'{html.escape(name)}</strong><small>{html.escape(_role_label(role))}'
            '</small></span></div>',
            unsafe_allow_html=True,
        )
        if st.button("Profile", key="acp_profile_shortcut", use_container_width=True):
            navigate("profile_settings")
            st.rerun()


def navbar(user_name: str, role_label: str, role: Optional[str] = None,
           demo: bool = False) -> None:
    """Compatibility wrapper retained for callers using the shared shell."""
    if role:
        _sidebar(role)
        _topbar(role)


def content_padding() -> None:
    """Retained for compatibility; the dashboard shell uses normal flow."""


def layout_shell(role: Optional[str], renderer: Callable[[], None],
                 title: str = "AI Cognitive Partner") -> None:
    inject_design_system()
    if role is not None:
        _sidebar(role)
        _topbar(role)
    renderer()
    render_toasts()
    page_close()


def toast_container() -> None:
    from ui.components import toast
    toast()
