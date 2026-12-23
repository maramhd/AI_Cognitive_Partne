"""Navigation and routing for the AI Cognitive Partner Platform.

Defines the role-based navigation structure and the UI state keys used to
track the signed-in user, selected role, and current page.

Supports three roles: administrator, teacher, student.
"""

from typing import Dict, List, Optional

import streamlit as st

# ---------------------------------------------------------------------------
# Role-based navigation structure
# ---------------------------------------------------------------------------

ADMIN_NAV: List[Dict[str, str]] = [
    {"label": "Dashboard", "page": "admin_dashboard"},
    {"label": "User Management", "page": "admin_users"},
    {"label": "Courses & Enrollments", "page": "admin_courses"},
    {"label": "Manage Assignments", "page": "assignments_evaluations"},
    {"label": "System Status", "page": "admin_system"},
]

TEACHER_NAV: List[Dict[str, str]] = [
    {"label": "Dashboard", "page": "teacher_dashboard"},
    {"label": "Course Management", "page": "course_management"},
    {"label": "AI Lesson Generator", "page": "lesson_generator"},
    {"label": "Manage Assignments", "page": "assignments_evaluations"},
    {"label": "Manage Students", "page": "students_analytics"},
    {"label": "Diagnostic Report", "page": "student_diagnostic_report"},
]

STUDENT_NAV: List[Dict[str, str]] = [
    {"label": "My Learning", "page": "my_learning"},
    {"label": "Learning Dashboard", "page": "student_learning_dashboard"},
    {"label": "My Courses", "page": "student_dashboard"},
    {"label": "My Assignments", "page": "student_submissions"},
    {"label": "AI Cognitive Partner", "page": "ai_workspace"},
    {"label": "Profile Settings", "page": "profile_settings"},
]
for _nav in (ADMIN_NAV, TEACHER_NAV):
    _nav.append({"label": "Profile Settings", "page": "profile_settings"})

ROLE_LABELS: Dict[str, str] = {
    "administrator": "System Administrator",
    "teacher": "Faculty & Educator",
    "student": "Student Scholar",
}

ROLE_SUBTITLES: Dict[str, str] = {
    "administrator": "Platform Oversight & User Management",
    "teacher": "Curriculum & Review",
    "student": "Sources & Inquiry",
}

# Default landing page after login for each role
ROLE_LANDING_PAGE: Dict[str, str] = {
    "administrator": "admin_dashboard",
    "teacher": "teacher_dashboard",
    "student": "my_learning",
}

WELCOME_PAGE = "welcome"

VALID_ROLES = {"administrator", "teacher", "student"}


def nav_for_role(role: str) -> List[Dict[str, str]]:
    """Return the navigation items for a given role."""
    if role == "administrator":
        return ADMIN_NAV
    if role == "teacher":
        return TEACHER_NAV
    if role == "student":
        return STUDENT_NAV
    return []


def page_allowed(role: str, page: str) -> bool:
    """Return whether a registered role navigation exposes this page."""
    return any(item["page"] == page for item in nav_for_role(role))


def page_title_for(page: str) -> str:
    titles = {
        "welcome": "Welcome",
        "admin_dashboard": "Admin Dashboard",
        "admin_users": "User Management",
        "admin_courses": "Course Oversight",
        "admin_system": "System Status",
        "teacher_dashboard": "Teacher Dashboard",
        "course_management": "Course Management",
        "lesson_generator": "AI Lesson Generator",
        "assignments_evaluations": "Assignments & Evaluations",
        "students_analytics": "Students & Analytics",
        "student_diagnostic_report": "Student Diagnostic Report",
        "my_learning": "My Learning",
        "student_learning_dashboard": "Learning Dashboard",
        "student_submissions": "My Assignments",
        "student_dashboard": "My Courses",
        "ai_workspace": "AI Cognitive Partner Workspace",
        "profile_settings": "Profile Settings",
    }
    return titles.get(page, page.replace("_", " ").title())


# ---------------------------------------------------------------------------
# Session-state keys
# ---------------------------------------------------------------------------

KEY_USER = "acp_user"            # dict: {id, username, role, display_name}
KEY_ROLE = "acp_role"            # "administrator" | "teacher" | "student" | None
KEY_PAGE = "acp_page"            # current page id
KEY_AUTH_USER = "auth_user"      # full user record from database
KEY_DEMO_MODE = "acp_demo_mode"  # whether demo database is active


def init_ui_state() -> None:
    """Initialize UI-only session state. Does not touch backend state."""
    if KEY_USER not in st.session_state:
        st.session_state[KEY_USER] = None
    if KEY_ROLE not in st.session_state:
        st.session_state[KEY_ROLE] = None
    if KEY_PAGE not in st.session_state:
        st.session_state[KEY_PAGE] = WELCOME_PAGE
    if KEY_AUTH_USER not in st.session_state:
        st.session_state[KEY_AUTH_USER] = None
    if KEY_DEMO_MODE not in st.session_state:
        st.session_state[KEY_DEMO_MODE] = False


def is_authenticated() -> bool:
    """Return True if a user has successfully logged in."""
    ss = st.session_state
    role = ss.get(KEY_ROLE)
    if not role:
        return False
    # Both KEY_USER and KEY_AUTH_USER must be set for a valid session
    return bool(ss.get(KEY_USER)) and bool(ss.get(KEY_AUTH_USER))


def current_role() -> str:
    """Return the current user's role, or empty string if not authenticated."""
    return st.session_state.get(KEY_ROLE) or ""


def current_page() -> str:
    """Return the current page id."""
    return st.session_state.get(KEY_PAGE) or WELCOME_PAGE


def current_user() -> dict:
    """Return the current user dict, or empty dict if not authenticated."""
    return st.session_state.get(KEY_USER) or {}


def current_auth_user() -> dict:
    """Return the full authenticated user record from the database."""
    return st.session_state.get(KEY_AUTH_USER) or {}


def is_demo_mode() -> bool:
    """Legacy compatibility: normal application sessions use one data store."""
    return False


def set_demo_mode(value: bool) -> None:
    """Legacy compatibility no-op; environment selection is retired."""
    st.session_state[KEY_DEMO_MODE] = False


def clear_user() -> None:
    """Clear all authentication session state and redirect to welcome."""
    ss = st.session_state
    for k in [
        KEY_USER, KEY_ROLE, KEY_PAGE, KEY_AUTH_USER,
        "auth_user", "selected_course", "selected_sources", "chat_history",
        "welcome_name", "welcome_role", "welcome_password", "welcome_register",
        "pipeline", "pipeline_initialized", "pipeline_error",
        KEY_DEMO_MODE,
    ]:
        ss.pop(k, None)
    ss[KEY_PAGE] = WELCOME_PAGE
    ss[KEY_USER] = None
    ss[KEY_ROLE] = None
    ss[KEY_AUTH_USER] = None


def set_user(user_id: str, username: str, role: str, display_name: str,
             demo_mode: bool = False) -> None:
    """Store authenticated user in session state and route to landing page."""
    ss = st.session_state
    ss[KEY_USER] = {
        "id": user_id,
        "username": username,
        "role": role,
        "display_name": display_name,
    }
    ss[KEY_ROLE] = role
    ss[KEY_AUTH_USER] = {
        "id": user_id,
        "username": username,
        "role": role,
        "display_name": display_name,
    }
    ss[KEY_DEMO_MODE] = demo_mode
    ss[KEY_PAGE] = ROLE_LANDING_PAGE.get(role, WELCOME_PAGE)


def navigate(page: str) -> None:
    """Set the current page in session state."""
    st.session_state[KEY_PAGE] = page


def require_role(allowed_roles: List[str]) -> bool:
    """Check if the current user has one of the allowed roles.

    Returns True if authorized, False otherwise. Shows an error message
    via Streamlit if not authorized.
    """
    role = current_role()
    if role not in allowed_roles:
        st.error(
            f"Access restricted to: {', '.join(allowed_roles)}. "
            f"Your role: {role or 'not authenticated'}."
        )
        return False
    return True
