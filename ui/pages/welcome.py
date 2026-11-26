"""Welcome & Authentication screen.

Supports:
- Student registration
- Student login
- Teacher login
- Administrator login
- Logout
- Password validation and hashing
- Session management
- User profile information

Role selection on the welcome screen never grants authenticated access by itself.
After successful authentication, the user is redirected to the correct dashboard
based on their actual database role.

Passwords are never stored in plaintext. Uses pbkdf2_hmac sha256 hashing.
"""

import streamlit as st
from pathlib import Path

from ui.components import (
    inject_design_system,
    label,
    text_input,
    button,
    caption,
    notice,
)
from ui.navigation import (
    ROLE_LABELS,
    ROLE_SUBTITLES,
    set_user,
    clear_user,
    is_demo_mode,
    set_demo_mode,
    is_authenticated,
)
from src.security.user_manager import (
    authenticate_user,
    create_user,
    get_user_by_username,
)

# ---------------------------------------------------------------------------
# Database path resolver
# ---------------------------------------------------------------------------

def _resolve_db_path() -> str:
    """Resolve the active database path based on demo mode."""
    if is_demo_mode():
        from demo_db_manager import DEMO_DB_PATH
        return str(DEMO_DB_PATH)
    return str(Path(__file__).resolve().parents[2] / "data" / "local_memory.db")


def _validate_password(password: str) -> tuple[bool, str]:
    """Validate password strength. Returns (ok, message)."""
    if len(password) < 8:
        return False, "Password must be at least 8 characters long."
    if not any(c.isupper() for c in password):
        return False, "Password must contain at least one uppercase letter."
    if not any(c.islower() for c in password):
        return False, "Password must contain at least one lowercase letter."
    if not any(c.isdigit() for c in password):
        return False, "Password must contain at least one digit."
    return True, ""


def render() -> None:
    # The app router normally sends authenticated sessions directly to their
    # role dashboard. Keep this screen safe if a caller invokes it directly.
    if is_authenticated():
        return

    inject_design_system()
    st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)

    brand_col, form_col = st.columns([0.92, 1.08], gap="small")
    with brand_col:
        st.markdown('<span class="acp-auth-marker"></span>', unsafe_allow_html=True)
        st.markdown(_brand_panel_html(), unsafe_allow_html=True)
    with form_col:
        _render_auth_form()


def _brand_panel_html() -> str:
    """Static brand panel shown to the left of the sign-in form."""
    return """
    <div class="acp-auth-brand">
        <div class="acp-auth-brand__logo">
            <span class="acp-auth-brand__logo-mark">ACP</span>
            <span class="acp-auth-brand__logo-name">AI Cognitive Partner</span>
        </div>
        <div class="acp-auth-brand__eyebrow">Academic Learning Environment</div>
        <h1 class="acp-auth-brand__title">Better questions.<br />Deeper <span>understanding</span>.</h1>
        <p class="acp-auth-brand__lead">The teacher guides. AI supports. You discover what's possible.</p>
        <div class="acp-auth-brand__list">
            <div class="acp-auth-brand__item"><span class="acp-auth-brand__dot"></span>Role-based academic workspaces</div>
            <div class="acp-auth-brand__item"><span class="acp-auth-brand__dot"></span>Source-grounded AI answers</div>
            <div class="acp-auth-brand__item"><span class="acp-auth-brand__dot"></span>Your learning stays yours</div>
        </div>
        <div class="acp-auth-brand__foot">
            <span style="width:6px;height:6px;background:#93c5fd;display:inline-block;"></span>
            <span>Cognitive Systems &middot; Strict Source Verification</span>
        </div>
    </div>
    """


def _render_auth_form() -> None:
    st.markdown(
        '<div class="acp-auth-form__eyebrow">Sign in</div>'
        '<h1 class="acp-auth-form__title">Welcome back</h1>'
        '<p class="acp-auth-form__sub">Sign in to your academic workspace.</p>',
        unsafe_allow_html=True,
    )

    # Environment selector (Demo / Production)
    label("Environment")
    env_cols = st.columns(2, gap="small")
    with env_cols[0]:
        if st.button(
            "Demo",
            key="welcome_env_demo",
            type="primary" if is_demo_mode() else "secondary",
            use_container_width=True,
        ):
            set_demo_mode(True)
            st.rerun()
    with env_cols[1]:
        if st.button(
            "Production",
            key="welcome_env_prod",
            type="secondary" if is_demo_mode() else "primary",
            use_container_width=True,
        ):
            set_demo_mode(False)
            st.rerun()

    if not is_demo_mode():
        notice(
            "Production mode uses the platform database. Changes affect real platform data.",
            variant="warning",
        )
    if is_demo_mode():
        notice(
            "Running in DEMO mode. All data is isolated in the demo database. "
            "Use the demonstration credentials below.",
            variant="info",
        )

    username = text_input(
        label_text="Username",
        key="welcome_username",
        value=st.session_state.get("welcome_username", ""),
        placeholder="demo_teacher",
    )
    password = st.text_input(
        "Password",
        type="password",
        key="welcome_password",
        placeholder="Enter your password",
    )

    # Role selection
    label("Select Role")
    if "welcome_role" not in st.session_state:
        st.session_state["welcome_role"] = None

    role = st.session_state.get("welcome_role")
    role_cols = st.columns(3, gap="small")
    for col, role_key in zip(role_cols, ("administrator", "teacher", "student")):
        with col:
            if st.button(
                ROLE_LABELS[role_key],
                key=f"role_{role_key}",
                type="primary" if role == role_key else "secondary",
                use_container_width=True,
                help=ROLE_SUBTITLES[role_key],
            ):
                st.session_state["welcome_role"] = role_key
                st.rerun()
            st.markdown(
                f"<div class='acp-auth-form__role-sub'>{ROLE_SUBTITLES[role_key]}</div>",
                unsafe_allow_html=True,
            )

    # Register option (only for students)
    register = False
    if role == "student":
        register = st.checkbox(
            "Register new account",
            key="welcome_register",
            value=st.session_state.get("welcome_register", False),
        )

    # Validate inputs
    disabled = not (username and role and password)
    if role == "student" and register:
        ok, msg = _validate_password(password)
        if not ok:
            disabled = True
            caption(f"Password: {msg}")

    if disabled:
        if not username:
            caption("Please enter your username.")
        elif not role:
            caption("Please select a role.")
        elif not password:
            caption("Please enter your password.")

    # Login / Register button
    if button(
        "Sign In",
        key="welcome_signin",
        variant="primary",
        full_width=True,
        disabled=disabled,
    ):
        _handle_authentication(role, username, password, register)

    # Demo credentials hint
    if is_demo_mode():
        st.markdown(
            "<div class='acp-auth-creds'>"
            "<div class='acp-auth-creds__title'>Demo Credentials</div>"
            "<div class='acp-auth-creds__row'>"
            "&bull; Teacher: <b>demo_teacher</b> / <b>TeacherDemo2026!</b></div>"
            "<div class='acp-auth-creds__row'>"
            "&bull; Student A: <b>demo_student1</b> / <b>StudentDemo2026!</b></div>"
            "<div class='acp-auth-creds__row'>"
            "&bull; Student B: <b>demo_student2</b> / <b>StudentDemo2026!</b></div>"
            "<div class='acp-auth-creds__note'>"
            "DEMONSTRATION CREDENTIALS ONLY - NOT FOR PRODUCTION</div>"
            "</div>",
            unsafe_allow_html=True,
        )

    st.markdown(
        "<div class='acp-auth-form__foot'>"
        "<span class='acp-auth-form__foot-dot'></span>"
        "<span>Cognitive Systems</span>"
        "<span>&middot;</span>"
        "<span>Strict Source Verification</span>"
        "</div>",
        unsafe_allow_html=True,
    )


def _handle_authentication(role: str, username: str, password: str,
                           register: bool) -> None:
    """Handle sign-in / registration logic."""
    db_path = _resolve_db_path()

    try:
        if role == "student" and register:
            # Student registration
            if get_user_by_username(db_path, username):
                st.error("Username already exists. Please choose another.")
                return
            try:
                uid = create_user(db_path, username, password, "student", username)
            except Exception as e:
                st.error(f"Registration failed: {e}")
                return
            user = authenticate_user(db_path, username, password)
            if not user:
                st.error("Registration succeeded but login failed. Please try again.")
                return
            st.success(f"Account created for {username}.")
            _set_session(user, demo_mode=is_demo_mode())
            st.rerun()
        else:
            # Login (teacher, administrator, or student without registration)
            user = authenticate_user(db_path, username, password)
            if not user:
                st.error("Invalid username or password.")
                return
            # Verify the user's role matches the selected role
            db_role = user.get("role", "")
            if db_role != role:
                st.error(
                    f"The selected role is '{role}', but this account is a "
                    f"'{db_role}'. Please select the correct role."
                )
                return
            _set_session(user, demo_mode=is_demo_mode())
            st.rerun()
    except Exception as e:
        st.error(f"Authentication error: {e}")


def _set_session(user: dict, demo_mode: bool = False) -> None:
    """Set session state from an authenticated user record."""
    set_user(
        user_id=user["id"],
        username=user["username"],
        role=user["role"],
        display_name=user.get("display_name") or user["username"],
        demo_mode=demo_mode,
    )
