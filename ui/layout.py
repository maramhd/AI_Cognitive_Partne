"""Shared layout shell for the AI Cognitive Partner Platform.

Provides a fixed, glassmorphism top navigation bar used by every
role-based screen. Presentation only; page content is rendered by the
page modules.

Design:
- Fixed top navbar with glassmorphism (backdrop blur, semi-transparent)
- No sidebar — navigation lives entirely in the top bar
- Page content receives padding-top so the fixed navbar never covers it
- Responsive: collapses to a hamburger menu on narrow viewports
"""

import html
from typing import Callable, Optional

import streamlit as st

from ui.components import (
    inject_design_system,
    page_close,
    render_toasts,
)
from ui.navigation import (
    current_page,
    current_role,
    current_user,
    current_auth_user,
    is_authenticated,
    nav_for_role,
    navigate,
    is_demo_mode,
    clear_user,
    ROLE_LABELS,
)


def _display_name() -> str:
    """Resolve the display name for the current authenticated user."""
    user = current_user()
    auth_user = current_auth_user()
    return (
        user.get("display_name")
        or user.get("name")
        or auth_user.get("display_name")
        or auth_user.get("username")
        or "User"
    )


def _role_label() -> str:
    """Resolve the role label for the current authenticated user."""
    user = current_user()
    auth_user = current_auth_user()
    role = user.get("role") or auth_user.get("role") or ""
    return ROLE_LABELS.get(role, role.replace("_", " ").title())


def navbar(user_name: str, role_label: str, role: Optional[str] = None,
         demo: bool = False) -> None:
    """Render the fixed two-row enterprise navigation bar.

    Row 1 (utility strip): environment badge + role on the left, product
    tagline on the right. Row 2 (primary bar): brand, role navigation and
    the signed-in user / sign-out action.

    Both rows are fixed at the top of the viewport. The primary bar is a
    Streamlit ``columns`` block carrying a marker class; the design system
    CSS fixes it in place. Page content accounts for the header height via
    :func:`content_padding`.

    Dynamic values (user name, role) are HTML-escaped before insertion.
    """
    user_name_safe = html.escape(user_name or "User")
    role_label_safe = html.escape(role_label or "")
    initial = html.escape((user_name or "User")[0].upper())
    env_class = "acp-env--demo" if demo else "acp-env--prod"
    env_label = "Demo mode" if demo else "Production"

    # --- Utility strip (static HTML, fixed) ---
    st.markdown(
        f"""
        <div class="acp-hdr-util">
            <div class="acp-hdr-util__group">
                <span class="acp-env {env_class}">{env_label}</span>
                <span class="acp-hdr-util__role">{role_label_safe}</span>
            </div>
            <div class="acp-hdr-util__group">
                <span>Academic Learning Environment</span>
                <span class="acp-hdr-util__sep"></span>
                <span>v2.0</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- Primary bar (fixed Streamlit columns block) ---
    brand_col, nav_col, action_col = st.columns([2.4, 4.8, 1.8])

    with brand_col:
        # Marker used by the design-system CSS to fix this block in place.
        st.markdown('<span class="acp-hdr-marker"></span>', unsafe_allow_html=True)
        st.markdown(
            """
            <div class="acp-hdr-brand">
                <div class="acp-hdr-logo">ACP</div>
                <div class="acp-hdr-wordmark">
                    <span class="acp-hdr-name">AI Cognitive Partner</span>
                    <span class="acp-hdr-tag">Think &middot; Explore &middot; Understand</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with nav_col:
        st.markdown('<span class="acp-hdr-nav-marker"></span>', unsafe_allow_html=True)
        _nav_links(role)

    with action_col:
        st.markdown('<span class="acp-hdr-actions-marker"></span>', unsafe_allow_html=True)
        user_c, signout_c = st.columns([1.1, 1.0], gap="small")
        with user_c:
            st.markdown(
                f"""
                <div class="acp-hdr-user">
                    <div class="acp-hdr-user__text">
                        <span class="acp-hdr-user__name">{user_name_safe}</span>
                        <span class="acp-hdr-user__role">{role_label_safe}</span>
                    </div>
                    <div class="acp-hdr-avatar">{initial}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with signout_c:
            if st.button("Sign out", key="acp_signout_top", type="secondary", use_container_width=False):
                clear_user()
                st.rerun()


def _nav_links(role: Optional[str]) -> None:
    """Render navigation links for the given role in the primary bar.

    Equal-width columns keep long labels from crushing short ones into an
    unreadable sliver; the design system trims the button chrome so the row
    reads like inline text links.
    """
    items = nav_for_role(role) if role else []
    if not items:
        return
    current = current_page()
    cols = st.columns([1] * len(items), gap="small")
    for col, item in zip(cols, items):
        with col:
            is_active = current == item["page"]
            if st.button(
                item["label"],
                key=f"nav_{item['page']}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
                help=item["label"],
            ):
                navigate(item["page"])
                st.rerun()


def content_padding() -> None:
    """Render a spacer div equal to the navbar height so content isn't covered.

    Call this immediately after the navbar on every page so the fixed
    navbar doesn't overlap page content.
    """
    st.markdown(
        '<div class="acp-topbar-spacer"></div>',
        unsafe_allow_html=True,
    )


def layout_shell(role: Optional[str], renderer: Callable[[], None],
                 title: str = "AI Cognitive Partner") -> None:
    """Wrap a page renderer with the shared application layout.

    The layout consists of a fixed glassmorphism navbar followed by the
    page content. No sidebar is used.
    """
    inject_design_system()

    if role is not None:
        user_name = _display_name()
        role_label = _role_label()
        navbar(user_name, role_label, role, demo=is_demo_mode())
        content_padding()

    renderer()
    render_toasts()
    page_close()


def toast_container() -> None:
    """Render the toast notification container at the top-right of the page.

    Call this once per page so toasts injected via session state appear.
    """
    toast()