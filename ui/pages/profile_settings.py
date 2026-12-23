"""Self-service profile and password settings for the signed-in user."""

import streamlit as st

from src.core.config import production_db_path
from src.security.user_manager import (
    change_own_password,
    get_user_by_id,
    update_own_profile,
)
from ui.components import inject_design_system, page_close, page_container, heading
from ui.navigation import current_auth_user, require_role


def render() -> None:
    if not require_role(["administrator", "teacher", "student"]):
        return
    inject_design_system()
    user = current_auth_user()
    user_id = str(user.get("id", ""))
    if not user_id:
        st.error("Your session could not be verified. Sign in again.")
        return
    saved = get_user_by_id(production_db_path(), user_id)
    if not saved:
        st.error("Your account was not found. Sign in again.")
        return

    page_container()
    heading("Profile settings")
    st.caption("Manage your account details and password.")
    with st.form("profile_name_form"):
        name = st.text_input(
            "Display name", value=saved.get("display_name") or saved["username"],
            max_chars=120,
        )
        save_name = st.form_submit_button("Save name", type="primary")
    if save_name:
        try:
            update_own_profile(production_db_path(), user_id, name)
            refreshed = get_user_by_id(production_db_path(), user_id)
            st.session_state["acp_user"]["display_name"] = refreshed["display_name"]
            st.session_state["auth_user"]["display_name"] = refreshed["display_name"]
            st.success("Display name saved.")
        except Exception as exc:
            st.error(f"Could not save your name: {exc}")

    st.subheader("Change password")
    with st.form("profile_password_form"):
        current = st.text_input("Current password", type="password")
        new = st.text_input("New password", type="password")
        confirm = st.text_input("Confirm new password", type="password")
        save_password = st.form_submit_button("Change password")
    if save_password:
        if new != confirm:
            st.error("The new passwords do not match.")
        else:
            try:
                change_own_password(production_db_path(), user_id, current, new)
                st.success("Password changed. Your new password is stored as a salted hash.")
            except Exception as exc:
                st.error(f"Could not change password: {exc}")
    page_close()
