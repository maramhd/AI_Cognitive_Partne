from ui import navigation


def test_new_session_uses_production_by_default(monkeypatch):
    session_state = {}
    monkeypatch.setattr(navigation.st, "session_state", session_state)

    navigation.init_ui_state()

    assert navigation.is_demo_mode() is False


def test_legacy_demo_flag_cannot_switch_the_active_environment(monkeypatch):
    session_state = {navigation.KEY_DEMO_MODE: True}
    monkeypatch.setattr(navigation.st, "session_state", session_state)

    assert navigation.is_demo_mode() is False
    navigation.set_demo_mode(True)
    assert session_state[navigation.KEY_DEMO_MODE] is False


def test_profile_settings_is_available_for_every_authenticated_role():
    for role in ("administrator", "teacher", "student"):
        assert navigation.page_allowed(role, "profile_settings")


def test_student_sidebar_opens_ai_cognitive_partner():
    ai_item = next(
        item for item in navigation.nav_for_role("student")
        if item["label"] == "AI Cognitive Partner"
    )

    assert ai_item["page"] == "ai_workspace"
    assert navigation.page_allowed("student", ai_item["page"])
    assert navigation.page_title_for(ai_item["page"]) == "AI Cognitive Partner Workspace"


def test_logout_returns_environment_to_production(monkeypatch):
    session_state = {}
    monkeypatch.setattr(navigation.st, "session_state", session_state)
    navigation.init_ui_state()
    navigation.set_demo_mode(True)

    navigation.clear_user()

    assert navigation.is_demo_mode() is False
