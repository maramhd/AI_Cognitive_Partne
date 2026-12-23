"""Streamlit UI coverage for an unavailable AI pipeline."""

from streamlit.testing.v1 import AppTest

def _render_workspace_without_pipeline():
    from ui.pages.ai_workspace import render

    render(pipeline=None)


def test_unavailable_ai_workspace_explains_failure_and_allows_retry():
    app = AppTest.from_function(_render_workspace_without_pipeline)
    app.session_state["acp_role"] = "student"
    app.session_state["pipeline_error"] = "test initialization failure"
    app.session_state["pipeline_initialized"] = True

    app.run()

    visible_text = " ".join(str(element.value) for element in app.markdown)
    assert "Your question was not sent" in visible_text
    assert "demo mode" not in visible_text.lower()
    assert [button.label for button in app.button] == ["Retry AI setup"]

    app.button[0].click().run()

    assert app.session_state["pipeline"] is None
    assert app.session_state["pipeline_initialized"] is False
    assert app.session_state["pipeline_error"] is None
