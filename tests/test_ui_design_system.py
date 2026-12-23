from ui.design_tokens import design_system_css
from ui.components import badge_markup


def test_dashboard_design_system_keeps_light_surfaces_and_black_ink():
    css = design_system_css()

    assert "--acp-bg: #F3F5F7" in css
    assert "--acp-surface: #FFFFFF" in css
    assert "--acp-primary: #7650D8" in css
    assert "--acp-secondary: #3478E5" in css
    assert '[data-testid="stApp"] * { color:#111111 !important; }' in css
    assert "linear-gradient(145deg, #F5F0FF" in css
    assert "visibility: visible !important" in css


def test_select_search_and_disabled_fields_have_readable_foreground():
    css = design_system_css()

    assert '[data-testid="stSelectbox"] input' in css
    assert "-webkit-text-fill-color:#111111 !important" in css
    assert '[data-testid="stTextInput"] input:disabled' in css
    assert '[data-testid="stTextInputRootElement"] button[aria-label="Show password"]' in css
    assert 'background:#F3F5F7 !important' in css
    assert 'header[data-testid="stHeader"]' in css


def test_file_uploader_dropzone_uses_light_readable_surface():
    css = design_system_css()

    assert '[data-testid="stFileUploaderDropzone"]' in css
    assert "background-color: var(--acp-surface-alt) !important" in css
    assert "color: var(--acp-text) !important" in css
    assert "border: 1px dashed var(--acp-border) !important" in css


def test_expanders_use_light_surfaces_and_readable_text():
    css = design_system_css()

    assert '[data-testid="stExpander"] details' in css
    assert "background-color: #FFFFFF !important" in css
    assert '[data-testid="stExpander"] summary' in css
    assert "background-color: #F8F9FB !important" in css


def test_virtual_select_dropdown_has_light_surface_and_readable_options():
    css = design_system_css()

    assert '[data-testid$="VirtualDropdown"]' in css
    assert '[data-testid$="VirtualDropdown"] [role="option"]' in css
    assert 'background:#FFFFFF !important; color:#111111 !important' in css
    assert '[role="option"][aria-selected="true"]' in css


def test_student_downloads_and_password_toggle_use_accessible_accent_colors():
    css = design_system_css()

    assert '[data-testid="stDownloadButton"] button' in css
    assert "color:#FFFFFF !important; border:1px solid #7650D8 !important" in css
    assert "background:#F0EBFC !important; color:#7650D8 !important" in css
    assert '[data-testid="stSidebar"]' in css
    assert "order:2;" in css


def test_ai_workspace_panels_and_image_upload_use_light_surfaces():
    css = design_system_css()

    assert "background:#F8FAFC !important; color:#111111 !important" in css
    assert "border:1px dashed #C4B5FD !important" in css
    assert "div[data-testid=\"stColumn\"]:has(.acp-workspace-panel-marker)" in css


def test_badge_markup_is_renderable_and_escapes_user_content():
    markup = badge_markup("<script>alert(1)</script>", "success")

    assert "acp-badge--success" in markup
    assert "&lt;script&gt;" in markup
    assert "<script>" not in markup
