"""Design tokens for the AI Cognitive Partner Platform.

Single source of truth for colors, typography, spacing, borders, and
component styling. All screens consume these tokens so the interface
remains consistent and can be themed from one location.

Visual direction: modern, polished, premium educational technology.
- Glassmorphism (backdrop blur, semi-transparent surfaces)
- Elegant, subtle gradients
- Deep academic indigo/slate primary palette
- Clean, readable typography
- Consistent spacing and border radius
"""

from typing import Final

# ---------------------------------------------------------------------------
# Colors — Academic AI palette
# ---------------------------------------------------------------------------
COLOR_PRIMARY: Final[str] = "#7650D8"
COLOR_PRIMARY_HOVER: Final[str] = "#6540C2"
COLOR_PRIMARY_SOFT: Final[str] = "#F0EBFC"
COLOR_PRIMARY_GRADIENT_START: Final[str] = "#7650D8"
COLOR_PRIMARY_GRADIENT_END: Final[str] = "#3478E5"

COLOR_SECONDARY: Final[str] = "#3478E5"
COLOR_SECONDARY_SOFT: Final[str] = "#EAF1FD"

COLOR_BACKGROUND: Final[str] = "#F3F5F7"
COLOR_SURFACE: Final[str] = "#ffffff"       # White (cards, surfaces)
COLOR_SURFACE_ALT: Final[str] = "#f1f5f9"   # Slate 100

COLOR_TEXT_PRIMARY: Final[str] = "#111111"
COLOR_TEXT_SECONDARY: Final[str] = "#333333"
COLOR_TEXT_MUTED: Final[str] = "#333333"
COLOR_TEXT_INVERSE: Final[str] = "#111111"

COLOR_SUCCESS: Final[str] = "#10b981"       # Emerald
COLOR_SUCCESS_SOFT: Final[str] = "#d1fae5"
COLOR_ATTENTION: Final[str] = "#f59e0b"     # Amber
COLOR_ATTENTION_SOFT: Final[str] = "#fef3c7"
COLOR_CRITICAL: Final[str] = "#ef4444"      # Red
COLOR_CRITICAL_SOFT: Final[str] = "#fee2e2"
COLOR_INFO: Final[str] = COLOR_SECONDARY
COLOR_INFO_SOFT: Final[str] = COLOR_SECONDARY_SOFT

COLOR_BORDER: Final[str] = "#E5E7EB"
COLOR_BORDER_LIGHT: Final[str] = "#E5E7EB"

COLOR_SHADOW: Final[str] = "0 1px 3px 0 rgb(0 0 0 / 0.1), 0 1px 2px -1px rgb(0 0 0 / 0.1)"
COLOR_SHADOW_MD: Final[str] = "0 4px 6px -1px rgb(0 0 0 / 0.1), 0 2px 4px -2px rgb(0 0 0 / 0.1)"
COLOR_SHADOW_LG: Final[str] = "0 10px 15px -3px rgb(0 0 0 / 0.1), 0 4px 6px -4px rgb(0 0 0 / 0.1)"

# ---------------------------------------------------------------------------
# Gradients (elegant, subtle)
# ---------------------------------------------------------------------------
GRADIENT_PRIMARY: Final[str] = (
    f"linear-gradient(135deg, {COLOR_PRIMARY_GRADIENT_START}, {COLOR_PRIMARY_GRADIENT_END})"
)
GRADIENT_SURFACE: Final[str] = f"linear-gradient(180deg, {COLOR_SURFACE}, {COLOR_SURFACE_ALT})"
GRADIENT_MESH: Final[str] = (
    f"radial-gradient(circle at 0% 0%, {COLOR_PRIMARY_GRADIENT_START}15, transparent 40%), "
    f"radial-gradient(circle at 100% 100%, {COLOR_SECONDARY}15, transparent 40%)"
)

# ---------------------------------------------------------------------------
# Typography
# ---------------------------------------------------------------------------
FONT_SANS: Final[str] = "Inter, system-ui, -apple-system, Segoe UI, Roboto, sans-serif"
FONT_SERIF_READING: Final[str] = "Georgia, 'Source Serif 4', serif"
FONT_MONO: Final[str] = "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"

TEXT_XS: Final[str] = "0.75rem"     # 12px
TEXT_SM: Final[str] = "0.875rem"    # 14px
TEXT_BASE: Final[str] = "1rem"      # 16px
TEXT_LG: Final[str] = "1.125rem"    # 18px
TEXT_XL: Final[str] = "1.25rem"     # 20px
TEXT_2XL: Final[str] = "1.5rem"     # 24px
TEXT_3XL: Final[str] = "1.875rem"   # 30px
TEXT_4XL: Final[str] = "2.25rem"    # 36px

FONT_WEIGHT_NORMAL: Final[int] = 400
FONT_WEIGHT_MEDIUM: Final[int] = 500
FONT_WEIGHT_SEMIBOLD: Final[int] = 600
FONT_WEIGHT_BOLD: Final[int] = 700

LINE_HEIGHT_TIGHT: Final[str] = "1.25"
LINE_HEIGHT_NORMAL: Final[str] = "1.5"
LINE_HEIGHT_RELAXED: Final[str] = "1.75"

# ---------------------------------------------------------------------------
# Spacing
# ---------------------------------------------------------------------------
SPACE_1: Final[str] = "0.25rem"   # 4px
SPACE_2: Final[str] = "0.5rem"    # 8px
SPACE_3: Final[str] = "0.75rem"   # 12px
SPACE_4: Final[str] = "1rem"      # 16px
SPACE_5: Final[str] = "1.25rem"   # 20px
SPACE_6: Final[str] = "1.5rem"    # 24px
SPACE_8: Final[str] = "2rem"      # 32px
SPACE_10: Final[str] = "2.5rem"   # 40px
SPACE_12: Final[str] = "3rem"     # 48px

# ---------------------------------------------------------------------------
# Borders & radius
# ---------------------------------------------------------------------------
BORDER_RADIUS_SM: Final[str] = "6px"
BORDER_RADIUS_MD: Final[str] = "10px"
BORDER_RADIUS_LG: Final[str] = "16px"
BORDER_RADIUS_XL: Final[str] = "24px"
BORDER_WIDTH: Final[str] = "1px"

# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
NAVBAR_HEIGHT: Final[str] = "64px"
CONTAINER_MAX_WIDTH: Final[str] = "1440px"
CONTENT_MAX_WIDTH: Final[str] = "1200px"

# ---------------------------------------------------------------------------
# Transitions
# ---------------------------------------------------------------------------
TRANSITION_FAST: Final[str] = "150ms cubic-bezier(0.4, 0, 0.2, 1)"
TRANSITION_NORMAL: Final[str] = "250ms cubic-bezier(0.4, 0, 0.2, 1)"
TRANSITION_SLOW: Final[str] = "350ms cubic-bezier(0.4, 0, 0.2, 1)"

# ---------------------------------------------------------------------------
# Glassmorphism
# ---------------------------------------------------------------------------
GLASS_BG: Final[str] = "rgba(255, 255, 255, 0.65)"
GLASS_BORDER: Final[str] = "rgba(255, 255, 255, 0.7)"
GLASS_SHADOW: Final[str] = "0 8px 32px 0 rgba(31, 38, 135, 0.08)"
GLASS_BLUR: Final[str] = "blur(16px) saturate(180%)"

# ---------------------------------------------------------------------------
# CSS injection helper
# ---------------------------------------------------------------------------

def design_system_css() -> str:
    """Return the global CSS block that applies the design system.

    Injected once via st.markdown(unsafe_allow_html=True). Scoped so it does
    not leak into unrelated Streamlit chrome.
    """
    return f"""
    <style>
    :root{{
        color-scheme: light;
        --acp-bg: {COLOR_BACKGROUND};
        --acp-surface: {COLOR_SURFACE};
        --acp-surface-alt: {COLOR_SURFACE_ALT};
        --acp-primary: {COLOR_PRIMARY};
        --acp-primary-hover: {COLOR_PRIMARY_HOVER};
        --acp-primary-soft: {COLOR_PRIMARY_SOFT};
        --acp-secondary: {COLOR_SECONDARY};
        --acp-secondary-soft: {COLOR_SECONDARY_SOFT};
        --acp-text: {COLOR_TEXT_PRIMARY};
        --acp-text-secondary: {COLOR_TEXT_SECONDARY};
        --acp-text-muted: {COLOR_TEXT_MUTED};
        --acp-text-inverse: {COLOR_TEXT_INVERSE};
        --acp-border: {COLOR_BORDER};
        --acp-border-light: {COLOR_BORDER_LIGHT};
        --acp-shadow: {COLOR_SHADOW};
        --acp-shadow-md: {COLOR_SHADOW_MD};
        --acp-shadow-lg: {COLOR_SHADOW_LG};
        --acp-success: {COLOR_SUCCESS};
        --acp-success-soft: {COLOR_SUCCESS_SOFT};
        --acp-attention: {COLOR_ATTENTION};
        --acp-attention-soft: {COLOR_ATTENTION_SOFT};
        --acp-critical: {COLOR_CRITICAL};
        --acp-critical-soft: {COLOR_CRITICAL_SOFT};
        --acp-info: {COLOR_INFO};
        --acp-info-soft: {COLOR_INFO_SOFT};
        --acp-radius-sm: {BORDER_RADIUS_SM};
        --acp-radius-md: {BORDER_RADIUS_MD};
        --acp-radius-lg: {BORDER_RADIUS_LG};
        --acp-radius-xl: {BORDER_RADIUS_XL};
        --acp-font-sans: {FONT_SANS};
        --acp-font-reading: {FONT_SERIF_READING};
        --acp-font-mono: {FONT_MONO};
        --acp-gradient-primary: {GRADIENT_PRIMARY};
        --acp-gradient-surface: {GRADIENT_SURFACE};
        --acp-gradient-mesh: {GRADIENT_MESH};
        --acp-glass-bg: {GLASS_BG};
        --acp-glass-border: {GLASS_BORDER};
        --acp-glass-shadow: {GLASS_SHADOW};
        --acp-glass-blur: {GLASS_BLUR};
        --acp-transition-fast: {TRANSITION_FAST};
        --acp-transition-normal: {TRANSITION_NORMAL};
        --acp-transition-slow: {TRANSITION_SLOW};
        --acp-navbar-height: {NAVBAR_HEIGHT};
        /* Enterprise (two-row header / auth) tokens */
        --acp-ink: #111111;
        --acp-ink-2: #111827;
        --acp-blue: #2563eb;
        --acp-blue-dark: #1d4ed8;
        --acp-line: #e5e7eb;
        --acp-line-2: #d1d5db;
        --acp-muted: #6b7280;
        --acp-subtle: #f9fafb;
        --acp-header-h: 94px;
    }}

    /* Reset and base */
    html, body, [data-testid="stAppViewContainer"] {{
        background: var(--acp-bg);
        color: var(--acp-text);
        font-family: var(--acp-font-sans);
        font-size: {TEXT_BASE};
        line-height: {LINE_HEIGHT_NORMAL};
    }}

    [data-testid="stAppViewContainer"] > .main {{
        background: var(--acp-bg);
        padding: 0;
    }}

    header[data-testid="stHeader"] {{
        height: 0 !important;
        min-height: 0 !important;
        visibility: visible !important;
        overflow: visible !important;
    }}
    [data-testid="stAppDeployButton"],
    header[data-testid="stHeader"] button[data-testid="stBaseButton-header"],
    header[data-testid="stHeader"] [data-testid="stMainMenuButton"] {{ display:none !important; }}

    /* Hide Streamlit's default sidebar chrome */
    [data-testid="stSidebarNav"] {{
        display: none !important;
    }}

    /* Global background gradient mesh */
    [data-testid="stAppViewContainer"]::before {{
        content: "";
        position: fixed;
        top: 0; left: 0; right: 0; bottom: 0;
        background: var(--acp-gradient-mesh);
        z-index: -1;
        pointer-events: none;
    }}

    /* Typography helpers */
    .acp-text-xs {{ font-size: {TEXT_XS}; }}
    .acp-text-sm {{ font-size: {TEXT_SM}; }}
    .acp-text-base {{ font-size: {TEXT_BASE}; }}
    .acp-text-lg {{ font-size: {TEXT_LG}; }}
    .acp-text-xl {{ font-size: {TEXT_XL}; }}
    .acp-text-2xl {{ font-size: {TEXT_2XL}; }}
    .acp-text-3xl {{ font-size: {TEXT_3XL}; }}
    .acp-text-4xl {{ font-size: {TEXT_4XL}; }}
    .acp-font-medium {{ font-weight: {FONT_WEIGHT_MEDIUM}; }}
    .acp-font-semibold {{ font-weight: {FONT_WEIGHT_SEMIBOLD}; }}
    .acp-font-bold {{ font-weight: {FONT_WEIGHT_BOLD}; }}
    .acp-font-reading {{ font-family: var(--acp-font-reading); }}
    .acp-font-mono {{ font-family: var(--acp-font-mono); }}
    .acp-text-primary {{ color: var(--acp-text); }}
    .acp-text-secondary {{ color: var(--acp-text-secondary); }}
    .acp-text-muted {{ color: var(--acp-text-muted); }}
    .acp-text-inverse {{ color: var(--acp-text-inverse); }}
    .acp-line-tight {{ line-height: {LINE_HEIGHT_TIGHT}; }}
    .acp-line-normal {{ line-height: {LINE_HEIGHT_NORMAL}; }}
    .acp-line-relaxed {{ line-height: {LINE_HEIGHT_RELAXED}; }}

    /* Layout */
    .acp-page {{
        max-width: {CONTAINER_MAX_WIDTH};
        margin: 0 auto;
        padding: {SPACE_6} {SPACE_8};
    }}
    .acp-section {{
        margin-bottom: {SPACE_8};
    }}

    /* Surface card */
    .acp-card {{
        background: var(--acp-surface);
        border: {BORDER_WIDTH} solid var(--acp-border);
        border-radius: var(--acp-radius-lg);
        padding: {SPACE_6};
        box-shadow: var(--acp-shadow);
        transition: box-shadow var(--acp-transition-normal), border-color var(--acp-transition-normal);
    }}
    .acp-card:hover {{
        box-shadow: var(--acp-shadow-md);
        border-color: var(--acp-primary);
    }}
    .acp-card--borderless {{
        border: none;
        box-shadow: none;
    }}
    .acp-card--padded-lg {{ padding: {SPACE_8}; }}
    .acp-card--glass {{
        background: var(--acp-glass-bg);
        backdrop-filter: var(--acp-glass-blur);
        -webkit-backdrop-filter: var(--acp-glass-blur);
        border: {BORDER_WIDTH} solid var(--acp-glass-border);
        box-shadow: var(--acp-glass-shadow);
    }}

    /* Glass panel (elevated frosted glass) */
    .acp-glass-panel {{
        background: rgba(255, 255, 255, 0.7);
        backdrop-filter: var(--acp-glass-blur);
        -webkit-backdrop-filter: var(--acp-glass-blur);
        border: {BORDER_WIDTH} solid var(--acp-glass-border);
        border-radius: var(--acp-radius-lg);
        box-shadow: var(--acp-glass-shadow);
    }}

    /* Badges / status */
    .acp-badge {{
        display: inline-flex;
        align-items: center;
        padding: 2px 8px;
        border-radius: {BORDER_RADIUS_SM};
        font-size: {TEXT_XS};
        font-weight: {FONT_WEIGHT_SEMIBOLD};
        white-space: nowrap;
    }}
    .acp-badge--primary {{ background: var(--acp-primary); color: var(--acp-text-inverse); }}
    .acp-badge--secondary {{ background: var(--acp-secondary); color: var(--acp-text-inverse); }}
    .acp-badge--attention {{ background: var(--acp-attention); color: var(--acp-text-inverse); }}
    .acp-badge--critical {{ background: var(--acp-critical); color: var(--acp-text-inverse); }}
    .acp-badge--success {{ background: var(--acp-success); color: var(--acp-text-inverse); }}
    .acp-badge--outline {{
        background: transparent;
        border: {BORDER_WIDTH} solid var(--acp-border);
        color: var(--acp-text-secondary);
    }}
    .acp-badge--glass {{
        background: rgba(255, 255, 255, 0.6);
        backdrop-filter: blur(6px);
        border: {BORDER_WIDTH} solid rgba(255, 255, 255, 0.8);
        color: var(--acp-text);
    }}

    /* Status pill */
    .acp-status-pill {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 6px 12px;
        border-radius: 999px;
        font-size: {TEXT_SM};
        font-weight: {FONT_WEIGHT_MEDIUM};
    }}
    .acp-status-pill--success {{
        background: var(--acp-success-soft);
        color: var(--acp-success);
    }}
    .acp-status-pill--info {{
        background: var(--acp-info-soft);
        color: var(--acp-info);
    }}
    .acp-status-pill--warning {{
        background: var(--acp-attention-soft);
        color: var(--acp-attention);
    }}
    .acp-status-pill--critical {{
        background: var(--acp-critical-soft);
        color: var(--acp-critical);
    }}

    /* Buttons (Streamlit native, styled by design system) */
    [data-testid="stButton"] button {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        gap: 6px;
        padding: {SPACE_3} {SPACE_5};
        border: {BORDER_WIDTH} solid transparent;
        border-radius: var(--acp-radius-md);
        font-size: {TEXT_BASE};
        font-weight: {FONT_WEIGHT_MEDIUM};
        font-family: var(--acp-font-sans);
        cursor: pointer;
        text-decoration: none;
        transition: all var(--acp-transition-fast);
        box-shadow: var(--acp-shadow);
        width: auto;
        max-width: 100%;
    }}
    button[data-testid="stBaseButton-primary"] {{
        background: var(--acp-gradient-primary) !important;
        color: var(--acp-text-inverse) !important;
        border-color: transparent !important;
        box-shadow: 0 4px 12px -2px rgba(79, 70, 229, 0.35) !important;
    }}
    button[data-testid="stBaseButton-primary"]:hover {{
        box-shadow: 0 6px 16px -2px rgba(79, 70, 229, 0.45) !important;
        transform: translateY(-1px);
    }}
    [data-testid="stButton"] button[kind="secondary"] {{
        background: var(--acp-surface);
        color: var(--acp-text);
        border: {BORDER_WIDTH} solid var(--acp-border);
        box-shadow: var(--acp-shadow);
    }}
    [data-testid="stButton"] button[kind="secondary"]:hover {{
        background: var(--acp-surface-alt);
        border-color: var(--acp-primary);
        box-shadow: var(--acp-shadow-md);
    }}
    [data-testid="stButton"] button:disabled {{
        opacity: 0.5;
        cursor: not-allowed;
        box-shadow: none;
    }}

    /* Glass button */
    [data-testid="stButton"] button.acp-btn-glass,
    .acp-btn-glass {{
        background: rgba(255, 255, 255, 0.5);
        backdrop-filter: blur(6px);
        border: {BORDER_WIDTH} solid var(--acp-glass-border);
        color: var(--acp-text);
        box-shadow: var(--acp-glass-shadow);
    }}

    /* File uploader & selectbox restraint */
    [data-testid="stFileUploader"], [data-testid="stSelectbox"], [data-testid="stTextInput"] {{
        max-width: 100%;
    }}

    /* Inputs (modern focus ring) */
    [data-testid="stTextInput"] input,
    [data-testid="stTextArea"] textarea,
    [data-testid="stSelectbox"] div[data-baseweb="select"] {{
        background-color: var(--acp-surface) !important;
        color: var(--acp-text) !important;
        border-radius: var(--acp-radius-md) !important;
        border: {BORDER_WIDTH} solid var(--acp-border) !important;
        transition: border-color var(--acp-transition-fast), box-shadow var(--acp-transition-fast);
    }}
    [data-testid="stTextInput"] input:focus,
    [data-testid="stTextArea"] textarea:focus {{
        background-color: var(--acp-surface) !important;
        color: var(--acp-text) !important;
        border-color: var(--acp-primary) !important;
        box-shadow: 0 0 0 3px var(--acp-primary-soft) !important;
        outline: none !important;
    }}

    /* Keep native form controls readable regardless of the browser/OS theme. */
    [data-testid="stTextInput"] input::placeholder,
    [data-testid="stTextArea"] textarea::placeholder {{
        color: var(--acp-text-secondary) !important;
        opacity: 1;
    }}
    [data-testid="stTextInput"] input:disabled,
    [data-testid="stTextArea"] textarea:disabled,
    [data-testid="stSelectbox"] [aria-disabled="true"] {{
        background-color: var(--acp-surface-alt) !important;
        color: var(--acp-text-secondary) !important;
        opacity: 1 !important;
        -webkit-text-fill-color: var(--acp-text-secondary) !important;
    }}
    [data-testid="stSelectbox"] [data-baseweb="select"] > div {{
        background-color: var(--acp-surface) !important;
        color: var(--acp-text) !important;
    }}
    [data-baseweb="popover"] [role="option"],
    [data-baseweb="menu"] {{
        background-color: var(--acp-surface) !important;
        color: var(--acp-text) !important;
    }}
    [data-testid="stAlert"] {{
        color: var(--acp-text) !important;
    }}

    /* ========== Responsive: stack on narrow viewports ========== */
    @media (max-width: 900px) {{
        .acp-page {{ padding: {SPACE_4} {SPACE_4}; }}
        .acp-page-header {{ flex-direction: column; align-items: flex-start; gap: {SPACE_3}; }}
    }}

    @media (max-width: 640px) {{
        .acp-page {{ padding: {SPACE_3} {SPACE_4}; }}
    }}

    @media (max-width: 480px) {{
        .acp-page {{ padding: {SPACE_2} {SPACE_3}; }}
        [data-testid="stButton"] button {{
            font-size: 0.875rem;
            padding: {SPACE_2} {SPACE_4};
        }}
    }}

    /* ========== Zoom resilience ========== */
    /* Buttons must not grow disproportionately at high zoom levels */
    [data-testid="stButton"] button {{
        min-width: 80px;
        max-width: 260px;
        height: auto;
        min-height: 36px;
    }}
    /* Primary buttons slightly larger but bounded */
    button[data-testid="stBaseButton-primary"] {{
        min-height: 40px;
        max-width: 300px;
    }}
    /* Secondary buttons compact */
    [data-testid="stButton"] button[kind="secondary"] {{
        min-height: 36px;
        max-width: 260px;
    }}

    /* File uploader restraint */
    [data-testid="stFileUploader"] {{
        max-width: 100%;
    }}
    [data-testid="stFileUploader"] > section {{
        padding: {SPACE_4} {SPACE_6};
    }}
    [data-testid="stFileUploaderDropzone"],
    [data-testid="stFileUploaderDropzone"] section,
    [data-testid="stFileUploaderDropzone"] > div,
    [data-testid="stFileUploaderDropzone"] [data-testid="stMarkdownContainer"] {{
        background-color: var(--acp-surface-alt) !important;
        color: var(--acp-text) !important;
    }}
    [data-testid="stFileUploaderDropzone"] {{
        border: 1px dashed var(--acp-border) !important;
        border-radius: var(--acp-radius-lg) !important;
        min-height: 54px;
    }}
    [data-testid="stFileUploaderDropzone"] button {{
        background: var(--acp-surface) !important;
        color: var(--acp-text) !important;
        border: 1px solid var(--acp-border) !important;
    }}
    [data-testid="stFileUploaderDropzone"] small,
    [data-testid="stFileUploaderDropzone"] span,
    [data-testid="stFileUploader"] small {{
        color: var(--acp-text-secondary) !important;
    }}
    [data-testid="stExpander"] details,
    [data-testid="stExpander"] details > div,
    [data-testid="stExpander"] [data-testid="stExpanderDetails"] {{
        background-color: #FFFFFF !important;
        color: #111111 !important;
        border-color: #E5E7EB !important;
    }}
    [data-testid="stExpander"] summary {{
        background-color: #F8F9FB !important;
        color: #111111 !important;
        border: 1px solid #E5E7EB !important;
        border-radius: 8px !important;
    }}
    [data-testid="stExpander"] summary:hover {{
        background-color: #F0EBFC !important;
    }}
    [data-testid="stExpander"] summary *,
    [data-testid="stExpander"] [data-testid="stMarkdownContainer"] *,
    [data-testid="stExpander"] [data-testid="stMarkdownContainer"] {{
        color: #111111 !important;
    }}

    /* Text inputs and selectboxes bounded */
    [data-testid="stTextInput"] > div > div,
    [data-testid="stSelectbox"] > div > div,
    [data-testid="stTextArea"] > div > div {{
        max-width: 100%;
    }}

    /* Prevent horizontal overflow on any container */
    .acp-page,
    [data-testid="stAppViewContainer"] > .main {{
        min-width: 0;
        max-width: 100%;
    }}
    [data-testid="stHorizontalBlock"],
    [data-testid="column"],
    [data-testid="stVerticalBlock"] {{
        min-width: 0;
    }}
    [data-testid="stDataFrame"],
    .acp-table {{
        max-width: 100%;
        overflow-x: auto;
    }}

    /* ========== Empty state ========== */
    .acp-empty-state {{
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        padding: 4rem 2rem;
        text-align: center;
        color: var(--acp-text-muted);
        background: var(--acp-surface);
        border: 1px dashed var(--acp-border);
        border-radius: var(--acp-radius-lg);
        box-shadow: var(--acp-shadow);
    }}
    .acp-empty-state--glass {{
        background: var(--acp-glass-bg);
        backdrop-filter: var(--acp-glass-blur);
        border: {BORDER_WIDTH} solid var(--acp-glass-border);
    }}
    .acp-empty-state__title {{
        font-size: {TEXT_LG};
        font-weight: {FONT_WEIGHT_SEMIBOLD};
        color: var(--acp-text);
        margin-bottom: {SPACE_3};
    }}

    /* ========== Page header ========== */
    .acp-page-header {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        margin-bottom: {SPACE_8};
        flex-wrap: wrap;
    }}
    .acp-page-title {{
        font-size: {TEXT_2XL};
        font-weight: {FONT_WEIGHT_BOLD};
        color: var(--acp-text);
        margin: 0;
        letter-spacing: -0.02em;
    }}
    .acp-page-subtitle {{
        font-size: {TEXT_SM};
        color: var(--acp-text-secondary);
        margin: 0;
        margin-top: {SPACE_2};
    }}

    /* ========== Divider ========== */
    .acp-divider {{
        border: none;
        border-top: {BORDER_WIDTH} solid var(--acp-border);
        margin: {SPACE_8} 0;
    }}

    /* ========== Notice / callout ========== */
    .acp-notice {{
        padding: {SPACE_4} {SPACE_6};
        border-radius: var(--acp-radius-md);
        font-size: {TEXT_SM};
        line-height: {LINE_HEIGHT_RELAXED};
        margin: {SPACE_4} 0;
        border-left: 4px solid;
        background: var(--acp-surface);
        border: {BORDER_WIDTH} solid var(--acp-border);
        box-shadow: var(--acp-shadow);
    }}
    .acp-notice--info {{
        border-left-color: var(--acp-info);
        background: var(--acp-info-soft);
        color: var(--acp-text);
    }}
    .acp-notice--success {{
        border-left-color: var(--acp-success);
        background: var(--acp-success-soft);
        color: var(--acp-text);
    }}
    .acp-notice--warning {{
        border-left-color: var(--acp-attention);
        background: var(--acp-attention-soft);
        color: var(--acp-text);
    }}
    .acp-notice--critical {{
        border-left-color: var(--acp-critical);
        background: var(--acp-critical-soft);
        color: var(--acp-text);
    }}

    /* ========== Toast notifications ========== */
    .acp-toast {{
        position: fixed;
        top: {SPACE_8};
        right: {SPACE_8};
        z-index: 10000;
        display: flex;
        flex-direction: column;
        gap: {SPACE_3};
        pointer-events: none;
    }}
    .acp-toast-item {{
        background: var(--acp-surface);
        border: {BORDER_WIDTH} solid var(--acp-border);
        border-radius: var(--acp-radius-md);
        box-shadow: var(--acp-shadow-lg);
        padding: {SPACE_4} {SPACE_6};
        min-width: 300px;
        max-width: 450px;
        animation: acp-toast-slide {TRANSITION_NORMAL} ease-out;
        pointer-events: auto;
        backdrop-filter: blur(8px);
        border-top: 4px solid;
    }}
    .acp-toast-item--success {{ border-top-color: var(--acp-success); }}
    .acp-toast-item--info {{ border-top-color: var(--acp-info); }}
    .acp-toast-item--warning {{ border-top-color: var(--acp-attention); }}
    .acp-toast-item--critical {{ border-top-color: var(--acp-critical); }}
    @keyframes acp-toast-slide {{
        from {{ transform: translateX(100%); opacity: 0; }}
        to {{ transform: translateX(0); opacity: 1; }}
    }}

    /* ========== Chat message styles ========== */
    .acp-message {{
        margin: {SPACE_4} 0;
        display: flex;
        flex-direction: column;
    }}
    .acp-message--user {{
        flex-direction: row-reverse;
    }}
    .acp-message__content {{
        max-width: 75%;
        padding: {SPACE_4} {SPACE_6};
        border-radius: var(--acp-radius-lg);
        font-size: {TEXT_SM};
        line-height: {LINE_HEIGHT_RELAXED};
    }}
    .acp-message--user .acp-message__content {{
        background: var(--acp-gradient-primary);
        color: var(--acp-text-inverse);
        border-bottom-right-radius: {BORDER_RADIUS_SM};
    }}
    .acp-message--assistant .acp-message__content {{
        background: var(--acp-surface);
        border: {BORDER_WIDTH} solid var(--acp-border);
        color: var(--acp-text);
        box-shadow: var(--acp-shadow);
        border-bottom-left-radius: {BORDER_RADIUS_SM};
    }}
    .acp-message__meta {{
        font-size: {TEXT_XS};
        color: var(--acp-text-muted);
        margin-top: {SPACE_2};
    }}

    /* ========== Citation styles ========== */
    .acp-citation {{
        display: inline-flex;
        align-items: center;
        gap: 4px;
        background: var(--acp-surface-alt);
        border: {BORDER_WIDTH} solid var(--acp-border);
        border-radius: {BORDER_RADIUS_SM};
        padding: 2px 8px;
        font-size: {TEXT_XS};
        color: var(--acp-text-secondary);
        cursor: help;
        transition: all var(--acp-transition-fast);
    }}
    .acp-citation:hover {{
        border-color: var(--acp-primary);
        background: var(--acp-primary-soft);
        color: var(--acp-primary);
    }}
    .acp-citation--video {{
        border-left: 3px solid var(--acp-secondary);
    }}
    .acp-citation--audio {{
        border-left: 3px solid var(--acp-attention);
    }}

    /* ========== Interactive inline citation markers + hover cards ========== */
    .citation-number {{
        position: relative;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        min-width: 1.15rem;
        height: 1.15rem;
        padding: 0 4px;
        margin: 0 2px;
        background: var(--acp-primary-soft);
        color: var(--acp-primary);
        border: 1px solid var(--acp-primary);
        border-radius: 999px;
        font-size: 0.65rem;
        font-weight: 700;
        line-height: 1;
        vertical-align: super;
        cursor: help;
        z-index: 50;
    }}
    .citation-number:hover {{
        background: var(--acp-primary);
        color: var(--acp-text-inverse);
    }}
    .citation-tooltip {{
        display: none;
        position: absolute;
        bottom: 140%;
        left: 50%;
        transform: translateX(-50%);
        width: 21rem;
        max-width: 70vw;
        background: var(--acp-surface);
        color: var(--acp-text);
        border: 1px solid var(--acp-border);
        border-radius: var(--acp-radius-md);
        box-shadow: var(--acp-shadow);
        padding: 0.6rem 0.75rem;
        font-size: 0.75rem;
        font-weight: 400;
        line-height: 1.5;
        text-align: left;
        z-index: 10000;
    }}
    .citation-number:hover .citation-tooltip {{
        display: block;
    }}
    .tooltip-source {{
        font-weight: 600;
        color: var(--acp-primary);
        margin-bottom: 0.3rem;
        word-break: break-word;
    }}
    .tooltip-content {{
        color: var(--acp-text-secondary);
        max-height: 11rem;
        overflow-y: auto;
        word-break: break-word;
    }}

    /* ========== Media player ========== */
    .acp-media-player {{
        width: 100%;
        border-radius: var(--acp-radius-md);
        overflow: hidden;
        background: var(--acp-surface-alt);
        border: {BORDER_WIDTH} solid var(--acp-border);
    }}

    /* ========== Source list item ========== */
    .acp-source-item {{
        display: flex;
        align-items: center;
        gap: {SPACE_4};
        padding: {SPACE_4};
        border: {BORDER_WIDTH} solid var(--acp-border);
        border-radius: var(--acp-radius-md);
        margin-bottom: {SPACE_3};
        background: var(--acp-surface);
        transition: all var(--acp-transition-fast);
    }}
    .acp-source-item:hover {{
        border-color: var(--acp-primary);
        box-shadow: var(--acp-shadow);
    }}
    .acp-source-item--selected {{
        border-color: var(--acp-primary);
        background: var(--acp-primary-soft);
    }}
    .acp-source-item--video {{ border-left: 4px solid var(--acp-secondary); }}
    .acp-source-item--audio {{ border-left: 4px solid var(--acp-attention); }}
    .acp-source-item--document {{ border-left: 4px solid var(--acp-primary); }}

    /* ========== Fixed glassmorphism navbar ========== */
    .acp-topbar {{
        position: fixed;
        top: 0;
        left: 0;
        right: 0;
        height: var(--acp-navbar-height);
        z-index: 1000;
        display: flex;
        align-items: center;
        background: var(--acp-glass-bg);
        backdrop-filter: var(--acp-glass-blur);
        -webkit-backdrop-filter: var(--acp-glass-blur);
        border-bottom: {BORDER_WIDTH} solid var(--acp-glass-border);
        box-shadow: var(--acp-glass-shadow);
        padding: 0 {SPACE_6};
    }}
    .acp-topbar__inner {{
        width: 100%;
        max-width: {CONTAINER_MAX_WIDTH};
        margin: 0 auto;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: {SPACE_4};
    }}
    .acp-topbar__brand {{
        display: flex;
        align-items: center;
        gap: {SPACE_3};
        flex-shrink: 0;
    }}
    .acp-topbar__title {{
        display: flex;
        flex-direction: column;
        line-height: 1.2;
    }}
    .acp-topbar__nav-stub {{
        display: flex;
        gap: {SPACE_2};
        flex: 1;
        justify-content: flex-start;
        padding-left: {SPACE_4};
    }}
    .acp-topbar__nav-stub [data-testid="stButton"] button {{
        width: auto;
        padding: {SPACE_2} {SPACE_4};
        font-size: {TEXT_SM};
        font-weight: {FONT_WEIGHT_MEDIUM};
        background: transparent !important;
        color: var(--acp-text-secondary) !important;
        border: none !important;
        border-bottom: 2px solid transparent !important;
        border-radius: 0 !important;
        box-shadow: none !important;
    }}
    .acp-topbar__nav-stub [data-testid="stButton"] button:hover {{
        color: var(--acp-primary) !important;
        border-bottom-color: var(--acp-primary) !important;
        background: transparent !important;
    }}
    .acp-topbar__nav-stub [data-testid="stButton"] button[kind="primary"] {{
        color: var(--acp-primary) !important;
        border-bottom-color: var(--acp-primary) !important;
        font-weight: {FONT_WEIGHT_SEMIBOLD} !important;
        background: transparent !important;
    }}
    .acp-topbar__user {{
        display: flex;
        align-items: center;
        gap: {SPACE_3};
        flex-shrink: 0;
    }}
    .acp-topbar__user-info {{
        display: flex;
        flex-direction: column;
        gap: 2px;
    }}
    .acp-topbar__avatar {{
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 700;
        font-size: 0.9rem;
        color: var(--acp-text-inverse);
    }}

    /* Spacer so fixed navbar doesn't cover page content */
    .acp-topbar-spacer {{
        height: var(--acp-navbar-height);
    }}

    /* ========== Page container with navbar offset ========== */
    .acp-page {{
        padding-top: calc(var(--acp-navbar-height) + {SPACE_8});
    }}

    /* Hide Streamlit's default deploy/button chrome */
    [data-testid="stDecoration"], [data-testid="stStatusWidget"] {{
        display: none !important;
    }}

    /* ============================================================
       Enterprise two-row header (Charter-style: zero radius,
       hairline dividers, dense utility strip + primary bar)
       ============================================================ */
    .block-container {{
        padding-top: 0 !important;
    }}

    /* --- Utility strip (fixed, full width) --- */
    .acp-hdr-util {{
        position: fixed;
        top: 0;
        left: 0;
        right: 0;
        height: 34px;
        z-index: 1001;
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0 28px;
        background: #ffffff;
        border-bottom: 1px solid var(--acp-line);
        font-size: 11px;
        color: var(--acp-muted);
    }}
    .acp-hdr-util__group {{
        display: flex;
        align-items: center;
        gap: 14px;
        min-width: 0;
    }}
    .acp-hdr-util__role {{
        color: #374151;
        font-weight: 500;
        white-space: nowrap;
    }}
    .acp-hdr-util__sep {{
        width: 1px;
        height: 12px;
        background: var(--acp-line-2);
        display: inline-block;
    }}
    .acp-env {{
        display: inline-flex;
        align-items: center;
        gap: 5px;
        font-size: 10px;
        font-weight: 600;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        padding: 2px 8px;
        border: 1px solid var(--acp-line-2);
        color: #374151;
        white-space: nowrap;
    }}
    .acp-env--demo {{
        background: #eff6ff;
        border-color: #bfdbfe;
        color: #1d4ed8;
    }}
    .acp-env--prod {{
        background: #ecfdf5;
        border-color: #a7f3d0;
        color: #047857;
    }}

    /* --- Primary bar: the st.columns block carrying the marker --- */
    [data-testid="stHorizontalBlock"]:has(.acp-hdr-marker) {{
        position: fixed;
        top: 34px;
        left: 0;
        right: 0;
        z-index: 1000;
        height: 60px;
        padding: 0 28px;
        background: #ffffff;
        border-bottom: 1px solid var(--acp-line);
        box-shadow: 0 1px 2px 0 rgba(0, 0, 0, 0.03);
        flex-wrap: nowrap;
        align-items: stretch;
        gap: 16px;
        overflow: hidden;
    }}
    [data-testid="stHorizontalBlock"]:has(.acp-hdr-marker) > div[data-testid="stColumn"] {{
        display: flex;
        flex-direction: column;
        justify-content: center;
        padding: 0;
        min-width: 0;
    }}

    .acp-hdr-brand {{
        display: flex;
        align-items: center;
        gap: 10px;
        text-decoration: none;
    }}
    .acp-hdr-logo {{
        width: 34px;
        height: 34px;
        background: linear-gradient(145deg, #F5F0FF 0%, #EEE9FB 55%, #EAF1FD 100%);
        color: #111111;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-size: 0.78rem;
        letter-spacing: 0.02em;
        flex-shrink: 0;
    }}
    .acp-hdr-wordmark {{
        display: flex;
        flex-direction: column;
        line-height: 1.15;
    }}
    .acp-hdr-name {{
        font-weight: 700;
        font-size: 0.95rem;
        color: #111111;
        white-space: nowrap;
    }}
    .acp-hdr-tag {{
        font-size: 0.6rem;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: var(--acp-muted);
        white-space: nowrap;
    }}

    /* --- Nav links (Streamlit buttons restyled as sharp links) --- */
    div[data-testid="stColumn"]:has(.acp-hdr-nav-marker) [data-testid="stHorizontalBlock"] {{
        gap: 8px;
        justify-content: center;
        flex-wrap: nowrap;
        align-items: stretch;
    }}
    div[data-testid="stColumn"]:has(.acp-hdr-nav-marker) [data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {{
        padding: 0;
    }}
    div[data-testid="stColumn"]:has(.acp-hdr-nav-marker) [data-testid="stButton"] button {{
        width: 100%;
        min-width: 0;
        max-width: none;
        height: 60px;
        padding: 0 10px;
        font-size: 0.8rem;
        font-weight: 500;
        line-height: 1.25;
        text-align: center;
        color: #374151 !important;
        background: transparent !important;
        border: none !important;
        border-radius: 0 !important;
        border-bottom: 2px solid transparent !important;
        box-shadow: none !important;
        transform: none !important;
        white-space: normal;
        overflow: hidden;
        overflow-wrap: break-word;
    }}
    div[data-testid="stColumn"]:has(.acp-hdr-nav-marker) [data-testid="stButton"] button:hover {{
        color: var(--acp-ink) !important;
        border-bottom-color: var(--acp-line-2) !important;
        background: transparent !important;
    }}
    div[data-testid="stColumn"]:has(.acp-hdr-nav-marker) [data-testid="stButton"] button[kind="primary"] {{
        color: var(--acp-ink) !important;
        font-weight: 600;
        border-bottom-color: var(--acp-ink) !important;
    }}

    /* --- Header actions (user + sign out) --- */
    .acp-hdr-actions {{
        display: flex;
        align-items: center;
        gap: 12px;
        justify-content: flex-end;
    }}
    div[data-testid="stColumn"]:has(.acp-hdr-actions-marker) [data-testid="stHorizontalBlock"] {{
        align-items: center;
        gap: 10px;
        justify-content: flex-end;
    }}
    .acp-hdr-user {{
        display: flex;
        align-items: center;
        justify-content: flex-end;
        gap: 9px;
    }}
    .acp-hdr-user__text {{
        display: flex;
        flex-direction: column;
        line-height: 1.2;
        text-align: right;
    }}
    .acp-hdr-user__name {{
        font-size: 0.83rem;
        font-weight: 600;
        color: var(--acp-ink);
        white-space: nowrap;
    }}
    .acp-hdr-user__role {{
        font-size: 0.66rem;
        color: var(--acp-muted);
        white-space: nowrap;
    }}
    .acp-hdr-avatar {{
        width: 30px;
        height: 30px;
        border-radius: 50%;
        background: #EAF1FD;
        color: #111111;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 0.72rem;
        font-weight: 700;
        flex-shrink: 0;
    }}
    div[data-testid="stColumn"]:has(.acp-hdr-actions-marker) [data-testid="stButton"] button {{
        min-width: 0;
        max-width: none;
        width: 100%;
        height: 32px;
        padding: 0 8px;
        font-size: 0.76rem;
        white-space: nowrap;
        border-radius: 0 !important;
        box-shadow: none !important;
    }}

    /* Spacer below the fixed two-row header */
    .acp-topbar-spacer {{
        height: var(--acp-header-h);
    }}

    /* ============================================================
       Auth screen (split brand panel + form, same enterprise skin)
       ============================================================ */
    [data-testid="stHorizontalBlock"]:has(.acp-auth-marker) {{
        gap: 0 !important;
        align-items: stretch;
        border: 1px solid var(--acp-line);
        background: #ffffff;
        box-shadow: 0 24px 50px -28px rgba(15, 23, 42, 0.35);
    }}
    [data-testid="stHorizontalBlock"]:has(.acp-auth-marker) > div[data-testid="stColumn"]:nth-of-type(1) {{
        background: linear-gradient(145deg, #F5F0FF 0%, #EEE9FB 55%, #EAF1FD 100%);
        color: #111111;
        padding: 52px 46px;
        min-height: 640px;
    }}
    [data-testid="stHorizontalBlock"]:has(.acp-auth-marker) > div[data-testid="stColumn"]:nth-of-type(2) {{
        background: #ffffff;
        padding: 52px 54px;
        min-height: 640px;
    }}

    /* Brand panel content */
    .acp-auth-brand__logo {{
        display: inline-flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 46px;
    }}
    .acp-auth-brand__logo-mark {{
        width: 36px;
        height: 36px;
        background: #ffffff;
        color: var(--acp-ink);
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-size: 0.8rem;
    }}
    .acp-auth-brand__logo-name {{
        font-weight: 700;
        font-size: 0.95rem;
        color: #111111;
    }}
    .acp-auth-brand__eyebrow {{
        font-size: 0.66rem;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        color: #333333;
        margin-bottom: 16px;
    }}
    .acp-auth-brand__title {{
        font-size: 2.1rem;
        line-height: 1.08;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #111111;
        margin: 0 0 18px 0;
    }}
    .acp-auth-brand__title span {{
        color: #111111;
    }}
    .acp-auth-brand__lead {{
        font-size: 0.9rem;
        line-height: 1.7;
        color: #333333;
        margin-bottom: 30px;
        max-width: 380px;
    }}
    .acp-auth-brand__list {{
        display: flex;
        flex-direction: column;
        gap: 12px;
        margin-bottom: 40px;
    }}
    .acp-auth-brand__item {{
        display: flex;
        align-items: center;
        gap: 10px;
        font-size: 0.84rem;
        color: #111111;
    }}
    .acp-auth-brand__dot {{
        width: 6px;
        height: 6px;
        background: #93c5fd;
        flex-shrink: 0;
    }}
    .acp-auth-brand__foot {{
        padding-top: 20px;
        border-top: 1px solid #D9CEF6;
        font-size: 0.72rem;
        color: #333333;
        display: flex;
        align-items: center;
        gap: 8px;
    }}

    /* Auth form controls */
    [data-testid="stHorizontalBlock"]:has(.acp-auth-marker) [data-testid="stTextInput"] input {{
        border-radius: 0 !important;
        border: 1px solid var(--acp-line-2) !important;
        background: #ffffff !important;
        padding: 10px 12px !important;
        font-size: 0.88rem !important;
        box-shadow: none !important;
    }}
    [data-testid="stHorizontalBlock"]:has(.acp-auth-marker) [data-testid="stTextInput"] input:focus {{
        border-color: var(--acp-blue) !important;
        box-shadow: none !important;
        outline: none !important;
    }}
    [data-testid="stHorizontalBlock"]:has(.acp-auth-marker) [data-testid="stButton"] button {{
        border-radius: 0 !important;
        box-shadow: none !important;
        font-weight: 600;
        transform: none !important;
    }}
    [data-testid="stHorizontalBlock"]:has(.acp-auth-marker) [data-testid="stButton"] button[data-testid="stBaseButton-primary"] {{
        background: var(--acp-blue) !important;
        border-color: var(--acp-blue) !important;
        color: #111111 !important;
    }}
    [data-testid="stHorizontalBlock"]:has(.acp-auth-marker) [data-testid="stButton"] button[data-testid="stBaseButton-primary"]:hover {{
        background: var(--acp-blue-dark) !important;
        border-color: var(--acp-blue-dark) !important;
    }}
    [data-testid="stHorizontalBlock"]:has(.acp-auth-marker) .acp-notice {{
        border-radius: 0;
    }}

    /* Auth form typography */
    .acp-auth-form__eyebrow {{
        font-size: 0.66rem;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        color: var(--acp-muted);
        margin-bottom: 10px;
    }}
    .acp-auth-form__title {{
        font-size: 1.7rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: var(--acp-ink);
        margin: 0 0 6px 0;
    }}
    .acp-auth-form__sub {{
        font-size: 0.86rem;
        color: var(--acp-muted);
        margin: 0 0 26px 0;
    }}
    .acp-auth-form__role-sub {{
        font-size: 0.68rem;
        color: var(--acp-muted);
        text-align: center;
        margin-top: 6px;
        line-height: 1.35;
    }}

    /* Demo credentials card */
    .acp-auth-creds {{
        margin-top: 22px;
        padding: 16px 18px;
        border: 1px solid var(--acp-line);
        background: var(--acp-subtle);
        font-size: 0.78rem;
        color: var(--acp-ink);
        line-height: 1.7;
    }}
    .acp-auth-creds__title {{
        font-size: 0.66rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: var(--acp-muted);
        margin-bottom: 8px;
    }}
    .acp-auth-creds__row {{ margin-bottom: 2px; }}
    .acp-auth-creds__note {{
        margin-top: 8px;
        font-size: 0.68rem;
        color: var(--acp-muted);
    }}

    /* Auth footer */
    .acp-auth-form__foot {{
        margin-top: 26px;
        padding-top: 16px;
        border-top: 1px solid var(--acp-line);
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 0.72rem;
        color: var(--acp-muted);
    }}
    .acp-auth-form__foot-dot {{
        width: 6px;
        height: 6px;
        background: var(--acp-blue);
        display: inline-block;
    }}
    /* Hide Streamlit's auto-added heading anchor links */
    [data-testid="stHorizontalBlock"]:has(.acp-auth-marker) [data-testid="stHeaderActionElements"] {{
        display: none;
    }}

    /* Responsive behaviour for the enterprise surfaces */
    @media (max-width: 900px) {{
        .acp-hdr-util {{
            padding: 0 16px;
        }}
        [data-testid="stHorizontalBlock"]:has(.acp-hdr-marker) {{
            padding: 0 16px;
            gap: 8px;
        }}
        .acp-hdr-tag {{
            display: none;
        }}
        .acp-hdr-user__text {{
            display: none;
        }}
        div[data-testid="stColumn"]:has(.acp-hdr-nav-marker) [data-testid="stButton"] button {{
            font-size: 0.72rem;
            padding: 0 4px;
            white-space: normal;
            overflow-wrap: break-word;
        }}
        [data-testid="stHorizontalBlock"]:has(.acp-auth-marker) {{
            flex-direction: column;
        }}
        [data-testid="stHorizontalBlock"]:has(.acp-auth-marker) > div[data-testid="stColumn"] {{
            width: 100% !important;
            flex: 1 1 100% !important;
            min-height: 0;
            padding: 32px 28px;
        }}
        .acp-auth-brand__logo {{
            margin-bottom: 28px;
        }}
        .acp-auth-brand__title {{
            font-size: 1.75rem;
        }}
        .acp-auth-form__title {{
            font-size: 1.5rem;
        }}
    }}

    /* On phones, keep the brand/actions on row one and expose all role
       navigation in a scrollable second row instead of compressing it into
       the narrow middle column (which made the account label overlap links). */
    @media (max-width: 640px) {{
        :root {{ --acp-header-h: 104px; }}
        [data-testid="stHorizontalBlock"]:has(.acp-hdr-marker) {{
            height: 104px;
            padding: 0 10px;
            overflow: visible;
        }}
        [data-testid="stHorizontalBlock"]:has(.acp-hdr-marker) > div[data-testid="stColumn"]:has(.acp-hdr-nav-marker) {{
            position: absolute;
            top: 54px;
            left: 0;
            right: 0;
            width: 100%;
            height: 50px;
            padding: 0 8px;
            background: #ffffff;
            border-top: 1px solid var(--acp-line);
            overflow-x: auto;
            overflow-y: hidden;
        }}
        div[data-testid="stColumn"]:has(.acp-hdr-nav-marker) [data-testid="stHorizontalBlock"] {{
            width: max-content;
            min-width: max-content;
            flex-wrap: nowrap;
            justify-content: flex-start;
            gap: 4px;
        }}
        div[data-testid="stColumn"]:has(.acp-hdr-nav-marker) [data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {{
            flex: 0 0 auto;
            width: auto !important;
        }}
        div[data-testid="stColumn"]:has(.acp-hdr-nav-marker) [data-testid="stButton"] button {{
            width: max-content;
            min-width: 72px;
            height: 46px;
            padding: 0 8px;
            white-space: nowrap;
            overflow: visible;
        }}
        .acp-hdr-user__text {{ display: none; }}
    }}

    /* Dashboard refresh: light surfaces, readable ink, and purple/blue accents. */
    :root {{
        --acp-bg: #F3F5F7; --acp-surface: #FFFFFF; --acp-surface-alt: #F8F9FB;
        --acp-text: #111111; --acp-text-secondary: #333333; --acp-text-muted: #333333;
        --acp-text-inverse: #111111; --acp-border: #E5E7EB; --acp-border-light: #E5E7EB;
        --acp-primary: #7650D8; --acp-primary-hover: #6540C2; --acp-primary-soft: #F0EBFC;
        --acp-secondary: #3478E5; --acp-secondary-soft: #EAF1FD;
        --acp-gradient-primary: linear-gradient(135deg, #7650D8, #3478E5);
        --acp-gradient-mesh: none;
    }}
    html, body, [data-testid="stApp"], [data-testid="stAppViewContainer"],
    [data-testid="stAppViewContainer"] > .main {{ background:#F3F5F7 !important; color:#111111 !important; }}
    [data-testid="stApp"] :is(p, span, label, small, strong, em, li, th, td, h1, h2, h3, h4, h5, h6,
      [data-testid="stMarkdownContainer"], [data-testid="stWidgetLabel"], [data-testid="stMetricValue"],
      [data-testid="stMetricLabel"], [data-testid="stAlert"], button),
    [data-baseweb="popover"] *, [data-baseweb="menu"] *, [role="listbox"] *, [role="option"] {{
        color:#111111 !important;
    }}
    [data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea,
    [data-testid="stNumberInput"] input, [data-testid="stDateInput"] input,
    [data-testid="stSelectbox"] input, [data-testid="stMultiSelect"] input,
    [data-testid="stSelectbox"] [data-baseweb="select"] > div {{
        color:#111111 !important; background:#FFFFFF !important; -webkit-text-fill-color:#111111 !important;
    }}
    [data-testid="stTextInput"] input::placeholder, [data-testid="stTextArea"] textarea::placeholder {{ color:#333333 !important; }}
    [data-testid="stTextInput"] input:disabled, [data-testid="stTextArea"] textarea:disabled {{ background:#F3F5F7 !important; }}
    /* Streamlit selectbox menus render in a portaled virtual dropdown whose
       default background follows the dark Streamlit theme, not the page CSS. */
    [data-testid$="VirtualDropdown"], [data-testid="stMultiSelectDropdown"] {{
        background:#FFFFFF !important; color:#111111 !important;
        border:1px solid #E5E7EB !important; box-shadow:0 8px 24px rgba(17,17,17,.12) !important;
    }}
    [data-testid$="VirtualDropdown"] [role="listbox"],
    [data-testid$="VirtualDropdown"] [role="option"],
    [data-testid="stMultiSelectDropdown"] [role="listbox"],
    [data-testid="stMultiSelectDropdown"] [role="option"] {{
        background:#FFFFFF !important; color:#111111 !important;
        -webkit-text-fill-color:#111111 !important;
    }}
    [data-testid$="VirtualDropdown"] [role="option"]:hover,
    [data-testid$="VirtualDropdown"] [role="option"][aria-selected="true"],
    [data-testid="stMultiSelectDropdown"] [role="option"]:hover,
    [data-testid="stMultiSelectDropdown"] [role="option"][aria-selected="true"] {{
        background:#F0EBFC !important; color:#111111 !important;
    }}
    /* Streamlit wraps password fields and their eye toggle in a dark root. */
    [data-testid="stTextInputRootElement"] {{
        background:#FFFFFF !important; border:1px solid #D1D5DB !important;
        border-radius:9px !important; box-shadow:none !important;
    }}
    [data-testid="stTextInputRootElement"] input {{
        background:#FFFFFF !important; color:#111111 !important;
        -webkit-text-fill-color:#111111 !important;
    }}
    [data-testid="stTextInputRootElement"] button[aria-label="Show password"],
    [data-testid="stTextInputRootElement"] button[aria-label="Hide password"] {{
        min-width:36px !important; max-width:36px !important;
        background:#F0EBFC !important; color:#7650D8 !important;
        border:0 !important; border-left:1px solid #D1D5DB !important;
        border-radius:0 8px 8px 0 !important; box-shadow:none !important;
    }}
    [data-testid="stTextInputRootElement"] button[aria-label="Show password"]:hover,
    [data-testid="stTextInputRootElement"] button[aria-label="Hide password"]:hover {{
        background:#E4D9FA !important; color:#6540C2 !important;
    }}
    [data-testid="stTextInputRootElement"] button[aria-label="Show password"] svg,
    [data-testid="stTextInputRootElement"] button[aria-label="Hide password"] svg {{
        color:#7650D8 !important; fill:#7650D8 !important;
    }}
    [data-testid="stSidebar"] {{
        position:fixed !important;
        left:0 !important;
        right:auto !important;
        top:0 !important;
        bottom:0 !important;
        width:256px !important;
        min-width:256px !important;
        height:100vh !important;
        order:1;
        background:#FCFAFF !important;
        border-left:0 !important;
        border-right:1px solid #E5E7EB !important;
        z-index:100 !important;
    }}
    [data-testid="stSidebar"] > div:first-child {{ background:#FCFAFF !important; }}
    [data-testid="stAppViewContainer"] > .main,
    [data-testid="stAppViewContainer"] [data-testid="stMain"] {{
        margin-left:256px !important;
        width:calc(100% - 256px) !important;
        max-width:calc(100% - 256px) !important;
        order:2;
    }}
    /* Streamlit 1.50 wraps stMain in an extra div, so the sidebar offset
       must use a descendant selector; drop the offset while collapsed. */
    [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][aria-expanded="false"]) [data-testid="stMain"] {{
        margin-left:0 !important;
        width:100% !important;
        max-width:100% !important;
    }}
    [data-testid="stSidebar"] [data-testid="stButton"] button {{
        justify-content:flex-start; text-align:left; width:100%; max-width:none; min-height:42px;
        margin:2px 0; background:transparent !important; color:#111111 !important;
        border:1px solid transparent !important; box-shadow:none !important;
    }}
    [data-testid="stSidebar"] [data-testid="stButton"] button:hover {{ background:#F3F5F7 !important; border-color:#E5E7EB !important; }}
    [data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"] {{
        background:#F0EBFC !important; border-color:#D9CEF6 !important;
        box-shadow:inset 3px 0 #7650D8 !important; font-weight:650;
    }}
    /* Nav icons: Material Symbols rendered by st.button(icon=...). Tint them
       with the brand accent so they match the app palette instead of the
       default gray/black text color. */
    [data-testid="stSidebar"] [data-testid="stButton"] button [data-testid="stIconMaterial"] {{
        color:#7650D8 !important; font-size:18px; vertical-align:-3px;
    }}
    [data-testid="stSidebar"] [data-testid="stButton"] button:hover [data-testid="stIconMaterial"] {{
        color:#6540C2 !important;
    }}
    [data-testid="stButton"] button[data-testid="stBaseButton-primary"], [data-testid="stFormSubmitButton"] button {{
        background:#7650D8 !important; color:#111111 !important; border-color:#7650D8 !important; box-shadow:none !important;
    }}
    [data-testid="stButton"] button[kind="secondary"] {{ color:#111111 !important; background:#FFFFFF !important; border-color:#E5E7EB !important; }}
    [data-testid="stDownloadButton"] button {{
        background:linear-gradient(135deg, #7650D8, #3478E5) !important;
        color:#FFFFFF !important; border:1px solid #7650D8 !important;
        box-shadow:0 3px 10px rgba(118,80,216,.2) !important;
    }}
    [data-testid="stDownloadButton"] button:hover {{
        background:#6540C2 !important; border-color:#6540C2 !important;
    }}
    [data-testid="stDownloadButton"] button :is(span, svg) {{
        color:#FFFFFF !important; fill:#FFFFFF !important;
    }}
    [data-testid="stAudioInput"] {{
        border:1px solid #D1D5DB !important;
        border-radius:12px !important;
        background:#F8FAFC !important;
    }}
    [data-testid="stAudioInput"] button {{
        background:#E8E4F3 !important;
        color:#2F2852 !important;
        border:1px solid #C8BEDF !important;
        box-shadow:none !important;
    }}
    [data-testid="stAudioInput"] button:hover {{
        background:#DCD5EF !important;
        border-color:#7650D8 !important;
    }}
    [data-testid="stFileUploaderDropzone"],
    [data-testid="stFileUploaderDropzone"] section,
    [data-testid="stFileUploaderDropzone"] > div,
    [data-testid="stFileUploaderDropzone"] [data-testid="stMarkdownContainer"] {{
        background:#F8FAFC !important; color:#111111 !important;
    }}
    [data-testid="stFileUploaderDropzone"] {{
        border:1px dashed #C4B5FD !important; border-radius:12px !important;
    }}
    [data-testid="stFileUploaderDropzone"] button {{
        background:#FFFFFF !important; color:#6540C2 !important;
        border:1px solid #D9CEF6 !important; border-radius:8px !important;
    }}
    [data-testid="stHorizontalBlock"]:has(.acp-workspace-panel-marker) {{
        gap:1rem; align-items:flex-start;
    }}
    div[data-testid="stColumn"]:has(.acp-workspace-panel-marker) {{
        background:#FFFFFF; border:1px solid #E5E7EB; border-radius:16px;
        padding:1rem; box-shadow:0 2px 10px rgba(17,17,17,.04);
    }}
    @media (max-width: 900px) {{
        div[data-testid="stColumn"]:has(.acp-workspace-panel-marker) {{
            padding:0.75rem;
        }}
    }}
    .block-container {{ max-width:1600px; padding:1.5rem 2rem 3rem !important; }}
    .acp-sidebar-brand {{ display:flex; align-items:center; gap:12px; padding:8px 4px 24px; color:#111111; font-size:14px; line-height:1.25; }}
    .acp-sidebar-brand strong, .acp-sidebar-user strong {{ display:block; font-size:13px; }}
    .acp-sidebar-brand small, .acp-sidebar-user small {{ display:block; color:#333333; font-size:11px; }}
    .acp-brand-mark {{ display:grid; place-items:center; width:34px; height:34px; border-radius:11px; background:#F0EBFC; color:#7650D8 !important; font-size:18px; }}
    .acp-sidebar-caption {{ margin:8px 8px 10px; color:#333333; font-size:10px; font-weight:700; letter-spacing:.09em; }}
    .acp-sidebar-spacer {{ height:20px; }}
    .acp-sidebar-user, .acp-topbar-profile {{ display:flex; align-items:center; gap:10px; min-width:0; color:#111111; }}
    .acp-user-avatar {{ display:grid; place-items:center; flex:0 0 34px; height:34px; border-radius:50%; background:#EAF1FD; color:#3478E5 !important; font-weight:700; }}
    .acp-topbar-profile {{ justify-content:flex-end; padding:4px 0; }}
    [data-testid="stHorizontalBlock"]:has(.acp-topbar-marker) {{
        align-items:center; background:#FFFFFF; border:1px solid #E5E7EB;
        border-radius:14px; box-shadow:0 2px 8px rgba(17,17,17,.04);
        padding:10px 16px; margin-bottom:18px;
    }}
    .acp-topbar-profile strong {{ display:block; font-size:12px; }}
    .acp-topbar-profile small {{ display:block; font-size:10px; color:#333333; }}
    .acp-topbar-title span {{ display:block; font-size:10px; letter-spacing:.08em; color:#333333; }}
    .acp-topbar-title strong {{ display:block; font-size:18px; color:#111111; }}
    [data-testid="stHorizontalBlock"]:has(.acp-auth-marker) > div[data-testid="stColumn"]:first-child,
    [data-testid="stHorizontalBlock"]:has(.acp-auth-marker) > div[data-testid="stColumn"]:nth-child(2) {{
        background:#FFFFFF !important; color:#111111 !important; border-color:#E5E7EB !important;
    }}
    [data-testid="stHorizontalBlock"]:has(.acp-auth-marker) > div[data-testid="stColumn"]:first-child {{
        background:
          radial-gradient(circle at 82% 18%, rgba(167,139,250,.32) 0 70px, transparent 72px),
          radial-gradient(circle at 16% 78%, rgba(52,120,229,.13) 0 95px, transparent 98px),
          linear-gradient(145deg, #F5F0FF 0%, #EEE9FB 55%, #EAF1FD 100%) !important;
    }}
    [data-testid="stHorizontalBlock"]:has(.acp-auth-marker) {{ border-radius:16px; overflow:hidden; }}
    [data-testid="stForm"] {{ margin:0; }}
    .acp-page-header {{ display:flex; justify-content:space-between; align-items:center; gap:16px; margin:14px 0 22px; }}
    .acp-page-title, .acp-page-header h1 {{ color:#111111 !important; }}
    .acp-card, [data-testid="stVerticalBlockBorderWrapper"] {{ border-radius:14px; border-color:#E5E7EB; box-shadow:0 2px 8px rgba(17,17,17,.04); }}
    [data-testid="stDataFrame"], [data-testid="stTable"] {{ max-width:100%; overflow-x:auto; }}
    [data-testid="stHorizontalBlock"] {{ min-width:0; }}
    @media (max-width:900px) {{ .block-container {{ padding:1.1rem 1.25rem 2rem !important; }} .acp-topbar-title strong {{ font-size:16px; }} }}
    @media (max-width:640px) {{
        header[data-testid="stHeader"] {{ height:44px !important; min-height:44px !important; max-height:44px !important; background:transparent !important; }}
        header[data-testid="stHeader"] [data-testid="stMainMenuButton"] {{ display:none !important; }}
        .block-container {{ padding:.6rem .85rem 1.5rem !important; }}
        [data-testid="stHorizontalBlock"]:has(.acp-topbar-marker) {{ padding:8px; gap:6px; }}
        .acp-topbar-profile {{ display:none; }}
        [data-testid="stHorizontalBlock"] {{ flex-wrap:wrap; }}
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{ min-width:min(100%, 240px); }}
        .acp-page-header {{ align-items:flex-start; }}
        [data-testid="stDataFrame"], [data-testid="stTable"] {{ font-size:.85rem; }}
    }}
    /* Some page modules use inline-muted text; keep the stated ink rule global. */
    [data-testid="stApp"] * {{ color:#111111 !important; }}
    .acp-brand-mark {{ color:#7650D8 !important; }}
    </style>
    """
