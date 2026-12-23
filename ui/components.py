"""Reusable UI components for the AI Cognitive Partner Platform.

Components render Streamlit primitives wrapped in design-system CSS classes
so every screen shares consistent colors, typography, spacing, and behavior.
Business logic stays out of this module; components are pure presentation.
"""

import html
from typing import List, Optional
from uuid import uuid4

import streamlit as st
import streamlit.components.v1 as components

from ui.design_tokens import (
    COLOR_PRIMARY,
    COLOR_SECONDARY,
    COLOR_TEXT_PRIMARY,
    COLOR_TEXT_SECONDARY,
    FONT_WEIGHT_BOLD,
    FONT_WEIGHT_MEDIUM,
    TEXT_SM,
    design_system_css,
)


def inject_design_system() -> None:
    """Inject the global design-system CSS once per app run."""
    st.markdown(design_system_css(), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Layout primitives
# ---------------------------------------------------------------------------

def page_container() -> None:
    """Keep the page content inside Streamlit's main block container."""


def page_close() -> None:
    """Retained for page-renderer compatibility."""


def section() -> None:
    """Retained for page-renderer compatibility."""


def section_close() -> None:
    """Retained for page-renderer compatibility."""


def card(borderless: bool = False, padded_lg: bool = False):
    """Context-managed card surface."""
    return st.container(
        border=not borderless,
        key=f"acp-card-{'lg-' if padded_lg else ''}{uuid4().hex}",
    )


# ---------------------------------------------------------------------------
# Typography
# ---------------------------------------------------------------------------

def heading(text: str, level: int = 1, **kwargs) -> None:
    """Render a section heading with design-system typography."""
    tag = f"h{level}"
    classes = "acp-text-primary acp-font-semibold acp-line-tight"
    size_map = {1: "acp-text-3xl", 2: "acp-text-2xl", 3: "acp-text-xl", 4: "acp-text-lg"}
    classes += " " + size_map.get(level, "acp-text-xl")
    st.markdown(f"<{tag} class='{classes}'>{text}</{tag}>", unsafe_allow_html=True, **kwargs)


def subheading(text: str, **kwargs) -> None:
    st.markdown(
        f"<p class='acp-text-lg acp-font-semibold acp-text-primary acp-line-tight'>{text}</p>",
        unsafe_allow_html=True,
        **kwargs,
    )


def body(text: str, reading: bool = False, **kwargs) -> None:
    cls = "acp-font-reading" if reading else ""
    st.markdown(
        f"<p class='{cls} acp-text-base acp-line-relaxed acp-text-primary'>{text}</p>",
        unsafe_allow_html=True,
        **kwargs,
    )


def caption(text: str, **kwargs) -> None:
    st.markdown(
        f"<p class='acp-text-xs acp-text-secondary'>{text}</p>",
        unsafe_allow_html=True,
        **kwargs,
    )


def label(text: str, helper: Optional[str] = None) -> None:
    st.markdown(f"<label class='acp-label'>{text}</label>", unsafe_allow_html=True)
    if helper:
        st.markdown(f"<p class='acp-helper'>{helper}</p>", unsafe_allow_html=True)


def divider() -> None:
    st.markdown('<hr class="acp-divider">', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Badges / status
# ---------------------------------------------------------------------------

def badge(text: str, variant: str = "outline") -> None:
    """Render a status/informational badge."""
    st.markdown(badge_markup(text, variant), unsafe_allow_html=True)


def badge_markup(text: str, variant: str = "outline") -> str:
    """Return escaped badge markup for table cells and other HTML renderers."""
    valid = {"primary", "secondary", "attention", "critical", "success", "outline"}
    v = variant if variant in valid else "outline"
    return f"<span class='acp-badge acp-badge--{v}'>{html.escape(str(text))}</span>"


def status_pill(text: str, variant: str = "info") -> None:
    valid = {"success", "info", "warning", "critical"}
    v = variant if variant in valid else "info"
    st.markdown(
        f"<span class='acp-status-pill acp-status-pill--{v}'>{text}</span>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Buttons
# ---------------------------------------------------------------------------

def button(
    label: str,
    key: Optional[str] = None,
    variant: str = "primary",
    full_width: bool = False,
    disabled: bool = False,
    help_text: Optional[str] = None,
) -> bool:
    """Styled text button. Returns True when clicked."""
    kind = "primary" if variant == "primary" else "secondary"
    return st.button(
        label,
        key=key,
        type=kind,
        use_container_width=full_width,
        disabled=disabled,
        help=help_text,
    )


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def text_input(
    label_text: str,
    key: str,
    value: str = "",
    placeholder: Optional[str] = None,
    disabled: bool = False,
    helper: Optional[str] = None,
) -> str:
    """Render a labeled text input. `label_text` avoids shadowing `label()`."""
    label(label_text, helper=helper)
    return st.text_input(
        label_text,
        value=value,
        placeholder=placeholder,
        key=key,
        disabled=disabled,
        label_visibility="collapsed",
    )


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def table(headers: List[str], rows: List[List[str]], key_prefix: str = "tbl") -> None:
    """Render a simple design-system HTML table."""
    thead = "".join(f"<th>{h}</th>" for h in headers)
    tbody = ""
    for row_idx, row in enumerate(rows):
        cells = "".join(f"<td>{cell}</td>" for cell in row)
        tbody += f"<tr>{cells}</tr>"
    st.markdown(
        f"<table class='acp-table'><thead><tr>{thead}</tr></thead><tbody>{tbody}</tbody></table>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Empty state
# ---------------------------------------------------------------------------

def empty_state(title: str, message: str) -> None:
    """Render an empty state with title and message only."""
    st.markdown(
        f"""
        <div class="acp-empty-state">
            <div class="acp-empty-state__title">{title}</div>
            <p class="acp-text-sm">{message}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Page header / navigation shell
# ---------------------------------------------------------------------------

def page_header(title: str, subtitle: str = "", actions=None) -> None:
    """Render a consistent page header with optional trailing actions."""
    actions_html = ""
    if actions:
        actions_html = '<div style="display:flex;gap:8px;">' + actions + "</div>"
    st.markdown(
        f"""
        <div class="acp-page-header">
            <div>
                <h1 class="acp-page-title">{title}</h1>
                {f"<p class='acp-page-subtitle'>{subtitle}</p>" if subtitle else ""}
            </div>
            {actions_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def nav_item(label: str, active: bool = False, key: Optional[str] = None) -> bool:
    """Render a navigation list item. Returns True when clicked."""
    kind = "primary" if active else "secondary"
    return st.button(
        label,
        key=key,
        type=kind,
        use_container_width=True,
        help=label,
    )


def nav_section(title: str) -> None:
    st.markdown(f"<div class='acp-nav-section'>{title}</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Callout / notice
# ---------------------------------------------------------------------------

def notice(text: str, variant: str = "info") -> None:
    color_map = {
        "info": COLOR_SECONDARY,
        "success": COLOR_PRIMARY,
        "warning": "#FFDDD2",
        "critical": COLOR_PRIMARY,
    }
    color = color_map.get(variant, COLOR_SECONDARY)
    st.markdown(
        f"""
        <div style="background:rgba({_hex_to_rgb(color)},0.1);border-left:3px solid {color};
            padding:{SPACE_3} {SPACE_4};border-radius:0 {BORDER_RADIUS_MD} {BORDER_RADIUS_MD} 0;
            color:var(--acp-text);font-size:{TEXT_SM};margin:{SPACE_4} 0;">
            {text}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _hex_to_rgb(hex_color: str) -> str:
    hex_color = hex_color.lstrip("#")
    return f"{int(hex_color[0:2], 16)}, {int(hex_color[2:4], 16)}, {int(hex_color[4:6], 16)}"


# Expose spacing for callers that need raw values
SPACE_2 = "0.5rem"
SPACE_3 = "0.75rem"
SPACE_4 = "1rem"
SPACE_6 = "1.5rem"
SPACE_8 = "2rem"
SPACE_12 = "3rem"
BORDER_RADIUS_MD = "8px"


# ---------------------------------------------------------------------------
# Toast notifications
# ---------------------------------------------------------------------------

def toast(
    message: Optional[str] = None,
    variant: str = "info",
    duration_seconds: float = 5.0,
) -> None:
    """Render a toast notification.

    Toasts are accumulated in session state under ``acp_toasts`` and rendered
    by :func:`render_toasts`. Each call appends a new toast item.

    Args:
        message: The toast text. If None, only the container is rendered.
        variant: One of "success", "info", "warning", "critical".
        duration_seconds: How long the toast remains visible.
    """
    if message is None:
        # Render the toast container + any pending toasts
        _render_toasts()
        return

    st.session_state.setdefault("acp_toasts", [])
    st.session_state["acp_toasts"].append({
        "message": message,
        "variant": variant,
        "duration_seconds": duration_seconds,
        "id": str(uuid4()),
    })


def render_toasts() -> None:
    """Render all pending toast notifications and clear them."""
    toasts = st.session_state.pop("acp_toasts", [])
    if not toasts:
        return
    st.markdown('<div class="acp-toast">', unsafe_allow_html=True)
    for t in toasts:
        variant_class = f"acp-toast-item--{t['variant']}"
        st.markdown(
            f"""
            <div class="acp-toast-item {variant_class}" role="alert">
                <div style="font-size:0.875rem;font-weight:{FONT_WEIGHT_MEDIUM};color:var(--acp-text);">
                    {t['message']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown('</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Audio Recorder Component (NotebookLM-style browser recording)
# ---------------------------------------------------------------------------

AUDIO_RECORDER_HTML = """
<div id="acp-audio-recorder-{key}" class="acp-audio-recorder{recording_class}" role="region" aria-label="Audio recorder">
  <div style="display:flex;flex-direction:column;align-items:center;gap:12px;">
    <div id="acp-recorder-status-{key}" style="font-size:0.875rem;font-weight:600;color:var(--acp-text);">
      {status_text}
    </div>
    <div id="acp-recorder-timer-{key}" style="font-family:var(--acp-font-mono);font-size:1.125rem;color:var(--acp-text-secondary);font-weight:600;">00:00</div>
    <div class="acp-audio-waveform" id="acp-recorder-waveform-{key}" style="display:none;">
      <div style="animation-delay:0s;"></div>
      <div style="animation-delay:0.1s;"></div>
      <div style="animation-delay:0.2s;"></div>
      <div style="animation-delay:0.3s;"></div>
      <div style="animation-delay:0.4s;"></div>
    </div>
    <div style="display:flex;gap:10px;">
      <button id="acp-recorder-btn-{key}" class="acp-recorder-btn{' acp-recorder-btn--recording' if isRecording else ''}" type="button">
        <span id="acp-recorder-btn-icon-{key}">{btn_icon}</span>
        <span id="acp-recorder-btn-label-{key}">{btn_label}</span>
      </button>
      <button id="acp-recorder-stop-{key}" class="acp-recorder-btn acp-recorder-btn--stop" type="button" style="display:none;">
        <span>⏹</span>
      </button>
    </div>
    <div id="acp-recorder-hint-{key}" style="font-size:0.75rem;color:var(--acp-text-muted);">{hint_text}</div>
  </div>
  <input type="file" id="acp-recorder-file-{key}" style="display:none;" accept="audio/*">
</div>
<script>
(function(){{
  const container = document.getElementById('acp-audio-recorder-{key}');
  const statusEl = document.getElementById('acp-recorder-status-{key}');
  const timerEl = document.getElementById('acp-recorder-timer-{key}');
  const waveformEl = document.getElementById('acp-recorder-waveform-{key}');
  const btn = document.getElementById('acp-recorder-btn-{key}');
  const btnIcon = document.getElementById('acp-recorder-btn-icon-{key}');
  const btnLabel = document.getElementById('acp-recorder-btn-label-{key}');
  const stopBtn = document.getElementById('acp-recorder-stop-{key}');
  const hintEl = document.getElementById('acp-recorder-hint-{key}');
  const fileInput = document.getElementById('acp-recorder-file-{key}');

  let mediaRecorder = null;
  let chunks = [];
  let startTime = null;
  let timerInterval = null;
  let stream = null;

  function formatTime(seconds){{
    const m = Math.floor(seconds / 60);
    const s = Math.floor(seconds % 60);
    return String(m).padStart(2,'0') + ':' + String(s).padStart(2,'0');
  }}

  function updateTimer(){{
    if (!startTime) return;
    const now = Date.now();
    const elapsed = Math.floor((now - startTime) / 1000);
    timerEl.textContent = formatTime(elapsed);
  }}

  async function startRecording(){{
    try {{
      stream = await navigator.mediaDevices.getUserMedia({{ audio: true }});
      mediaRecorder = new MediaRecorder(stream, {{ mimeType: 'audio/webm;codecs=opus' }});
      chunks = [];
      mediaRecorder.ondataavailable = e => {{ if (e.data.size > 0) chunks.push(e.data); }};
      mediaRecorder.onstop = async () => {{
        const blob = new Blob(chunks, {{ type: 'audio/webm' }});
        const url = URL.createObjectURL(blob);
        fileInput.files = null;
        const dt = new DataTransfer();
        dt.items.add(new File([blob], 'recording.webm', {{ type: 'audio/webm' }}));
        fileInput.files = dt.files;
        // Notify Streamlit via custom event
        window.parent.postMessage({{ type: 'acp-audio-recorded', key: '{key}', name: 'recording.webm', size: blob.size }}, '*');
      }};
      mediaRecorder.start();
      startTime = Date.now();
      timerInterval = setInterval(updateTimer, 1000);
      document.getElementById('acp-audio-recorder-{key}').classList.add('acp-audio-recorder--recording');
      waveformEl.style.display = 'flex';
      btn.classList.add('acp-recorder-btn--recording');
      btnIcon.textContent = '⏺';
      btnLabel.textContent = 'Recording...';
      stopBtn.style.display = 'flex';
      statusEl.textContent = 'Recording in progress...';
      hintEl.textContent = 'Click stop to finish the recording and save the file.';
    }} catch (err) {{
      statusEl.textContent = 'Microphone access failed: ' + err.message;
      statusEl.style.color = 'var(--acp-critical)';
    }}
  }}

  function stopRecording(){{
    if (mediaRecorder && mediaRecorder.state !== 'inactive') mediaRecorder.stop();
    if (stream) {{
      stream.getTracks().forEach(t => t.stop());
      stream = null;
    }}
    clearInterval(timerInterval);
    timerInterval = null;
    startTime = null;
    document.getElementById('acp-audio-recorder-{key}').classList.remove('acp-audio-recorder--recording');
    waveformEl.style.display = 'none';
    btn.classList.remove('acp-recorder-btn--recording');
    btnIcon.textContent = '🎙';
    btnLabel.textContent = 'Start audio recording';
    stopBtn.style.display = 'none';
    statusEl.textContent = 'Recording saved';
    hintEl.textContent = 'The recording file is ready to upload.';
  }}

  btn.addEventListener('click', () => {{
    if (mediaRecorder && mediaRecorder.state !== 'inactive') {{
      stopRecording();
    }} else {{
      startRecording();
    }}
  }});

  stopBtn.addEventListener('click', stopRecording);

  // Initialize UI
  btnIcon.textContent = '{{btn_icon}}';
  btnLabel.textContent = '{{btn_label}}';
  statusEl.textContent = '{{status_text}}';
  hintEl.textContent = '{{hint_text}}';
}})();
</script>
<style>
#acp-audio-recorder-{key} {{
  border: 2px dashed var(--acp-border);
  border-radius: var(--acp-radius-lg);
  padding: 24px;
  text-align: center;
  background: var(--acp-surface);
  transition: all var(--acp-transition-fast);
}}
#acp-audio-recorder-{key}:hover {{
  border-color: var(--acp-primary);
  background: var(--acp-primary-muted);
}}
#acp-audio-recorder-{key}.acp-audio-recorder--recording {{
  border-color: var(--acp-critical);
  background: #FEF2F2;
  animation: acp-pulse-{key} 2s infinite;
}}
@keyframes acp-pulse-{key} {{
  0%, 100% {{ opacity: 1; }}
  50% {{ opacity: 0.7; }}
}}
.acp-recorder-btn {{
  width: 56px;
  height: 56px;
  border-radius: 50%;
  border: none;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 1.5rem;
  cursor: pointer;
  transition: all var(--acp-transition-fast);
  box-shadow: var(--acp-shadow);
}}
.acp-recorder-btn:hover {{
  transform: scale(1.05);
  box-shadow: var(--acp-shadow-md);
}}
.acp-recorder-btn--recording {{
  background: var(--acp-critical);
  color: white;
}}
.acp-recorder-btn--stop {{
  background: var(--acp-surface);
  color: var(--acp-text);
  border: 1px solid var(--acp-border);
}}
.acp-recorder-btn--stop:hover {{
  background: var(--acp-border-light);
}}
</style>
"""


def audio_recorder_component(
    key: str = "audio_recorder",
    is_recording: bool = False,
) -> bool:
    """Render an audio recorder using Streamlit's native audio input.

    Uses ``st.audio_input`` which is the reliable, supported way to capture
    microphone audio in Streamlit. When the user finishes recording, the
    audio bytes are stored in session state under ``acp_pending_audio_<key>``
    and this function returns True so the caller can persist the recording.

    Args:
        key: Unique key for the widget and session-state namespace.
        is_recording: Kept for backward compatibility; ``st.audio_input``
            manages its own recording state.

    Returns:
        True when a new recording is available in session state.
    """
    import hashlib

    recorded = st.audio_input(
        label="Record audio note",
        key=f"acp_audio_input_{key}",
        help="Record a voice note using your microphone.",
    )

    if recorded is None:
        return False

    try:
        content = recorded.read()
    except Exception:
        content = recorded.getvalue() if hasattr(recorded, "getvalue") else b""
    if not content:
        return False

    digest = hashlib.sha256(content).hexdigest()
    if st.session_state.get(f"acp_last_audio_{key}") == digest:
        # Same bytes already handed over on a previous run; do not re-store.
        return False

    st.session_state[f"acp_pending_audio_{key}"] = {
        "name": getattr(recorded, "name", f"recording_{key}.webm"),
        "content": content,
        "mime_type": getattr(recorded, "type", "audio/webm"),
        "duration_seconds": None,
    }
    st.session_state[f"acp_last_audio_{key}"] = digest
    return True


def audio_player_component(
    audio_bytes: bytes,
    filename: str = "audio",
    key: str = "audio_player",
) -> None:
    """Render an audio player for a stored audio file."""
    import base64
    b64 = base64.b64encode(audio_bytes).decode("utf-8")
    st.markdown(
        f"""
        <div class="acp-audio-player">
          <audio controls style="width:100%;height:44px;border-radius:8px;">
            <source src="data:audio/webm;base64,{b64}" type="audio/webm">
            We cannot play audio in this browser.
          </audio>
          <div style="margin-top:8px;font-size:0.8125rem;color:var(--acp-text-secondary);">{filename}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Enhanced cards
# ---------------------------------------------------------------------------

def metric_card(
    title: str,
    value: str,
    subtitle: Optional[str] = None,
    variant: str = "primary",
    key: Optional[str] = None,
) -> None:
    """Render a metric/stat card with hover effect."""
    color_map = {
        "primary": "var(--acp-primary)",
        "secondary": "var(--acp-secondary)",
        "success": "var(--acp-success)",
        "warning": "var(--acp-attention)",
        "critical": "var(--acp-critical)",
    }
    accent = color_map.get(variant, "var(--acp-primary)")
    st.markdown(
        f"""
        <div class="acp-card acp-card--hover" style="border-top:4px solid {accent};">
          <div style="display:flex;justify-content:space-between;align-items:flex-start;">
            <div>
              <div class="acp-text-xs acp-text-muted" style="text-transform:uppercase;letter-spacing:0.05em;">{title}</div>
              <div style="font-size:2rem;font-weight:{FONT_WEIGHT_BOLD};color:var(--acp-text);margin-top:4px;">{value}</div>
              {f"<div class='acp-text-xs acp-text-muted' style='margin-top:4px;'>{subtitle}</div>" if subtitle else ""}
            </div>
            <div style="width:36px;height:36px;background:{accent}22;border-radius:8px;display:flex;align-items:center;justify-content:center;color:{accent};">
              ◆
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
