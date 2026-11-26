"""Helpers to keep the local Ollama service pointed at the project's H: models."""
from __future__ import annotations

import logging
import os
import subprocess
import time
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

VISION_MODEL_CANDIDATES = (
    "moondream",
    "llava",
    "bakllava",
    "qwen2.5vl",
    "qwen2.5-vl",
    "minicpm-v",
    "gemma3",
    "llama3.2-vision",
)


def project_models_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "models" / "ollama"


def available_vision_model_names() -> list[str]:
    """Vision model names whose manifests exist in the project models dir."""
    root = project_models_dir() / "manifests" / "registry.ollama.ai" / "library"
    if not root.exists():
        return []
    result: list[str] = []
    for candidate in VISION_MODEL_CANDIDATES:
        # Ollama stores manifests under library/<name>/<tag>; handle dashes vs dots.
        name_dir = candidate.replace(".", "").replace("-", "")
        for entry in root.iterdir():
            if entry.is_dir() and entry.name.lower().replace(".", "").replace("-", "") == name_dir:
                result.append(candidate)
                break
    return result


def restart_ollama_with_project_models(timeout: int = 20) -> bool:
    """Restart the Ollama service so it uses the project's H: models dir.

    Returns True if a vision model becomes available within ``timeout`` seconds.
    """
    if not os.path.exists(str(project_models_dir())):
        return False

    models_dir = str(project_models_dir())
    env = dict(os.environ)
    env["OLLAMA_MODELS"] = models_dir

    # Kill running ollama processes (Windows).
    try:
        subprocess.run(
            ["taskkill", "/F", "/IM", "ollama.exe"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            ["taskkill", "/F", "/IM", "ollama app.exe"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception as exc:
        logger.debug("taskkill failed: %s", exc)
    time.sleep(3)

    try:
        subprocess.Popen(
            ["ollama", "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except Exception as exc:
        logger.warning("Failed to start ollama: %s", exc)
        return False

    # Wait for the service to report a vision model.
    import urllib.request, json
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                names = [m.get("name", "").lower() for m in data.get("models", [])]
                if any(
                    any(cand in name for cand in VISION_MODEL_CANDIDATES)
                    for name in names
                ):
                    return True
        except Exception:
            pass
        time.sleep(1)
    return False


def ensure_vision_ready(llm) -> tuple[bool, str]:
    """Make sure a vision model is reachable. Try repair if missing.

    Returns (ok, message).
    """
    try:
        if llm.is_vision_available():
            return True, ""
    except Exception:
        pass

    if not available_vision_model_names():
        return False, (
            "No vision model is installed in the project models directory. "
            "Run `ollama pull moondream` with OLLAMA_MODELS set to the project path."
        )

    ok = restart_ollama_with_project_models()
    if not ok:
        return False, (
            "Could not restart Ollama with the project models. "
            "Please start Ollama manually with OLLAMA_MODELS pointed at the project's models/ollama folder."
        )
    try:
        if llm.is_vision_available():
            return True, ""
    except Exception:
        pass
    return False, "Vision model is still unavailable after restarting Ollama."
