"""Test environment defaults for local model paths.

The application loads ``.env`` before importing the embedding generator. Tests
do not run through ``app.py``, so mirror only the local E5 model path here.
Other ``.env`` values (notably vector paths) are intentionally not copied,
because configuration tests expect framework defaults.
"""

import os
from pathlib import Path

from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_config = dotenv_values(PROJECT_ROOT / ".env")
_e5_dir = _config.get("E5_MODEL_DIR")

if _e5_dir:
    resolved = Path(_e5_dir)
    if not resolved.is_absolute():
        resolved = PROJECT_ROOT / resolved
    if resolved.is_dir():
        os.environ.setdefault("E5_MODEL_DIR", str(resolved))
