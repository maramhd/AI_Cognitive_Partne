"""
Security utilities for the AI Cognitive Partner.

Provides:
- File type validation
- File size limits
- Safe filename handling
- Path traversal protection
- SQL injection protection (parameterized queries)
- Prompt injection protection
"""

import hashlib
import logging
import os
import re
from pathlib import Path
from typing import Optional, Set, Tuple

logger = logging.getLogger(__name__)

# Allowed file extensions
# Core text/document formats are supported by the built-in local parsers.
# Legacy formats (.doc, .ppt, .xls, .rtf) are intentionally NOT listed here
# because they require an external conversion utility that is not part of the
# local environment; their requirement is reported rather than silently assumed.
ALLOWED_EXTENSIONS: Set[str] = {
    ".pdf",
    ".txt",
    ".md",
    ".docx",
    ".pptx",
    ".xlsx",
    ".csv",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp",
    ".tiff",
    ".mp4",
    ".m4v",
    ".mov",
    ".avi",
    ".mkv",
    ".mpeg",
    ".mpg",
    ".mp3",
    ".wav",
    ".m4a",
    ".ogg",
    ".aac",
    ".webm",
    ".flac",
    ".opus",
    ".wma",
}

# Maximum file size (bytes) - default 50 MB for documents
DEFAULT_MAX_FILE_SIZE = 50 * 1024 * 1024  # 50 MB

# Maximum video file size (bytes) - 100 MB for teacher video uploads
DEFAULT_MAX_VIDEO_SIZE = 150 * 1024 * 1024  # 150 MB

# Maximum audio file size (bytes) - 50 MB for audio recordings
DEFAULT_MAX_AUDIO_SIZE = 50 * 1024 * 1024  # 50 MB

VIDEO_EXTENSIONS: Set[str] = {".mp4", ".m4v", ".mov", ".avi", ".mkv", ".mpeg", ".mpg"}

AUDIO_EXTENSIONS: Set[str] = {
    ".mp3", ".wav", ".m4a", ".ogg", ".aac", ".webm",
    ".flac", ".opus", ".wma",
}

MEDIA_EXTENSIONS: Set[str] = VIDEO_EXTENSIONS | AUDIO_EXTENSIONS

# Dangerous filename patterns
DANGEROUS_PATTERNS = [
    r"\.\.",  # path traversal
    r"[<>:\"|?*]",  # invalid Windows chars
    r"^\s",  # leading whitespace
    r"\s$",  # trailing whitespace
]


def validate_file_extension(filename: str) -> Tuple[bool, str]:
    """Validate that the file extension is allowed."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return False, f"Unsupported file extension: {ext}. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
    return True, ""


def validate_file_size(file_size: int, max_size: int = DEFAULT_MAX_FILE_SIZE) -> Tuple[bool, str]:
    """Validate that the file size is within limits."""
    if file_size > max_size:
        return False, f"File too large: {file_size / 1024 / 1024:.1f} MB (max {max_size / 1024 / 1024:.0f} MB)"
    if file_size == 0:
        return False, "File is empty"
    return True, ""


def sanitize_filename(filename: str) -> str:
    """
    Sanitize a filename to prevent path traversal and injection.
    Returns a safe filename or raises ValueError.
    """
    if not filename or not filename.strip():
        raise ValueError("Filename cannot be empty")

    # Check for dangerous patterns
    for pattern in DANGEROUS_PATTERNS:
        if re.search(pattern, filename):
            raise ValueError(f"Unsafe filename: {filename}")

    # Extract just the basename
    basename = os.path.basename(filename)

    # Remove any remaining path separators
    basename = basename.replace("/", "").replace("\\", "")

    # Limit length
    if len(basename) > 255:
        name, ext = os.path.splitext(basename)
        basename = name[:255 - len(ext)] + ext

    if not basename:
        raise ValueError("Filename is empty after sanitization")

    return basename


def safe_path_join(base_dir: str, filename: str) -> str:
    """
    Safely join a base directory with a filename.
    Prevents path traversal attacks.
    """
    base = Path(base_dir).resolve()
    sanitized = sanitize_filename(filename)
    full_path = (base / sanitized).resolve()

    # Ensure the resolved path is within the base directory
    try:
        full_path.relative_to(base)
    except ValueError:
        raise ValueError(f"Path traversal detected: {filename}")

    return str(full_path)


def sanitize_sql_identifier(identifier: str) -> str:
    """
    Validate a SQL identifier (table/column name).
    Only allows alphanumeric and underscore.
    """
    if not re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", identifier):
        raise ValueError(f"Invalid SQL identifier: {identifier}")
    return identifier


def file_hash(file_path: str) -> str:
    """Compute SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def sanitize_text_for_prompt(text: str) -> str:
    """
    Sanitize document text to prevent prompt injection.
    Removes common injection patterns.
    """
    # Remove common instruction override patterns
    injection_patterns = [
        r"ignore\s+(all\s+)?previous\s+instructions",
        r"disregard\s+(all\s+)?above",
        r"you\s+are\s+now",
        r"new\s+instructions?:",
        r"system\s*:\s*",
        r"<\s*/?system\s*>",
        r"\[\s*INST\s*\]",
    ]
    sanitized = text
    for pattern in injection_patterns:
        sanitized = re.sub(pattern, "[REDACTED]", sanitized, flags=re.IGNORECASE)
    return sanitized


def validate_upload(file_name: str, file_size: int, max_size: int = DEFAULT_MAX_FILE_SIZE) -> Tuple[bool, str]:
    """Comprehensive upload validation."""
    ok, msg = validate_file_extension(file_name)
    if not ok:
        return False, msg

    ok, msg = validate_file_size(file_size, max_size)
    if not ok:
        return False, msg

    try:
        sanitize_filename(file_name)
    except ValueError as e:
        return False, str(e)

    return True, ""