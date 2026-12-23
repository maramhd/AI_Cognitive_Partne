"""Centralized configuration for the AI Cognitive Partner V2.

Reads existing environment variables (from ``.env`` and the OS environment)
without exposing secrets. Provides typed accessors so configuration is
consumed from a single place instead of scattered ``os.getenv()`` calls.
Application startup explicitly pins runtime caches and temporary files to the
project directory.
"""

import os
from pathlib import Path
from typing import Dict, Optional

from src.core.exceptions import ConfigurationError


# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
"""Project root directory (parent of ``src/``)."""


def project_root() -> Path:
    """Return the absolute project root path."""
    return _PROJECT_ROOT


# ---------------------------------------------------------------------------
# Data and storage directories
# ---------------------------------------------------------------------------

def data_dir() -> Path:
    """Return the data directory path.

    Reads ``ACP_DATA_DIR`` env var, falling back to ``./data`` relative
    to the project root.
    """
    return Path(os.getenv("ACP_DATA_DIR", str(_PROJECT_ROOT / "data"))).resolve()


def models_dir() -> Path:
    """Return the models directory path."""
    return Path(os.getenv("MODELS_DIR", str(_PROJECT_ROOT / "models"))).resolve()


def cache_dir() -> Path:
    """Return the cache directory path."""
    return Path(os.getenv("CACHE_DIR", str(_PROJECT_ROOT / "cache"))).resolve()


def temp_dir() -> Path:
    """Return the temp directory path."""
    return Path(os.getenv("TEMP_DIR", str(_PROJECT_ROOT / "temp"))).resolve()


def configure_project_runtime_paths(project_root: Optional[Path] = None) -> Dict[str, Path]:
    """Keep application caches and downloaded model files under the project root."""
    root = Path(project_root or _PROJECT_ROOT).resolve()
    paths = {
        "TEMP_DIR": root / "temp",
        "MODELS_DIR": root / "models",
        "CACHE_DIR": root / "cache",
        "HF_HOME": root / "cache" / "huggingface",
        "HF_HUB_CACHE": root / "cache" / "huggingface" / "hub",
        "TRANSFORMERS_CACHE": root / "cache" / "huggingface" / "transformers",
        "TORCH_HOME": root / "models" / "torch",
        "FASTEMBED_CACHE_PATH": root / "models" / "embeddings" / "fastembed",
        "OLLAMA_MODELS": root / "models" / "ollama",
    }
    for variable, path in paths.items():
        resolved = path.resolve()
        resolved.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(resolved)
        paths[variable] = resolved
    return paths


def logs_dir() -> Path:
    """Return the logs directory path."""
    return Path(os.getenv("LOGS_DIR", str(_PROJECT_ROOT / "logs"))).resolve()


def backups_dir() -> Path:
    """Return the backups directory path."""
    return Path(os.getenv("BACKUPS_DIR", str(_PROJECT_ROOT / "backups"))).resolve()


# ---------------------------------------------------------------------------
# Database paths
# ---------------------------------------------------------------------------

def production_db_path() -> str:
    """Return the production SQLite database path."""
    return str(data_dir() / "local_memory.db")


def production_faiss_path() -> str:
    """Return the production FAISS index path."""
    return str(data_dir() / "faiss_index.bin")


def vector_index_path() -> str:
    """Return the FAISS index path from env or default."""
    return os.getenv("VECTOR_INDEX_PATH", production_faiss_path())


def vector_metadata_db() -> str:
    """Return the vector metadata database path from env or default."""
    return os.getenv("VECTOR_METADATA_DB", production_db_path())


# ---------------------------------------------------------------------------
# LLM configuration
# ---------------------------------------------------------------------------

def llm_model() -> str:
    """Return the local LLM model name."""
    return os.getenv("LOCAL_LLM_MODEL", "qwen3:1.7b")


def ollama_host() -> str:
    """Return the Ollama host URL."""
    return os.getenv("OLLAMA_HOST", "http://localhost:11434")


def ollama_request_timeout() -> int:
    """Return the Ollama request timeout in seconds."""
    return int(os.getenv("OLLAMA_REQUEST_TIMEOUT", "120"))


def llm_max_tokens() -> int:
    """Return the default max tokens for LLM generation."""
    return int(os.getenv("LOCAL_LLM_MAX_TOKENS", "2048"))


def llm_temperature() -> float:
    """Return the default temperature for LLM generation."""
    return float(os.getenv("LOCAL_LLM_TEMPERATURE", "0.1"))


def llm_concurrent_requests() -> int:
    """Return the max concurrent LLM requests."""
    return int(os.getenv("LOCAL_LLM_CONCURRENT_REQUESTS", "1"))


def llm_device() -> str:
    """Return the LLM device (cpu/cuda)."""
    return os.getenv("LOCAL_LLM_DEVICE", "cpu")


# ---------------------------------------------------------------------------
# Embedding configuration
# ---------------------------------------------------------------------------

def embedding_model() -> str:
    """Return the embedding model name."""
    return os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")


def embedding_dimension() -> int:
    """Return the embedding vector dimension."""
    return int(os.getenv("EMBEDDING_DIMENSION", "384"))


def e5_model_dir() -> str:
    """Return the E5 model directory path."""
    return os.getenv(
        "E5_MODEL_DIR",
        str(_PROJECT_ROOT / "models" / "embeddings" / "multilingual-e5-small"),
    )


# ---------------------------------------------------------------------------
# Hugging Face / Transformers cache
# ---------------------------------------------------------------------------

def hf_home() -> Optional[str]:
    """Return the HF_HOME cache path, or None if not set."""
    return os.getenv("HF_HOME")


def hf_hub_cache() -> str:
    """Return the Hugging Face Hub cache path, anchored to the project if relative."""
    cache = os.getenv("HF_HUB_CACHE")
    if cache:
        cache_path = Path(cache)
        if not cache_path.is_absolute():
            cache_path = _PROJECT_ROOT / cache_path
        return str(cache_path.resolve())

    home = Path(hf_home()) if hf_home() else _PROJECT_ROOT / "cache" / "huggingface"
    if not home.is_absolute():
        home = _PROJECT_ROOT / home
    return str((home / "hub").resolve())


def torch_home() -> Optional[str]:
    """Return the TORCH_HOME cache path, or None if not set."""
    return os.getenv("TORCH_HOME")


def transformers_cache() -> Optional[str]:
    """Return the TRANSFORMERS_CACHE path, or None if not set."""
    return os.getenv("TRANSFORMERS_CACHE")


def fastembed_cache() -> Optional[str]:
    """Return the FASTEMBED_CACHE path, or None if not set."""
    return os.getenv("FASTEMBED_CACHE")


# ---------------------------------------------------------------------------
# Security
# ---------------------------------------------------------------------------

def max_file_size_mb() -> int:
    """Return the maximum allowed file size in MB."""
    return int(os.getenv("MAX_FILE_SIZE_MB", "50"))


# ---------------------------------------------------------------------------
# Optional feature keys (read-only, never expose values in logs)
# ---------------------------------------------------------------------------

def assemblyai_api_key() -> Optional[str]:
    """Return the AssemblyAI API key if configured."""
    return os.getenv("ASSEMBLYAI_API_KEY") or None


def firecrawl_api_key() -> Optional[str]:
    """Return the Firecrawl API key if configured."""
    return os.getenv("FIRECRAWL_API_KEY") or None


def zep_api_key() -> Optional[str]:
    """Return the Zep API key if configured."""
    return os.getenv("ZEP_API_KEY") or None


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

def app_name() -> str:
    """Return the application name."""
    return "AI Cognitive Partner V2"


def app_version() -> str:
    """Return the application version."""
    return "2.0.0"


def log_level() -> str:
    """Return the configured logging level."""
    return os.getenv("ACP_LOG_LEVEL", "INFO")


def log_file() -> Optional[str]:
    """Return the configured log file path, or None."""
    return os.getenv("ACP_LOG_FILE")


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate() -> None:
    """Validate that required configuration is present.

    Raises:
        ConfigurationError: If a required setting is missing or invalid.
    """
    errors = []

    # Validate embedding dimension is positive
    try:
        dim = embedding_dimension()
        if dim <= 0:
            errors.append("EMBEDDING_DIMENSION must be a positive integer")
    except (TypeError, ValueError):
        errors.append("EMBEDDING_DIMENSION must be a valid integer")

    # Validate LLM max tokens is positive
    try:
        tokens = llm_max_tokens()
        if tokens <= 0:
            errors.append("LOCAL_LLM_MAX_TOKENS must be a positive integer")
    except (TypeError, ValueError):
        errors.append("LOCAL_LLM_MAX_TOKENS must be a valid integer")

    # Validate file size is positive
    try:
        size = max_file_size_mb()
        if size <= 0:
            errors.append("MAX_FILE_SIZE_MB must be a positive integer")
    except (TypeError, ValueError):
        errors.append("MAX_FILE_SIZE_MB must be a valid integer")

    if errors:
        raise ConfigurationError(
            "Configuration validation failed: " + "; ".join(errors),
            code="config_validation_failed",
        )


# ---------------------------------------------------------------------------
# Summary (safe for logging — no secrets)
# ---------------------------------------------------------------------------

def summary() -> dict:
    """Return a safe configuration summary for diagnostics.

    Excludes all secrets and API keys. Safe to include in log output.
    """
    return {
        "app": app_name(),
        "version": app_version(),
        "data_dir": str(data_dir()),
        "models_dir": str(models_dir()),
        "cache_dir": str(cache_dir()),
        "logs_dir": str(logs_dir()),
        "vector_index_path": vector_index_path(),
        "vector_metadata_db": vector_metadata_db(),
        "llm_model": llm_model(),
        "ollama_host": ollama_host(),
        "embedding_model": embedding_model(),
        "embedding_dimension": embedding_dimension(),
        "max_file_size_mb": max_file_size_mb(),
        "log_level": log_level(),
        "hf_cache_configured": hf_home() is not None,
        "zep_configured": zep_api_key() is not None,
    }
