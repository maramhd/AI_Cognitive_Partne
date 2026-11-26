"""
Tests for src.core.config — centralized configuration.

These tests verify that configuration values are read correctly from
environment variables with sensible defaults. No production data is touched.
"""

import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

from src.core.config import (
    app_name,
    app_version,
    data_dir,
    embedding_dimension,
    llm_max_tokens,
    llm_model,
    max_file_size_mb,
    ollama_host,
    production_db_path,
    production_faiss_path,
    vector_index_path,
    vector_metadata_db,
    validate,
    log_level,
)


def test_app_name():
    assert app_name() == "AI Cognitive Partner V2"
    print("PASS: test_app_name")


def test_app_version():
    assert app_version() == "2.0.0"
    print("PASS: test_app_version")


def test_default_llm_model():
    assert llm_model() == "qwen3:1.7b"
    print("PASS: test_default_llm_model")


def test_default_embedding_dimension():
    assert embedding_dimension() == 384
    print("PASS: test_default_embedding_dimension")


def test_default_llm_max_tokens():
    assert llm_max_tokens() == 2048
    print("PASS: test_default_llm_max_tokens")


def test_default_max_file_size_mb():
    assert max_file_size_mb() == 50
    print("PASS: test_default_max_file_size_mb")


def test_default_ollama_host():
    assert ollama_host() == "http://localhost:11434"
    print("PASS: test_default_ollama_host")


def test_production_db_path():
    path = production_db_path()
    assert path.endswith(os.path.join("data", "local_memory.db"))
    print("PASS: test_production_db_path")


def test_production_faiss_path():
    path = production_faiss_path()
    assert path.endswith(os.path.join("data", "faiss_index.bin"))
    print("PASS: test_production_faiss_path")


def test_vector_index_path_defaults_to_production():
    assert vector_index_path() == production_faiss_path()
    print("PASS: test_vector_index_path_defaults_to_production")


def test_vector_metadata_db_defaults_to_production():
    assert vector_metadata_db() == production_db_path()
    print("PASS: test_vector_metadata_db_defaults_to_production")


def test_validate_passes_with_defaults():
    """Validation should pass with default configuration."""
    try:
        validate()
        print("PASS: test_validate_passes_with_defaults")
    except Exception as exc:
        print(f"FAIL: test_validate_passes_with_defaults - {exc}")
        raise


def test_data_dir_returns_path():
    d = data_dir()
    assert str(d).endswith("data") or str(d).endswith("data\\")
    print("PASS: test_data_dir_returns_path")


def test_log_level_default():
    level = log_level()
    assert level in ("DEBUG", "INFO", "WARNING", "ERROR")
    print("PASS: test_log_level_default")


def run_all_tests():
    tests = [
        test_app_name,
        test_app_version,
        test_default_llm_model,
        test_default_embedding_dimension,
        test_default_llm_max_tokens,
        test_default_max_file_size_mb,
        test_default_ollama_host,
        test_production_db_path,
        test_production_faiss_path,
        test_vector_index_path_defaults_to_production,
        test_vector_metadata_db_defaults_to_production,
        test_validate_passes_with_defaults,
        test_data_dir_returns_path,
        test_log_level_default,
    ]
    passed = 0
    failed = 0
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as exc:
            print(f"FAIL: {test.__name__} - {exc}")
            failed += 1
    print(f"\nResults: {passed} passed, {failed} failed out of {len(tests)} tests")
    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
