import sys
from types import SimpleNamespace

from src.audio_processing.audio_processor import AudioProcessor


def test_audio_whisper_uses_configured_huggingface_cache(tmp_path, monkeypatch):
    cache_path = tmp_path / "huggingface" / "hub"
    calls = []

    def fake_whisper_model(*args, **kwargs):
        calls.append((args, kwargs))
        return object()

    monkeypatch.setenv("HF_HUB_CACHE", str(cache_path))
    monkeypatch.setitem(
        sys.modules,
        "faster_whisper",
        SimpleNamespace(WhisperModel=fake_whisper_model),
    )

    model = AudioProcessor()._get_whisper_model()

    assert model is not None
    assert calls[0][1]["download_root"] == str(cache_path)
