"""
Local LLM engine for the AI Cognitive Partner.

Supports two backends:
1. Ollama (preferred) - if installed and running on Windows
2. HuggingFace Transformers (fallback) - only if a model is already cached locally

No external API keys required. The application never crashes if no LLM backend
is available; it returns honest errors and continues to work for document
processing, embedding, and retrieval.
"""

import io
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)

# --- Configuration ---
DEFAULT_MODEL_NAME = os.getenv("LOCAL_LLM_MODEL", "qwen3:1.7b")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_REQUEST_TIMEOUT = int(os.getenv("OLLAMA_REQUEST_TIMEOUT", "120"))
MAX_CONCURRENT_REQUESTS = int(os.getenv("LOCAL_LLM_CONCURRENT_REQUESTS", "1"))
DEFAULT_MAX_TOKENS = int(os.getenv("LOCAL_LLM_MAX_TOKENS", "2048"))
DEFAULT_TEMPERATURE = float(os.getenv("LOCAL_LLM_TEMPERATURE", "0.1"))
MAX_VISION_IMAGE_DIMENSION = 2048
VISION_MODEL_FAMILIES = (
    "moondream",
    "llava",
    "bakllava",
    "qwen2.5vl",
    "qwen2.5-vl",
    "minicpm-v",
    "gemma3",
    "llama3.2-vision",
)


def _vision_model_base(model_name: str) -> str:
    return model_name.split(":", 1)[0].strip().casefold()


def _is_vision_model(model_name: str) -> bool:
    return _vision_model_base(model_name) in VISION_MODEL_FAMILIES

# Models that are small enough for 8 GB RAM
SUITABLE_MODELS = ["qwen3:1.7b", "qwen2.5:0.5b", "llama3.2:1b", "gemma3:1b"]


@dataclass
class LLMResponse:
    """Consistent response object from the local LLM."""
    content: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_seconds: float = 0.0
    finish_reason: str = "completed"
    error: Optional[str] = None
    backend: str = ""
    model_digest: Optional[str] = None

    @property
    def success(self) -> bool:
        return self.error is None and bool(self.content.strip())

    @property
    def is_empty(self) -> bool:
        return not self.content or not self.content.strip()


# ============================================================================
# Ollama backend
# ============================================================================

class OllamaBackend:
    """Communicates with a local Ollama service via its HTTP API."""

    def __init__(self, host: str = OLLAMA_HOST, model: str = DEFAULT_MODEL_NAME,
                 timeout: int = OLLAMA_REQUEST_TIMEOUT):
        self.host = host.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._session_lock = threading.Lock()

    def is_installed(self) -> bool:
        """Check if the ollama executable exists on this machine."""
        import shutil
        return shutil.which("ollama") is not None

    def is_running(self) -> bool:
        """Check if the Ollama HTTP service is responding."""
        try:
            req = urllib.request.Request(f"{self.host}/api/tags")
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status == 200
        except Exception:
            return False

    def list_models(self) -> list:
        """Return list of installed model names."""
        try:
            req = urllib.request.Request(f"{self.host}/api/tags")
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return [m.get("name", "") for m in data.get("models", [])]
        except Exception as e:
            logger.debug(f"Ollama list_models failed: {e}")
            return []

    def get_model_digest(self, model: str) -> Optional[str]:
        """Return the installed Ollama digest for a model tag when available."""
        try:
            req = urllib.request.Request(f"{self.host}/api/tags")
            with urllib.request.urlopen(req, timeout=min(self.timeout, 5)) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            for entry in data.get("models", []):
                if entry.get("name") == model:
                    return entry.get("digest")
        except Exception as exc:
            logger.debug("Ollama model digest lookup failed for %s: %s", model, exc)
        return None

    def model_available(self, model: Optional[str] = None) -> bool:
        """Check if a specific model is pulled in Ollama."""
        target = model or self.model
        installed = self.list_models()
        return any(target in name or name.startswith(target + ":") for name in installed)

    def pull_instructions(self, model: Optional[str] = None) -> str:
        """Human-readable setup instructions for installing/pulling a model."""
        target = model or self.model
        return (
            f"Ollama model '{target}' is not available.\n"
            f"1. Install Ollama from https://ollama.com (Windows installer).\n"
            f"2. Start the Ollama service.\n"
            f"3. Start scripts\\start_ollama_windows.bat (sets OLLAMA_MODELS inside the project).\n"
            f"4. Run: ollama pull {target} with OLLAMA_MODELS set to the same project folder.\n"
            f"5. Restart this application.\n"
        )

    @staticmethod
    def friendly_error(exc: Exception) -> str:
        """Turn low-level Ollama/network errors into actionable messages."""
        text = str(exc)
        lowered = text.lower()
        status = getattr(exc, "code", None)
        if isinstance(exc, urllib.error.HTTPError):
            try:
                body = exc.read().decode("utf-8", errors="replace").strip()
            except (OSError, ValueError):
                body = ""
            detail = f" Ollama response: {body[:600]}" if body else ""
            if status in (500, 503):
                return (
                    f"Ollama returned HTTP {status}.{detail} "
                    "Check that the selected model supports vision and that "
                    "the image fits available memory; then retry."
                )
            return f"Ollama returned HTTP {status}.{detail}"
        if status in (500, 503) or "internal server error" in lowered or "http error 500" in lowered:
            return (
                "The local AI service returned a temporary error (HTTP 500/503). "
                "This usually means a model was still loading or ran out of memory. "
                "Please retry; if it continues, restart Ollama with "
                "scripts\\start_ollama_windows.bat and try again."
            )
        if isinstance(exc, urllib.error.URLError) or "timed out" in lowered:
            return f"Ollama connection error: {exc}. Is the Ollama service running?"
        return f"Local AI error: {exc}"

    def _post(self, endpoint: str, payload: Dict[str, Any], attempts: int = 3) -> Dict[str, Any]:
        """POST JSON to Ollama, retrying short transient model-loading errors."""
        data = json.dumps(payload).encode("utf-8")
        url = f"{self.host}{endpoint}"
        last_exc: Optional[Exception] = None
        for attempt in range(attempts):
            request = urllib.request.Request(
                url,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    result = json.loads(response.read().decode("utf-8"))
                    if not isinstance(result, dict):
                        raise ValueError(
                            "Ollama returned a JSON response that was not an object."
                        )
                    return result
            except urllib.error.HTTPError as exc:
                last_exc = exc
                if exc.code in (500, 503) and attempt < attempts - 1:
                    time.sleep(1 + attempt)
                    continue
                raise
            except urllib.error.URLError as exc:
                # A timeout means the request already ran; retrying would
                # multiply the wait by three without helping.
                if "timed out" in str(exc).lower() or isinstance(exc.reason, TimeoutError):
                    raise
                last_exc = exc
                if attempt < attempts - 1:
                    time.sleep(1 + attempt)
                    continue
                raise
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("Ollama request failed")

    def generate(self, prompt: str, max_tokens: int = DEFAULT_MAX_TOKENS,
                 temperature: float = DEFAULT_TEMPERATURE,
                 system_prompt: Optional[str] = None) -> LLMResponse:
        """Generate text using Ollama's /api/generate endpoint."""
        start = time.time()

        if not self.is_running():
            return LLMResponse(
                content="",
                model=self.model,
                error="Ollama service is not running. Start Ollama and try again.",
                backend="ollama",
            )

        if not self.model_available():
            return LLMResponse(
                content="",
                model=self.model,
                error=self.pull_instructions(),
                backend="ollama",
            )

        payload: Dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
            },
        }
        if system_prompt:
            payload["system"] = system_prompt

        try:
            result = self._post("/api/generate", payload)

            content = result.get("response", "")
            latency = round(time.time() - start, 3)

            if not content.strip():
                return LLMResponse(
                    content="",
                    model=self.model,
                    error="Ollama returned an empty response.",
                    backend="ollama",
                    latency_seconds=latency,
                )

            return LLMResponse(
                content=content.strip(),
                model=self.model,
                prompt_tokens=result.get("prompt_eval_count", 0),
                completion_tokens=result.get("eval_count", 0),
                total_tokens=result.get("prompt_eval_count", 0)
                + result.get("eval_count", 0),
                latency_seconds=latency,
                finish_reason=result.get("done_reason", "completed"),
                backend="ollama",
            )

        except urllib.error.URLError as e:
            latency = round(time.time() - start, 3)
            return LLMResponse(
                content="",
                model=self.model,
                error=self.friendly_error(e),
                backend="ollama",
                latency_seconds=latency,
            )
        except Exception as e:
            latency = round(time.time() - start, 3)
            logger.error(f"Ollama generation error: {e}")
            return LLMResponse(
                content="",
                model=self.model,
                error=self.friendly_error(e),
                backend="ollama",
                latency_seconds=latency,
            )


# ============================================================================
# Transformers backend (fallback, only if model already cached locally)
# ============================================================================

class TransformersBackend:
    """Local HuggingFace Transformers backend. Does NOT download models."""

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME, device: str = "cpu",
                 cache_dir: Optional[str] = None):
        self.model_name = model_name
        self.device = device
        self.cache_dir = cache_dir or os.getenv("TRANSFORMERS_CACHE", None)
        self._model = None
        self._tokenizer = None
        self._load_lock = threading.Lock()
        self._is_loaded = False
        self._load_error: Optional[str] = None
        self._semaphore = threading.Semaphore(MAX_CONCURRENT_REQUESTS)

    def is_available(self) -> bool:
        """Check if transformers and torch are installed."""
        try:
            import transformers  # noqa: F401
            import torch  # noqa: F401
            return True
        except ImportError:
            return False

    def is_cached_locally(self) -> bool:
        """Check if model weights are already in the local cache (no download)."""
        try:
            from huggingface_hub import snapshot_download
            # try to resolve without downloading
            from huggingface_hub.utils import cached_download
            # Just check if any cache dir has the model
            cache_root = self.cache_dir or os.path.expanduser("~/.cache/huggingface/hub")
            model_safe = self.model_name.replace("/", "--")
            model_dir = os.path.join(cache_root, f"models--{model_safe}")
            if os.path.isdir(model_dir):
                # Check for weight files
                for root, _dirs, files in os.walk(model_dir):
                    for f in files:
                        if f.endswith((".safetensors", ".bin", ".pt")):
                            if os.path.getsize(os.path.join(root, f)) > 1000:
                                return True
            return False
        except Exception:
            return False

    def load(self) -> bool:
        """Load model from local cache only. Never downloads."""
        if self._is_loaded:
            return True
        if self._load_error:
            self._load_error = None
            self._model = None
            self._tokenizer = None

        if not self.is_available():
            self._load_error = "transformers/torch not installed"
            return False

        if not self.is_cached_locally():
            self._load_error = (
                f"Model '{self.model_name}' is not cached locally. "
                f"No download will be performed."
            )
            return False

        with self._load_lock:
            if self._is_loaded:
                return True

            try:
                import torch
                from transformers import AutoTokenizer, AutoModelForCausalLM

                logger.info(f"Loading local transformers model: {self.model_name}")

                kwargs: Dict[str, Any] = {}
                if self.cache_dir:
                    kwargs["cache_dir"] = self.cache_dir
                kwargs["local_files_only"] = True

                self._tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name, trust_remote_code=True, **kwargs
                )
                self._model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    trust_remote_code=True,
                    torch_dtype=torch.float32,
                    low_cpu_mem_usage=True,
                    **kwargs,
                )
                self._model.to(self.device)
                self._model.eval()

                self._is_loaded = True
                self._load_error = None
                logger.info(f"Transformers model loaded: {self.model_name}")
                return True

            except Exception as e:
                self._load_error = str(e)
                self._is_loaded = False
                logger.error(f"Transformers load error: {e}")
                return False

    def get_load_error(self) -> Optional[str]:
        return self._load_error

    def is_loaded(self) -> bool:
        return self._is_loaded

    def unload(self) -> None:
        with self._load_lock:
            self._model = None
            self._tokenizer = None
            self._is_loaded = False

    def generate(self, prompt: str, max_tokens: int = DEFAULT_MAX_TOKENS,
                 temperature: float = DEFAULT_TEMPERATURE,
                 system_prompt: Optional[str] = None) -> LLMResponse:
        start = time.time()

        if not prompt or not prompt.strip():
            return LLMResponse(
                content="",
                model=self.model_name,
                error="Empty prompt provided",
                backend="transformers",
            )

        if not self._is_loaded:
            if not self.load():
                return LLMResponse(
                    content="",
                    model=self.model_name,
                    error=self._load_error or "Failed to load model",
                    backend="transformers",
                )

        acquired = self._semaphore.acquire(timeout=30)
        if not acquired:
            return LLMResponse(
                content="",
                model=self.model_name,
                error="Server busy: too many concurrent requests",
                backend="transformers",
            )

        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForCausalLM

            full_prompt = prompt
            if system_prompt:
                full_prompt = f"System: {system_prompt}\n\nUser: {prompt}\n\nAssistant: "

            inputs = self._tokenizer(
                full_prompt,
                return_tensors="pt",
                truncation=True,
                max_length=2048,
            ).to(self.device)

            input_token_count = inputs.input_ids.shape[1]

            with torch.no_grad():
                outputs = self._model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    do_sample=temperature > 0,
                    pad_token_id=self._tokenizer.pad_token_id
                    or self._tokenizer.eos_token_id,
                    eos_token_id=self._tokenizer.eos_token_id,
                    repetition_penalty=1.1,
                )

            generated_tokens = outputs[0][input_token_count:]
            content = self._tokenizer.decode(generated_tokens, skip_special_tokens=True)

            latency = round(time.time() - start, 3)

            return LLMResponse(
                content=content.strip(),
                model=self.model_name,
                prompt_tokens=input_token_count,
                completion_tokens=len(generated_tokens),
                total_tokens=input_token_count + len(generated_tokens),
                latency_seconds=latency,
                finish_reason="completed",
                backend="transformers",
            )

        except Exception as e:
            latency = round(time.time() - start, 3)
            logger.error(f"Transformers generation error: {e}")
            return LLMResponse(
                content="",
                model=self.model_name,
                error=str(e),
                backend="transformers",
                latency_seconds=latency,
            )
        finally:
            self._semaphore.release()


# ============================================================================
# Unified LocalLLM interface
# ============================================================================

class LocalLLM:
    """
    Unified local LLM interface.

    Prefers Ollama when installed and running. Falls back to a locally-cached
    transformers model. Never downloads model weights automatically.
    """

    _instance: Optional["LocalLLM"] = None
    _lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        model_name: Optional[str] = None,
        prefer_ollama: bool = True,
        cache_dir: Optional[str] = None,
    ):
        if hasattr(self, "_initialized") and self._initialized:
            return

        self.model_name = model_name or DEFAULT_MODEL_NAME
        self.prefer_ollama = prefer_ollama
        self.cache_dir = cache_dir or os.getenv("TRANSFORMERS_CACHE", None)

        self.ollama = OllamaBackend(model=self.model_name)
        self.transformers = TransformersBackend(
            model_name=self.model_name, cache_dir=self.cache_dir
        )

        self._active_backend: Optional[str] = None
        self._initialized = True

        logger.info(
            f"LocalLLM configured: model={self.model_name}, prefer_ollama={prefer_ollama}"
        )

    # ------------------------------------------------------------------
    # Status / detection
    # ------------------------------------------------------------------
    def status(self) -> Dict[str, Any]:
        """Return a detailed status dict for the UI health panel."""
        ollama_installed = self.ollama.is_installed()
        ollama_running = self.ollama.is_running() if ollama_installed else False
        ollama_model_available = (
            self.ollama.model_available() if ollama_running else False
        )

        tf_available = self.transformers.is_available()
        tf_cached = self.transformers.is_cached_locally() if tf_available else False
        tf_loaded = self.transformers.is_loaded()

        backend = "none"
        if ollama_running and ollama_model_available:
            backend = "ollama"
        elif tf_loaded:
            backend = "transformers"
        elif tf_cached:
            backend = "transformers (cached, not loaded)"

        return {
            "model": self.model_name,
            "backend": backend,
            "ollama_installed": ollama_installed,
            "ollama_running": ollama_running,
            "ollama_model_available": ollama_model_available,
            "ollama_models": self.ollama.list_models() if ollama_running else [],
            "transformers_available": tf_available,
            "transformers_cached": tf_cached,
            "transformers_loaded": tf_loaded,
            "is_available": self.is_available(),
            "setup_instructions": self.ollama.pull_instructions()
            if ollama_installed and not ollama_model_available
            else "",
        }

    def is_available(self) -> bool:
        """True if at least one backend can generate text."""
        if self.ollama.is_installed() and self.ollama.is_running():
            return self.ollama.model_available()
        if self.transformers.is_available() and self.transformers.is_loaded():
            return True
        if self.transformers.is_available() and self.transformers.is_cached_locally():
            return True
        return False

    def is_loaded(self) -> bool:
        if self._active_backend == "ollama":
            return self.ollama.is_running() and self.ollama.model_available()
        if self._active_backend == "transformers":
            return self.transformers.is_loaded()
        return False

    def get_load_error(self) -> Optional[str]:
        status = self.status()
        if status["backend"] == "none":
            if status["ollama_installed"] and not status["ollama_running"]:
                return "Ollama is installed but not running."
            if status["ollama_installed"] and not status["ollama_model_available"]:
                return status.get("setup_instructions", "Ollama model not available.")
            if not status["transformers_available"]:
                return "No LLM backend available (Ollama not running, transformers model not cached)."
            return "No LLM model available."
        return None

    def _select_backend(self) -> Optional[str]:
        """Pick the best available backend. Returns backend name or None."""
        if self.prefer_ollama:
            if self.ollama.is_installed() and self.ollama.is_running():
                if self.ollama.model_available():
                    self._active_backend = "ollama"
                    return "ollama"
        if self.transformers.is_loaded():
            self._active_backend = "transformers"
            return "transformers"
        if self.transformers.is_cached_locally():
            self._active_backend = "transformers"
            return "transformers"
        # Ollama running but model missing
        if self.ollama.is_installed() and self.ollama.is_running():
            self._active_backend = "ollama"
            return "ollama"
        return None

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------
    def generate(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        system_prompt: Optional[str] = None,
    ) -> LLMResponse:
        """
        Generate text using the best available local backend.

        Returns an LLMResponse with an honest error if no backend works.
        Never raises an exception to the caller.
        """
        max_tokens = max_tokens or DEFAULT_MAX_TOKENS
        temperature = temperature if temperature is not None else DEFAULT_TEMPERATURE

        backend = self._select_backend()

        if backend == "ollama":
            return self.ollama.generate(
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                system_prompt=system_prompt,
            )
        if backend == "transformers":
            return self.transformers.generate(
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                system_prompt=system_prompt,
            )

        # No backend available
        return LLMResponse(
            content="",
            model=self.model_name,
            error=(
                "No local LLM backend is available.\n"
                "Install Ollama (https://ollama.com), pull a model (e.g. `ollama pull qwen3:1.7b`), "
                "and restart the application.\n"
                "Document processing, embedding, and retrieval still work without an LLM."
            ),
            backend="none",
        )

    def generate_with_system(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> LLMResponse:
        """Generate with a system + user prompt split."""
        return self.generate(
            prompt=user_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            system_prompt=system_prompt,
        )

    # ------------------------------------------------------------------
    # Vision (image understanding)
    # ------------------------------------------------------------------
    def generate_with_image(
        self,
        prompt: str,
        image_path: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        system_prompt: Optional[str] = None,
        vision_model: Optional[str] = None,
        additional_image_paths: Optional[list[str]] = None,
    ) -> LLMResponse:
        """Generate a description/analysis of an image using a vision model.

        Uses Ollama's vision API (moondream, llava, etc.) to understand
        image content. Returns an LLMResponse with the description.

        Args:
            prompt: Question or instruction about the image.
            image_path: Path to the image file.
            max_tokens: Maximum tokens to generate.
            temperature: Generation temperature.
            system_prompt: Optional system prompt.
            vision_model: Vision model name (default: moondream).
            additional_image_paths: Optional supplementary crops for the image.

        Returns:
            LLMResponse with the vision model's output.
        """
        import base64
        import os

        max_tokens = max_tokens or DEFAULT_MAX_TOKENS
        temperature = temperature if temperature is not None else DEFAULT_TEMPERATURE
        vm = vision_model or self.resolve_vision_model()
        start = time.time()
        image_paths = [image_path] + list(additional_image_paths or [])

        if not self.ollama.is_running():
            return LLMResponse(
                content="",
                model=vm,
                error="Ollama service is not running. Start Ollama and try again.",
                backend="ollama",
            )

        # Check if vision model is available
        installed = self.ollama.list_models()
        model_available = any(
            _vision_model_base(vm) == _vision_model_base(name)
            for name in installed
        )
        if not model_available:
            return LLMResponse(
                content="",
                model=vm,
                error=f"Vision model '{vm}' is not installed. Run: ollama pull {vm}",
                backend="ollama",
            )

        images_b64 = []
        for path in image_paths:
            if not os.path.isfile(path):
                return LLMResponse(
                    content="",
                    model=vm,
                    error=f"Image file not found: {path}",
                    backend="ollama",
                )
            try:
                from PIL import Image, ImageOps

                with Image.open(path) as source:
                    source.load()
                    image = ImageOps.exif_transpose(source)
                    image.thumbnail(
                        (MAX_VISION_IMAGE_DIMENSION, MAX_VISION_IMAGE_DIMENSION),
                        getattr(Image, "Resampling", Image).LANCZOS,
                    )
                    if "A" in image.getbands():
                        rgba = image.convert("RGBA")
                        rgb = Image.new("RGB", rgba.size, "white")
                        rgb.paste(rgba, mask=rgba.getchannel("A"))
                    else:
                        rgb = image.convert("RGB")
                    encoded = io.BytesIO()
                    rgb.save(encoded, format="PNG", optimize=True)
                    images_b64.append(
                        base64.b64encode(encoded.getvalue()).decode("ascii")
                    )
            except Exception as e:
                return LLMResponse(
                    content="",
                    model=vm,
                    error=f"Failed to decode or prepare vision image {path}: {e}",
                    backend="ollama",
                )

        payload = {
            "model": vm,
            "prompt": prompt,
            "images": images_b64,
            "stream": False,
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
            },
        }
        if system_prompt:
            payload["system"] = system_prompt

        try:
            model_digest = self.ollama.get_model_digest(vm)
            result = self.ollama._post("/api/generate", payload)

            server_error = result.get("error")
            if server_error:
                latency = round(time.time() - start, 3)
                return LLMResponse(
                    content="",
                    model=vm,
                    error=f"Ollama vision request failed: {server_error}",
                    backend="ollama-vision",
                    latency_seconds=latency,
                    model_digest=model_digest,
                )
            content = result.get("response", "")
            prompt_tokens = result.get("prompt_eval_count", 0) or 0
            completion_tokens = result.get("eval_count", 0) or 0
            finish_reason = result.get("done_reason", "completed") or "completed"
            latency = round(time.time() - start, 3)

            if not isinstance(content, str) or not content.strip():
                return LLMResponse(
                    content="",
                    model=vm,
                    error="Vision model returned an empty response.",
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=prompt_tokens + completion_tokens,
                    backend="ollama-vision",
                    latency_seconds=latency,
                    finish_reason=finish_reason,
                    model_digest=model_digest,
                )

            return LLMResponse(
                content=content.strip(),
                model=vm,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                latency_seconds=latency,
                finish_reason=finish_reason,
                backend="ollama-vision",
                model_digest=model_digest,
            )

        except urllib.error.URLError as e:
            latency = round(time.time() - start, 3)
            return LLMResponse(
                content="",
                model=vm,
                error=self.ollama.friendly_error(e),
                backend="ollama",
                latency_seconds=latency,
            )
        except Exception as e:
            latency = round(time.time() - start, 3)
            logger.error(f"Vision generation error: {e}")
            return LLMResponse(
                content="",
                model=vm,
                error=self.ollama.friendly_error(e),
                backend="ollama",
                latency_seconds=latency,
            )

    def resolve_vision_model(self) -> str:
        """Return an installed vision model name, or 'moondream' as default."""
        if not self.ollama.is_running():
            return "moondream"
        installed = self.ollama.list_models()
        for name in installed:
            if _is_vision_model(name):
                return name
        return "moondream"

    def is_vision_available(self) -> bool:
        """Check if a vision-capable model is installed in Ollama."""
        if not self.ollama.is_running():
            return False
        installed = self.ollama.list_models()
        return any(_is_vision_model(name) for name in installed)

    def unload(self) -> None:
        """Unload the transformers model to free memory (Ollama is managed externally)."""
        self.transformers.unload()
        self._active_backend = None


def get_llm() -> LocalLLM:
    """Get the singleton LocalLLM instance."""
    return LocalLLM()


def quick_test() -> None:
    """Smoke test: print status without attempting generation."""
    llm = LocalLLM()
    status = llm.status()
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    quick_test()