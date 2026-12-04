import subprocess
import threading

from .providers import OllamaProvider, ProviderError


PRIMARY_MODEL = "qwen3.5:2b"
VISION_MODEL = "hf.co/ggml-org/SmolVLM2-2.2B-Instruct-GGUF:Q4_K_M"


class ModelLifecycleManager:
    def __init__(self, provider=None, concurrency=1, ollama_models=None):
        self.provider = provider or OllamaProvider()
        self.semaphore = threading.Semaphore(max(1, concurrency))
        self.lock = threading.RLock()
        self.ollama_models = ollama_models

    def ensure_primary_loaded(self):
        with self.lock:
            models = self.provider.models()
            if PRIMARY_MODEL not in models:
                raise ProviderError(f"Required primary model is unavailable: {PRIMARY_MODEL}")
            return True

    def ensure_vision_available(self):
        with self.lock:
            models = self.provider.models()
            if VISION_MODEL not in models:
                raise ProviderError(f"Required vision model is unavailable: {VISION_MODEL}")

    def primary_chat(self, messages, options=None):
        with self.semaphore:
            request_options = dict(options or {})
            request_options["num_ctx"] = 16384
            request_options["keep_alive"] = -1
            return self.provider.chat(PRIMARY_MODEL, messages, request_options)

    def primary_chat_stream(self, messages, options=None, request_control=None, include_thinking=False, tools=None):
        with self.semaphore:
            request_options = dict(options or {})
            request_options["num_ctx"] = 16384
            request_options["keep_alive"] = -1
            stream_options = {"request_control": request_control}
            if include_thinking:
                stream_options["include_thinking"] = True
            if tools:
                stream_options["tools"] = tools
            yield from self.provider.chat_stream(
                PRIMARY_MODEL,
                messages,
                request_options,
                **stream_options,
            )

    def vision_chat(self, prompt, image_base64):
        return self.multimodal_chat([{
            "role": "user",
            "content": prompt,
            "images": [image_base64],
        }])

    def multimodal_chat(self, messages):
        with self.lock:
            self.ensure_vision_available()
        with self.semaphore:
            return self.provider.chat(
                VISION_MODEL,
                messages,
                {"num_ctx": 16384, "keep_alive": 0},
            )

    def multimodal_chat_stream(self, messages, request_control=None, include_thinking=False, tools=None):
        with self.lock:
            self.ensure_vision_available()
        with self.semaphore:
            stream_options = {"request_control": request_control}
            if include_thinking:
                stream_options["include_thinking"] = True
            if tools:
                stream_options["tools"] = tools
            yield from self.provider.chat_stream(
                VISION_MODEL,
                messages,
                {"num_ctx": 16384, "keep_alive": 0},
                **stream_options,
            )
