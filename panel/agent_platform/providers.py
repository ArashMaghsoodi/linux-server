import json
import os
import threading

import requests


class ProviderError(RuntimeError):
    pass


class OllamaRequestControl:
    def __init__(self):
        self.cancelled = threading.Event()
        self._lock = threading.Lock()
        self._response = None

    def attach_response(self, response):
        with self._lock:
            if self.cancelled.is_set():
                close_response = True
            else:
                self._response = response
                close_response = False
        if close_response:
            response.close()

    def stop(self):
        self.cancelled.set()
        with self._lock:
            response = self._response
        if response is not None:
            response.close()


class OllamaProvider:
    name = "ollama"

    def __init__(self, base_url=None, timeout=120):
        configured_url = base_url or os.environ.get("OLLAMA_HOST") or "127.0.0.1:11434"
        if "://" not in configured_url:
            configured_url = f"http://{configured_url}"
        self.base_url = configured_url.rstrip("/")
        self.timeout = timeout
        self._thinking_support_cache = {}
        self._thinking_support_lock = threading.Lock()

    def supports_thinking(self, model):
        with self._thinking_support_lock:
            cached = self._thinking_support_cache.get(model)
        if cached is not None:
            return cached

        try:
            response = requests.post(
                f"{self.base_url}/api/show",
                json={"model": model},
                timeout=(3, 10),
                allow_redirects=False,
            )
        except requests.RequestException as error:
            raise ProviderError(f"Unable to inspect Ollama model thinking support: {error}") from error

        try:
            if not response.ok:
                raise ProviderError(
                    f"Ollama returned HTTP {response.status_code} while inspecting model thinking support"
                )
            data = response.json()
        except ValueError as error:
            raise ProviderError("Ollama returned invalid model metadata") from error
        finally:
            response.close()

        if not isinstance(data, dict):
            raise ProviderError("Ollama returned unexpected model metadata")
        thinking = data.get("thinking")
        values = thinking.get("values") if isinstance(thinking, dict) else None
        supported = isinstance(values, list) and any(
            value is True or (isinstance(value, str) and bool(value.strip()))
            for value in values
        )
        with self._thinking_support_lock:
            self._thinking_support_cache[model] = supported
        return supported

    def chat(self, model, messages, options=None):
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "keep_alive": options.pop("keep_alive", -1) if options else -1,
            "options": options or {"num_ctx": 16384},
        }
        if "num_ctx" not in payload["options"]:
            payload["options"]["num_ctx"] = 16384
        try:
            response = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=(5, self.timeout),
                allow_redirects=False,
            )
        except requests.RequestException as error:
            raise ProviderError(f"Ollama request failed: {error}") from error
        if not response.ok:
            raise ProviderError(f"Ollama returned HTTP {response.status_code}: {response.text[:500]}")
        data = response.json()
        message = data.get("message") if isinstance(data, dict) else None
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ProviderError("Ollama returned an unexpected chat response")
        return message["content"]

    def chat_stream(self, model, messages, options=None, request_control=None, include_thinking=False, tools=None):
        request_options = dict(options or {})
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "keep_alive": request_options.pop("keep_alive", -1),
            "options": request_options or {"num_ctx": 16384},
        }
        if "num_ctx" not in payload["options"]:
            payload["options"]["num_ctx"] = 16384
        if tools:
            payload["tools"] = tools
        if request_control and request_control.cancelled.is_set():
            return
        if include_thinking and self.supports_thinking(model):
            payload["think"] = True
        try:
            response = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=(5, self.timeout),
                allow_redirects=False,
                stream=True,
            )
        except requests.RequestException as error:
            raise ProviderError(f"Ollama request failed: {error}") from error

        if request_control:
            request_control.attach_response(response)
        if not response.ok:
            detail = response.text[:500]
            response.close()
            raise ProviderError(f"Ollama returned HTTP {response.status_code}: {detail}")

        try:
            tool_calls = None
            for line in response.iter_lines(decode_unicode=True, chunk_size=1):
                if request_control and request_control.cancelled.is_set():
                    break
                if not line:
                    continue
                if isinstance(line, bytes):
                    line = line.decode("utf-8")
                try:
                    data = json.loads(line)
                except (TypeError, ValueError) as error:
                    raise ProviderError("Ollama returned an invalid streaming response") from error
                if isinstance(data, dict) and data.get("error"):
                    raise ProviderError(str(data["error"]))
                message = data.get("message", {}) if isinstance(data, dict) else {}
                thinking = message.get("thinking") if isinstance(message, dict) else None
                if include_thinking and isinstance(thinking, str) and thinking:
                    yield {"type": "thinking", "delta": thinking}
                candidate_tool_calls = message.get("tool_calls") if isinstance(message, dict) else None
                if isinstance(candidate_tool_calls, list) and candidate_tool_calls:
                    tool_calls = candidate_tool_calls
                content = message.get("content") if isinstance(message, dict) else None
                if isinstance(content, str) and content:
                    if include_thinking:
                        yield {"type": "content", "delta": content}
                    else:
                        yield content
                if isinstance(data, dict) and data.get("done"):
                    break
            if tool_calls and not (request_control and request_control.cancelled.is_set()):
                yield {"type": "tool_calls", "calls": tool_calls}
        except requests.RequestException as error:
            if not request_control or not request_control.cancelled.is_set():
                raise ProviderError(f"Ollama stream failed: {error}") from error
        finally:
            response.close()

    def health(self):
        try:
            response = requests.get(f"{self.base_url}/api/version", timeout=(2, 5), allow_redirects=False)
            return response.ok
        except requests.RequestException:
            return False

    def models(self):
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=(3, 10), allow_redirects=False)
            response.raise_for_status()
            data = response.json()
        except (requests.RequestException, ValueError) as error:
            raise ProviderError(f"Unable to list Ollama models: {error}") from error
        models = data.get("models", []) if isinstance(data, dict) else []
        return {entry["name"] for entry in models if isinstance(entry, dict) and entry.get("name")}
