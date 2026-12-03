import json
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
        self.base_url = (base_url or "http://127.0.0.1:11434").rstrip("/")
        self.timeout = timeout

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

    def chat_stream(self, model, messages, options=None, request_control=None):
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
        if request_control and request_control.cancelled.is_set():
            return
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
                content = message.get("content") if isinstance(message, dict) else None
                if isinstance(content, str) and content:
                    yield content
                if isinstance(data, dict) and data.get("done"):
                    break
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
