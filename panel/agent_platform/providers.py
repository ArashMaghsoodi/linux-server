import requests


class ProviderError(RuntimeError):
    pass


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
