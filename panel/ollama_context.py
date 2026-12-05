from urllib.parse import urlsplit, urlunsplit

import requests


def get_ollama_context_length(model_name, base_url):
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("An Ollama model name is required to resolve its context length")

    parts = urlsplit(base_url)
    if (
        parts.scheme not in {"http", "https"}
        or not parts.netloc
        or parts.username
        or parts.password
        or parts.query
        or parts.fragment
    ):
        raise ValueError("Invalid Ollama base URL")

    api_path = parts.path.rstrip("/")
    if api_path.endswith("/v1"):
        api_path = api_path[:-3].rstrip("/")
    api_url = urlunsplit((parts.scheme, parts.netloc, f"{api_path}/api/show", "", ""))

    try:
        response = requests.post(
            api_url,
            json={"model": model_name.strip()},
            timeout=(2, 10),
            allow_redirects=False,
        )
    except requests.RequestException as error:
        raise RuntimeError("could not read Ollama model metadata") from error

    try:
        if not response.ok:
            raise RuntimeError(
                f"Ollama returned HTTP {response.status_code} while reading model metadata"
            )
        try:
            payload = response.json()
        except ValueError as error:
            raise ValueError("Ollama returned invalid model metadata") from error
    finally:
        response.close()

    model_info = payload.get("model_info") if isinstance(payload, dict) else None
    if not isinstance(model_info, dict):
        raise ValueError("Ollama model metadata has no context length")

    architecture = model_info.get("general.architecture")
    if isinstance(architecture, str):
        context_length = model_info.get(f"{architecture}.context_length")
        if (
            isinstance(context_length, int)
            and not isinstance(context_length, bool)
            and context_length > 0
        ):
            return context_length

    context_lengths = [
        value
        for key, value in model_info.items()
        if isinstance(key, str)
        and key.endswith(".context_length")
        and isinstance(value, int)
        and not isinstance(value, bool)
        and value > 0
    ]
    if context_lengths:
        return max(context_lengths)

    raise ValueError("Ollama model metadata has no context length")
