import json
import os

import requests

from .providers import OllamaRequestControl, ProviderError


class HermesProvider:
    def __init__(self, base_url=None, api_key=None, timeout=120):
        configured_url = base_url or os.environ.get("HERMES_API_URL") or "http://127.0.0.1:8642"
        if "://" not in configured_url:
            configured_url = f"http://{configured_url}"
        self.base_url = configured_url.rstrip("/")
        self.api_key = (
            os.environ.get("HERMES_API_SERVER_KEY", "")
            if api_key is None else api_key
        )
        self.timeout = timeout

    def health(self):
        if not self.api_key:
            return False
        try:
            response = requests.get(
                f"{self.base_url}/v1/health",
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=(2, 5),
                allow_redirects=False,
            )
            try:
                return response.ok
            finally:
                response.close()
        except requests.RequestException:
            return False

    def _request(self, provider, model, messages, session_key, stream):
        if not self.api_key:
            raise ProviderError("Hermes API server key is not configured")
        if not isinstance(provider, str) or not provider.strip():
            raise ProviderError("Hermes provider is not configured")
        if not isinstance(model, str) or not model.strip():
            raise ProviderError("Hermes model is not configured")
        if not isinstance(messages, list):
            raise ProviderError("Hermes messages must be a list")
        if (
            not isinstance(session_key, str)
            or not session_key
            or len(session_key) > 256
            or any(ord(char) < 32 for char in session_key)
        ):
            raise ProviderError("Invalid Hermes session key")

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "text/event-stream" if stream else "application/json",
            "Content-Type": "application/json",
            "X-Hermes-Session-Key": session_key,
        }
        try:
            response = requests.post(
                f"{self.base_url}/v1/chat/completions",
                headers=headers,
                json={
                    "provider": provider,
                    "model": model,
                    "messages": messages,
                    "stream": stream,
                },
                timeout=(5, self.timeout),
                allow_redirects=False,
                stream=stream,
            )
        except requests.Timeout as error:
            raise ProviderError("Hermes request timed out while waiting for the gateway") from error
        except requests.RequestException as error:
            raise ProviderError(f"Hermes request failed while connecting to the gateway: {error}") from error
        return response

    @staticmethod
    def _error_detail(response):
        try:
            data = response.json()
        except (ValueError, requests.RequestException):
            data = None
        error = data.get("error") if isinstance(data, dict) else None
        if isinstance(error, dict):
            detail = error.get("message") or error.get("code")
        else:
            detail = error
        if isinstance(detail, str) and detail.strip():
            return detail[:500]
        return response.text[:500] or "Hermes rejected the request"

    def chat(self, provider, model, messages, session_key):
        response = self._request(provider, model, messages, session_key, stream=False)
        try:
            if not response.ok:
                raise ProviderError(
                    f"Hermes returned HTTP {response.status_code}: {self._error_detail(response)}"
                )
            try:
                data = response.json()
            except (ValueError, requests.RequestException) as error:
                raise ProviderError("Hermes returned an invalid chat response") from error
            choices = data.get("choices") if isinstance(data, dict) else None
            message = choices[0].get("message") if isinstance(choices, list) and choices else None
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, str):
                raise ProviderError("Hermes returned an unexpected chat response")
            return content
        finally:
            response.close()

    def chat_stream(
        self,
        provider,
        model,
        messages,
        session_key,
        request_control=None,
    ):
        if request_control and request_control.cancelled.is_set():
            return
        response = self._request(provider, model, messages, session_key, stream=True)
        if request_control:
            request_control.attach_response(response)
        try:
            if not response.ok:
                raise ProviderError(
                    f"Hermes returned HTTP {response.status_code}: {self._error_detail(response)}"
                )
            content_type = response.headers.get("Content-Type", "").lower()
            if "text/event-stream" not in content_type:
                raise ProviderError("Hermes returned an unexpected response")

            event_name = "message"
            data_lines = []
            completed = False
            try:
                for raw_line in response.iter_lines(decode_unicode=True, chunk_size=1):
                    if request_control and request_control.cancelled.is_set():
                        break
                    if isinstance(raw_line, bytes):
                        try:
                            line = raw_line.decode("utf-8")
                        except UnicodeDecodeError as error:
                            raise ProviderError("Hermes returned invalid streaming data") from error
                    else:
                        line = raw_line or ""
                    if not line:
                        for chunk in self._decode_event(event_name, data_lines):
                            if chunk.get("type") == "done":
                                completed = True
                            yield chunk
                        event_name = "message"
                        data_lines = []
                    elif line.startswith(":"):
                        continue
                    elif line.startswith("event:"):
                        event_name = line[6:].strip() or "message"
                    elif line.startswith("data:"):
                        data_lines.append(line[5:].lstrip())
            except requests.RequestException as error:
                if not request_control or not request_control.cancelled.is_set():
                    raise ProviderError(f"Hermes stream failed: {error}") from error

            if data_lines and not (request_control and request_control.cancelled.is_set()):
                for chunk in self._decode_event(event_name, data_lines):
                    if chunk.get("type") == "done":
                        completed = True
                    yield chunk
            if (
                not completed
                and not (request_control and request_control.cancelled.is_set())
            ):
                raise ProviderError("Hermes stream ended before completion")
        finally:
            response.close()

    @staticmethod
    def _decode_event(event_name, data_lines):
        if not data_lines:
            return
        data_text = "\n".join(data_lines)
        if data_text == "[DONE]":
            yield {"type": "done"}
            return
        try:
            data = json.loads(data_text)
        except (TypeError, ValueError) as error:
            raise ProviderError("Hermes returned invalid streaming JSON") from error
        if not isinstance(data, dict):
            raise ProviderError("Hermes returned an unexpected streaming event")
        if data.get("error"):
            error = data["error"]
            detail = error.get("message") if isinstance(error, dict) else error
            raise ProviderError(str(detail))
        if event_name == "hermes.tool.progress":
            yield {"type": "tool_progress", "data": data}
            return

        choices = data.get("choices")
        if not isinstance(choices, list):
            return
        for choice in choices:
            delta = choice.get("delta") if isinstance(choice, dict) else None
            if not isinstance(delta, dict):
                continue
            reasoning = delta.get("reasoning_content")
            if isinstance(reasoning, str) and reasoning:
                yield {"type": "thinking", "delta": reasoning}
            content = delta.get("content")
            if isinstance(content, str) and content:
                yield {"type": "content", "delta": content}
