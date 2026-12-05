#!/usr/bin/env python3
"""Point Hermes' Ollama provider at the server-managed Ollama daemon."""

import argparse
import os
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from panel.ollama_context import get_ollama_context_length


def configure_hermes_ollama(config_path, base_url):
    parts = urlsplit(base_url)
    if (
        parts.scheme not in {"http", "https"}
        or not parts.netloc
        or parts.username
        or parts.password
        or parts.query
        or parts.fragment
        or not parts.path.rstrip("/").endswith("/v1")
    ):
        raise ValueError("Ollama base URL must be an HTTP(S) OpenAI-compatible /v1 endpoint")

    path = Path(config_path)
    try:
        contents = path.read_text(encoding="utf-8") if path.exists() else ""
        config = yaml.safe_load(contents) if contents else {}
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid Hermes config YAML: {error}") from error

    if config is None:
        config = {}
    if not isinstance(config, dict):
        raise ValueError("Hermes config must contain a YAML mapping")

    providers = config.setdefault("providers", {})
    if not isinstance(providers, dict):
        raise ValueError("Hermes providers config must contain a YAML mapping")

    ollama = providers.setdefault("ollama", {})
    if not isinstance(ollama, dict):
        raise ValueError("Hermes Ollama provider config must contain a YAML mapping")
    ollama["base_url"] = base_url.rstrip("/")

    model = config.get("model")
    if isinstance(model, dict) and model.get("provider") == "ollama":
        model_name = model.get("default") or model.get("model")
        context_length = get_ollama_context_length(model_name, base_url)
        model["context_length"] = context_length
        model["ollama_num_ctx"] = context_length

    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_path = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
        text=True,
    )
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as handle:
            yaml.safe_dump(config, handle, sort_keys=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary_path, 0o600)
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            os.unlink(temporary_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to Hermes config.yaml")
    parser.add_argument("--base-url", required=True, help="Ollama OpenAI-compatible /v1 URL")
    args = parser.parse_args()

    try:
        configure_hermes_ollama(args.config, args.base_url)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Could not configure Hermes Ollama endpoint: {error}\n")


if __name__ == "__main__":
    main()
