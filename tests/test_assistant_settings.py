import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml
from flask import Flask

from panel import assistant_settings
from panel.assistant_settings import create_settings_blueprint


class AssistantSettingsTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.hermes_home = Path(self.temporary_directory.name)
        self.environment = patch.dict(os.environ, {
            "HERMES_HOME": str(self.hermes_home),
            "OLLAMA_HOST": "ollama.internal:11434",
        })
        self.environment.start()
        self.addCleanup(self.environment.stop)

        app = Flask(__name__)
        app.secret_key = "test-secret"
        app.register_blueprint(create_settings_blueprint(lambda function: function))
        self.client = app.test_client()

    def test_settings_offer_local_ollama_without_an_api_key(self):
        response = self.client.get("/settings")

        self.assertEqual(response.status_code, 200)
        ollama = next(provider for provider in response.json["providers"] if provider["id"] == "ollama")
        self.assertEqual(ollama["base_url"], "http://ollama.internal:11434/v1")
        self.assertFalse(ollama["key_configured"])

    def test_saving_ollama_model_keeps_its_endpoint_and_needs_no_key(self):
        config_path = self.hermes_home / "config.yaml"
        config_path.write_text(
            "model:\n  api_key: stale-cloud-key\n"
            "providers:\n  ollama:\n    base_url: http://ollama.internal:11434/v1\n",
            encoding="utf-8",
        )
        csrf = self.client.get("/settings").json["csrf_token"]

        with patch.object(
            assistant_settings,
            "get_ollama_context_length",
            return_value=262144,
        ):
            response = self.client.post(
                "/settings/model",
                json={
                    "provider": "ollama",
                    "model": "qwen3.5:2b",
                    "base_url": "",
                    "api_key": "",
                },
                headers={"X-CSRF-Token": csrf},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["provider"], "ollama")
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        self.assertEqual(config["model"]["provider"], "ollama")
        self.assertEqual(config["model"]["default"], "qwen3.5:2b")
        self.assertEqual(config["model"]["context_length"], 262144)
        self.assertEqual(config["model"]["ollama_num_ctx"], 262144)
        self.assertNotIn("api_key", config["model"])
        self.assertEqual(
            config["providers"]["ollama"]["base_url"],
            "http://ollama.internal:11434/v1",
        )
        self.assertFalse((self.hermes_home / ".env").exists())

    def test_saving_ollama_rejects_an_api_key(self):
        csrf = self.client.get("/settings").json["csrf_token"]

        response = self.client.post(
            "/settings/model",
            json={
                "provider": "ollama",
                "model": "qwen3.5:2b",
                "base_url": "",
                "api_key": "must-not-be-saved",
            },
            headers={"X-CSRF-Token": csrf},
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("does not use an API key", response.json["error"])
        self.assertFalse((self.hermes_home / ".env").exists())

    def test_switching_away_from_ollama_removes_its_derived_context(self):
        config_path = self.hermes_home / "config.yaml"
        config_path.write_text(
            "model:\n  provider: ollama\n  default: qwen3.5:2b\n"
            "  context_length: 262144\n  ollama_num_ctx: 262144\n",
            encoding="utf-8",
        )
        csrf = self.client.get("/settings").json["csrf_token"]

        response = self.client.post(
            "/settings/model",
            json={
                "provider": "openrouter",
                "model": "openai/gpt-4.1",
                "base_url": "",
                "api_key": "",
            },
            headers={"X-CSRF-Token": csrf},
        )

        self.assertEqual(response.status_code, 200)
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        self.assertNotIn("context_length", config["model"])
        self.assertNotIn("ollama_num_ctx", config["model"])


if __name__ == "__main__":
    unittest.main()
