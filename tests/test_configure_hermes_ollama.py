import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from scripts.configure_hermes_ollama import configure_hermes_ollama


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "configure_hermes_ollama.py"


class ConfigureHermesOllamaTests(unittest.TestCase):
    def test_configures_local_ollama_without_replacing_other_hermes_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.yaml"
            config_path.write_text(
                """model:
  default: qwen3.5:2b
  provider: openrouter
providers:
  openrouter:
    base_url: https://openrouter.ai/api/v1
  ollama:
    api_key: local-token
""",
                encoding="utf-8",
            )

            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--config",
                    str(config_path),
                    "--base-url",
                    "http://127.0.0.1:11434/v1",
                ],
                capture_output=True,
                text=True,
                check=False,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            self.assertEqual(settings["providers"]["ollama"]["base_url"], "http://127.0.0.1:11434/v1")
            self.assertEqual(settings["providers"]["ollama"]["api_key"], "local-token")
            self.assertEqual(settings["providers"]["openrouter"]["base_url"], "https://openrouter.ai/api/v1")
            self.assertEqual(settings["model"], {"default": "qwen3.5:2b", "provider": "openrouter"})

    def test_does_not_replace_malformed_hermes_config(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.yaml"
            original = b"providers: [\n"
            config_path.write_bytes(original)

            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--config",
                    str(config_path),
                    "--base-url",
                    "http://127.0.0.1:11434/v1",
                ],
                capture_output=True,
                text=True,
                check=False,
            )

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("config", result.stderr.lower())
            self.assertEqual(config_path.read_bytes(), original)

    @patch(
        "scripts.configure_hermes_ollama.get_ollama_context_length",
        return_value=524288,
    )
    def test_configures_ollama_context_from_selected_model_metadata(self, get_context_length):
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.yaml"
            config_path.write_text(
                "model:\n  default: hf-owner-model:latest\n  provider: ollama\n"
                "  context_length: 4096\n  ollama_num_ctx: 4096\n",
                encoding="utf-8",
            )

            configure_hermes_ollama(
                config_path,
                "http://127.0.0.1:11434/v1",
            )

            settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            self.assertEqual(settings["model"]["context_length"], 524288)
            self.assertEqual(settings["model"]["ollama_num_ctx"], 524288)
            get_context_length.assert_called_once_with(
                "hf-owner-model:latest",
                "http://127.0.0.1:11434/v1",
            )


if __name__ == "__main__":
    unittest.main()
