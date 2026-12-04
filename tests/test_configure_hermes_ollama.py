import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml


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


if __name__ == "__main__":
    unittest.main()
