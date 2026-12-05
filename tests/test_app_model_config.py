import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "panel"))
with patch.dict(os.environ, {"BOT_CREDENTIALS_KEY": "test-only-key"}):
    import app as panel_app


class HermesModelConfigTests(unittest.TestCase):
    def test_selecting_a_remote_provider_removes_ollama_derived_context(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(
            panel_app,
            "HERMES_HOME",
            directory,
        ):
            config_path = Path(directory) / "config.yaml"
            config_path.write_text(
                "model:\n  provider: ollama\n  default: qwen3.5:2b\n"
                "  context_length: 262144\n  ollama_num_ctx: 262144\n",
                encoding="utf-8",
            )

            panel_app.write_hermes_model("openrouter", "openai/gpt-4.1")

            config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            self.assertEqual(config["model"]["provider"], "openrouter")
            self.assertNotIn("context_length", config["model"])
            self.assertNotIn("ollama_num_ctx", config["model"])


if __name__ == "__main__":
    unittest.main()
