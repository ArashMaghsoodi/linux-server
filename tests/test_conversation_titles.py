import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


PANEL_DIR = Path(__file__).resolve().parents[1] / "panel"
sys.path.insert(0, str(PANEL_DIR))

from conversation_titles import TitleGenerationError, generate_conversation_title


class ConversationTitleTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        config_path = Path(self.temporary_directory.name) / "config.yaml"
        config_path.write_text(
            "model:\n  provider: ollama\n  default: qwen3.5:2b\n",
            encoding="utf-8",
        )
        self.environment = patch.dict(os.environ, {
            "HERMES_HOME": self.temporary_directory.name,
            "OLLAMA_HOST": "ollama.internal:11434",
            "HERMES_MODEL": "fallback-model",
        })
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def test_title_uses_the_configured_server_model_and_validates_plain_text(self):
        response = Mock(ok=True)
        response.json.return_value = {
            "choices": [{"message": {"content": '  "Plan a weekend in Kyoto"  '}}],
        }

        with patch("conversation_titles.requests.post", return_value=response) as post:
            title = generate_conversation_title("Plan a three-day trip to Kyoto.")

        self.assertEqual(title, "Plan a weekend in Kyoto")
        self.assertEqual(
            post.call_args.args[0],
            "http://ollama.internal:11434/v1/chat/completions",
        )
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["model"], "qwen3.5:2b")
        self.assertFalse(payload["stream"])
        self.assertIn("Plan a three-day trip to Kyoto.", payload["messages"][1]["content"])
        self.assertNotIn("Authorization", post.call_args.kwargs["headers"])
        response.close.assert_called_once()

    def test_title_uses_an_installed_local_model_when_hermes_uses_a_cloud_provider(self):
        config_path = Path(self.temporary_directory.name) / "config.yaml"
        config_path.write_text(
            "model:\n  provider: openrouter\n  default: cloud-model\n",
            encoding="utf-8",
        )
        models_response = Mock(ok=True)
        models_response.json.return_value = {
            "data": [{"id": "qwen3.5:2b"}, {"id": "llama3.2:3b"}],
        }
        title_response = Mock(ok=True)
        title_response.json.return_value = {
            "choices": [{"message": {"content": "Compare local models"}}],
        }

        with patch("conversation_titles.requests.get", return_value=models_response) as get, patch(
            "conversation_titles.requests.post",
            return_value=title_response,
        ) as post:
            title = generate_conversation_title("Compare the installed local language models.")

        self.assertEqual(title, "Compare local models")
        self.assertEqual(get.call_args.args[0], "http://ollama.internal:11434/v1/models")
        self.assertEqual(post.call_args.kwargs["json"]["model"], "llama3.2:3b")
        models_response.close.assert_called_once()
        title_response.close.assert_called_once()

    def test_title_generation_rejects_empty_model_output(self):
        response = Mock(ok=True)
        response.json.return_value = {
            "choices": [{"message": {"content": "   "}}],
        }

        with patch("conversation_titles.requests.post", return_value=response):
            with self.assertRaises(TitleGenerationError):
                generate_conversation_title("Summarize this request.")

        response.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
