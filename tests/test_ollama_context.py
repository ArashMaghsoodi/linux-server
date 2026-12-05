import unittest
from unittest.mock import patch

import requests

from panel.ollama_context import get_ollama_context_length


class OllamaContextTests(unittest.TestCase):
    @patch("panel.ollama_context.requests.post")
    def test_reads_context_length_from_model_architecture_metadata(self, post):
        response = post.return_value
        response.ok = True
        response.json.return_value = {
            "model_info": {
                "general.architecture": "llama",
                "llama.context_length": 524288,
            },
        }

        context_length = get_ollama_context_length(
            "hf-owner-model:latest",
            "http://127.0.0.1:11434/v1",
        )

        self.assertEqual(context_length, 524288)
        self.assertEqual(
            post.call_args.args[0],
            "http://127.0.0.1:11434/api/show",
        )
        self.assertEqual(post.call_args.kwargs["json"], {"model": "hf-owner-model:latest"})

    @patch("panel.ollama_context.requests.post")
    def test_rejects_model_metadata_without_a_context_length(self, post):
        response = post.return_value
        response.ok = True
        response.json.return_value = {"model_info": {"general.architecture": "llama"}}

        with self.assertRaisesRegex(ValueError, "context length"):
            get_ollama_context_length("model:latest", "http://127.0.0.1:11434/v1")

    @patch("panel.ollama_context.requests.post", side_effect=requests.Timeout)
    def test_surfaces_ollama_metadata_request_failures(self, _post):
        with self.assertRaisesRegex(RuntimeError, "could not read Ollama model metadata"):
            get_ollama_context_length("model:latest", "http://127.0.0.1:11434/v1")


if __name__ == "__main__":
    unittest.main()
