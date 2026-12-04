import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "panel"))

import model_management


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self.payload = payload
        self.status_code = status_code
        self.ok = 200 <= status_code < 300

    def json(self):
        return self.payload

    def close(self):
        pass


class ModelFitTests(unittest.TestCase):
    def test_model_fitting_exact_ram_and_disk_limits_is_allowed(self):
        file_size = 8 * 1024**3
        result = model_management.estimate_model_fit(
            file_size,
            total_ram_bytes=file_size * 2,
            free_disk_bytes=file_size * 2 + 5 * 1024**3,
        )

        self.assertTrue(result["can_download"])
        self.assertEqual(result["estimated_ram_bytes"], file_size * 1.5)
        self.assertEqual(result["required_disk_bytes"], file_size * 2 + 5 * 1024**3)

    def test_model_fitting_disables_models_exceeding_ram_budget(self):
        result = model_management.estimate_model_fit(
            10 * 1024**3,
            total_ram_bytes=16 * 1024**3,
            free_disk_bytes=40 * 1024**3,
        )

        self.assertFalse(result["can_download"])
        self.assertIn("RAM", result["reason"])

    def test_model_fitting_disables_models_without_required_disk_space(self):
        file_size = 2 * 1024**3
        result = model_management.estimate_model_fit(
            file_size,
            total_ram_bytes=32 * 1024**3,
            free_disk_bytes=file_size * 2 + 5 * 1024**3 - 1,
        )

        self.assertFalse(result["can_download"])
        self.assertIn("disk", result["reason"].lower())

    def test_model_fitting_disables_when_resource_metadata_is_missing(self):
        result = model_management.estimate_model_fit(
            None,
            total_ram_bytes=32 * 1024**3,
            free_disk_bytes=100 * 1024**3,
        )

        self.assertFalse(result["can_download"])
        self.assertTrue(result["reason"])


class HuggingFaceCatalogTests(unittest.TestCase):
    def test_repo_and_gguf_paths_are_validated(self):
        self.assertEqual(
            model_management.validate_hf_repo_id("owner/model-name"),
            "owner/model-name",
        )
        self.assertEqual(
            model_management.validate_hf_gguf_path("quantized/Q4_K_M.gguf"),
            "quantized/Q4_K_M.gguf",
        )
        for invalid in ("../model", "owner/model/extra", "owner/..", "http://host/repo"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                model_management.validate_hf_repo_id(invalid)
        for invalid in ("../model.gguf", "/model.gguf", r"..\\model.gguf", "model.safetensors"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                model_management.validate_hf_gguf_path(invalid)

    @patch("model_management.requests.get")
    def test_search_returns_public_gguf_repositories_and_bounded_pages(self, get):
        get.return_value = FakeResponse([
            {
                "id": "owner/model-a-GGUF",
                "private": False,
                "tags": ["gguf"],
                "downloads": 120,
                "likes": 6,
            },
            {
                "id": "owner/private-model",
                "private": True,
                "tags": ["gguf"],
            },
            {
                "id": "owner/not-gguf",
                "private": False,
                "tags": ["transformers"],
            },
        ])

        result = model_management.HuggingFaceCatalog().search_models("model", page=1)

        self.assertEqual([model["id"] for model in result["models"]], ["owner/model-a-GGUF"])
        self.assertFalse(result["has_more"])
        self.assertEqual(get.call_args.kwargs["params"]["filter"], "gguf")
        self.assertLessEqual(get.call_args.kwargs["params"]["limit"], 101)

    @patch("model_management.requests.get")
    def test_search_caps_page_number(self, get):
        catalog = model_management.HuggingFaceCatalog()

        with self.assertRaises(ValueError):
            catalog.search_models("", page=6)

        get.assert_not_called()

    @patch("model_management.requests.get")
    def test_detail_rejects_private_or_gated_repositories(self, get):
        get.return_value = FakeResponse({
            "id": "owner/model",
            "private": False,
            "gated": "auto",
            "siblings": [],
        })

        with self.assertRaises(model_management.ModelManagementError):
            model_management.HuggingFaceCatalog().get_model("owner/model")

    @patch("model_management.requests.get")
    def test_detail_exposes_only_gguf_files_with_known_sizes(self, get):
        get.return_value = FakeResponse({
            "id": "owner/model",
            "private": False,
            "gated": False,
            "disabled": False,
            "sha": "a" * 40,
            "downloads": 5,
            "likes": 2,
            "tags": ["gguf", "license:apache-2.0"],
            "siblings": [
                {"rfilename": "Q4_K_M.gguf", "size": 1234},
                {"rfilename": "README.md", "size": 100},
                {"rfilename": "unknown-size.gguf"},
            ],
        })

        result = model_management.HuggingFaceCatalog().get_model("owner/model")

        self.assertEqual([item["filename"] for item in result["files"]], ["Q4_K_M.gguf"])
        self.assertEqual(result["files"][0]["size_bytes"], 1234)


if __name__ == "__main__":
    unittest.main()
