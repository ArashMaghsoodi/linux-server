import sys
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "panel"))

import model_management
import app as panel_app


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

    def test_model_fitting_treats_zero_free_disk_as_known_and_insufficient(self):
        result = model_management.estimate_model_fit(
            1024**3,
            total_ram_bytes=32 * 1024**3,
            free_disk_bytes=0,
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
                {"rfilename": "mmproj-Q4_K_M.gguf", "size": 50},
                {"rfilename": "model-00001-of-00002.gguf", "size": 100},
                {"rfilename": "README.md", "size": 100},
                {"rfilename": "unknown-size.gguf"},
            ],
        })

        result = model_management.HuggingFaceCatalog().get_model("owner/model")

        self.assertEqual(
            [item["filename"] for item in result["files"]],
            ["Q4_K_M.gguf", "mmproj-Q4_K_M.gguf", "model-00001-of-00002.gguf"],
        )
        self.assertEqual(result["files"][0]["size_bytes"], 1234)


class ModelManagementApiTests(unittest.TestCase):
    def setUp(self):
        panel_app.app.config["TESTING"] = True
        self.client = panel_app.app.test_client()
        with self.client.session_transaction() as session:
            session["logged_in"] = True

    def test_resources_endpoint_requires_panel_authentication(self):
        client = panel_app.app.test_client()

        response = client.get("/api/models/resources")

        self.assertEqual(response.status_code, 401)

    def test_resources_endpoint_returns_model_storage_and_csrf_token(self):
        with tempfile.TemporaryDirectory() as model_dir, patch.dict(
            os.environ, {"OLLAMA_MODELS": model_dir, "OLLAMA_CONTEXT_LENGTH": "32768"}
        ), patch.object(
            model_management.psutil, "virtual_memory",
            return_value=type("Memory", (), {"total": 64 * 1024**3})(),
        ), patch.object(
            model_management.psutil, "disk_usage",
            return_value=type("Disk", (), {"free": 100 * 1024**3})(),
        ):
            response = self.client.get("/api/models/resources")

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json["csrf_token"])
        self.assertEqual(response.json["resources"]["total_ram_bytes"], 64 * 1024**3)
        self.assertEqual(response.json["resources"]["free_disk_bytes"], 100 * 1024**3)
        self.assertEqual(response.json["resources"]["context_length"], 32768)

    @patch.object(model_management.HuggingFaceCatalog, "search_models")
    def test_catalog_route_returns_model_list(self, search_models):
        search_models.return_value = {
            "models": [{"id": "owner/model", "downloads": 7}],
            "page": 1,
            "has_more": False,
        }

        response = self.client.get("/api/models/catalog?search=model")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["models"][0]["id"], "owner/model")
        search_models.assert_called_once_with("model", page=1)

    @patch.object(model_management.HuggingFaceCatalog, "get_model")
    @patch.object(model_management, "read_model_resources")
    def test_model_detail_includes_per_file_fit_estimates(self, resources, get_model):
        resources.return_value = {
            "total_ram_bytes": 64 * 1024**3,
            "free_disk_bytes": 100 * 1024**3,
            "context_length": 32768,
            "model_storage_available": True,
        }
        get_model.return_value = {
            "id": "owner/model",
            "files": [{"filename": "Q4_K_M.gguf", "size_bytes": 8 * 1024**3}],
        }

        response = self.client.get("/api/models/catalog/owner/model")

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json["model"]["files"][0]["fit"]["can_download"])
        self.assertEqual(response.json["resources"]["context_length"], 32768)
        self.assertTrue(response.json["model"]["files"][0]["import_supported"])

    @patch("model_downloads.ModelDownloadManager.list_installed")
    def test_installed_route_returns_ollama_models(self, list_installed):
        list_installed.return_value = [{"name": "qwen3.5:2b", "size_bytes": 100}]

        response = self.client.get("/api/models/installed")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["models"][0]["name"], "qwen3.5:2b")

    @patch("model_downloads.ModelDownloadManager.delete_installed")
    def test_delete_route_requires_csrf_and_explicit_confirmation(self, delete_installed):
        delete_installed.return_value = {"deleted": "qwen3.5:2b"}
        with self.client.session_transaction() as session:
            session["model_management_csrf"] = "csrf-value"

        missing_token = self.client.delete(
            "/api/models/installed",
            json={"name": "qwen3.5:2b", "confirm": True},
        )
        no_confirmation = self.client.delete(
            "/api/models/installed",
            json={"name": "qwen3.5:2b", "confirm": False},
            headers={"X-CSRF-Token": "csrf-value"},
        )
        response = self.client.delete(
            "/api/models/installed",
            json={"name": "qwen3.5:2b", "confirm": True},
            headers={"X-CSRF-Token": "csrf-value"},
        )

        self.assertEqual(missing_token.status_code, 403)
        self.assertEqual(no_confirmation.status_code, 400)
        self.assertEqual(response.status_code, 200)
        delete_installed.assert_called_once_with("qwen3.5:2b")

    @patch("model_downloads.ModelDownloadManager.start_download")
    def test_download_route_starts_a_job_with_valid_csrf(self, start_download):
        start_download.return_value = {"id": "job-id", "status": "queued"}
        with self.client.session_transaction() as session:
            session["model_management_csrf"] = "csrf-value"

        response = self.client.post(
            "/api/models/downloads",
            json={"repo_id": "owner/model", "filename": "Q4_K_M.gguf"},
            headers={"X-CSRF-Token": "csrf-value"},
        )

        self.assertEqual(response.status_code, 202)
        self.assertEqual(response.json["job"]["id"], "job-id")
        start_download.assert_called_once_with("owner/model", "Q4_K_M.gguf")

    @patch("model_downloads.ModelDownloadManager.cancel_job")
    def test_download_cancellation_uses_csrf_protected_job_route(self, cancel_job):
        cancel_job.return_value = {"id": "job-id", "status": "downloading"}
        with self.client.session_transaction() as session:
            session["model_management_csrf"] = "csrf-value"

        response = self.client.post(
            "/api/models/downloads/job-id/cancel",
            headers={"X-CSRF-Token": "csrf-value"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["job"]["status"], "downloading")
        cancel_job.assert_called_once_with("job-id")


if __name__ == "__main__":
    unittest.main()
