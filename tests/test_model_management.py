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
    def __init__(self, payload, status_code=200, headers=None):
        self.payload = payload
        self.status_code = status_code
        self.headers = headers or {}
        self.ok = status_code < 400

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
    def test_metadata_lookup_follows_only_same_host_hugging_face_redirects(self, get):
        get.side_effect = [
            FakeResponse(None, status_code=307, headers={
                "Location": "/api/models/lmstudio-community/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-GGUF",
            }),
            FakeResponse({"id": "lmstudio-community/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-GGUF"}),
        ]

        payload = model_management.HuggingFaceCatalog()._get_json(
            "https://huggingface.co/api/models/lmstudio-community/nemotron-3-nano-omni-30b-a3b-reasoning-gguf",
            params={"blobs": "true"},
        )

        self.assertEqual(payload["id"], "lmstudio-community/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-GGUF")
        self.assertEqual(get.call_count, 2)
        self.assertEqual(
            get.call_args_list[1].args[0],
            "https://huggingface.co/api/models/lmstudio-community/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-GGUF",
        )
        self.assertEqual(get.call_args_list[1].kwargs["params"], {"blobs": "true"})

    @patch("model_management.requests.get")
    def test_metadata_lookup_rejects_redirects_to_other_hosts(self, get):
        get.return_value = FakeResponse(None, status_code=307, headers={
            "Location": "https://example.com/collect",
        })

        with self.assertRaises(model_management.ModelManagementError):
            model_management.HuggingFaceCatalog()._get_json(
                "https://huggingface.co/api/models/owner/model"
            )

        get.assert_called_once()

    @patch("model_management.requests.get")
    def test_search_returns_public_gguf_repositories_and_bounded_pages(self, get):
        get.return_value = FakeResponse([
            {
                "id": "owner/model-a-GGUF",
                "private": False,
                "tags": [
                    "gguf",
                    "image-text-to-text",
                    "tool_use",
                    "reasoning",
                    "base_model:Qwen/Qwen3.5-2B",
                ],
                "downloads": 120,
                "likes": 6,
                "pipeline_tag": "image-text-to-text",
                "gguf": {"context_length": 32768},
            },
            {
                "id": "owner/model-unknown-GGUF",
                "private": False,
                "tags": ["gguf"],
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

        self.assertEqual(
            [model["id"] for model in result["models"]],
            ["owner/model-a-GGUF", "owner/model-unknown-GGUF"],
        )
        self.assertFalse(result["has_more"])
        self.assertEqual(
            result["models"][0]["capabilities"],
            {"vision": True, "tools": True, "reasoning": True},
        )
        self.assertEqual(result["models"][0]["context_length"], 32768)
        self.assertEqual(result["models"][0]["parameter_count"], "2B")
        self.assertEqual(
            result["models"][0]["logo_url"],
            "https://huggingface.co/api/avatars/Qwen",
        )
        self.assertEqual(
            result["models"][1]["capabilities"],
            {"vision": None, "tools": None, "reasoning": None},
        )
        self.assertIsNone(result["models"][1]["context_length"])
        self.assertIsNone(result["models"][1]["parameter_count"])
        self.assertEqual(get.call_args.kwargs["params"]["filter"], "gguf")
        self.assertLessEqual(get.call_args.kwargs["params"]["limit"], 101)

    @patch("model_management.requests.get")
    def test_search_does_not_use_lmstudio_avatar_without_base_model_metadata(self, get):
        get.return_value = FakeResponse([{
            "id": "lmstudio-community/other-model-GGUF",
            "private": False,
            "tags": ["gguf"],
        }])

        result = model_management.HuggingFaceCatalog().search_models("other-model")

        self.assertEqual(len(result["models"]), 1)
        self.assertIsNone(result["models"][0]["logo_url"])

    def test_catalog_capabilities_recognize_reasoning_tags_not_code_tags(self):
        reasoning = model_management._catalog_model_capabilities(["reasoning"], None)
        code = model_management._catalog_model_capabilities(["code"], None)

        self.assertIs(reasoning["reasoning"], True)
        self.assertIsNone(code["reasoning"])

    @patch.object(model_management.HuggingFaceCatalog, "_get_json", return_value=[])
    def test_search_includes_curated_models_not_in_popularity_results(self, get_json):
        result = model_management.HuggingFaceCatalog().search_models("Qwen3.8-27B")

        model = next(
            item for item in result["models"]
            if item["id"] == "lmstudio-community/Qwen3.8-27B-GGUF"
        )
        self.assertEqual(
            model["capabilities"],
            {"vision": True, "tools": True, "reasoning": True},
        )
        self.assertEqual(model["parameter_count"], "27B")
        self.assertEqual(model["context_length"], 262144)
        self.assertEqual(model["catalog_source"], "curated")
        self.assertEqual(
            model["logo_url"],
            "https://huggingface.co/api/avatars/qwen",
        )
        get_json.assert_called_once()

    @patch.object(model_management.HuggingFaceCatalog, "_get_json")
    def test_search_overlays_curated_capabilities_on_live_hub_metadata(self, get_json):
        get_json.return_value = [{
            "id": "lmstudio-community/Qwen3.8-27B-GGUF",
            "tags": ["gguf"],
            "downloads": 120,
            "likes": 6,
        }]

        result = model_management.HuggingFaceCatalog().search_models("Qwen3.8-27B")

        self.assertEqual(len(result["models"]), 1)
        self.assertEqual(result["models"][0]["downloads"], 120)
        self.assertEqual(
            result["models"][0]["capabilities"],
            {"vision": True, "tools": True, "reasoning": True},
        )
        self.assertEqual(result["models"][0]["catalog_source"], "curated")

    @patch.object(model_management.HuggingFaceCatalog, "_get_json")
    def test_search_deduplicates_live_results_with_canonical_repository_casing(self, get_json):
        canonical_id = "lmstudio-community/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-GGUF"
        get_json.return_value = [{
            "id": canonical_id,
            "tags": ["gguf"],
            "downloads": 42,
        }]

        result = model_management.HuggingFaceCatalog().search_models("Nemotron")

        matching = [item for item in result["models"] if item["id"].casefold() == canonical_id.casefold()]
        self.assertEqual(len(matching), 1)
        self.assertEqual(matching[0]["id"], canonical_id)
        self.assertEqual(matching[0]["downloads"], 42)
        self.assertEqual(matching[0]["catalog_source"], "curated")

    def test_catalog_manifest_curates_three_capability_models_with_unique_sources(self):
        curated_models = model_management.HuggingFaceCatalog().curated_models
        repo_ids = [model["id"] for model in curated_models]

        self.assertEqual(len(repo_ids), 29)
        self.assertEqual(len(repo_ids), len(set(repo_ids)))
        self.assertTrue(all(
            model["capabilities"] == {"vision": True, "tools": True, "reasoning": True}
            for model in curated_models
        ))

    @patch.object(model_management.HuggingFaceCatalog, "_get_json")
    def test_search_reports_when_the_catalog_result_cap_is_reached(self, get_json):
        get_json.return_value = [
            {"id": f"owner/model-{index}", "tags": ["gguf"]}
            for index in range(model_management.MAX_CATALOG_RESULTS + 1)
        ]

        result = model_management.HuggingFaceCatalog().search_models("ordinary", page=5)

        self.assertTrue(result["limit_reached"])
        self.assertEqual(len(result["models"]), model_management.CATALOG_PAGE_SIZE)

    def test_catalog_capability_values_keep_false_mixed_and_unknown_distinct(self):
        self.assertIs(model_management._catalog_capability_value(True), True)
        self.assertIs(model_management._catalog_capability_value(False), False)
        self.assertEqual(model_management._catalog_capability_value("mixed"), "mixed")
        self.assertIsNone(model_management._catalog_capability_value(None))
        with self.assertRaises(ValueError):
            model_management._catalog_capability_value("unknown")

    @patch("model_management.requests.get")
    def test_search_caps_page_number(self, get):
        catalog = model_management.HuggingFaceCatalog()

        with self.assertRaises(ValueError):
            catalog.search_models("", page=6)

        get.assert_not_called()

    @patch("model_management.requests.get")
    def test_context_lookup_returns_only_reported_gguf_context(self, get):
        get.return_value = FakeResponse({
            "id": "OWNER/MODEL",
            "private": False,
            "gated": False,
            "disabled": False,
            "gguf": {"context_length": 65536},
        })

        result = model_management.HuggingFaceCatalog().get_model_context("owner/model")

        self.assertEqual(result, {"id": "owner/model", "context_length": 65536})
        self.assertEqual(get.call_args.args[0], "https://huggingface.co/api/models/owner/model")

    @patch("model_management.requests.get")
    def test_context_lookup_accepts_canonical_repository_casing(self, get):
        get.side_effect = [
            FakeResponse(None, status_code=307, headers={
                "Location": "/api/models/lmstudio-community/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-GGUF",
            }),
            FakeResponse({
                "id": "lmstudio-community/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-GGUF",
                "private": False,
                "gated": False,
                "disabled": False,
                "gguf": {"context_length": 262144},
            }),
        ]

        result = model_management.HuggingFaceCatalog().get_model_context(
            "lmstudio-community/nemotron-3-nano-omni-30b-a3b-reasoning-gguf"
        )

        self.assertEqual(
            result,
            {
                "id": "lmstudio-community/nemotron-3-nano-omni-30b-a3b-reasoning-gguf",
                "context_length": 262144,
            },
        )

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
    def test_detail_rejects_repositories_without_gguf_metadata(self, get):
        get.return_value = FakeResponse({
            "id": "owner/model",
            "private": False,
            "gated": False,
            "disabled": False,
            "tags": ["text-generation"],
            "siblings": [{"rfilename": "model.gguf", "size": 1234}],
        })

        with self.assertRaises(model_management.ModelManagementError):
            model_management.HuggingFaceCatalog().get_model("owner/model")

    @patch("model_management.requests.get")
    def test_detail_rejects_repositories_without_supported_gguf_weights(self, get):
        get.return_value = FakeResponse({
            "id": "owner/model",
            "private": False,
            "gated": False,
            "disabled": False,
            "tags": ["gguf"],
            "siblings": [
                {"rfilename": "mmproj-model.gguf", "size": 1234},
                {"rfilename": "model-00001-of-00002.gguf", "size": 1234},
            ],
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

    def test_models_tab_exposes_capabilities_type_filter_and_server_fit_controls(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertEqual(response.status_code, 200)
        self.assertIn('data-tab="models"', page)
        self.assertIn('id="tab-models"', page)
        self.assertIn('class="model-manager-copy"', page)
        self.assertNotIn('id="model-catalog-count"', page)
        self.assertIn('id="model-filter-open"', page)
        self.assertIn('data-lucide="funnel"', page)
        self.assertIn('id="model-filter-panel"', page)
        self.assertIn('role="dialog"', page)
        self.assertIn('id="model-filter-type"', page)
        self.assertIn('id="model-filter-capability-vision"', page)
        self.assertIn('id="model-filter-capability-tools"', page)
        self.assertIn('id="model-filter-capability-reasoning"', page)
        self.assertIn('id="model-filter-min-parameters"', page)
        self.assertIn('id="model-filter-max-parameters"', page)
        self.assertIn('id="model-filter-min-context"', page)
        self.assertIn('id="model-filter-max-context"', page)
        self.assertIn(
            ".model-manager-layout > .model-panel > .model-panel-header { min-height:49px; }",
            page,
        )
        self.assertIn("function filterModelCatalog", page)
        self.assertIn("function parseModelParameterCount", page)
        self.assertIn("function displayCatalogModelName(repoId)", page)
        self.assertIn("displayCatalogModelName(model.id)", page)
        self.assertIn("displayCatalogModelName(job.repo_id)", page)
        self.assertIn("filterSearchActive: false", page)
        self.assertIn("async function fetchModelCatalogMatches(restart = false)", page)
        self.assertIn("fetchModelCatalogMatches(true)", page)
        self.assertIn("fetchModelCatalogMatches(false)", page)
        self.assertIn("Searching additional Hugging Face results for models matching these filters…", page)
        self.assertIn("No matches were found in the first 100 catalog results", page)
        self.assertIn("model.catalog_source === 'curated'", page)
        self.assertIn("supported === 'mixed'", page)
        self.assertIn("capabilities[capability] !== true", page)
        self.assertIn("catalogLimitReached: false", page)
        self.assertIn("if (!$('model-filter-error').hidden) return;", page)
        self.assertIn("$('model-filter-open').addEventListener('click'", page)
        self.assertIn(".model-filter-panel { left:0; right:auto; width:min(340px,calc(100vw - 48px)); }", page)
        self.assertIn(".model-filter-note,.model-filter-range-unit { color:#8d9b9d; }", page)
        self.assertIn(".model-filter-panel .field::placeholder { color:#8d9b9d; }", page)
        self.assertIn(".model-manager-header { display:flex; align-items:stretch;", page)
        self.assertIn(".model-resource-strip { flex:0 0 230px; display:flex; flex-direction:column;", page)
        self.assertIn(".model-search-wrap { position:relative; display:flex; align-items:stretch;", page)
        self.assertIn(".model-search-icon { position:absolute; top:50%; left:10px; display:flex; align-items:center; justify-content:center; width:14px; height:14px;", page)
        self.assertIn("gap:8px; padding:7px 10px; background:#101619;", page)
        self.assertIn("class: `model-catalog-icon", page)
        self.assertIn("class: 'model-catalog-logo'", page)
        self.assertIn("text: displayCatalogModelName(model.id).slice(0, 1).toUpperCase()", page)
        self.assertIn("modelCapabilityBadge('brain', 'Reasoning'", page)
        self.assertIn("M17.707 6.294A3 3 0 1 0 12 5a3 3 0 1 0-5.707 1.294", page)
        self.assertIn("class: 'model-catalog-context'", page)
        self.assertIn("catalog-context/", page)
        self.assertIn("new IntersectionObserver", page)
        self.assertIn("model.logo_url", page)
        self.assertIn("model.parameter_count", page)
        self.assertIn("Parameters not reported", page)
        self.assertNotIn("text: `${formatModelCount(model.downloads)} downloads`", page)
        self.assertIn("pipeline_tag || 'unknown'", page)
        self.assertIn("file.fit?.can_download === true", page)
        self.assertIn("disabled: !fitAllowed || missingToken", page)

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

    @patch.object(model_management.HuggingFaceCatalog, "get_model_context")
    def test_catalog_context_route_returns_reported_length(self, get_context):
        get_context.return_value = {"id": "owner/model", "context_length": 65536}

        response = self.client.get("/api/models/catalog-context/owner/model")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json, {"model": get_context.return_value})
        get_context.assert_called_once_with("owner/model")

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
