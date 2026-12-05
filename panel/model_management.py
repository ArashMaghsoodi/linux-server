"""Hugging Face model discovery and conservative local-fit estimates."""
import json
import math
import logging
import os
import re
import secrets
from urllib.parse import quote, urljoin, urlsplit

import psutil
import requests
from flask import Blueprint, jsonify, request, session


HUGGING_FACE_API = "https://huggingface.co/api"
CATALOG_PAGE_SIZE = 20
MAX_CATALOG_PAGES = 5
MAX_CATALOG_RESULTS = CATALOG_PAGE_SIZE * MAX_CATALOG_PAGES
DISK_RESERVE_BYTES = 5 * 1024**3
RAM_FILE_MULTIPLIER = 1.5
RAM_BUDGET_RATIO = 0.75
_REPO_PART_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
_SPLIT_GGUF_RE = re.compile(r"-\d{5}-of-\d{5}\.gguf$", re.IGNORECASE)
_PARAMETER_COUNT_RE = re.compile(
    r"(?<![A-Za-z0-9.])(?:(?P<experts>\d+)\s*[x×]\s*)?"
    r"(?P<size>\d+(?:\.\d+)?)\s*(?P<unit>[BM])(?=$|[^A-Za-z0-9])",
    re.IGNORECASE,
)
_CATALOG_MANIFEST_PATH = os.path.join(os.path.dirname(__file__), "model_catalog_manifest.json")


class ModelManagementError(RuntimeError):
    def __init__(self, message, status_code=502):
        super().__init__(message)
        self.status_code = status_code


def validate_hf_repo_id(repo_id):
    if not isinstance(repo_id, str) or len(repo_id) > 193:
        raise ValueError("Invalid Hugging Face model ID")
    parts = repo_id.split("/")
    if len(parts) != 2 or not all(_REPO_PART_RE.fullmatch(part) for part in parts):
        raise ValueError("Invalid Hugging Face model ID")
    return repo_id


def validate_hf_gguf_path(filename):
    if (
        not isinstance(filename, str)
        or len(filename) > 500
        or "\\" in filename
        or filename.startswith("/")
        or any(ord(char) < 32 for char in filename)
        or not filename.lower().endswith(".gguf")
    ):
        raise ValueError("Invalid GGUF filename")
    parts = filename.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError("Invalid GGUF filename")
    return filename


def gguf_import_reason(filename):
    if filename.lower().startswith("mmproj-"):
        return "Vision projector files are auxiliary and cannot be imported by themselves."
    if _SPLIT_GGUF_RE.search(filename):
        return "Split GGUF files require all shards and are not supported by this importer."
    return None


def _catalog_model_capabilities(tags, pipeline_tag):
    normalized_tags = {
        tag.strip().lower().replace("-", "_").replace(" ", "_")
        for tag in tags
        if isinstance(tag, str)
    }
    normalized_pipeline = (
        pipeline_tag.strip().lower().replace("-", "_").replace(" ", "_")
        if isinstance(pipeline_tag, str)
        else ""
    )
    vision_pipelines = {
        "image_text_to_text",
        "image_to_text",
        "visual_question_answering",
        "video_text_to_text",
        "image_to_video",
        "text_to_video",
    }
    return {
        "vision": True if normalized_pipeline in vision_pipelines or normalized_tags.intersection(
            {"vision", "image_text_to_text", "image_to_text", "visual_question_answering"}
        ) else None,
        "tools": True if normalized_tags.intersection(
            {"tools", "tool_use", "tool_calling", "function_calling", "function_call"}
        ) else None,
        "reasoning": True if normalized_tags.intersection(
            {"reasoning", "reasoning_model", "reasoning_capability", "chain_of_thought"}
        ) else None,
    }


def _catalog_capability_value(value):
    if value is None or isinstance(value, bool) or value == "mixed":
        return value
    raise ValueError("Capability metadata must be true, false, mixed, or omitted")


def _load_catalog_manifest():
    with open(_CATALOG_MANIFEST_PATH, encoding="utf-8") as manifest_file:
        manifest = json.load(manifest_file)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("models"), list):
        raise ValueError("Model catalog manifest must contain a models list")

    curated_models = []
    seen_repo_ids = set()
    for model in manifest["models"]:
        if (
            not isinstance(model, dict)
            or not isinstance(model.get("model"), str)
            or not model["model"].strip()
        ):
            raise ValueError("Each catalog manifest model must have a model identifier")
        metadata = model.get("metadataOverrides")
        compatibility_types = metadata.get("compatibilityTypes") if isinstance(metadata, dict) else None
        if not isinstance(compatibility_types, list) or "gguf" not in compatibility_types:
            raise ValueError("Each curated catalog model must declare GGUF compatibility")
        capabilities = {
            "vision": _catalog_capability_value(metadata.get("vision")),
            "tools": _catalog_capability_value(metadata.get("trainedForToolUse")),
            "reasoning": _catalog_capability_value(metadata.get("reasoning")),
        }
        sources = []
        bases = model.get("base")
        if not isinstance(bases, list):
            raise ValueError("Each curated catalog model must have a base list")
        for base in bases:
            if not isinstance(base, dict) or not isinstance(base.get("sources"), list):
                raise ValueError("Each catalog model base must declare its sources")
            for source in base["sources"]:
                if not isinstance(source, dict) or source.get("type") != "huggingface":
                    raise ValueError("Curated GGUF sources must be Hugging Face repositories")
                user = source.get("user")
                repo = source.get("repo")
                repo_id = validate_hf_repo_id(f"{user}/{repo}")
                if base.get("key") != repo_id or repo_id in seen_repo_ids:
                    raise ValueError("Curated Hugging Face source keys must be unique and match their repository")
                seen_repo_ids.add(repo_id)
                sources.append({
                    "id": repo_id,
                    "capabilities": capabilities,
                    "parameter_count": _first_parameter_string(metadata.get("paramsStrings")),
                    "context_length": _first_context_length(metadata.get("contextLengths")),
                    "model": model["model"],
                })
        if not sources:
            raise ValueError("Each curated catalog model must have a Hugging Face source")
        curated_models.extend(sources)
    return curated_models


def _first_parameter_string(values):
    if isinstance(values, list):
        return next((value for value in values if isinstance(value, str) and value.strip()), None)
    return None


def _first_context_length(values):
    if isinstance(values, list):
        return next(
            (value for value in values
             if isinstance(value, int) and not isinstance(value, bool) and value > 0),
            None,
        )
    return None


def _catalog_model_logo_url(repo_id, tags, manifest_model=None):
    model_ids = (
        [manifest_model.get("model")]
        if manifest_model
        else [
            tag.partition(":")[2]
            for tag in tags
            if isinstance(tag, str) and tag.startswith("base_model:")
        ]
    )
    for model_id in model_ids:
        try:
            validate_hf_repo_id(model_id)
        except ValueError:
            continue
        publisher = model_id.partition("/")[0]
        return f"{HUGGING_FACE_API}/avatars/{quote(publisher, safe='')}"

    publisher = repo_id.partition("/")[0]
    if publisher.casefold() == "lmstudio-community":
        return None
    return f"{HUGGING_FACE_API}/avatars/{quote(publisher, safe='')}"


def _model_parameter_count(repo_id, tags):
    base_models = [
        tag.partition(":")[2]
        for tag in tags
        if isinstance(tag, str) and tag.startswith("base_model:")
    ]
    for candidate in (*base_models, repo_id):
        match = _PARAMETER_COUNT_RE.search(candidate)
        if match:
            size = f"{match.group('size')}{match.group('unit').upper()}"
            experts = match.group("experts")
            return f"{experts}×{size}" if experts else size
    return None


def estimate_model_fit(file_size_bytes, total_ram_bytes, free_disk_bytes):
    if (
        not isinstance(file_size_bytes, (int, float))
        or isinstance(file_size_bytes, bool)
        or file_size_bytes <= 0
        or not isinstance(total_ram_bytes, (int, float))
        or isinstance(total_ram_bytes, bool)
        or total_ram_bytes <= 0
        or not isinstance(free_disk_bytes, (int, float))
        or isinstance(free_disk_bytes, bool)
        or free_disk_bytes < 0
    ):
        return {
            "can_download": False,
            "reason": "Model size or server RAM/storage information is unavailable.",
            "estimated_ram_bytes": None,
            "ram_limit_bytes": None,
            "required_disk_bytes": None,
            "free_disk_bytes": free_disk_bytes if isinstance(free_disk_bytes, int) else None,
        }

    estimated_ram = math.ceil(file_size_bytes * RAM_FILE_MULTIPLIER)
    ram_limit = math.floor(total_ram_bytes * RAM_BUDGET_RATIO)
    required_disk = file_size_bytes * 2 + DISK_RESERVE_BYTES
    reason = None
    if estimated_ram > ram_limit:
        reason = "Estimated RAM use exceeds 75% of this server's total RAM."
    elif free_disk_bytes < required_disk:
        reason = "Not enough free disk space in model storage for download and import."

    return {
        "can_download": reason is None,
        "reason": reason,
        "estimated_ram_bytes": estimated_ram,
        "ram_limit_bytes": ram_limit,
        "required_disk_bytes": required_disk,
        "free_disk_bytes": free_disk_bytes,
    }


class HuggingFaceCatalog:
    def __init__(self):
        self.curated_models = _load_catalog_manifest()

    def _get_json(self, url, params=None):
        current_url = url
        current_params = params
        redirect_count = 0
        while True:
            try:
                response = requests.get(
                    current_url,
                    params=current_params,
                    headers={"Accept": "application/json", "User-Agent": "linux-server-model-manager"},
                    timeout=(4, 20),
                    allow_redirects=False,
                )
            except requests.RequestException as error:
                raise ModelManagementError("Hugging Face is unavailable. Try again shortly.") from error
            if response.status_code not in {301, 302, 303, 307, 308}:
                break
            if redirect_count >= 3:
                response.close()
                raise ModelManagementError("Hugging Face returned too many redirects.")
            location = response.headers.get("Location")
            if not isinstance(location, str) or not location:
                response.close()
                raise ModelManagementError("Hugging Face returned an invalid redirect.")
            try:
                redirect_url = urljoin(current_url, location)
                redirect = urlsplit(redirect_url)
                redirect_port = redirect.port
            except ValueError as error:
                response.close()
                raise ModelManagementError("Hugging Face returned an invalid redirect.") from error
            if (
                redirect.scheme != "https"
                or redirect.hostname != "huggingface.co"
                or redirect_port not in (None, 443)
                or redirect.username is not None
                or redirect.password is not None
            ):
                response.close()
                raise ModelManagementError("Hugging Face returned an unsafe redirect.")
            response.close()
            current_url = redirect_url
            current_params = params if not redirect.query else None
            redirect_count += 1
        try:
            if response.status_code == 404:
                raise ModelManagementError("Model not found or not publicly accessible.", 404)
            if not response.ok:
                raise ModelManagementError(
                    f"Hugging Face rejected the request (HTTP {response.status_code}).",
                    503 if response.status_code == 429 else 502,
                )
            try:
                return response.json()
            except ValueError as error:
                raise ModelManagementError("Hugging Face returned invalid model metadata.") from error
        finally:
            response.close()

    def search_models(self, search="", page=1):
        if not isinstance(search, str) or len(search) > 100:
            raise ValueError("Search text must be 100 characters or fewer")
        if not isinstance(page, int) or isinstance(page, bool) or not 1 <= page <= MAX_CATALOG_PAGES:
            raise ValueError("Catalog page is out of range")

        limit = min(page * CATALOG_PAGE_SIZE + 1, MAX_CATALOG_RESULTS + 1)
        params = {
            "filter": "gguf",
            "sort": "downloads",
            "direction": "-1",
            "limit": limit,
            "full": "true",
        }
        if search.strip():
            params["search"] = search.strip()
        payload = self._get_json(f"{HUGGING_FACE_API}/models", params=params)
        if not isinstance(payload, list):
            raise ModelManagementError("Hugging Face returned an unexpected catalog response.")

        query = search.strip().casefold()
        curated = [
            item for item in self.curated_models
            if not query or query in item["model"].casefold() or query in item["id"].casefold()
        ]
        curated_by_id = {item["id"].casefold(): item for item in curated}
        discovered = {}
        for item in payload[:MAX_CATALOG_RESULTS + 1]:
            if not isinstance(item, dict) or item.get("private") is True or item.get("gated") not in (None, False, "false"):
                continue
            repo_id = item.get("id") or item.get("modelId")
            try:
                validate_hf_repo_id(repo_id)
            except ValueError:
                continue
            tags = item.get("tags")
            if not isinstance(tags, list) or not any(tag == "gguf" for tag in tags):
                continue
            pipeline_tag = item.get("pipeline_tag") if isinstance(item.get("pipeline_tag"), str) else None
            gguf = item.get("gguf") if isinstance(item.get("gguf"), dict) else {}
            context_length = gguf.get("context_length")
            if not isinstance(context_length, int) or isinstance(context_length, bool) or context_length <= 0:
                context_length = None
            manifest_model = curated_by_id.get(repo_id.casefold())
            capabilities = _catalog_model_capabilities(tags, pipeline_tag)
            if manifest_model:
                for capability, value in manifest_model["capabilities"].items():
                    if value is not None:
                        capabilities[capability] = value
                context_length = context_length or manifest_model["context_length"]
            discovered[repo_id] = {
                "id": repo_id,
                "downloads": item.get("downloads") if isinstance(item.get("downloads"), int) else 0,
                "likes": item.get("likes") if isinstance(item.get("likes"), int) else 0,
                "pipeline_tag": pipeline_tag or ("image-text-to-text" if manifest_model else None),
                "last_modified": item.get("lastModified") if isinstance(item.get("lastModified"), str) else None,
                "capabilities": capabilities,
                "context_length": context_length,
                "parameter_count": _model_parameter_count(repo_id, tags)
                or (manifest_model and manifest_model["parameter_count"]),
                "logo_url": _catalog_model_logo_url(repo_id, tags, manifest_model),
                "license": next(
                    (tag.partition(":")[2] for tag in tags if isinstance(tag, str) and tag.startswith("license:")),
                    None,
                ),
                "catalog_source": "curated" if manifest_model else "huggingface",
            }

        models = []
        for manifest_model in curated:
            live_model = discovered.pop(manifest_model["id"], None)
            if live_model is None:
                matching_id = next(
                    (repo_id for repo_id in discovered if repo_id.casefold() == manifest_model["id"].casefold()),
                    None,
                )
                if matching_id is not None:
                    live_model = discovered.pop(matching_id)
            if live_model:
                models.append(live_model)
                continue
            models.append({
                "id": manifest_model["id"],
                "downloads": 0,
                "likes": 0,
                "pipeline_tag": "image-text-to-text",
                "last_modified": None,
                "capabilities": manifest_model["capabilities"],
                "context_length": manifest_model["context_length"],
                "parameter_count": manifest_model["parameter_count"],
                "logo_url": _catalog_model_logo_url(manifest_model["id"], [], manifest_model),
                "license": None,
                "catalog_source": "curated",
            })
        models.extend(discovered.values())
        models = models[:MAX_CATALOG_RESULTS + 1]
        start = (page - 1) * CATALOG_PAGE_SIZE
        page_models = models[start:start + CATALOG_PAGE_SIZE]
        has_more = page < MAX_CATALOG_PAGES and len(models) > start + CATALOG_PAGE_SIZE
        limit_reached = page == MAX_CATALOG_PAGES and len(models) > MAX_CATALOG_RESULTS
        return {
            "models": page_models,
            "page": page,
            "has_more": has_more,
            "limit_reached": limit_reached,
        }

    def get_model(self, repo_id):
        validate_hf_repo_id(repo_id)
        encoded_id = quote(repo_id, safe="/")
        payload = self._get_json(
            f"{HUGGING_FACE_API}/models/{encoded_id}",
            params={"blobs": "true"},
        )
        if not isinstance(payload, dict) or payload.get("private") is True or payload.get("gated") not in (None, False, "false") or payload.get("disabled") is True:
            raise ModelManagementError("Model not found or not publicly accessible.", 404)
        response_repo_id = payload.get("id") or payload.get("modelId")
        if not isinstance(response_repo_id, str) or response_repo_id.casefold() != repo_id.casefold():
            raise ModelManagementError("Hugging Face returned mismatched model metadata.")

        tags = payload.get("tags") if isinstance(payload.get("tags"), list) else []
        if "gguf" not in tags:
            raise ModelManagementError("Model is no longer a public GGUF repository.", 404)
        siblings = payload.get("siblings")
        if not isinstance(siblings, list):
            raise ModelManagementError("Hugging Face returned an incomplete file listing.")

        files = []
        for sibling in siblings:
            if not isinstance(sibling, dict):
                continue
            filename = sibling.get("rfilename")
            try:
                validate_hf_gguf_path(filename)
            except ValueError:
                continue
            size = sibling.get("size")
            if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
                continue
            lfs = sibling.get("lfs")
            sha256 = lfs.get("sha256") if isinstance(lfs, dict) else None
            files.append({
                "filename": filename,
                "size_bytes": size,
                "sha256": sha256 if isinstance(sha256, str) and re.fullmatch(r"[a-fA-F0-9]{64}", sha256) else None,
            })

        if not any(gguf_import_reason(model_file["filename"]) is None for model_file in files):
            raise ModelManagementError("Public GGUF repository has no supported single-file model weights.", 404)

        gguf = payload.get("gguf") if isinstance(payload.get("gguf"), dict) else {}
        card = payload.get("cardData") if isinstance(payload.get("cardData"), dict) else {}
        return {
            "id": repo_id,
            "downloads": payload.get("downloads") if isinstance(payload.get("downloads"), int) else 0,
            "likes": payload.get("likes") if isinstance(payload.get("likes"), int) else 0,
            "last_modified": payload.get("lastModified") if isinstance(payload.get("lastModified"), str) else None,
            "license": card.get("license") if isinstance(card.get("license"), str) else None,
            "base_model": card.get("base_model") if isinstance(card.get("base_model"), str) else None,
            "architecture": gguf.get("architecture") if isinstance(gguf.get("architecture"), str) else None,
            "context_length": gguf.get("context_length") if isinstance(gguf.get("context_length"), int) else None,
            "sha": payload.get("sha") if isinstance(payload.get("sha"), str) and re.fullmatch(r"[a-fA-F0-9]{40,64}", payload.get("sha")) else None,
            "tags": [tag for tag in tags if isinstance(tag, str) and (tag.startswith("license:") or tag.startswith("base_model:"))][:30],
            "files": files,
        }

    def get_model_context(self, repo_id):
        validate_hf_repo_id(repo_id)
        encoded_id = quote(repo_id, safe="/")
        payload = self._get_json(f"{HUGGING_FACE_API}/models/{encoded_id}")
        if (
            not isinstance(payload, dict)
            or payload.get("private") is True
            or payload.get("gated") not in (None, False, "false")
            or payload.get("disabled") is True
        ):
            raise ModelManagementError("Model not found or not publicly accessible.", 404)
        response_repo_id = payload.get("id") or payload.get("modelId")
        if not isinstance(response_repo_id, str) or response_repo_id.casefold() != repo_id.casefold():
            raise ModelManagementError("Hugging Face returned mismatched model metadata.")

        gguf = payload.get("gguf") if isinstance(payload.get("gguf"), dict) else {}
        context_length = gguf.get("context_length")
        if not isinstance(context_length, int) or isinstance(context_length, bool) or context_length <= 0:
            context_length = None
        return {"id": repo_id, "context_length": context_length}


def read_model_resources():
    total_ram = psutil.virtual_memory().total
    model_directory = os.environ.get("OLLAMA_MODELS", "").strip()
    free_disk = None
    storage_available = bool(
        model_directory
        and os.path.isdir(model_directory)
        and os.access(model_directory, os.W_OK)
    )
    if storage_available:
        try:
            free_disk = psutil.disk_usage(model_directory).free
        except OSError:
            logging.getLogger(__name__).warning(
                "Could not read free space for the configured Ollama model directory."
            )

    raw_context_length = os.environ.get("OLLAMA_CONTEXT_LENGTH", "")
    context_length = (
        int(raw_context_length)
        if raw_context_length.isdigit() and int(raw_context_length) > 0
        else None
    )
    return {
        "total_ram_bytes": total_ram if isinstance(total_ram, int) and total_ram > 0 else None,
        "free_disk_bytes": free_disk if isinstance(free_disk, int) and free_disk >= 0 else None,
        "context_length": context_length,
        "model_storage_available": storage_available,
    }


def create_model_management_blueprint(login_required):
    blueprint = Blueprint("model_management", __name__, url_prefix="/api/models")
    catalog = HuggingFaceCatalog()
    try:
        from .model_downloads import ModelDownloadManager
    except ImportError:
        from model_downloads import ModelDownloadManager
    download_manager = ModelDownloadManager(catalog)

    @blueprint.before_request
    @login_required
    def authenticate():
        if request.method in {"POST", "DELETE"}:
            expected = session.get("model_management_csrf")
            provided = request.headers.get("X-CSRF-Token", "")
            if not expected or not secrets.compare_digest(expected, provided):
                return jsonify(error="CSRF validation failed"), 403
        return None

    @blueprint.get("/resources")
    def resources():
        token = session.get("model_management_csrf")
        if not token:
            token = secrets.token_urlsafe(32)
            session["model_management_csrf"] = token
        return jsonify(
            csrf_token=token,
            resources=read_model_resources(),
            retention="best_effort",
        )

    @blueprint.get("/catalog")
    def search_catalog():
        try:
            page = int(request.args.get("page", "1"))
            result = catalog.search_models(request.args.get("search", ""), page=page)
        except ValueError as error:
            return jsonify(error=str(error)), 400
        except ModelManagementError as error:
            return jsonify(error=str(error)), error.status_code
        return jsonify(result)

    @blueprint.get("/catalog-context/<path:repo_id>")
    def model_context(repo_id):
        try:
            result = catalog.get_model_context(repo_id)
        except ValueError as error:
            return jsonify(error=str(error)), 400
        except ModelManagementError as error:
            return jsonify(error=str(error)), error.status_code
        return jsonify(model=result)

    @blueprint.get("/catalog/<path:repo_id>")
    def model_detail(repo_id):
        try:
            result = catalog.get_model(repo_id)
        except ValueError as error:
            return jsonify(error=str(error)), 400
        except ModelManagementError as error:
            return jsonify(error=str(error)), error.status_code

        resources = read_model_resources()
        for model_file in result["files"]:
            unsupported_reason = gguf_import_reason(model_file["filename"])
            model_file["import_supported"] = unsupported_reason is None
            model_file["import_reason"] = unsupported_reason
            model_file["fit"] = estimate_model_fit(
                model_file["size_bytes"],
                resources["total_ram_bytes"],
                resources["free_disk_bytes"],
            )
        return jsonify(model=result, resources=resources)

    @blueprint.get("/installed")
    def installed_models():
        try:
            models = download_manager.list_installed()
        except ModelManagementError as error:
            return jsonify(error=str(error)), error.status_code
        return jsonify(models=models)

    @blueprint.delete("/installed")
    def delete_installed_model():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or not isinstance(payload.get("name"), str):
            return jsonify(error="Provide an installed model name"), 400
        if payload.get("confirm") is not True:
            return jsonify(error="Explicit confirmation is required to delete a model"), 400
        try:
            result = download_manager.delete_installed(payload["name"])
        except ValueError as error:
            return jsonify(error=str(error)), 400
        except ModelManagementError as error:
            return jsonify(error=str(error)), error.status_code
        return jsonify(result)

    @blueprint.get("/downloads")
    def list_download_jobs():
        return jsonify(jobs=download_manager.list_jobs())

    @blueprint.post("/downloads")
    def start_download():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify(error="Invalid JSON body"), 400
        repo_id = payload.get("repo_id")
        filename = payload.get("filename")
        try:
            result = download_manager.start_download(repo_id, filename)
        except ValueError as error:
            return jsonify(error=str(error)), 400
        except ModelManagementError as error:
            return jsonify(error=str(error)), error.status_code
        return jsonify(job=result), 202

    @blueprint.get("/downloads/<job_id>")
    def get_download_job(job_id):
        try:
            result = download_manager.get_job(job_id)
        except ModelManagementError as error:
            return jsonify(error=str(error)), error.status_code
        return jsonify(job=result)

    @blueprint.post("/downloads/<job_id>/cancel")
    def cancel_download(job_id):
        try:
            result = download_manager.cancel_job(job_id)
        except ModelManagementError as error:
            return jsonify(error=str(error)), error.status_code
        return jsonify(job=result)

    return blueprint
