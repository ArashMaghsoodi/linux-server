"""Secure GGUF downloads, Ollama imports, and installed-model operations."""
import hashlib
import ipaddress
import logging
import os
import re
import secrets
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import quote, urljoin, urlsplit

import requests

try:
    from .model_management import (
        ModelManagementError,
        HuggingFaceCatalog,
        estimate_model_fit,
        read_model_resources,
        gguf_import_reason,
        validate_hf_gguf_path,
        validate_hf_repo_id,
    )
except ImportError:
    from model_management import (
        ModelManagementError,
        HuggingFaceCatalog,
        estimate_model_fit,
        read_model_resources,
        gguf_import_reason,
        validate_hf_gguf_path,
        validate_hf_repo_id,
    )


_HF_DOWNLOAD_HOSTS = ("huggingface.co", "hf.co")
_REDIRECT_STATUSES = {301, 302, 303, 307, 308}
_MODEL_SHA_RE = re.compile(r"^[a-fA-F0-9]{40,64}$")
_SHA256_RE = re.compile(r"^[a-fA-F0-9]{64}$")


def validate_download_url(url):
    if not isinstance(url, str) or any(ord(char) < 32 for char in url):
        raise ValueError("Invalid Hugging Face download URL")
    parsed = urlsplit(url)
    hostname = (parsed.hostname or "").lower()
    allowed_host = any(
        hostname == domain or hostname.endswith(f".{domain}")
        for domain in _HF_DOWNLOAD_HOSTS
    )
    try:
        port = parsed.port
    except ValueError as error:
        raise ValueError("Invalid Hugging Face download URL") from error
    if (
        parsed.scheme != "https"
        or not allowed_host
        or parsed.username
        or parsed.password
        or port not in (None, 443)
        or parsed.fragment
    ):
        raise ValueError("Hugging Face provided an unsupported download location")
    return url


def _require_public_dns(url):
    hostname = urlsplit(url).hostname
    try:
        records = socket.getaddrinfo(hostname, 443, type=socket.SOCK_STREAM)
    except socket.gaierror as error:
        raise ModelManagementError("Hugging Face download host could not be resolved.") from error
    addresses = {record[4][0] for record in records}
    if not addresses or any(not ipaddress.ip_address(address).is_global for address in addresses):
        raise ModelManagementError("Hugging Face returned a non-public download host.")


def download_hf_file(
    url,
    target,
    expected_size,
    expected_sha256,
    progress_callback,
    cancelled,
    http_get=None,
):
    if not isinstance(expected_size, int) or isinstance(expected_size, bool) or expected_size <= 0:
        raise ValueError("GGUF file size is unavailable")
    if expected_sha256 is not None and not _SHA256_RE.fullmatch(expected_sha256):
        raise ValueError("Invalid model checksum metadata")
    get = http_get or requests.get
    current_url = validate_download_url(url)

    for _ in range(6):
        _require_public_dns(current_url)
        try:
            response = get(
                current_url,
                headers={"User-Agent": "linux-server-model-manager"},
                timeout=(5, 60),
                stream=True,
                allow_redirects=False,
            )
        except requests.RequestException as error:
            raise ModelManagementError("Hugging Face download failed. Try again shortly.") from error
        if response.status_code in _REDIRECT_STATUSES:
            location = response.headers.get("Location")
            response.close()
            if not location:
                raise ModelManagementError("Hugging Face returned an invalid download redirect.")
            current_url = validate_download_url(urljoin(current_url, location))
            continue
        break
    else:
        raise ModelManagementError("Hugging Face returned too many download redirects.")

    try:
        if not response.ok:
            raise ModelManagementError(
                f"Hugging Face could not provide this file (HTTP {response.status_code}).",
                404 if response.status_code == 404 else 502,
            )
        content_length = response.headers.get("Content-Length")
        if content_length:
            try:
                content_length_bytes = int(content_length)
            except ValueError as error:
                raise ModelManagementError("Hugging Face returned invalid file size metadata.") from error
            if content_length_bytes != expected_size:
                raise ModelManagementError("Downloaded file size does not match model metadata.")

        downloaded = 0
        digest = hashlib.sha256()
        with Path(target).open("wb") as file_handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if cancelled.is_set():
                    raise DownloadCancelled()
                if not chunk:
                    continue
                downloaded += len(chunk)
                if downloaded > expected_size:
                    raise ModelManagementError("Downloaded file exceeded its reported size.")
                file_handle.write(chunk)
                digest.update(chunk)
                progress_callback(downloaded)
        if downloaded != expected_size:
            raise ModelManagementError("Downloaded file size does not match model metadata.")
        if expected_sha256 and digest.hexdigest().lower() != expected_sha256.lower():
            raise ModelManagementError("Downloaded file failed its SHA-256 integrity check.")
    except requests.RequestException as error:
        raise ModelManagementError("Hugging Face download was interrupted. Try again shortly.") from error
    finally:
        response.close()


class DownloadCancelled(RuntimeError):
    pass


def _ollama_base_url():
    configured = (os.environ.get("OLLAMA_HOST") or "127.0.0.1:11434").strip().rstrip("/")
    if "://" not in configured:
        configured = f"http://{configured}"
    parsed = urlsplit(configured)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.username or parsed.password:
        raise ModelManagementError("The configured Ollama endpoint is invalid.", 503)
    return f"{parsed.scheme}://{parsed.netloc}"


def _ollama_models_from_payload(payload):
    if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
        raise ModelManagementError("Ollama returned an unexpected model list.")
    models = []
    for item in payload["models"]:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            continue
        details = item.get("details") if isinstance(item.get("details"), dict) else {}
        models.append({
            "name": item["name"],
            "size_bytes": item.get("size") if isinstance(item.get("size"), int) else None,
            "modified_at": item.get("modified_at") if isinstance(item.get("modified_at"), str) else None,
            "family": details.get("family") if isinstance(details.get("family"), str) else None,
            "parameter_size": details.get("parameter_size") if isinstance(details.get("parameter_size"), str) else None,
            "quantization": details.get("quantization_level") if isinstance(details.get("quantization_level"), str) else None,
        })
    return sorted(models, key=lambda model: model["name"].casefold())


class ModelDownloadManager:
    def __init__(self, catalog=None):
        self.catalog = catalog or HuggingFaceCatalog()
        self._jobs = {}
        self._lock = threading.RLock()

    def _ollama_response(self, method, path, **kwargs):
        try:
            response = getattr(requests, method)(
                f"{_ollama_base_url()}{path}",
                timeout=(4, 60),
                allow_redirects=False,
                **kwargs,
            )
        except requests.RequestException as error:
            raise ModelManagementError("Ollama is unavailable. Check the server's Ollama service.", 503) from error
        return response

    def list_installed(self):
        response = self._ollama_response("get", "/api/tags")
        try:
            if not response.ok:
                raise ModelManagementError(
                    f"Ollama returned HTTP {response.status_code} while listing models.",
                    503,
                )
            try:
                payload = response.json()
            except ValueError as error:
                raise ModelManagementError("Ollama returned invalid model metadata.", 503) from error
            return _ollama_models_from_payload(payload)
        finally:
            response.close()

    def delete_installed(self, model_name):
        if (
            not isinstance(model_name, str)
            or not model_name
            or len(model_name) > 200
            or any(ord(char) < 32 for char in model_name)
        ):
            raise ValueError("Invalid installed model name")
        installed = self.list_installed()
        if model_name not in {model["name"] for model in installed}:
            raise ModelManagementError("That model is not currently installed.", 404)

        response = self._ollama_response(
            "delete",
            "/api/delete",
            json={"model": model_name},
        )
        try:
            if not response.ok:
                raise ModelManagementError(
                    f"Ollama could not delete this model (HTTP {response.status_code}).",
                    502,
                )
        finally:
            response.close()
        return {"deleted": model_name}

    def start_download(self, repo_id, filename):
        validate_hf_repo_id(repo_id)
        validate_hf_gguf_path(filename)
        model = self.catalog.get_model(repo_id)
        model_file = next((item for item in model["files"] if item["filename"] == filename), None)
        if model_file is None:
            raise ModelManagementError("The selected GGUF file is not available in this repository.", 404)
        unsupported_reason = gguf_import_reason(filename)
        if unsupported_reason:
            raise ModelManagementError(unsupported_reason, 422)
        revision = model.get("sha")
        if not isinstance(revision, str) or not _MODEL_SHA_RE.fullmatch(revision):
            raise ModelManagementError("The model revision is unavailable; this file cannot be downloaded safely.", 422)

        resources = read_model_resources()
        fit = estimate_model_fit(
            model_file["size_bytes"],
            resources["total_ram_bytes"],
            resources["free_disk_bytes"],
        )
        if not fit["can_download"]:
            raise ModelManagementError(fit["reason"], 422)
        model_directory = os.environ.get("OLLAMA_MODELS", "").strip()
        if not model_directory or not os.path.isdir(model_directory):
            raise ModelManagementError("The configured Ollama model storage is not available.", 503)

        model_name = _ollama_name(repo_id, filename)
        installed = self.list_installed()
        if model_name in {model["name"] for model in installed}:
            raise ModelManagementError("This GGUF is already installed in Ollama.", 409)

        with self._lock:
            if any(job["status"] in {"queued", "downloading", "importing", "verifying"} for job in self._jobs.values()):
                raise ModelManagementError("Another model download or import is already running.", 409)
            job_id = secrets_token()
            job = {
                "id": job_id,
                "repo_id": repo_id,
                "filename": filename,
                "model_name": model_name,
                "_context_length": model.get("context_length"),
                "status": "queued",
                "progress_percent": 0,
                "bytes_downloaded": 0,
                "total_bytes": model_file["size_bytes"],
                "error": None,
                "_cancelled": threading.Event(),
                "_thread": None,
            }
            self._jobs[job_id] = job
            thread = threading.Thread(
                target=self._run_download,
                args=(job_id, model_directory, revision, model_file),
                daemon=True,
                name=f"model-download-{job_id}",
            )
            job["_thread"] = thread
            thread.start()
            return _public_job(job)

    def list_jobs(self):
        with self._lock:
            return [_public_job(job) for job in self._jobs.values()]

    def get_job(self, job_id):
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise ModelManagementError("Download job was not found.", 404)
            return _public_job(job)

    def cancel_job(self, job_id):
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise ModelManagementError("Download job was not found.", 404)
            if job["status"] not in {"queued", "downloading", "importing", "verifying"}:
                raise ModelManagementError("This model job is no longer running.", 409)
            job["_cancelled"].set()
            return _public_job(job)

    def _update_job(self, job_id, **changes):
        with self._lock:
            job = self._jobs.get(job_id)
            if job:
                job.update(changes)

    def _run_download(self, job_id, model_directory, revision, model_file):
        staging_directory = None
        completed = False
        try:
            job = self._jobs[job_id]
            if job["_cancelled"].is_set():
                raise DownloadCancelled()
            root = Path(model_directory).resolve(strict=True)
            staging_directory = Path(tempfile.mkdtemp(prefix="model-manager-", dir=str(root)))
            target = staging_directory / "model.gguf"
            self._update_job(job_id, status="downloading", progress_percent=0)
            download_url = (
                f"https://huggingface.co/{job['repo_id']}/resolve/{revision}/"
                f"{quote(job['filename'], safe='/')}?download=true"
            )

            def update_progress(downloaded):
                self._update_job(
                    job_id,
                    bytes_downloaded=downloaded,
                    progress_percent=min(99, int(downloaded * 100 / model_file["size_bytes"])),
                )

            download_hf_file(
                download_url,
                target,
                expected_size=model_file["size_bytes"],
                expected_sha256=model_file.get("sha256"),
                progress_callback=update_progress,
                cancelled=job["_cancelled"],
            )
            if job["_cancelled"].is_set():
                raise DownloadCancelled()

            model_file_text = "FROM ./model.gguf\n"
            context_length = job.get("_context_length")
            if (
                isinstance(context_length, int)
                and not isinstance(context_length, bool)
                and context_length > 0
            ):
                model_file_text += f"PARAMETER num_ctx {context_length}\n"
            (staging_directory / "Modelfile").write_text(model_file_text, encoding="utf-8")
            self._update_job(job_id, status="importing", progress_percent=100)
            process = subprocess.Popen(
                ["ollama", "create", job["model_name"], "-f", "Modelfile"],
                cwd=str(staging_directory),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.STDOUT,
            )
            deadline = time.monotonic() + 4 * 60 * 60
            while True:
                try:
                    process.communicate(timeout=1)
                    break
                except subprocess.TimeoutExpired:
                    if job["_cancelled"].is_set():
                        process.terminate()
                        try:
                            process.communicate(timeout=10)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.communicate()
                        raise DownloadCancelled()
                    if time.monotonic() >= deadline:
                        process.terminate()
                        process.communicate()
                        raise ModelManagementError("Ollama import exceeded its time limit.", 504)
            if process.returncode:
                logging.getLogger(__name__).warning(
                    "Ollama rejected imported GGUF model %s with exit code %s.",
                    job["model_name"],
                    process.returncode,
                )
                raise ModelManagementError("Ollama could not import this GGUF model.", 502)

            self._update_job(job_id, status="verifying")
            installed = self.list_installed()
            if job["model_name"] not in {model["name"] for model in installed}:
                raise ModelManagementError("Ollama did not report the imported model as installed.", 502)
            completed = True
            self._update_job(job_id, status="completed", progress_percent=100, error=None)
        except DownloadCancelled:
            self._update_job(job_id, status="cancelled", error=None)
        except (ModelManagementError, OSError, subprocess.SubprocessError) as error:
            logging.getLogger(__name__).warning(
                "Model download/import job %s failed: %s", job_id, error
            )
            self._update_job(
                job_id,
                status="failed",
                error=str(error) if isinstance(error, ModelManagementError) else "Model download or import failed.",
            )
        finally:
            if staging_directory is not None:
                try:
                    _remove_staging_directory(staging_directory, Path(model_directory))
                except (OSError, RuntimeError):
                    logging.getLogger(__name__).exception(
                        "Could not safely remove temporary model staging data for job %s.", job_id
                    )
                    if completed:
                        self._update_job(
                            job_id,
                            status="failed",
                            error="Model imported, but temporary download data could not be safely removed.",
                        )


def _remove_staging_directory(path, model_root):
    root = Path(model_root).resolve(strict=True)
    candidate = Path(path)
    if candidate.is_symlink():
        raise RuntimeError("Temporary model staging path became a symlink")
    resolved = candidate.resolve(strict=True)
    if resolved.parent != root or not resolved.name.startswith("model-manager-"):
        raise RuntimeError("Temporary model staging path escaped its approved root")
    stat_result = resolved.stat()
    if hasattr(os, "getuid") and stat_result.st_uid != os.getuid():
        raise RuntimeError("Temporary model staging path is not owned by this process")
    shutil.rmtree(resolved)


def _ollama_name(repo_id, filename):
    slug = re.sub(r"[^a-z0-9]+", "-", f"{repo_id}-{Path(filename).stem}".lower()).strip("-")
    suffix = hashlib.sha256(f"{repo_id}:{filename}".encode("utf-8")).hexdigest()[:10]
    return f"hf-{slug[:56].strip('-')}-{suffix}:latest"


def _public_job(job):
    return {
        key: value
        for key, value in job.items()
        if not key.startswith("_")
    }


def secrets_token():
    return secrets.token_hex(16)
