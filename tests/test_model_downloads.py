import hashlib
import socket
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "panel"))

import model_downloads


class FakeResponse:
    def __init__(self, status_code, headers=None, chunks=()):
        self.status_code = status_code
        self.headers = headers or {}
        self.chunks = chunks
        self.ok = 200 <= status_code < 300
        self.closed = False

    def iter_content(self, chunk_size):
        yield from self.chunks

    def close(self):
        self.closed = True


class HuggingFaceDownloadTests(unittest.TestCase):
    def test_download_url_only_accepts_https_hugging_face_hosts(self):
        self.assertEqual(
            model_downloads.validate_download_url("https://huggingface.co/owner/model"),
            "https://huggingface.co/owner/model",
        )
        self.assertEqual(
            model_downloads.validate_download_url("https://cdn-lfs.huggingface.co/file"),
            "https://cdn-lfs.huggingface.co/file",
        )
        for url in (
            "http://huggingface.co/file",
            "https://huggingface.co.evil.example/file",
            "https://user@huggingface.co/file",
            "https://huggingface.co:444/file",
            "http://127.0.0.1/file",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                model_downloads.validate_download_url(url)

    @patch("model_downloads.requests.get")
    def test_download_follows_valid_redirect_and_verifies_size_and_sha(self, get):
        content = b"small test GGUF bytes"
        redirect = FakeResponse(302, {"Location": "https://cdn-lfs.huggingface.co/model.gguf"})
        final = FakeResponse(
            200,
            {"Content-Length": str(len(content))},
            (content[:5], content[5:]),
        )
        get.side_effect = [redirect, final]
        progress = []

        with patch(
            "model_downloads.socket.getaddrinfo",
            return_value=[(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("1.1.1.1", 443))],
        ), tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "model.gguf"
            model_downloads.download_hf_file(
                "https://huggingface.co/owner/model/resolve/" + "a" * 40 + "/model.gguf",
                target,
                expected_size=len(content),
                expected_sha256=hashlib.sha256(content).hexdigest(),
                progress_callback=progress.append,
                cancelled=threading.Event(),
            )

            self.assertEqual(target.read_bytes(), content)

        self.assertEqual(len(progress), 2)
        self.assertTrue(redirect.closed)
        self.assertTrue(final.closed)
        self.assertTrue(all(call.kwargs["allow_redirects"] is False for call in get.call_args_list))

    @patch("model_downloads.requests.get")
    def test_download_rejects_redirect_to_untrusted_host(self, get):
        response = FakeResponse(302, {"Location": "http://127.0.0.1/private"})
        get.return_value = response

        with patch(
            "model_downloads.socket.getaddrinfo",
            return_value=[(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("1.1.1.1", 443))],
        ), tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
            model_downloads.download_hf_file(
                "https://huggingface.co/owner/model/resolve/" + "a" * 40 + "/model.gguf",
                Path(directory) / "model.gguf",
                expected_size=10,
                expected_sha256=None,
                progress_callback=lambda _value: None,
                cancelled=threading.Event(),
            )

        self.assertEqual(get.call_count, 1)
        self.assertTrue(response.closed)

    @patch("model_downloads.requests.get")
    def test_interrupted_stream_returns_an_explicit_failure(self, get):
        class InterruptedResponse(FakeResponse):
            def iter_content(self, chunk_size):
                raise requests.exceptions.ChunkedEncodingError("connection interrupted")
                yield b""

        response = InterruptedResponse(200, {"Content-Length": "10"})
        get.return_value = response
        with patch(
            "model_downloads.socket.getaddrinfo",
            return_value=[(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("1.1.1.1", 443))],
        ), tempfile.TemporaryDirectory() as directory, self.assertRaisesRegex(
            model_downloads.ModelManagementError, "interrupted"
        ):
            model_downloads.download_hf_file(
                "https://huggingface.co/owner/model/resolve/" + "a" * 40 + "/model.gguf",
                Path(directory) / "model.gguf",
                expected_size=10,
                expected_sha256=None,
                progress_callback=lambda _value: None,
                cancelled=threading.Event(),
            )
        self.assertTrue(response.closed)

    @patch("model_downloads.requests.get")
    @patch("model_downloads.socket.getaddrinfo")
    def test_download_rejects_host_that_resolves_to_private_address(self, resolve, get):
        resolve.return_value = [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("1.1.1.1", 443)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443)),
        ]

        with tempfile.TemporaryDirectory() as directory, self.assertRaisesRegex(
            model_downloads.ModelManagementError, "non-public"
        ):
            model_downloads.download_hf_file(
                "https://huggingface.co/owner/model/resolve/" + "a" * 40 + "/model.gguf",
                Path(directory) / "model.gguf",
                expected_size=10,
                expected_sha256=None,
                progress_callback=lambda _value: None,
                cancelled=threading.Event(),
            )

        get.assert_not_called()


class InstalledModelTests(unittest.TestCase):
    @patch("model_downloads.requests.delete")
    @patch("model_downloads.requests.get")
    def test_delete_requires_exact_model_from_current_ollama_inventory(self, get, delete):
        get.return_value = FakeResponse(
            200,
            chunks=(),
        )
        get.return_value.json = lambda: {
            "models": [{"name": "qwen3.5:2b", "size": 123, "details": {}}]
        }
        delete.return_value = FakeResponse(200)
        manager = model_downloads.ModelDownloadManager()

        with patch.dict("os.environ", {"OLLAMA_HOST": "ollama.internal:11434"}):
            with self.assertRaises(model_downloads.ModelManagementError):
                manager.delete_installed("other-model:latest")
            result = manager.delete_installed("qwen3.5:2b")

        self.assertEqual(result["deleted"], "qwen3.5:2b")
        delete.assert_called_once()
        self.assertEqual(delete.call_args.kwargs["json"], {"model": "qwen3.5:2b"})
        self.assertFalse(delete.call_args.kwargs["allow_redirects"])


class DownloadJobTests(unittest.TestCase):
    class FakeThread:
        def __init__(self, target, args, **kwargs):
            self.target = target
            self.args = args
            self.kwargs = kwargs

        def start(self):
            pass

    def test_start_download_rejects_files_that_do_not_fit(self):
        catalog = type("Catalog", (), {
            "get_model": lambda _self, _repo_id: {
                "sha": "a" * 40,
                "files": [{
                    "filename": "Q4_K_M.gguf",
                    "size_bytes": 10 * 1024**3,
                    "sha256": None,
                }],
            },
        })()
        manager = model_downloads.ModelDownloadManager(catalog)

        with patch.object(
            model_downloads,
            "read_model_resources",
            return_value={
                "total_ram_bytes": 8 * 1024**3,
                "free_disk_bytes": 100 * 1024**3,
            },
        ), self.assertRaisesRegex(model_downloads.ModelManagementError, "RAM"):
            manager.start_download("owner/model", "Q4_K_M.gguf")

    def test_start_download_queues_a_safe_single_file_ollama_import(self):
        catalog = type("Catalog", (), {
            "get_model": lambda _self, _repo_id: {
                "sha": "a" * 40,
                "files": [{
                    "filename": "quantized/Q4_K_M.gguf",
                    "size_bytes": 8 * 1024**3,
                    "sha256": None,
                }],
                "context_length": 524288,
            },
        })()
        manager = model_downloads.ModelDownloadManager(catalog)

        with tempfile.TemporaryDirectory() as model_dir, patch.dict(
            "os.environ", {"OLLAMA_MODELS": model_dir}
        ), patch.object(
            model_downloads,
            "read_model_resources",
            return_value={
                "total_ram_bytes": 64 * 1024**3,
                "free_disk_bytes": 100 * 1024**3,
            },
        ), patch.object(manager, "list_installed", return_value=[]), patch(
            "model_downloads.threading.Thread", self.FakeThread
        ):
            job = manager.start_download("owner/model", "quantized/Q4_K_M.gguf")

        self.assertEqual(job["status"], "queued")
        self.assertEqual(job["total_bytes"], 8 * 1024**3)
        self.assertRegex(job["model_name"], r"^hf-[a-z0-9-]+-[a-f0-9]{10}:latest$")
        self.assertEqual(manager._jobs[job["id"]]["_context_length"], 524288)

    def test_start_download_rejects_split_gguf_and_its_multipart_metadata(self):
        catalog = type("Catalog", (), {
            "get_model": lambda _self, _repo_id: {
                "sha": "a" * 40,
                "files": [{
                    "filename": "model-00001-of-00002.gguf",
                    "size_bytes": 8 * 1024**3,
                    "sha256": None,
                }],
            },
        })()
        manager = model_downloads.ModelDownloadManager(catalog)

        with self.assertRaisesRegex(model_downloads.ModelManagementError, "(?i)split GGUF"):
            manager.start_download("owner/model", "model-00001-of-00002.gguf")

    def test_staging_cleanup_refuses_paths_outside_ollama_model_storage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "ollama"
            outside = Path(directory) / "not-ollama"
            root.mkdir()
            outside.mkdir()

            with self.assertRaisesRegex(RuntimeError, "escaped its approved root"):
                model_downloads._remove_staging_directory(outside, root)

            self.assertTrue(outside.exists())

    @patch("model_downloads.subprocess.Popen")
    @patch("model_downloads.download_hf_file")
    def test_completed_import_verifies_model_and_removes_temporary_weights(self, download, popen):
        manager = model_downloads.ModelDownloadManager()
        job_id = "a" * 32
        job = {
            "id": job_id,
            "repo_id": "owner/model",
            "filename": "Q4_K_M.gguf",
            "model_name": "hf-owner-model-q4-k-m-0123456789:latest",
            "_context_length": 524288,
            "status": "queued",
            "progress_percent": 0,
            "bytes_downloaded": 0,
            "total_bytes": 4,
            "error": None,
            "_cancelled": threading.Event(),
        }
        manager._jobs[job_id] = job
        process = popen.return_value
        process.returncode = 0
        process.communicate.return_value = (None, None)

        def fake_download(_url, target, expected_size, **kwargs):
            Path(target).write_bytes(b"GGUF")
            kwargs["progress_callback"](expected_size)

        modelfile = {}

        def capture_modelfile(command, cwd, **kwargs):
            modelfile["contents"] = (Path(cwd) / "Modelfile").read_text(encoding="utf-8")
            return process

        popen.side_effect = capture_modelfile
        download.side_effect = fake_download
        with tempfile.TemporaryDirectory() as model_dir, patch.object(
            manager,
            "list_installed",
            return_value=[{"name": job["model_name"]}],
        ):
            manager._run_download(
                job_id,
                model_dir,
                "a" * 40,
                {"size_bytes": 4, "sha256": None},
            )
            self.assertEqual(list(Path(model_dir).iterdir()), [])

        self.assertEqual(job["status"], "completed")
        self.assertEqual(job["progress_percent"], 100)
        command = popen.call_args.args[0]
        self.assertEqual(command[:3], ["ollama", "create", job["model_name"]])
        self.assertNotIn("shell", popen.call_args.kwargs)
        self.assertEqual(
            modelfile["contents"],
            "FROM ./model.gguf\nPARAMETER num_ctx 524288\n",
        )

    @patch("model_downloads.subprocess.Popen")
    @patch("model_downloads.download_hf_file")
    def test_failed_import_reports_failure_and_removes_staged_file(self, download, popen):
        manager = model_downloads.ModelDownloadManager()
        job_id = "b" * 32
        job = {
            "id": job_id,
            "repo_id": "owner/model",
            "filename": "Q4_K_M.gguf",
            "model_name": "hf-owner-model-q4-k-m-0123456789:latest",
            "status": "queued",
            "progress_percent": 0,
            "bytes_downloaded": 0,
            "total_bytes": 4,
            "error": None,
            "_cancelled": threading.Event(),
        }
        manager._jobs[job_id] = job
        process = popen.return_value
        process.returncode = 1
        process.communicate.return_value = ("", None)
        download.side_effect = lambda _url, target, **_kwargs: Path(target).write_bytes(b"GGUF")

        with tempfile.TemporaryDirectory() as model_dir:
            manager._run_download(
                job_id,
                model_dir,
                "a" * 40,
                {"size_bytes": 4, "sha256": None},
            )
            self.assertEqual(list(Path(model_dir).iterdir()), [])

        self.assertEqual(job["status"], "failed")
        self.assertIn("could not import", job["error"])


if __name__ == "__main__":
    unittest.main()
