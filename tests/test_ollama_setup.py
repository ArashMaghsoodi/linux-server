import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "setup-ollama.sh"


class OllamaSetupTests(unittest.TestCase):
    def setUp(self):
        if os.name == "nt":
            self.skipTest("Ollama setup shell integration requires Bash")
        self.bash = shutil.which("bash")
        if not self.bash:
            self.skipTest("Bash is not installed")

        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name)
        self.bin_directory = self.root / "bin"
        self.state_directory = self.root / "state"
        self.bin_directory.mkdir()
        self.state_directory.mkdir()
        self.write_command(
            "systemctl",
            """#!/bin/sh
case "$1:$2:$3" in
  is-active:--quiet:ollama.service) test -f "$OLLAMA_TEST_STATE/service-active" ;;
  stop:ollama.service:) rm -f "$OLLAMA_TEST_STATE/service-active"; exit 0 ;;
  *) exit 1 ;;
esac
""",
        )
        self.write_command(
            "sudo",
            """#!/bin/sh
if [ "$1" = "-n" ]; then shift; fi
exec "$@"
""",
        )
        self.write_command(
            "curl",
            """#!/bin/sh
if [ -f "$OLLAMA_TEST_STATE/service-active" ] || [ -f "$OLLAMA_TEST_STATE/daemon-ready" ]; then
  exit 0
fi
exit 1
""",
        )
        self.write_command(
            "nohup",
            """#!/bin/sh
exec "$@"
""",
        )
        self.write_command(
            "sleep",
            """#!/bin/sh
exit 0
""",
        )
        self.write_command(
            "ollama",
            """#!/bin/sh
case "$1" in
  serve)
    printf '%s\\n' "$OLLAMA_MODELS" > "$OLLAMA_TEST_STATE/daemon-models"
    touch "$OLLAMA_TEST_STATE/daemon-ready"
    ;;
  list)
    printf 'NAME ID SIZE MODIFIED\\n'
    ;;
  pull)
    printf '%s\\n' "$2" >> "$OLLAMA_TEST_STATE/pulled-models"
    mkdir -p "$OLLAMA_MODELS/blobs"
    printf '%s\\n' "$2" > "$OLLAMA_MODELS/blobs/model"
    ;;
  show)
    if [ "$2" = "--modelfile" ]; then
      printf 'FROM %s/blobs/model\\n' "$OLLAMA_MODELS"
    fi
    ;;
  *) exit 1 ;;
esac
""",
        )

    def write_command(self, name, content):
        path = self.bin_directory / name
        path.write_text(content, encoding="utf-8")
        path.chmod(0o755)

    def test_restarts_installer_service_with_the_cached_model_directory(self):
        (self.state_directory / "service-active").touch()
        home = self.root / "home"
        expected_models = home / "bot-server" / "ollama-models"
        environment = os.environ.copy()
        environment.update({
            "PATH": os.pathsep.join((str(self.bin_directory), environment["PATH"])),
            "HOME": str(home),
            "PERSISTENT_STORAGE_ROOT": str(self.root / "missing-persistent-storage"),
            "OLLAMA_TEST_STATE": str(self.state_directory),
            "OLLAMA_LOG_PATH": str(self.root / "ollama.log"),
            "OLLAMA_PID_PATH": str(self.root / "ollama.pid"),
            "OLLAMA_MODELS_ENV_PATH": str(self.root / "ollama-models.env"),
        })

        result = subprocess.run(
            [self.bash, str(SCRIPT_PATH)],
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertFalse((self.state_directory / "service-active").exists())
        self.assertEqual(
            (self.state_directory / "daemon-models").read_text(encoding="utf-8").strip(),
            str(expected_models),
        )
        self.assertEqual(
            (self.root / "ollama-models.env").read_text(encoding="utf-8").splitlines()[0],
            f"OLLAMA_MODELS={expected_models}",
        )
        self.assertTrue((expected_models / "blobs" / "model").is_file())
        self.assertIn(str(expected_models), result.stdout)


if __name__ == "__main__":
    unittest.main()
