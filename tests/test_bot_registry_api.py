import json
import os
import select
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from cryptography.fernet import Fernet

PANEL_DIR = Path(__file__).resolve().parents[1] / "panel"
sys.path.insert(0, str(PANEL_DIR))
import app as panel_app
from bot_registry import empty_registry, save_registry, set_bot_credentials
import assistant as assistant_module
import terminal as terminal_module
from terminal import (
    consume_terminal_token,
    close_terminal_session,
    issue_terminal_token,
    is_same_origin,
    parse_terminal_message,
    _start_shell,
    _stop_shell,
    _write_terminal_input,
)


class BotRegistryApiTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name)
        self.original_base_dir = panel_app.BASE_DIR
        self.original_registry_path = panel_app.BOT_REGISTRY_PATH
        self.original_credentials_key = panel_app.BOT_CREDENTIALS_KEY
        panel_app.BASE_DIR = str(self.root)
        panel_app.BOT_REGISTRY_PATH = str(self.root / "bot-registry.json")
        panel_app.BOT_CREDENTIALS_KEY = Fernet.generate_key().decode("ascii")
        self.addCleanup(setattr, panel_app, "BASE_DIR", self.original_base_dir)
        self.addCleanup(setattr, panel_app, "BOT_REGISTRY_PATH", self.original_registry_path)
        self.addCleanup(setattr, panel_app, "BOT_CREDENTIALS_KEY", self.original_credentials_key)
        panel_app.app.config["TESTING"] = True
        self.client = panel_app.app.test_client()
        with panel_app.BOT_INSTALL_JOBS_LOCK:
            original_jobs = dict(panel_app.BOT_INSTALL_JOBS)
            panel_app.BOT_INSTALL_JOBS.clear()
        self.addCleanup(self._restore_jobs, original_jobs)
        original_inputs = dict(panel_app.BOT_INSTALL_PAYLOADS)
        panel_app.BOT_INSTALL_PAYLOADS.clear()
        self.addCleanup(setattr, panel_app, "BOT_INSTALL_PAYLOADS", original_inputs)
        with self.client.session_transaction() as session:
            session["logged_in"] = True

    def run_javascript(self, source):
        node = shutil.which("node")
        if node is None:
            self.skipTest("Node.js is required to exercise terminal JavaScript helpers.")
        result = subprocess.run(
            [node, "-e", source],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()

    @staticmethod
    def _restore_jobs(jobs):
        with panel_app.BOT_INSTALL_JOBS_LOCK:
            panel_app.BOT_INSTALL_JOBS.clear()
            panel_app.BOT_INSTALL_JOBS.update(jobs)

    def add_bot(self):
        definition = {
            "id": "a" * 32,
            "name": "Example Bot",
            "repository": "https://github.com/example/telegram-bot.git",
            "ref": "main",
            "entrypoint": "src/bot.py",
            "enabled": False,
        }
        registry = empty_registry()
        registry["bots"].append(definition)
        return registry, definition

    def test_status_includes_available_ram_in_gigabytes(self):
        memory = SimpleNamespace(
            used=8 * 1024**3,
            total=16 * 1024**3,
            available=6 * 1024**3,
            percent=50.0,
        )
        disk = SimpleNamespace(
            percent=50.0,
            used=100 * 1024**3,
            total=200 * 1024**3,
            free=100 * 1024**3,
        )
        with patch.object(panel_app.psutil, "virtual_memory", return_value=memory), patch.object(
            panel_app.psutil, "disk_usage", return_value=disk
        ), patch.object(panel_app.psutil, "cpu_percent", return_value=10.0), patch.object(
            panel_app, "get_panel_url", return_value="Unavailable"
        ), patch.object(panel_app, "get_ssh_cmd", return_value="Unavailable"), patch.object(
            panel_app, "get_bot_statuses", return_value={}
        ):
            response = self.client.get("/api/status")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["system"]["ram_available_gb"], 6.0)

    def test_memory_card_shows_available_ram_instead_of_duplicate_utilization_meter(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn('id="ram-available"', page)
        self.assertNotIn('id="ram-meter"', page)
        self.assertIn("system.ram_available_gb", page)

    def test_metric_charts_show_percent_axes_and_minute_time_rails(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn('id="cpu-chart" data-scale-step="25" data-window-seconds="180"', page)
        self.assertIn('id="ram-chart" data-scale-step="25" data-window-seconds="60"', page)
        self.assertIn('id="disk-chart" data-scale-step="25" data-window-seconds="60"', page)
        self.assertIn('class="chart-y-axis"', page)
        self.assertIn('class="chart-time-rail"', page)
        self.assertIn("--chart-grid-color: #263237;", page)
        self.assertIn(".chart-y-axis, .chart-time-rail { color:var(--chart-grid-color);", page)
        self.assertIn(".chart-grid { stroke:var(--chart-grid-color);", page)
        self.assertIn(".metric:not(.primary) .chart { height:150px; margin-top:auto; }", page)
        self.assertIn("margin:8px 0; padding-top:0; border-top:0;", page)
        self.assertIn("metrics: { cpu: [], ram: [], disk: [], maxPoints: 61 }", page)

    def test_ssh_copy_button_is_centered_and_has_a_copy_icon(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn(
            '<div class="section-kicker" id="ssh-title">SSH to the server</div>\n      <div class="utility">',
            page,
        )
        self.assertIn("#ssh-title { margin-top:22px; margin-bottom:8px; }", page)
        self.assertIn(
            ".utility { display:grid; grid-template-columns:1fr auto; gap:1px; margin-top:0;",
            page,
        )
        self.assertIn(".utility-copy-block { display:flex; align-items:center; }", page)
        self.assertIn(
            '<div class="utility-block utility-copy-block"><button class="btn btn-compact" id="copy-ssh-btn" type="button"><span data-lucide="copy"></span><span>Copy command</span></button></div>',
            page,
        )

    def test_clear_logs_truncates_only_the_selected_log_file(self):
        selected_log = self.root / "panel.log"
        other_log = self.root / "hermes.log"
        selected_log.write_text("first line\nsecond line\n", encoding="utf-8")
        other_log.write_text("keep this log\n", encoding="utf-8")

        with patch.dict(
            panel_app.SERVICE_LOG_PATHS,
            {"panel": str(selected_log), "hermes": str(other_log)},
        ):
            response = self.client.post("/api/logs/panel/clear")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(selected_log.read_text(encoding="utf-8"), "")
        self.assertEqual(other_log.read_text(encoding="utf-8"), "keep this log\n")

    def test_clear_logs_rejects_an_unknown_target(self):
        response = self.client.post("/api/logs/not-a-target/clear")

        self.assertEqual(response.status_code, 404)

    def test_logs_toolbar_exposes_and_wires_the_clear_action(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn('id="clear-logs"', page)
        self.assertIn("`/api/logs/${encodeURIComponent(key)}/clear`", page)
        self.assertIn("$('clear-logs').addEventListener('click', clearSelectedLogs)", page)

    def test_file_search_returns_matching_files_and_folders_below_current_path(self):
        current = self.root / "workspace"
        nested = current / "nested"
        match_folder = current / "Needle Folder"
        nested.mkdir(parents=True)
        match_folder.mkdir()
        root_match = current / "needle.txt"
        nested_match = nested / "needles.py"
        outside_match = self.root / "outside-needle.txt"
        root_match.write_text("root", encoding="utf-8")
        nested_match.write_text("nested", encoding="utf-8")
        outside_match.write_text("outside", encoding="utf-8")

        response = self.client.get(
            "/api/files/search",
            query_string={"path": str(current), "q": "needle"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            {entry["path"] for entry in response.json["entries"]},
            {str(root_match), str(nested_match), str(match_folder)},
        )
        self.assertFalse(response.json["truncated"])

    def test_file_listing_marks_symlink_entries_for_recursive_search(self):
        current = self.root / "workspace"
        current.mkdir()
        (current / "file.txt").write_text("content", encoding="utf-8")

        response = self.client.get("/api/files", query_string={"path": str(current)})

        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json["entries"][0]["is_symlink"])

    def test_file_search_marks_recursive_results_for_older_frontends(self):
        current = self.root / "workspace"
        (current / "nested").mkdir(parents=True)

        response = self.client.get(
            "/api/files/search",
            query_string={"path": str(current), "q": "needle"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json["recursive"])

    def test_file_search_falls_back_to_recursive_listing_for_older_backends(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn("data.recursive === true", page)
        self.assertIn("collectFileSearchEntries(rootPath, query, requestId)", page)

    def test_file_search_returns_duplicate_filenames_with_distinct_relative_paths(self):
        current = self.root / "workspace"
        bot_directories = ("orbit-alerts", "market-watch", "docs-sync", "queue-worker")
        for directory in bot_directories:
            bot_directory = current / "bots" / directory
            bot_directory.mkdir(parents=True)
            (bot_directory / "bot.py").write_text("pass\n", encoding="utf-8")

        response = self.client.get(
            "/api/files/search",
            query_string={"path": str(current), "q": "bot.py"},
        )

        self.assertEqual(response.status_code, 200)
        entries = response.json["entries"]
        self.assertEqual(len(entries), 4)
        self.assertEqual({entry["name"] for entry in entries}, {"bot.py"})
        self.assertEqual(
            {entry["relative_path"] for entry in entries},
            {f"bots/{directory}/bot.py" for directory in bot_directories},
        )

    def test_assistant_file_search_lists_supported_files_across_file_explorer_roots(self):
        home = self.root / "home"
        temporary = self.root / "tmp"
        (home / "bots").mkdir(parents=True)
        temporary.mkdir()
        bot_file = home / "bots" / "bot.py"
        notes_file = temporary / "bot-notes.md"
        unsupported_file = home / "bots" / "bot.exe"
        hidden_file = home / ".secret" / "bot.py"
        bot_file.write_text("print('hello')", encoding="utf-8")
        notes_file.write_text("notes", encoding="utf-8")
        unsupported_file.write_text("binary", encoding="utf-8")
        hidden_file.parent.mkdir()
        hidden_file.write_text("hidden", encoding="utf-8")
        with patch.object(panel_app, "_file_explorer_roots", return_value=[str(home), str(temporary)]):
            response = self.client.get(
                "/api/assistant/files/search",
                query_string={"q": "bot"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            {entry["path"] for entry in response.json["entries"]},
            {str(bot_file), str(notes_file), str(hidden_file)},
        )
        self.assertTrue(all(entry["size_bytes"] >= 0 for entry in response.json["entries"]))

    def test_assistant_file_search_prioritizes_bot_server_before_large_cache(self):
        home = self.root / "home"
        workspace = home / "bot-server"
        temporary = self.root / "tmp"
        workspace.mkdir(parents=True)
        temporary.mkdir()
        bot_file = workspace / "bot.py"
        bot_file.write_text("print('hello')", encoding="utf-8")
        original_base_dir = panel_app.BASE_DIR
        panel_app.BASE_DIR = str(workspace)
        self.addCleanup(setattr, panel_app, "BASE_DIR", original_base_dir)

        def walk_with_large_cache(root, followlinks=False):
            if root == str(workspace):
                yield root, [], [bot_file.name]
            elif root == str(home):
                yield root, [], ["cache-entry.bin"] * 20001
            else:
                yield root, [], []

        with patch.object(panel_app, "_file_explorer_roots", return_value=[str(home), str(temporary)]):
            with patch.object(panel_app.os, "walk", side_effect=walk_with_large_cache):
                response = self.client.get("/api/assistant/files/search", query_string={"q": "bot"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual([entry["path"] for entry in response.json["entries"]], [str(bot_file)])

    def test_assistant_file_content_returns_text_and_image_attachments(self):
        root = self.root / "home"
        root.mkdir()
        text_file = root / "bot.py"
        text_file.write_text("print('hello')", encoding="utf-8")
        image_file = root / "diagram.png"
        image_bytes = b"\x89PNG\r\n\x1a\nimage"
        image_file.write_bytes(image_bytes)
        with patch.object(panel_app, "_file_explorer_roots", return_value=[str(root)]):
            text_response = self.client.get(
                "/api/assistant/files/content",
                query_string={"path": str(text_file)},
            )
            image_response = self.client.get(
                "/api/assistant/files/content",
                query_string={"path": str(image_file)},
            )

        self.assertEqual(text_response.status_code, 200)
        self.assertEqual(text_response.json["name"], "bot.py")
        self.assertEqual(text_response.json["text"], "print('hello')")
        self.assertEqual(image_response.status_code, 200)
        self.assertEqual(image_response.json["name"], "diagram.png")
        self.assertEqual(image_response.json["data"], "data:image/png;base64,iVBORw0KGgppbWFnZQ==")

    def test_assistant_file_content_rejects_unsupported_and_out_of_scope_paths(self):
        root = self.root / "home"
        root.mkdir()
        unsupported_file = root / "archive.zip"
        unsupported_file.write_bytes(b"archive")
        outside_file = self.root / "outside.py"
        outside_file.write_text("secret", encoding="utf-8")
        with patch.object(panel_app, "_file_explorer_roots", return_value=[str(root)]):
            unsupported_response = self.client.get(
                "/api/assistant/files/content",
                query_string={"path": str(unsupported_file)},
            )
            outside_response = self.client.get(
                "/api/assistant/files/content",
                query_string={"path": str(outside_file)},
            )

        self.assertEqual(unsupported_response.status_code, 415)
        self.assertEqual(outside_response.status_code, 403)

    def test_assistant_file_suggestions_are_exposed_in_the_composer(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn('contenteditable="true"', page)
        self.assertIn('id="assistant-file-suggestions"', page)
        self.assertIn("function searchAssistantFiles", page)
        self.assertIn("function insertAssistantFileMention", page)
        self.assertIn("function serializeAssistantInput", page)
        self.assertIn("`/api/assistant/files/content?path=${encodeURIComponent(entry.path)}`", page)
        self.assertIn("contenteditable: 'false'", page)
        self.assertIn("function reconcileAssistantFileMentions", page)
        self.assertIn("function adjacentAssistantMention(direction)", page)
        self.assertIn("function highlightAssistantMentions", page)
        self.assertIn("assistant.attachments.filter(attachment => attachment.source === 'server')", page)

    def test_enter_selects_the_active_assistant_file_suggestion_without_sending(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)
        handler_body = page.split("function onInputKeydown(event) {", 1)[1].split(
            "\n}\n\n/* 7. Bot controls", 1
        )[0]
        source = (
            "const list = { hidden: false };\n"
            "const assistant = { fileSuggestions: { activeIndex: 1, items: [{name:'first'}, {name:'active'}] } };\n"
            "let selected = null, sendCount = 0, prevented = false;\n"
            "function $(id) { return list; }\n"
            "function addAssistantServerFile(entry) { selected = entry; }\n"
            "function sendMessage() { sendCount += 1; }\n"
            "function setActiveAssistantSuggestion() {}\n"
            "function deleteAdjacentAssistantMention() { return false; }\n"
            "function closeAssistantFileSuggestions() {}\n"
            "function onInputKeydown(event) {" + handler_body + "\n}\n"
            "onInputKeydown({ key: 'Enter', shiftKey: false, preventDefault() { prevented = true; } });\n"
            "console.log(JSON.stringify({ selected: selected && selected.name, sendCount, prevented }));"
        )

        result = json.loads(self.run_javascript(source))

        self.assertEqual(result, {"selected": "active", "sendCount": 0, "prevented": True})

    def test_assistant_file_mention_insertion_adds_space_and_places_caret_after_it(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)
        insertion_body = page.split("function insertAssistantFileMention(entry, attachment) {", 1)[1].split(
            "\n}\n\nasync function addAssistantServerFile", 1
        )[0]
        source = (
            "const editor = { focus() {}, dispatchEvent() {} };\n"
            "const mentionNode = { nextSibling: null, after(node) { this.nextSibling = node; } };\n"
            "const originalRange = { deleteContents() {}, insertNode(node) { this.node = node; } };\n"
            "const selection = { removeAllRanges() {}, addRange() {} };\n"
            "const assistant = { fileSuggestions: { query: 'bot' } };\n"
            "function getCurrentAssistantMention() { return { query: 'bot', range: originalRange }; }\n"
            "function $(id) { return editor; }\n"
            "function h(tag, props) { mentionNode.textContent = props.text; return mentionNode; }\n"
            "let caretNode = null, caretOffset = null;\n"
            "const document = { createTextNode(text) { return { nodeType: 3, textContent: text }; }, "
            "createRange() { return { setStartAfter(node) { caretNode = node; }, "
            "setStart(node, offset) { caretNode = node; caretOffset = offset; }, collapse() {} }; } };\n"
            "const window = { getSelection() { return selection; } };\n"
            "function insertAssistantFileMention(entry, attachment) {" + insertion_body + "\n}\n"
            "const inserted = insertAssistantFileMention({ name: 'bot.py', path: '/bot.py' }, { mentionId: 'id' });\n"
            "console.log(JSON.stringify({ inserted, mention: mentionNode.textContent, "
            "space: mentionNode.nextSibling && mentionNode.nextSibling.textContent, "
            "caretAfterSpace: caretNode === mentionNode.nextSibling && caretOffset === null }));"
        )

        result = json.loads(self.run_javascript(source))

        self.assertEqual(result, {
            "inserted": True,
            "mention": "@bot.py",
            "space": " ",
            "caretAfterSpace": True,
        })

    def test_assistant_uuid_helper_falls_back_when_random_uuid_is_unavailable(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)
        helper_body = page.split("function createAssistantUuid() {", 1)[1].split("\n}\n", 1)[0]
        source = (
            "const crypto = { getRandomValues(bytes) { bytes.fill(17); return bytes; } };\n"
            "function createAssistantUuid() {" + helper_body + "\n}\n"
            "const id = createAssistantUuid();\n"
            "console.log(JSON.stringify({ id, valid: /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-"
            "[89ab][0-9a-f]{3}-[0-9a-f]{12}$/.test(id) }));"
        )

        result = json.loads(self.run_javascript(source))

        self.assertTrue(result["valid"])
        self.assertIn("mentionId: createAssistantUuid()", page)
        self.assertIn("assistant.requestId = createAssistantUuid()", page)
        self.assertNotIn("crypto.randomUUID()", page)

    def test_file_search_results_render_path_as_a_separate_subtitle(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn("class: 'file-item-path'", page)
        self.assertIn("class: 'file-item-name', text: entry.name", page)
        self.assertIn("function getFileEntrySubtitle(entry, searchResult)", page)

    def test_delete_file_explorer_entry_removes_file_or_folder(self):
        current = self.root / "workspace"
        current.mkdir()
        file_path = current / "remove.txt"
        folder_path = current / "remove-folder"
        nested_path = folder_path / "nested.txt"
        file_path.write_text("remove", encoding="utf-8")
        folder_path.mkdir()
        nested_path.write_text("remove", encoding="utf-8")

        for target in (file_path, nested_path, folder_path):
            response = self.client.post(
                "/api/files/delete",
                json={"path": str(target), "current_path": str(current)},
            )
            self.assertEqual(response.status_code, 200)
            self.assertFalse(target.exists())

    def test_file_explorer_delete_uses_a_styled_accessible_dialog(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn('id="file-delete-dialog"', page)
        self.assertIn('aria-labelledby="file-delete-title"', page)
        self.assertIn('id="file-delete-description"', page)
        self.assertIn('id="file-delete-cancel"', page)
        self.assertIn('id="file-delete-confirm"', page)
        self.assertNotIn("if (!confirm(`Delete ${entry.name}", page)

    def test_bot_delete_dialog_has_destructive_action_styling_and_icons(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn('class="bot-delete-dialog-icon"><span data-lucide="trash"></span></span>', page)
        self.assertIn('class="bot-delete-dialog-kicker">Permanent action</p>', page)
        self.assertIn('<dialog aria-describedby="bot-delete-description bot-delete-warning" aria-labelledby="bot-delete-title" class="bot-delete-dialog" id="bot-delete-dialog" role="alertdialog">', page)
        self.assertIn('id="bot-delete-title">Permanently delete this bot?</h2>', page)
        self.assertIn('id="bot-delete-description"></p>', page)
        self.assertIn('id="bot-delete-warning">This action cannot be undone.</p>', page)
        self.assertIn('autofocus class="btn" id="bot-delete-cancel" type="button">Cancel</button>', page)
        self.assertIn('id="bot-delete-confirm" type="submit"><span data-lucide="trash"></span><span id="bot-delete-confirm-label">Delete bot</span>', page)
        self.assertIn("$('bot-delete-title').textContent = `Permanently delete ${botName}?`;", page)
        self.assertIn("$('bot-delete-confirm-label').textContent = `Delete ${botName}`;", page)
        self.assertIn(".btn-delete-bot { min-height:36px;", page)
        self.assertIn("background:#a83f3b", page)

    def test_bot_update_uses_a_themed_confirmation_dialog(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn('<dialog aria-describedby="bot-update-description bot-update-state" aria-labelledby="bot-update-title" class="bot-update-dialog" id="bot-update-dialog" role="dialog">', page)
        self.assertIn('data-lucide="refreshCw"', page)
        self.assertIn('id="bot-update-confirm-label">Update bot</span>', page)
        self.assertIn("This bot is running. It will stop during the update and restart if the update succeeds.", page)
        self.assertIn("This bot is stopped. It will stay stopped after a successful update.", page)
        self.assertIn("$('bot-update-form').addEventListener('submit', confirmUpdateBot)", page)
        self.assertNotIn("if (bot.running && !confirm(", page)

    def test_file_preview_includes_line_number_gutter(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn('id="file-preview-lines"', page)
        self.assertIn('id="file-preview-content"', page)
        self.assertIn("function renderFilePreview(content, path, activate = true)", page)
        self.assertIn("lines.map((_, index) => index + 1).join('\\n')", page)

    def test_file_preview_has_a_filename_tab(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn("class: 'file-preview-tab'", page)
        self.assertIn("function renderFilePreview(content, path, activate = true)", page)
        self.assertIn("class: 'file-preview-name'", page)

    def test_file_preview_supports_multiple_closable_tabs(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn('role="tablist" aria-label="Open files" id="file-preview-tabs"', page)
        self.assertIn("function renderFileTabs()", page)
        self.assertIn("function closeFilePreview(path)", page)
        self.assertIn("'data-file-preview-close': preview.path", page)
        self.assertIn("'aria-label': `Close ${fileName}`", page)
        self.assertIn("event.key === 'ArrowRight'", page)

    def test_file_preview_remains_visible_when_files_tab_is_reloaded(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)
        load_files = page.split("async function loadFiles(", 1)[1].split(
            "\nasync function collectFileSearchEntries", 1
        )[0]

        self.assertIn("renderActiveFilePreview();", load_files)
        self.assertNotIn("$('file-preview-box').hidden = true;", load_files)

    def test_connection_indicators_reflect_live_health_and_pulse_by_state(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)
        refresh_status = page.split("async function refreshStatus()", 1)[1].split(
            "\n/* 5. Console tabs", 1
        )[0]

        self.assertIn('id="rail-connection-status"', page)
        self.assertIn("function setConnectionState(status, hint = '')", page)
        self.assertIn("['rail-connection-status', 'rail-connection-label']", page)
        self.assertNotIn("setConnectionState('busy')", refresh_status)
        self.assertIn("setConnectionState('connected')", refresh_status)
        self.assertIn("setConnectionState('error'", refresh_status)
        self.assertIn("state.logs.health = 'busy'", page)
        self.assertIn("state.logs.health = 'connected'", page)
        self.assertIn("state.logs.health = 'error'", page)
        self.assertIn("setModelStatus('connected'", page)
        self.assertIn("setModelStatus('error'", page)
        self.assertIn(".connection[data-state=connected]", page)
        self.assertIn(".connection[data-state=busy]", page)
        self.assertIn(".connection[data-state=error]", page)
        self.assertIn("@keyframes status-pulse", page)
        self.assertIn("@media (prefers-reduced-motion: reduce)", page)

    def test_collapsed_assistant_providers_button_sits_at_rail_bottom_with_sliders_icon(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn("--assistant-bottom-rail:64px;", page)
        self.assertIn(".assistant-sidebar-footer { margin-top:auto; flex:0 0 var(--assistant-bottom-rail);", page)
        self.assertIn(".assistant-composer { min-height:var(--assistant-bottom-rail);", page)
        self.assertIn(".assistant-sidebar.collapsed .assistant-sidebar-footer { justify-content:center;", page)
        self.assertIn('id="rail-providers-btn" title="Providers" type="button"><span data-lucide="slidersHorizontal">', page)
        self.assertIn("slidersHorizontal:", page)

    def test_provider_settings_panel_uses_transitionable_visibility(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn(".assistant-settings-panel { max-height:0;", page)
        self.assertIn("transition:max-height .28s ease", page)
        self.assertIn(".assistant-sidebar.settings-open .assistant-settings-panel { max-height:480px;", page)
        self.assertIn(".assistant-settings-panel { max-height:0; padding:0 11px;", page)
        self.assertIn("@media (prefers-reduced-motion: reduce)", page)

    def test_providers_button_toggles_settings_panel_open_and_closed(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)
        sidebar_handlers = page.split("// Assistant: sidebar", 1)[1].split(
            "// Assistant: provider settings", 1
        )[0]

        self.assertIn("$('providers-btn').addEventListener('click', () => {", sidebar_handlers)
        self.assertIn("setProviderPanelOpen(!sidebar().classList.contains('settings-open'));", sidebar_handlers)

    def test_terminal_is_the_fifth_operations_tab(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertTrue(
            '<button class="tab-btn" data-tab="terminal" type="button"><span class="tab-icon">05</span><span class="tab-span">Terminal</span></button>'
            in page,
            "expected the Terminal item in the Operations navigation",
        )
        self.assertTrue('<div hidden id="tab-terminal">' in page, "expected the Terminal panel")
        self.assertIn('id="terminal-clear"', page)
        self.assertIn('id="terminal-copy"', page)
        self.assertIn('data-lucide="keyboard"', page)
        self.assertIn('data-lucide="trash"', page)
        self.assertIn('data-lucide="copy"', page)
        self.assertIn("const TERMINAL_PROMPT = /", page)
        self.assertIn("$('terminal-clear').addEventListener('click', clearTerminalHistory);", page)
        self.assertIn("$('terminal-copy').addEventListener('click', copyTerminalContents);", page)
        self.assertNotIn('id="terminal-connect"', page)
        self.assertIn(".terminal-toolbar #terminal-interrupt { display:none; }", page)
        mobile_styles = page.split("@media (max-width:760px)", 1)[1].split(
            "@media (max-width:520px)", 1
        )[0]
        self.assertIn(
            ".terminal-toolbar #terminal-interrupt { display:inline-flex; }",
            mobile_styles,
        )
        self.assertTrue(
            "const TAB_IDS = ['assistant', 'logs', 'env', 'files', 'terminal'];" in page,
            "expected terminal to be registered as a tab",
        )
        self.assertIn(
            "if (data.supported === false) throw new Error('Interactive terminals require a Linux host.');",
            page,
        )

    def test_terminal_clear_finds_the_latest_prompt_with_a_dynamic_hostname(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)
        prompt_pattern = page.split("const TERMINAL_PROMPT = ", 1)[1].split(";", 1)[0]
        clear_body = page.split("function clearTerminalHistory() {", 1)[1].split(
            "\n\nfunction copyTerminalContents()", 1
        )[0]
        source = (
            "const TERMINAL_PROMPT = " + prompt_pattern + ";\n"
            "const lines = ['runner@runnervm0hi8g:~$ ^C', 'runner@runnervm0hi8g:~$', '', '', ''];\n"
            "let clearCount = 0;\n"
            "const writes = [];\n"
            "const toasts = [];\n"
            "const state = { terminal: { instance: { buffer: { active: { baseY: 0, cursorY: 1, "
            "length: lines.length, getLine(index) { return { isWrapped: false, "
            "translateToString() { return lines[index]; } }; } } }, "
            "clear() { clearCount += 1; }, write(text) { writes.push(text); } } } };\n"
            "function showToast(message, type) { toasts.push({ message, type }); }\n"
            "function $(id) { throw new Error('Unexpected element lookup: ' + id); }\n"
            "function clearTerminalHistory() {" + clear_body + "\n"
            "clearTerminalHistory();\n"
            "console.log(JSON.stringify({ clearCount, writes, toasts }));"
        )

        result = json.loads(self.run_javascript(source))

        self.assertEqual(result["clearCount"], 1)
        self.assertEqual(result["writes"], ["\u001b[Hrunner@runnervm0hi8g:~$"])
        self.assertEqual(result["toasts"], [])

    def test_terminal_copy_omits_unused_blank_screen_rows(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)
        buffer_body = page.split("function getTerminalBufferText(buffer) {", 1)[1].split(
            "\n}\n\nfunction clearTerminalHistory()", 1
        )[0]
        source = (
            "function getTerminalBufferText(buffer) {" + buffer_body + "\n}\n"
            "const lines = ['runner@host:~$ ^C', 'runner@host:~$', '', '', ''];\n"
            "const buffer = { length: lines.length, getLine(index) { return { "
            "translateToString() { return lines[index]; } }; } };\n"
            "console.log(JSON.stringify(getTerminalBufferText(buffer)));"
        )

        result = json.loads(self.run_javascript(source))

        self.assertEqual(result, "runner@host:~$ ^C\nrunner@host:~$")

    def test_generic_button_hover_is_limited_to_hover_capable_devices(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn("@media (hover:hover) { .btn:hover:not(:disabled)", page)

    def test_terminal_token_is_only_available_to_authenticated_sessions(self):
        response = self.client.get("/api/terminal/token")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json["token"])
        self.assertEqual(response.json["supported"], os.name == "posix")

        unauthenticated_client = panel_app.app.test_client()
        response = unauthenticated_client.get("/api/terminal/token")
        self.assertEqual(response.status_code, 401)

    def test_terminal_tokens_are_session_bound_and_single_use(self):
        token = issue_terminal_token("browser-session")

        self.assertFalse(consume_terminal_token(token, "different-session"))
        self.assertTrue(consume_terminal_token(token, "browser-session"))
        self.assertFalse(consume_terminal_token(token, "browser-session"))

    def test_logging_out_stops_the_active_terminal_session(self):
        terminal_session_id = "logout-session"
        stop_event = threading.Event()
        with patch.dict(
            terminal_module._active_terminal_sessions,
            {terminal_session_id: stop_event},
            clear=True,
        ):
            with self.client.session_transaction() as session:
                session["terminal_session_id"] = terminal_session_id

            response = self.client.get("/logout")

        self.assertEqual(response.status_code, 302)
        self.assertTrue(stop_event.is_set())

    def test_terminal_websocket_requires_a_same_origin(self):
        self.assertTrue(is_same_origin("https://panel.example", "panel.example"))
        self.assertFalse(is_same_origin("https://attacker.example", "panel.example"))
        self.assertFalse(is_same_origin("null", "panel.example"))
        self.assertFalse(is_same_origin("https://panel.example/path", "panel.example"))

    def test_terminal_protocol_accepts_input_and_bounded_dimensions(self):
        self.assertEqual(
            parse_terminal_message('{"type":"input","data":"ls\\r"}'),
            ("input", "ls\r"),
        )
        self.assertEqual(
            parse_terminal_message('{"type":"resize","cols":240,"rows":100}'),
            ("resize", 200, 80),
        )

    def test_terminal_protocol_rejects_malformed_or_oversized_input(self):
        for message in (
            "not json",
            '{"type":"input","data":7}',
            '{"type":"resize","cols":true,"rows":24}',
            "x" * 65537,
        ):
            with self.subTest(message=message[:24]):
                with self.assertRaises(ValueError):
                    parse_terminal_message(message)

    @unittest.skipUnless(os.name == "posix", "interactive PTY requires a POSIX host")
    def test_terminal_pty_runs_input_and_returns_shell_output(self):
        pid, master_fd = _start_shell()
        stopped = threading.Event()
        try:
            _write_terminal_input(master_fd, "printf '\\n__panel_terminal_smoke__\\n'\n")
            output = bytearray()
            deadline = time.monotonic() + 3
            while b"__panel_terminal_smoke__" not in output and time.monotonic() < deadline:
                readable, _, _ = select.select([master_fd], [], [], 0.1)
                if readable:
                    output.extend(os.read(master_fd, 4096))

            self.assertIn(b"__panel_terminal_smoke__", output)
        finally:
            _stop_shell(pid, master_fd, stopped)

    def test_fetched_model_list_is_portaled_and_bounded_to_the_viewport(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn(".model-combo-list { position:fixed;", page)
        self.assertIn("function positionModelList()", page)
        self.assertIn("document.body.append(list);", page)
        self.assertIn("Math.min(220, availableSpace)", page)
        self.assertIn("combo.append(list);", page)
        self.assertIn("if (!open) closeModelList();", page)
        self.assertIn("window.addEventListener('scroll', repositionModelList, true)", page)
        self.assertNotIn(".assistant-sidebar.model-list-open { overflow:visible; }", page)

    def test_model_capabilities_are_extracted_only_from_explicit_metadata(self):
        data = {"data": [
            {
                "id": "provider/vision-tools",
                "architecture": {"input_modalities": ["text", "image"]},
                "supported_parameters": ["tools", "tool_choice"],
            },
            {
                "id": "provider/text-only",
                "architecture": {"input_modalities": ["text"]},
                "supported_parameters": [],
            },
            {
                "id": "provider/explicit-support",
                "supports_image_input": True,
                "supports_tool_calling": False,
            },
            {"id": "provider/unknown"},
        ]}

        self.assertEqual(panel_app.extract_model_capabilities(data), {
            "provider/vision-tools": {"vision": True, "tools": True},
            "provider/text-only": {"vision": False, "tools": False},
            "provider/explicit-support": {"vision": True, "tools": False},
        })

    def test_model_list_api_preserves_ids_and_returns_capability_metadata(self):
        provider_response = Mock(ok=True)
        provider_response.json.return_value = {"data": [{
            "id": "provider/vision-tools",
            "architecture": {"input_modalities": ["text", "image"]},
            "supported_parameters": ["tools"],
        }]}

        with patch.object(panel_app.requests, "get", return_value=provider_response):
            response = self.client.post("/api/assistant/models", json={
                "provider": "custom",
                "base_url": "https://models.example/v1",
                "api_key": "test-key",
            })

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["models"], ["provider/vision-tools"])
        self.assertEqual(response.json["capabilities"], {
            "provider/vision-tools": {"vision": True, "tools": True},
        })

    def test_ollama_model_list_uses_server_local_endpoint(self):
        provider_response = Mock(ok=True)
        provider_response.json.return_value = {"models": [{"name": "qwen3.5:2b"}]}
        with patch.dict(os.environ, {"OLLAMA_HOST": "ollama.internal:11434"}), patch.object(
            panel_app.requests, "get", return_value=provider_response
        ) as get:
            response = self.client.post("/api/assistant/models", json={
                "provider": "ollama",
                "base_url": "",
                "api_key": "",
            })

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["models"], ["qwen3.5:2b"])
        self.assertEqual(get.call_args.args[0], "http://ollama.internal:11434/v1/models")

    def test_assistant_provider_menu_includes_local_ollama(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn("{ id: 'ollama', name: 'Ollama' }", page)
        self.assertIn('id="assistant-provider-hint"', page)
        self.assertIn("$('assistant-api-key-row').hidden = usesLocalOllama;", page)

    def test_assistant_auto_title_uses_first_message_and_preserves_named_sessions(self):
        with self.client.session_transaction() as browser_session:
            browser_session["assistant_csrf"] = "title-csrf-token"

        session_response = Mock(ok=True, status_code=200)
        session_response.json.return_value = {"session": {"title": "New chat"}}
        messages_response = Mock(ok=True, status_code=200)
        messages_response.json.return_value = {"data": [
            {"role": "user", "content": "Plan a three-day trip to Kyoto."},
            {"role": "assistant", "content": "Here is an itinerary."},
        ]}
        latest_session_response = Mock(ok=True, status_code=200)
        latest_session_response.json.return_value = {"session": {"title": "New chat"}}
        rename_response = Mock(ok=True, status_code=200)

        with patch.dict(os.environ, {
            "HERMES_API_URL": "http://hermes.internal:8642",
            "HERMES_API_SERVER_KEY": "test-key",
        }), patch.object(
            assistant_module.requests,
            "get",
            side_effect=[session_response, messages_response, latest_session_response],
        ) as get, patch.object(
            assistant_module.requests,
            "patch",
            return_value=rename_response,
        ) as rename, patch.object(
            assistant_module,
            "generate_conversation_title",
            return_value="Plan a Kyoto weekend",
            create=True,
        ) as generate:
            response = self.client.post(
                "/api/assistant/sessions/session-123/auto-title",
                json={},
                headers={"X-CSRF-Token": "title-csrf-token"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["title"], "Plan a Kyoto weekend")
        self.assertEqual(
            [call.args[0] for call in get.call_args_list],
            [
                "http://hermes.internal:8642/api/sessions/session-123",
                "http://hermes.internal:8642/api/sessions/session-123/messages",
                "http://hermes.internal:8642/api/sessions/session-123",
            ],
        )
        generate.assert_called_once_with("Plan a three-day trip to Kyoto.")
        self.assertEqual(rename.call_args.kwargs["json"], {"title": "Plan a Kyoto weekend"})
        session_response.close.assert_called_once()
        messages_response.close.assert_called_once()
        latest_session_response.close.assert_called_once()

    def test_assistant_auto_title_does_not_replace_a_custom_session_title(self):
        with self.client.session_transaction() as browser_session:
            browser_session["assistant_csrf"] = "title-csrf-token"

        session_response = Mock(ok=True, status_code=200)
        session_response.json.return_value = {"session": {"title": "Important research"}}

        with patch.dict(os.environ, {"HERMES_API_SERVER_KEY": "test-key"}), patch.object(
            assistant_module.requests,
            "get",
            return_value=session_response,
        ), patch.object(
            assistant_module,
            "generate_conversation_title",
            create=True,
        ) as generate:
            response = self.client.post(
                "/api/assistant/sessions/session-123/auto-title",
                json={},
                headers={"X-CSRF-Token": "title-csrf-token"},
            )

        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json["code"], "TITLE_ALREADY_SET")
        generate.assert_not_called()

    def test_assistant_auto_title_preserves_a_rename_during_generation(self):
        with self.client.session_transaction() as browser_session:
            browser_session["assistant_csrf"] = "title-csrf-token"

        placeholder_session = Mock(ok=True, status_code=200)
        placeholder_session.json.return_value = {"session": {"title": "New chat"}}
        messages_response = Mock(ok=True, status_code=200)
        messages_response.json.return_value = {"data": [
            {"role": "user", "content": "Plan a three-day trip to Kyoto."},
        ]}
        renamed_session = Mock(ok=True, status_code=200)
        renamed_session.json.return_value = {"session": {"title": "Important research"}}

        with patch.dict(os.environ, {"HERMES_API_SERVER_KEY": "test-key"}), patch.object(
            assistant_module.requests,
            "get",
            side_effect=[placeholder_session, messages_response, renamed_session],
        ), patch.object(
            assistant_module.requests,
            "patch",
        ) as rename, patch.object(
            assistant_module,
            "generate_conversation_title",
            return_value="Plan a Kyoto weekend",
            create=True,
        ):
            response = self.client.post(
                "/api/assistant/sessions/session-123/auto-title",
                json={},
                headers={"X-CSRF-Token": "title-csrf-token"},
            )

        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json["code"], "TITLE_ALREADY_SET")
        rename.assert_not_called()

    def test_new_assistant_and_agent_chats_request_server_generated_titles(self):
        page = self.client.get("/").get_data(as_text=True)

        self.assertIn("createSession(DEFAULT_CHAT_TITLE, true)", page)
        self.assertIn("/api/assistant/sessions/${encodeURIComponent(sessionId)}/auto-title", page)
        self.assertIn("autoTitleAgentSession", page)
        self.assertIn("/api/agents/sessions/${encodeURIComponent(sessionId)}/auto-title", page)
        self.assertIn("Could not generate an AI title:", page)

    def test_agent_auto_title_waits_for_a_successful_reply(self):
        page = self.client.get("/").get_data(as_text=True)

        self.assertRegex(
            page,
            r"if \(firstMessagePersisted && progress\.started && !progress\.failed\s+&& state\.agents\.sessions\.some\(session =>\s+session\.id === active\.sessionId && session\.name === 'New conversation'\)\)\s+\{\s+void autoTitleAgentSession",
        )

    def test_agent_header_name_fits_content_and_marquees_overflow(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn('<strong id="agent-name" title="Select an agent"><span id="agent-name-text">Select an agent</span></strong>', page)
        self.assertIn('width:fit-content; max-width:min(240px,40vw);', page)
        self.assertIn("@keyframes agent-name-marquee", page)
        self.assertIn("text.scrollWidth - name.clientWidth", page)
        self.assertIn("setAgentName(agent.name)", page)
        self.assertIn("setAgentName(savedAgent.name)", page)

    def test_active_model_capabilities_are_loaded_from_saved_provider_settings(self):
        hermes_home = self.root / "hermes"
        hermes_home.mkdir()
        (hermes_home / "config.yaml").write_text(
            "model:\n  provider: google\n  default: models/gemini-vision-model\n",
            encoding="utf-8",
        )
        env_path = hermes_home / ".env"
        env_path.write_text("GOOGLE_API_KEY=test-key\n", encoding="utf-8")
        original_home = panel_app.HERMES_HOME
        original_env_file = panel_app.HERMES_ENV_FILE
        panel_app.HERMES_HOME = str(hermes_home)
        panel_app.HERMES_ENV_FILE = str(env_path)
        self.addCleanup(setattr, panel_app, "HERMES_HOME", original_home)
        self.addCleanup(setattr, panel_app, "HERMES_ENV_FILE", original_env_file)

        provider_response = Mock(ok=True)
        provider_response.json.return_value = {"data": [{
            "id": "gemini-vision-model",
            "architecture": {"input_modalities": ["text", "image"]},
        }]}
        with patch.object(panel_app.requests, "get", return_value=provider_response) as get:
            response = self.client.get("/api/assistant/model-capabilities")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json, {
            "model": "models/gemini-vision-model",
            "capabilities": {"vision": True},
        })
        self.assertEqual(
            get.call_args.args[0],
            "https://generativelanguage.googleapis.com/v1beta/models",
        )
        self.assertEqual(get.call_args.kwargs["headers"]["x-goog-api-key"], "test-key")

    def test_ollama_capability_lookup_does_not_send_saved_cloud_key(self):
        hermes_home = self.root / "hermes"
        hermes_home.mkdir()
        (hermes_home / "config.yaml").write_text(
            "model:\n  provider: ollama\n  default: qwen3.5:2b\n  api_key: stale-cloud-key\n",
            encoding="utf-8",
        )
        original_home = panel_app.HERMES_HOME
        panel_app.HERMES_HOME = str(hermes_home)
        self.addCleanup(setattr, panel_app, "HERMES_HOME", original_home)

        provider_response = Mock(ok=True)
        provider_response.json.return_value = {"models": [{"name": "qwen3.5:2b"}]}
        with patch.dict(os.environ, {"OLLAMA_HOST": "ollama.internal:11434"}), patch.object(
            panel_app.requests, "get", return_value=provider_response
        ) as get:
            response = self.client.get("/api/assistant/model-capabilities")

        self.assertEqual(response.status_code, 200)
        self.assertNotIn("Authorization", get.call_args.kwargs["headers"])

    def test_fetched_model_options_show_capability_indicators(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn("function modelCapabilityBadge", page)
        self.assertIn("modelCapabilities", page)
        self.assertIn("supported == null ? '?' : ''", page)
        self.assertIn("eye: '<path", page)
        self.assertIn("data.capabilities", page)
        self.assertIn('id="assistant-model-capabilities"', page)
        self.assertIn("function loadActiveModelCapabilities", page)

    def test_assistant_api_key_can_toggle_masking(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn('id="assistant-api-key" placeholder="API key or token" type="password"', page)
        self.assertIn('id="assistant-api-key-toggle"', page)
        self.assertIn('aria-label="Show API key" class="assistant-api-key-toggle"', page)
        self.assertIn("function toggleAssistantApiKeyVisibility()", page)
        self.assertIn("input.type = visible ? 'text' : 'password';", page)
        self.assertIn("button.setAttribute('aria-label', `${action} API key`);", page)
        self.assertIn("button.innerHTML = visible ? ICONS.eyeOff : ICONS.eye;", page)
        self.assertIn("$('assistant-api-key-toggle').addEventListener('click', toggleAssistantApiKeyVisibility)", page)
        self.assertIn("apiJson('/api/assistant/model-capabilities'", page)

    def test_assistant_attach_button_has_spacing_and_model_list_spans_its_row(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn(".assistant-attach { flex:0 0 30px; width:30px; min-width:30px; height:30px; margin-left:8px;", page)
        self.assertIn(".assistant-model-fetch-row { position:relative; }", page)
        self.assertIn(".assistant-model-fetch-row .model-combo { position:static;", page)
        self.assertIn(".model-combo-control { position:relative;", page)
        self.assertIn('<div class="model-combo-control"><input aria-autocomplete="list"', page)

    def test_provider_model_dropdown_icon_tracks_open_state(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn(".model-combo-toggle .lucide-icon { width:14px; height:14px; stroke-linecap:round;", page)
        self.assertIn(".model-combo.open .model-combo-toggle .lucide-icon { transform:rotate(180deg); }", page)
        self.assertIn("combo.classList.add('open')", page)
        self.assertIn("combo.classList.remove('open')", page)

    def test_provider_fields_reveal_long_values_on_hover_and_focus(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn("function revealProviderFieldText(field)", page)
        self.assertIn("const PROVIDER_FIELD_SCROLL_SPEED = 24;", page)
        self.assertIn("requestAnimationFrame(animate)", page)
        self.assertIn("field.scrollTo({ left: 0, behavior });", page)
        self.assertIn("field.addEventListener('mouseenter', reveal)", page)
        self.assertIn("field.addEventListener('focus', reveal)", page)
        self.assertIn("field.addEventListener('mouseleave', () => resetProviderFieldText(field, true))", page)
        self.assertIn("field.addEventListener('blur', reset)", page)
        self.assertIn("field.title = field.selectedOptions[0]?.textContent?.trim() || '';", page)

    def test_provider_select_uses_the_model_picker_chevron(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn('<div class="provider-select-wrap"><select aria-label="Provider" class="field" id="assistant-provider-select"></select><span aria-hidden="true" class="provider-select-chevron"><span data-lucide="chevronDown"></span></span></div>', page)
        self.assertIn(".provider-select-wrap .field { appearance:none;", page)
        self.assertIn(".provider-select-chevron .lucide-icon { stroke-linecap:round; stroke-linejoin:round; }", page)

    def test_assistant_chat_list_preserves_newest_first_api_order(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn("list.replaceChildren(...sessions.map(session =>", page)
        self.assertNotIn("const newestFirst = [...sessions].reverse();", page)

    def test_mobile_console_tabs_keep_labels_clear_of_visible_scrollbar(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn(".console-tabs { height:48px; min-height:48px; min-width:0; align-items:flex-start; overflow-x:auto; overflow-y:hidden;", page)
        self.assertIn("scrollbar-width:auto; scrollbar-color:#71878b #1b2428;", page)
        self.assertIn(".console-tabs::-webkit-scrollbar { height:10px; }", page)

    def test_assistant_chat_history_actions_are_revealed_on_hover_and_focus(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn(".session-actions { display:flex; gap:1px; opacity:0; visibility:hidden;", page)
        self.assertIn(".assistant-session-item:hover .session-actions", page)
        self.assertIn(".assistant-session-item:focus-within .session-actions", page)
        self.assertIn("@media (hover:none)", page)

    def test_assistant_actions_fade_and_chat_uses_vazirmatn_with_auto_direction(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn("family=Vazirmatn", page)
        self.assertIn('--assistant-font: "Vazirmatn", var(--sans);', page)
        self.assertIn(".assistant-chat { height:620px;", page)
        self.assertIn("font-family:var(--assistant-font);", page)
        self.assertIn(".assistant-chat .message-code-block, .assistant-chat .message-code-inline { font-family:var(--mono); }", page)
        self.assertIn("transition:opacity .16s ease,visibility 0s linear .16s;", page)
        self.assertIn(".assistant-message-group:hover .assistant-message-action", page)
        self.assertIn("@media (prefers-reduced-motion: reduce)", page)
        self.assertIn(".assistant-message-action { transition:none; }", page)
        self.assertIn("class: `assistant-message ${message.role}`, dir: 'auto'", page)
        self.assertIn('<div aria-autocomplete="list" aria-controls="assistant-file-suggestions"', page)
        self.assertIn('contenteditable="true"', page)
        self.assertIn('role="textbox" spellcheck="true"></div>', page)
        self.assertIn("h('p', { dir: 'auto' })", page)

    def test_assistant_send_button_is_icon_only_and_inside_composer_input(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn('<div class="assistant-input-wrap" id="assistant-input-wrap"><input accept="image/*', page)
        self.assertIn('<div aria-autocomplete="list" aria-controls="assistant-file-suggestions" aria-expanded="false" aria-label="Message Hermes" class="assistant-input field" contenteditable="true"', page)
        self.assertIn('<button aria-label="Send message" class="btn btn-start assistant-send" id="assistant-send"', page)
        self.assertIn("sendHorizontal:", page)
        self.assertIn(".assistant-composer { min-height:var(--assistant-bottom-rail); max-height:260px; flex:0 0 auto; display:flex; flex-direction:column; align-items:stretch;", page)
        self.assertIn("border-top:0", page)
        self.assertIn(".assistant-input-wrap { position:relative; flex:1; min-width:0; max-height:184px; display:flex; align-items:center;", page)
        self.assertIn("height:34px; min-height:34px; max-height:174px", page)
        self.assertIn("assistantInput.addEventListener('input', onAssistantInput)", page)
        self.assertIn("input.style.height = `${Math.max(34, Math.min(input.scrollHeight, 174))}px`", page)
        self.assertIn(".assistant-send { flex:0 0 30px;", page)
        self.assertNotIn("position:absolute; right:7px; bottom:7px", page)
        self.assertIn("button.setAttribute('aria-label', busy ? 'Stop response' : 'Send message')", page)

    def test_assistant_composer_supports_images_and_text_documents(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn('class="assistant-attachments" hidden id="assistant-attachments"', page)
        self.assertIn('id="assistant-file-input"', page)
        self.assertIn('accept="image/*,.txt,.md,.csv,.json,.xml,.yaml,.yml,.log,.py,.js,.ts,.tsx,.jsx,.html,.css,.sh,.sql,.toml,.ini,.conf"', page)
        self.assertIn("function renderAssistantContent", page)
        self.assertIn("function buildAssistantContent", page)
        self.assertIn("assistant.attachments.push(...selected)", page)
        self.assertIn("assistantInput.addEventListener('paste', onAssistantPaste)", page)
        self.assertIn("function onAssistantPaste", page)
        self.assertIn("item.getAsFile()", page)

    def test_assistant_image_messages_render_clickable_previews_above_text(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn("function assistantImageParts", page)
        self.assertIn("assistant-message-image-stack", page)
        self.assertIn("Preview attached image", page)
        self.assertIn('id="assistant-image-preview-dialog"', page)
        self.assertIn("openAssistantImagePreview", page)

    def test_assistant_image_preview_dialog_animates_open_and_close(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn("display .18s allow-discrete,overlay .18s allow-discrete", page)
        self.assertIn("@starting-style", page)
        self.assertIn(".assistant-image-preview-dialog, .assistant-image-preview-dialog::backdrop { transition:none; }", page)

    def test_assistant_image_preview_restores_focus_without_scrolling(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn("assistant.imagePreviewTrigger?.focus({ preventScroll: true });", page)

    def test_assistant_composer_placeholder_starts_at_left_and_remains_vertically_centered(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn(".assistant-input:empty::before { content:attr(data-placeholder);", page)
        self.assertIn(".assistant-input-wrap { position:relative; flex:1; min-width:0; max-height:184px; display:flex; align-items:center;", page)
        self.assertIn("padding:8px 9px", page)

    def test_pending_image_attachment_opens_preview_before_sending(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn("class: 'assistant-attachment-preview'", page)
        self.assertIn("'aria-label': `Preview ${attachment.name}`", page)
        self.assertIn("onclick: event => openAssistantImagePreview(attachment.data, event.currentTarget)", page)

    def test_assistant_chat_forwards_image_and_text_content_parts(self):
        image_data = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/l3sAAAAASUVORK5CYII="
        image_part = {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{image_data}", "detail": "auto"},
        }
        messages = [{
            "role": "user",
            "content": [image_part.copy() for _ in range(4)],
        }, {
            "role": "assistant",
            "content": "Earlier text-only reply",
        }, {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe these files"},
                image_part,
                {"type": "text", "text": "[Attached file: notes.txt]\nremember the backup"},
            ],
        }]
        upstream = Mock(
            ok=True,
            headers={"Content-Type": "text/event-stream"},
            iter_lines=Mock(return_value=iter([])),
        )

        with patch.object(panel_app, "HERMES_API_KEY", "test-key"), patch.object(
            panel_app.requests, "post", return_value=upstream
        ) as post:
            response = self.client.post(
                "/api/assistant/chat",
                json={"messages": messages},
                headers={"X-Assistant-Request-Id": "multimodal-test"},
            )
            response.get_data()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(post.call_args.kwargs["json"]["messages"], messages)

    def test_assistant_chat_limits_images_per_message(self):
        image_data = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/l3sAAAAASUVORK5CYII="
        image_part = {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{image_data}"},
        }
        messages = [{"role": "user", "content": [image_part.copy() for _ in range(5)]}]

        with patch.object(panel_app, "HERMES_API_KEY", "test-key"):
            response = self.client.post(
                "/api/assistant/chat",
                json={"messages": messages},
                headers={"X-Assistant-Request-Id": "too-many-images-test"},
            )

        self.assertEqual(response.status_code, 413)

    def test_assistant_chat_rejects_non_data_image_urls(self):
        messages = [{
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": "https://example.com/image.png"}}],
        }]

        with patch.object(panel_app, "HERMES_API_KEY", "test-key"):
            response = self.client.post(
                "/api/assistant/chat",
                json={"messages": messages},
                headers={"X-Assistant-Request-Id": "invalid-image-test"},
            )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json["error"], "Invalid image content")

    def test_assistant_chat_rejects_non_string_image_urls(self):
        messages = [{
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": 123}}],
        }]

        with patch.object(panel_app, "HERMES_API_KEY", "test-key"):
            response = self.client.post(
                "/api/assistant/chat",
                json={"messages": messages},
                headers={"X-Assistant-Request-Id": "invalid-image-type-test"},
            )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json["error"], "Invalid image content")

    def test_bot_grid_empty_cells_use_page_background(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn(".bot-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:1px; background:var(--bg); }", page)

    def test_bot_cards_show_pid_uptime_and_repository_for_empty_and_configured_fleets(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)
        render_cards = page.split("function renderBotCards()", 1)[1].split(
            "\nfunction dismissInstallJob", 1
        )[0]

        self.assertIn("h('div', { class: 'stat-label', text: 'PID' })", render_cards)
        self.assertIn("h('div', { class: 'stat-label', text: 'UPTIME' })", render_cards)
        self.assertIn("h('div', { class: 'stat-label', text: 'REPO' })", render_cards)
        self.assertIn("displayBotRepository(bot.repository)", render_cards)
        self.assertIn("data-bot-field': 'repository'", render_cards)
        self.assertIn("function displayBotRepository(repository)", page)
        self.assertIn("'https://github.com/'", page)
        self.assertNotIn("'data-bot-field': 'restarts'", render_cards)

    def test_provider_handlers_do_not_reference_removed_settings_status(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertNotIn("assistant-settings-status", page)

    def test_top_actions_use_lucide_icons_for_redeploy_and_logout(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn('aria-label="Redeploy server" class="btn btn-restart" id="redeploy-btn" type="button"><span data-lucide="rotateCw"></span><span>Redeploy</span>', page)
        self.assertIn('aria-label="Log out" href="/logout" class="btn btn-delete"><span data-lucide="logOut"></span><span>Logout</span>', page)
        self.assertIn("logOut:", page)

    def test_mobile_controls_keep_top_actions_visible_and_fit_their_content(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn(".top-actions .btn { display:inline-flex; width:32px; min-width:32px;", page)
        self.assertIn(".top-actions .btn > span:last-child { display:none; }", page)
        self.assertIn(".bot-stats { grid-template-columns:minmax(0,1fr) minmax(0,1fr) minmax(0,2fr); }", page)
        self.assertIn(".assistant-model-fetch-row .model-combo { flex:1 1 auto; }", page)
        self.assertIn(".assistant-model-fetch-row #assistant-fetch-btn { flex:0 0 auto; }", page)
        self.assertIn('id="assistant-fetch-btn" type="button"><span data-lucide="refreshCw"></span><span>Fetch</span>', page)
        self.assertIn(".section-header #toggle-add-bot { flex:0 0 auto; width:max-content; white-space:nowrap; }", page)

    def test_mobile_logs_hide_line_count_and_visually_hide_status_text(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn(".console-toolbar #log-count { display:none; }", page)
        self.assertIn(".console-toolbar #log-state-text {", page)
        self.assertIn("clip:rect(0,0,0,0);", page)
        self.assertIn(".log-state-dot, .model-status-dot { width:6px; height:6px;", page)

    def test_mobile_file_toolbar_separates_path_from_navigation_and_search(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn(".file-toolbar {\n    display:grid;\n    grid-template-columns:auto minmax(0,1fr);", page)
        self.assertIn(".file-toolbar #current-file-path {\n    grid-column:1 / -1;", page)
        self.assertIn("text-overflow:ellipsis;", page)
        self.assertIn('aria-label="Go to parent directory"', page)
        self.assertIn('class="file-parent-mobile-label">Up</span>', page)
        self.assertIn('class="file-parent-desktop-label">Parent directory</span>', page)
        self.assertIn('placeholder="Search files…"', page)
        self.assertIn("$('current-file-path').title = `Path: ${data.current_path}`;", page)

    def test_delete_file_explorer_entry_rejects_paths_outside_current_directory(self):
        current = self.root / "workspace"
        current.mkdir()
        sibling = self.root / "keep.txt"
        sibling.write_text("keep", encoding="utf-8")

        response = self.client.post(
            "/api/files/delete",
            json={"path": str(sibling), "current_path": str(current)},
        )

        self.assertEqual(response.status_code, 403)
        self.assertTrue(sibling.exists())

    def test_status_reports_empty_fleet_without_default_bots(self):
        with (
            patch.object(panel_app.psutil, "cpu_percent", return_value=0),
            patch.object(panel_app.psutil, "virtual_memory", return_value=SimpleNamespace(
                used=0, total=1, available=1, percent=0
            )),
            patch.object(panel_app.psutil, "disk_usage", return_value=SimpleNamespace(
                percent=25,
                used=2 * 1024**3,
                total=8 * 1024**3,
                free=6 * 1024**3,
            )),
            patch.object(panel_app, "get_panel_url", return_value="unavailable"),
            patch.object(panel_app, "get_ssh_cmd", return_value="unavailable"),
        ):
            response = self.client.get("/api/status")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["system"]["disk_used_gb"], 2)
        self.assertEqual(response.json["system"]["disk_total_gb"], 8)
        self.assertEqual(response.json["system"]["disk_free_gb"], 6)
        self.assertEqual(response.json["fleet"], {"online": 0, "total": 0})
        self.assertEqual(response.json["bots"], {})

    def test_bot_status_reports_error_when_enabled_process_has_exited(self):
        _, definition = self.add_bot()
        definition["enabled"] = True

        with patch.object(panel_app, "get_bot_proc", return_value=None):
            status = panel_app.get_bot_statuses({"bots": [definition]})[definition["id"]]

        self.assertFalse(status["running"])
        self.assertTrue(status["error"])

    def test_bot_status_does_not_report_error_when_intentionally_stopped(self):
        _, definition = self.add_bot()

        with patch.object(panel_app, "get_bot_proc", return_value=None):
            status = panel_app.get_bot_statuses({"bots": [definition]})[definition["id"]]

        self.assertFalse(status["running"])
        self.assertFalse(status["error"])
        self.assertEqual(status["repository"], definition["repository"])

    def test_environment_parser_ignores_full_line_comments(self):
        environment = panel_app.parse_environment_assignments(
            "# credentials for the bot\nBOT_TOKEN = one two\n   # ignored too\nOTHER = value"
        )

        self.assertEqual(environment, {"BOT_TOKEN": "one two", "OTHER": "value"})

    def test_repository_metadata_returns_branches_and_default_branch_files(self):
        responses = [
            Mock(status_code=200, json=Mock(return_value={"default_branch": "main"})),
            Mock(status_code=200, json=Mock(return_value=[{"name": "main"}, {"name": "feature/ui"}])),
            Mock(status_code=200, json=Mock(return_value={
                "truncated": False,
                "tree": [
                    {"path": "src", "type": "tree"},
                    {"path": "src/bot.py", "type": "blob"},
                    {"path": "README.md", "type": "blob"},
                ],
            })),
        ]
        with patch.object(panel_app.requests, "get", side_effect=responses) as github_get:
            response = self.client.post(
                "/api/github/repository-metadata",
                json={"repository": "https://github.com/example/bot.git", "pat": "synthetic-pat"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["default_branch"], "main")
        self.assertEqual(response.json["branches"], ["main", "feature/ui"])
        self.assertEqual(response.json["files"], ["src/bot.py", "README.md"])
        self.assertFalse(response.json["files_truncated"])
        self.assertEqual(github_get.call_count, 3)
        self.assertEqual(github_get.call_args_list[0].kwargs["headers"]["Authorization"], "Bearer synthetic-pat")
        self.assertNotIn("synthetic-pat", response.get_data(as_text=True))

    def test_repository_metadata_uses_saved_pat_for_editing_bot(self):
        registry, definition = self.add_bot()
        set_bot_credentials(
            registry,
            definition["id"],
            {"pat": "synthetic-saved-pat", "environment": {"BOT_TOKEN": "synthetic-bot-token"}},
            panel_app.BOT_CREDENTIALS_KEY,
        )
        save_registry(panel_app.BOT_REGISTRY_PATH, registry)
        responses = [
            Mock(status_code=200, json=Mock(return_value={"default_branch": "main"})),
            Mock(status_code=200, json=Mock(return_value=[{"name": "main"}])),
            Mock(status_code=200, json=Mock(return_value={"truncated": False, "tree": [{"path": "src/bot.py", "type": "blob"}]})),
        ]
        with patch.object(panel_app.requests, "get", side_effect=responses) as github_get:
            response = self.client.post(
                "/api/github/repository-metadata",
                json={
                    "repository": definition["repository"],
                    "bot_id": definition["id"],
                    "pat": "",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(github_get.call_args_list[0].kwargs["headers"]["Authorization"], "Bearer synthetic-saved-pat")
        self.assertNotIn("synthetic-saved-pat", response.get_data(as_text=True))
        self.assertNotIn("synthetic-bot-token", response.get_data(as_text=True))

    def test_repository_metadata_rejects_non_github_hosts(self):
        with patch.object(panel_app.requests, "get") as github_get:
            response = self.client.post(
                "/api/github/repository-metadata",
                json={"repository": "https://example.com/org/repo", "pat": "synthetic-pat"},
            )

        self.assertEqual(response.status_code, 400)
        github_get.assert_not_called()

    def test_repository_metadata_loads_files_for_selected_branch(self):
        responses = [
            Mock(status_code=200, json=Mock(return_value={"default_branch": "main"})),
            Mock(status_code=200, json=Mock(return_value={
                "truncated": False,
                "tree": [{"path": "src/feature_bot.py", "type": "blob"}],
            })),
        ]
        with patch.object(panel_app.requests, "get", side_effect=responses) as github_get:
            response = self.client.post(
                "/api/github/repository-metadata",
                json={
                    "repository": "https://github.com/example/bot.git",
                    "ref": "feature/ui",
                    "include_branches": False,
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["ref"], "feature/ui")
        self.assertEqual(response.json["branches"], [])
        self.assertEqual(response.json["files"], ["src/feature_bot.py"])
        self.assertEqual(github_get.call_count, 2)
        self.assertIn("/git/trees/feature/ui", github_get.call_args_list[1].args[0])

    def test_environment_endpoint_returns_env_values_but_not_pat(self):
        registry, definition = self.add_bot()
        set_bot_credentials(
            registry,
            definition["id"],
            {
                "pat": "synthetic-private-token",
                "environment": {"BOT_TOKEN": "synthetic-bot-token"},
            },
            panel_app.BOT_CREDENTIALS_KEY,
        )
        save_registry(panel_app.BOT_REGISTRY_PATH, registry)

        response = self.client.get(f"/api/env/{definition['id']}")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["env"], {"BOT_TOKEN": "synthetic-bot-token"})
        self.assertNotIn("synthetic-private-token", response.get_data(as_text=True))

    def test_server_secrets_environment_lists_requested_keys_when_unset(self):
        expected_keys = {
            "SERVER_USERNAME",
            "SERVER_PASSWORD",
            "HERMES_API_SERVER_KEY",
            "HERMES_TELEGRAM_BOT_TOKEN",
            "STATUS_BOT_TOKEN",
            "OWNER_ID",
        }
        with patch.dict(panel_app.os.environ, {"SERVER_USERNAME": "panel-user"}, clear=True):
            response = self.client.get("/api/env/server-secrets")

        self.assertEqual(response.status_code, 200)
        self.assertTrue(expected_keys.issubset(response.json["env"]))
        self.assertEqual(set(response.json["env"]), expected_keys)
        self.assertNotIn("API_KEY_9ROUTER", response.json["env"])
        self.assertEqual(response.json["env"]["SERVER_USERNAME"], "panel-user")
        self.assertEqual(response.json["env"]["SERVER_PASSWORD"], "")
        self.assertEqual(response.json["count"], len(response.json["env"]))

    def test_server_secrets_environment_reads_hermes_telegram_token_from_hermes_env(self):
        hermes_env = self.root / "hermes.env"
        hermes_env.write_text(
            "TELEGRAM_BOT_TOKEN=synthetic-telegram-token\n",
            encoding="utf-8",
        )
        with (
            patch.object(panel_app, "HERMES_ENV_FILE", str(hermes_env)),
            patch.dict(panel_app.os.environ, {}, clear=True),
        ):
            response = self.client.get("/api/env/server-secrets")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json["env"]["HERMES_TELEGRAM_BOT_TOKEN"],
            "synthetic-telegram-token",
        )

    def test_logs_endpoint_reads_the_four_named_service_logs(self):
        service_logs = {
            "panel": "Management Panel started\n",
            "hermes": "Hermes Gateway ready\n",
            "status-bot": "Status Bot polling\n",
            "ollama": "Ollama server ready\n",
        }
        self.assertEqual(panel_app.SERVICE_LOG_PATHS["ollama"], "/tmp/ollama.log")
        log_paths = {}
        for key, content in service_logs.items():
            log_path = self.root / f"{key}.log"
            log_path.write_text(content, encoding="utf-8")
            log_paths[key] = str(log_path)

        with patch.dict(panel_app.SERVICE_LOG_PATHS, log_paths):
            for key, content in service_logs.items():
                with self.subTest(service=key):
                    response = self.client.get(f"/api/logs/{key}")

                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.json["logs"], content)
                    self.assertEqual(response.json["total_lines"], 1)

    def test_status_bot_worker_writes_to_its_dedicated_log(self):
        log_path = self.root / "status-bot.log"
        logger = panel_app.STATUS_BOT_LOGGER
        original_handlers = set(logger.handlers)
        try:
            with (
                patch.object(panel_app, "STATUS_BOT_LOG_PATH", str(log_path)),
                patch.dict(panel_app.os.environ, {"STATUS_BOT_TOKEN": "", "OWNER_ID": ""}, clear=True),
                patch.dict(panel_app.SERVICE_LOG_PATHS, {"status-bot": str(log_path)}),
            ):
                panel_app.telegram_poll_worker()
                for handler in logger.handlers:
                    handler.flush()
                response = self.client.get("/api/logs/status-bot")

            self.assertEqual(response.status_code, 200)
            self.assertIn("Telegram command listener skipped", response.json["logs"])
        finally:
            for handler in set(logger.handlers) - original_handlers:
                logger.removeHandler(handler)
                handler.close()

    def test_status_bot_delivery_errors_are_logged_without_secrets(self):
        log_path = self.root / "status-bot.log"
        logger = panel_app.STATUS_BOT_LOGGER
        original_handlers = set(logger.handlers)
        token = "synthetic-status-bot-token"
        try:
            with (
                patch.object(panel_app, "STATUS_BOT_LOG_PATH", str(log_path)),
                patch.dict(
                    panel_app.os.environ,
                    {"STATUS_BOT_TOKEN": token, "OWNER_ID": "synthetic-owner-id"},
                ),
                patch.object(panel_app.urllib.request, "urlopen", side_effect=OSError("request failed")),
            ):
                panel_app.send_telegram_msg("Test status message")
                for handler in logger.handlers:
                    handler.flush()
                log = log_path.read_text(encoding="utf-8")

            self.assertIn("Telegram message delivery failed (OSError)", log)
            self.assertNotIn(token, log)
        finally:
            for handler in set(logger.handlers) - original_handlers:
                logger.removeHandler(handler)
                handler.close()

    def test_status_bot_delivery_targets_owner_id(self):
        token = "synthetic-status-bot-token"
        owner_id = "123456789"
        requests = []

        def capture_request(request, timeout):
                requests.append(request)

        with (
                patch.dict(
                    panel_app.os.environ,
                    {"STATUS_BOT_TOKEN": token, "OWNER_ID": owner_id},
                    clear=True,
                ),
                patch.object(panel_app.urllib.request, "urlopen", side_effect=capture_request),
        ):
                panel_app.send_telegram_msg("Test status message")

        self.assertEqual(len(requests), 1)
        self.assertIn("chat_id=123456789", requests[0].data.decode("utf-8"))

    def test_logs_selector_starts_with_the_four_service_options(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn('<option value="panel">Management Panel</option>', page)
        self.assertIn('<option value="hermes">Hermes Gateway</option>', page)
        self.assertIn('<option value="status-bot">Status Bot</option>', page)
        self.assertIn('<option value="ollama">Ollama</option>', page)
        self.assertIn("? ['panel', 'ollama', 'hermes', 'status-bot']", page)
        self.assertNotIn('<option value="server-secrets">Server Secrets</option>', page)

    def test_add_bot_route_starts_background_install(self):
        with patch.object(panel_app.threading.Thread, "start"):
            response = self.client.post(
                "/api/bots",
                json={
                    "name": "Example Bot",
                    "repository": "https://github.com/example/telegram-bot.git",
                    "ref": "main",
                    "entrypoint": "src/bot.py",
                    "pat": "synthetic-token",
                    "environment": "BOT_TOKEN=synthetic-token OTHER_VAR = value-two",
                },
            )

        self.assertEqual(response.status_code, 202)
        self.assertIn("job", response.json)
        self.assertIn("bot", response.json)
        self.assertEqual(response.json["job"]["bot_name"], "Example Bot")
        self.assertEqual(response.json["job"]["definition"]["entrypoint"], "src/bot.py")
        self.assertEqual(response.json["bot"]["directory_name"], "Example Bot")
        self.assertNotIn("synthetic-token", response.get_data(as_text=True))

    def test_bot_info_uses_named_directory_and_legacy_id_fallback(self):
        _, definition = self.add_bot()
        named_definition = {**definition, "directory_name": "Example Bot"}

        self.assertEqual(
            panel_app.get_bot_info(named_definition)["dir"],
            str(self.root / "bots" / "Example Bot"),
        )
        self.assertEqual(
            panel_app.get_bot_info(definition)["dir"],
            str(self.root / "bots" / definition["id"]),
        )

    def test_add_bot_rejects_directory_name_already_reserved_by_queued_install(self):
        payload = {
            "name": "Example Bot",
            "repository": "https://github.com/example/telegram-bot.git",
            "ref": "main",
            "entrypoint": "src/bot.py",
        }
        with patch.object(panel_app.threading.Thread, "start"):
            first = self.client.post("/api/bots", json=payload)
            second = self.client.post("/api/bots", json=payload)

        self.assertEqual(first.status_code, 202)
        self.assertEqual(second.status_code, 409)

    def test_edit_bot_updates_fields_env_and_icon_without_revealing_pat(self):
        registry, definition = self.add_bot()
        set_bot_credentials(
            registry,
            definition["id"],
            {"pat": "synthetic-private-token", "environment": {"BOT_TOKEN": "old-token"}},
            panel_app.BOT_CREDENTIALS_KEY,
        )
        save_registry(panel_app.BOT_REGISTRY_PATH, registry)

        with patch.object(panel_app, "get_bot_proc", return_value=None):
            response = self.client.put(
                f"/api/bots/{definition['id']}",
                json={
                    "name": "Renamed Bot",
                    "repository": "https://github.com/example/new-bot.git",
                    "ref": "feature/branch",
                    "entrypoint": "package/main.py",
                    "icon": "🛰️",
                    "pat": "",
                    "environment": "BOT_TOKEN=new-token\n# ignored comment",
                },
            )

        self.assertEqual(response.status_code, 200)
        updated_registry = panel_app.get_bot_registry()
        updated = updated_registry["bots"][0]
        self.assertEqual(updated["name"], "Renamed Bot")
        self.assertEqual(updated["repository"], "https://github.com/example/new-bot.git")
        self.assertEqual(updated["ref"], "feature/branch")
        self.assertEqual(updated["entrypoint"], "package/main.py")
        self.assertEqual(updated["icon"], "🛰️")
        credentials = panel_app.get_bot_credentials(updated_registry, definition["id"], panel_app.BOT_CREDENTIALS_KEY)
        self.assertEqual(credentials["pat"], "synthetic-private-token")
        self.assertEqual(credentials["environment"], {"BOT_TOKEN": "new-token"})
        self.assertNotIn("synthetic-private-token", response.get_data(as_text=True))

    def test_update_bot_queues_stopped_update_using_saved_credentials(self):
        registry, definition = self.add_bot()
        set_bot_credentials(
            registry,
            definition["id"],
            {"pat": "synthetic-private-token", "environment": {"BOT_TOKEN": "synthetic-bot-token"}},
            panel_app.BOT_CREDENTIALS_KEY,
        )
        save_registry(panel_app.BOT_REGISTRY_PATH, registry)

        with patch.object(panel_app, "get_bot_proc", return_value=None), patch.object(panel_app, "stop_bot_process", return_value=True), patch.object(panel_app.threading.Thread, "start"):
            response = self.client.post(f"/api/bots/{definition['id']}/update")

        self.assertEqual(response.status_code, 202)
        self.assertEqual(response.json["job"]["operation"], "update")
        self.assertFalse(response.json["job"]["definition"]["enabled"])
        self.assertFalse(panel_app.BOT_INSTALL_PAYLOADS[response.json["job"]["id"]]["restart_after_update"])
        saved_payload = panel_app.BOT_INSTALL_PAYLOADS[response.json["job"]["id"]]
        self.assertEqual(saved_payload["pat"], "synthetic-private-token")
        self.assertEqual(saved_payload["environment"], {"BOT_TOKEN": "synthetic-bot-token"})
        self.assertNotIn("synthetic-private-token", response.get_data(as_text=True))
        self.assertFalse(panel_app.get_bot_registry()["bots"][0]["enabled"])

    def test_update_bot_remembers_to_restart_bot_that_was_running(self):
        registry, definition = self.add_bot()
        definition["enabled"] = True
        set_bot_credentials(
            registry,
            definition["id"],
            {"pat": "", "environment": {}},
            panel_app.BOT_CREDENTIALS_KEY,
        )
        save_registry(panel_app.BOT_REGISTRY_PATH, registry)

        with patch.object(panel_app, "get_bot_proc", return_value=Mock()), patch.object(panel_app, "stop_bot_process", return_value=True), patch.object(panel_app.threading.Thread, "start"):
            response = self.client.post(f"/api/bots/{definition['id']}/update")

        self.assertEqual(response.status_code, 202)
        payload = panel_app.BOT_INSTALL_PAYLOADS[response.json["job"]["id"]]
        self.assertTrue(payload["restart_after_update"])
        self.assertFalse(payload["definition"]["enabled"])
        self.assertFalse(panel_app.get_bot_registry()["bots"][0]["enabled"])

    def test_successful_update_keeps_previously_stopped_bot_stopped(self):
        registry, definition = self.add_bot()
        set_bot_credentials(registry, definition["id"], {"pat": "", "environment": {}}, panel_app.BOT_CREDENTIALS_KEY)
        save_registry(panel_app.BOT_REGISTRY_PATH, registry)
        with patch.object(panel_app, "get_bot_proc", return_value=None), patch.object(panel_app, "stop_bot_process", return_value=True), patch.object(panel_app.threading.Thread, "start"):
            response = self.client.post(f"/api/bots/{definition['id']}/update")

        job_id = response.json["job"]["id"]
        payload = dict(panel_app.BOT_INSTALL_PAYLOADS[job_id])

        def clone_to_staging(_job_id, _definition, _pat, repo_dir=None):
            Path(repo_dir).mkdir(parents=True)

        with patch.object(panel_app, "_clone_bot_repository", side_effect=clone_to_staging), patch.object(
            panel_app, "_install_bot_dependencies"
        ), patch.object(panel_app, "_validate_repo_entrypoint"), patch.object(panel_app, "start_bot_process") as start_bot:
            panel_app._run_bot_update(
                job_id,
                payload["definition"],
                payload["pat"],
                payload["environment"],
                payload["restart_after_update"],
            )

        start_bot.assert_not_called()
        self.assertEqual(panel_app.BOT_INSTALL_JOBS[job_id]["status"], "success")
        self.assertIn("remains stopped", panel_app.BOT_INSTALL_JOBS[job_id]["message"])
        self.assertFalse(panel_app.get_bot_registry()["bots"][0]["enabled"])

    def test_successful_update_restarts_previously_running_bot(self):
        registry, definition = self.add_bot()
        definition["enabled"] = True
        set_bot_credentials(registry, definition["id"], {"pat": "", "environment": {}}, panel_app.BOT_CREDENTIALS_KEY)
        save_registry(panel_app.BOT_REGISTRY_PATH, registry)
        with patch.object(panel_app, "get_bot_proc", return_value=Mock()), patch.object(panel_app, "stop_bot_process", return_value=True), patch.object(panel_app.threading.Thread, "start"):
            response = self.client.post(f"/api/bots/{definition['id']}/update")

        job_id = response.json["job"]["id"]
        payload = dict(panel_app.BOT_INSTALL_PAYLOADS[job_id])

        def clone_to_staging(_job_id, _definition, _pat, repo_dir=None):
            Path(repo_dir).mkdir(parents=True)

        def start_and_enable(bot_id, _definition):
            panel_app.set_bot_enabled(bot_id, True)
            return 200, "Example Bot started"

        with patch.object(panel_app, "_clone_bot_repository", side_effect=clone_to_staging), patch.object(
            panel_app, "_install_bot_dependencies"
        ), patch.object(panel_app, "_validate_repo_entrypoint"), patch.object(
            panel_app, "start_bot_process", side_effect=start_and_enable
        ) as start_bot:
            panel_app._run_bot_update(
                job_id,
                payload["definition"],
                payload["pat"],
                payload["environment"],
                payload["restart_after_update"],
            )

        start_bot.assert_called_once()
        self.assertEqual(panel_app.BOT_INSTALL_JOBS[job_id]["status"], "success")
        self.assertTrue(panel_app.get_bot_registry()["bots"][0]["enabled"])

    def test_start_bot_process_launches_bot_and_marks_it_enabled(self):
        registry, definition = self.add_bot()
        save_registry(panel_app.BOT_REGISTRY_PATH, registry)
        bot_dir = self.root / "bots" / definition["id"]
        entrypoint = bot_dir / "src" / "bot.py"
        entrypoint.parent.mkdir(parents=True)
        entrypoint.write_text("print('started')", encoding="utf-8")
        venv_python = bot_dir / ".venv" / "bin" / "python"
        venv_python.parent.mkdir(parents=True)
        venv_python.write_text("", encoding="utf-8")
        info = {
            **definition,
            "dir": str(bot_dir),
            "entry": definition["entrypoint"],
            "pid_path": str(self.root / "bot.pid"),
            "log_path": str(self.root / "bot.log"),
            "venv_python": str(venv_python),
        }

        with (
            patch.object(panel_app, "get_bot_info", return_value=info),
            patch.object(panel_app, "get_bot_proc", return_value=None),
            patch.object(panel_app.subprocess, "Popen", return_value=SimpleNamespace(pid=12345)) as process_start,
        ):
            status, message = panel_app.start_bot_process(definition["id"], definition)

        self.assertEqual(status, 200)
        self.assertEqual(message, "Example Bot started")
        self.assertTrue(panel_app.get_bot_registry()["bots"][0]["enabled"])
        self.assertEqual((self.root / "bot.pid").read_text(encoding="ascii"), "12345")
        process_start.assert_called_once()

    def test_update_worker_swaps_in_complete_staged_checkout(self):
        registry, definition = self.add_bot()
        save_registry(panel_app.BOT_REGISTRY_PATH, registry)
        current_dir = self.root / "bots" / definition["id"]
        current_dir.mkdir(parents=True)
        (current_dir / "old-version.txt").write_text("old", encoding="utf-8")
        job_id = "update-test-job"
        panel_app._record_bot_job(job_id, "queued", 0, "Queued", bot_id=definition["id"])

        def clone_to_staging(_job_id, update_definition, _pat, repo_dir=None):
            staging_dir = Path(repo_dir)
            entrypoint = staging_dir / update_definition["entrypoint"]
            entrypoint.parent.mkdir(parents=True, exist_ok=True)
            entrypoint.write_text("new", encoding="utf-8")

        with (
            patch.object(panel_app, "_clone_bot_repository", side_effect=clone_to_staging),
            patch.object(panel_app, "_install_bot_dependencies"),
            patch.object(panel_app, "start_bot_process", create=True) as start_bot,
        ):
            panel_app._run_bot_update(job_id, definition, "", {})

        self.assertFalse((current_dir / "old-version.txt").exists())
        self.assertEqual((current_dir / "src" / "bot.py").read_text(encoding="utf-8"), "new")
        self.assertEqual(panel_app.BOT_INSTALL_JOBS[job_id]["status"], "success")
        start_bot.assert_not_called()
        self.assertFalse(panel_app.get_bot_registry()["bots"][0]["enabled"])

    def test_update_worker_preserves_existing_checkout_when_clone_fails(self):
        registry, definition = self.add_bot()
        save_registry(panel_app.BOT_REGISTRY_PATH, registry)
        current_dir = self.root / "bots" / definition["id"]
        current_dir.mkdir(parents=True)
        existing_file = current_dir / "working-state.txt"
        existing_file.write_text("keep me", encoding="utf-8")
        job_id = "failed-update-job"
        panel_app._record_bot_job(job_id, "queued", 0, "Queued", bot_id=definition["id"])

        with patch.object(panel_app, "_clone_bot_repository", side_effect=RuntimeError("network timeout")):
            panel_app._run_bot_update(job_id, definition, "", {})

        self.assertEqual(existing_file.read_text(encoding="utf-8"), "keep me")
        self.assertFalse(any(self.root.joinpath("bots").glob(f".{definition['id']}.update-*")))
        self.assertEqual(panel_app.BOT_INSTALL_JOBS[job_id]["status"], "failed")

    def test_get_bot_edit_metadata_does_not_reveal_credentials(self):
        registry, definition = self.add_bot()
        set_bot_credentials(
            registry,
            definition["id"],
            {"pat": "synthetic-private-token", "environment": {"BOT_TOKEN": "synthetic-bot-token"}},
            panel_app.BOT_CREDENTIALS_KEY,
        )
        save_registry(panel_app.BOT_REGISTRY_PATH, registry)

        response = self.client.get(f"/api/bots/{definition['id']}")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["bot"], definition)
        self.assertNotIn("synthetic-private-token", response.get_data(as_text=True))
        self.assertNotIn("synthetic-bot-token", response.get_data(as_text=True))

    def test_icon_only_edit_preserves_running_bot_state(self):
        registry, definition = self.add_bot()
        definition["enabled"] = True
        save_registry(panel_app.BOT_REGISTRY_PATH, registry)

        with patch.object(panel_app, "stop_bot_process") as stop_bot:
            response = self.client.put(
                f"/api/bots/{definition['id']}",
                json={"icon": "🚀"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(panel_app.get_bot_registry()["bots"][0]["enabled"])
        self.assertEqual(panel_app.get_bot_registry()["bots"][0]["icon"], "🚀")
        stop_bot.assert_not_called()

    def test_delete_bot_removes_local_registry_credentials_and_directory_but_preserves_shared_cache(self):
        registry, definition = self.add_bot()
        set_bot_credentials(
            registry,
            definition["id"],
            {"pat": "synthetic-private-token", "environment": {"BOT_TOKEN": "synthetic-bot-token"}},
            panel_app.BOT_CREDENTIALS_KEY,
        )
        save_registry(panel_app.BOT_REGISTRY_PATH, registry)
        bot_dir = self.root / "bots" / definition["id"]
        bot_dir.mkdir(parents=True)
        (bot_dir / "cached-state.txt").write_text("state", encoding="utf-8")

        with patch.object(panel_app, "stop_bot_process", return_value=True):
            response = self.client.delete(f"/api/bots/{definition['id']}")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["deleted_cache_snapshots"], 0)
        self.assertIn("shared cache snapshots were preserved", response.json["message"].lower())
        self.assertEqual(panel_app.get_bot_registry()["bots"], [])
        self.assertEqual(panel_app.get_bot_registry()["encrypted_credentials"], {})
        self.assertFalse(bot_dir.exists())
        self.assertNotIn("synthetic-private-token", response.get_data(as_text=True))

    def test_delete_bot_rolls_back_directory_when_registry_save_fails(self):
        registry, definition = self.add_bot()
        save_registry(panel_app.BOT_REGISTRY_PATH, registry)
        bot_dir = self.root / "bots" / definition["id"]
        bot_dir.mkdir(parents=True)
        (bot_dir / "cached-state.txt").write_text("preserve", encoding="utf-8")

        with patch.object(panel_app, "stop_bot_process", return_value=True), patch.object(
            panel_app, "save_registry", side_effect=OSError("registry save failed")
        ):
            response = self.client.delete(f"/api/bots/{definition['id']}")

        self.assertEqual(response.status_code, 503)
        self.assertEqual(panel_app.get_bot_registry()["bots"], [definition])
        self.assertEqual((bot_dir / "cached-state.txt").read_text(encoding="utf-8"), "preserve")

    def test_failed_install_can_be_edited_and_retried_without_resending_secrets(self):
        with patch.object(panel_app.threading.Thread, "start"):
            created = self.client.post(
                "/api/bots",
                json={
                    "name": "Example Bot",
                    "repository": "https://github.com/example/telegram-bot.git",
                    "ref": "main",
                    "entrypoint": "missing.py",
                    "pat": "synthetic-private-token",
                    "environment": "BOT_TOKEN=synthetic-bot-token",
                },
            )

        job_id = created.json["job"]["id"]
        panel_app._record_bot_job(job_id, "failed", 100, "Missing entrypoint", step="error")
        self.assertNotIn("synthetic-private-token", self.client.get("/api/bots/jobs").get_data(as_text=True))
        self.assertNotIn("synthetic-bot-token", self.client.get("/api/bots/jobs").get_data(as_text=True))

        with patch.object(panel_app.threading.Thread, "start"):
            retried = self.client.post(
                f"/api/bots/jobs/{job_id}/retry",
                json={"entrypoint": "src/bot.py", "pat": "", "environment": ""},
            )

        self.assertEqual(retried.status_code, 202)
        self.assertEqual(retried.json["job"]["status"], "queued")
        self.assertEqual(retried.json["job"]["definition"]["entrypoint"], "src/bot.py")
        saved_input = panel_app.BOT_INSTALL_PAYLOADS[job_id]
        self.assertEqual(saved_input["pat"], "synthetic-private-token")
        self.assertEqual(saved_input["environment"], {"BOT_TOKEN": "synthetic-bot-token"})
        self.assertNotIn("synthetic-private-token", retried.get_data(as_text=True))
        self.assertNotIn("synthetic-bot-token", retried.get_data(as_text=True))

    def test_retry_rejects_non_object_json(self):
        with patch.object(panel_app.threading.Thread, "start"):
            created = self.client.post(
                "/api/bots",
                json={
                    "name": "Example Bot",
                    "repository": "https://github.com/example/telegram-bot.git",
                    "ref": "main",
                    "entrypoint": "src/bot.py",
                },
            )
        job_id = created.json["job"]["id"]
        panel_app._record_bot_job(job_id, "failed", 100, "failed", step="error")

        response = self.client.post(f"/api/bots/jobs/{job_id}/retry", json=[])

        self.assertEqual(response.status_code, 400)

    def test_successful_install_discards_in_memory_retry_secrets(self):
        with patch.object(panel_app.threading.Thread, "start"):
            created = self.client.post(
                "/api/bots",
                json={
                    "name": "Example Bot",
                    "repository": "https://github.com/example/telegram-bot.git",
                    "ref": "main",
                    "entrypoint": "src/bot.py",
                    "pat": "synthetic-private-token",
                    "environment": "BOT_TOKEN=synthetic-bot-token",
                },
            )
        job_id = created.json["job"]["id"]
        payload = panel_app.BOT_INSTALL_PAYLOADS[job_id]

        with (
            patch.object(panel_app, "_clone_bot_repository"),
            patch.object(panel_app, "_install_bot_dependencies"),
            patch.object(panel_app, "_validate_repo_entrypoint"),
        ):
            panel_app._run_bot_install(job_id, payload["definition"], payload["pat"], payload["environment"])

        self.assertNotIn(job_id, panel_app.BOT_INSTALL_PAYLOADS)
        self.assertEqual(panel_app.BOT_INSTALL_JOBS[job_id]["status"], "success")

    def test_failed_install_error_redacts_pat(self):
        with patch.object(panel_app.threading.Thread, "start"):
            created = self.client.post(
                "/api/bots",
                json={
                    "name": "Example Bot",
                    "repository": "https://github.com/example/telegram-bot.git",
                    "ref": "main",
                    "entrypoint": "src/bot.py",
                    "pat": "synthetic-private-token",
                },
            )
        job = created.json["job"]
        payload = panel_app.BOT_INSTALL_PAYLOADS[job["id"]]

        with patch.object(
            panel_app,
            "_clone_bot_repository",
            side_effect=RuntimeError("Authentication failed for https://synthetic-private-token@github.com/example/repo.git"),
        ):
            panel_app._run_bot_install(job["id"], payload["definition"], payload["pat"], payload["environment"])

        failure = self.client.get("/api/bots/jobs").get_data(as_text=True)
        self.assertNotIn("synthetic-private-token", failure)
        self.assertIn("[REDACTED]", failure)

    def test_dependency_install_uses_extended_pip_timeout_and_retries(self):
        bot_id = "d" * 32
        repo_dir = self.root / "bots" / bot_id
        python_executable = repo_dir / ".venv" / "bin" / "python"
        python_executable.parent.mkdir(parents=True)
        python_executable.touch()
        (repo_dir / "requirements.txt").write_text("example-package\n", encoding="utf-8")
        definition = {"id": bot_id}

        with patch.object(panel_app, "_run_install_command") as run_command:
            panel_app._install_bot_dependencies("test-job", definition)

        command = run_command.call_args.args[0]
        self.assertIn("--timeout", command)
        self.assertIn("120", command)
        self.assertIn("--retries", command)
        self.assertIn("5", command)

    def test_dependency_read_timeout_is_reported_concisely(self):
        error = """ERROR: Exception: Traceback (most recent call last):
TimeoutError: The read operation timed out
pip._vendor.urllib3.exceptions.ReadTimeoutError: HTTPSConnectionPool(host='files.pythonhosted.org', port=443): Read timed out."""

        message = panel_app.format_bot_install_error(error)

        self.assertIn("Dependency download timed out", message)
        self.assertIn("retry the installation", message)
        self.assertNotIn("Traceback", message)
        self.assertNotIn("files.pythonhosted.org", message)

    def test_other_long_dependency_tracebacks_are_not_shown_to_user(self):
        error = "ERROR: Exception: Traceback (most recent call last):\n" + ("pip internal stack frame\n" * 80)

        message = panel_app.format_bot_install_error(error)

        self.assertEqual(message, "Installation failed with lengthy output. Check the dependency settings and retry.")
        self.assertNotIn("Traceback", message)

    def test_failed_dependency_job_does_not_return_pip_traceback(self):
        with patch.object(panel_app.threading.Thread, "start"):
            created = self.client.post(
                "/api/bots",
                json={
                    "name": "Slow Download Bot",
                    "repository": "https://github.com/example/telegram-bot.git",
                    "ref": "main",
                    "entrypoint": "src/bot.py",
                },
            )
        job_id = created.json["job"]["id"]
        payload = panel_app.BOT_INSTALL_PAYLOADS[job_id]
        read_timeout = "Traceback (most recent call last): ReadTimeoutError: HTTPSConnectionPool(host='files.pythonhosted.org', port=443): Read timed out."

        with patch.object(panel_app, "_clone_bot_repository"), patch.object(
            panel_app,
            "_install_bot_dependencies",
            side_effect=RuntimeError(read_timeout),
        ):
            panel_app._run_bot_install(job_id, payload["definition"], payload["pat"], payload["environment"])

        response = self.client.get(f"/api/bots/jobs/{job_id}")

        self.assertEqual(response.status_code, 200)
        self.assertIn("Dependency download timed out", response.json["job"]["message"])
        self.assertNotIn("Traceback", response.get_data(as_text=True))

    def test_control_route_rejects_unknown_bot_id(self):
        response = self.client.post(f"/api/bot/{'b' * 32}/start")

        self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()